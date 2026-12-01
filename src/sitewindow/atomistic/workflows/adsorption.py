"""Relaxation, single-point and binding-energy workflows with content-addressed caching.

Binding energies (DERIVATIONS and manual C2):
    E_b(H; 1/2 H2) = E(sub+H) - E(sub) - E(H2)/2
    E_b(H; atom)   = E(sub+H) - E(sub) - E(H)
    E_b(H2)        = E(sub+H2) - E(sub) - E(H2)

Cache keys combine the structure hash, the calculator settings hash, the force tolerance and the
number of unpaired electrons, so that spin states of the same geometry are cached separately.
Under MPI every rank computes and only rank 0 writes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from traceback import walk_tb
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import CalculationFailed
from ase.io import read, write
from ase.optimize import BFGS, FIRE

from sitewindow.atomistic.calculators.base import Calculator, CalculatorSpec
from sitewindow.atomistic.parallel import abort, barrier, broadcast_array, is_master, rank, size
from sitewindow.atomistic.structures.builders import (
    hydrogen_atom,
    hydrogen_molecule,
    scale_tube_radius,
    set_unpaired_electrons,
    structure_hash,
)
from sitewindow.errors import ConvergenceError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RelaxResult:
    energy_eV: float
    max_force_eV_A: float
    n_steps: int
    converged: bool
    structure_hash: str
    settings_hash: str
    wall_s: float
    cached: bool
    scf_retried: bool = False
    magmoms: list[float] | None = None
    magmom: float | None = None


@dataclass(frozen=True)
class SinglePointResult:
    energy_eV: float
    structure_hash: str
    settings_hash: str
    wall_s: float
    cached: bool
    scf_retried: bool = False
    magmoms: list[float] | None = None
    magmom: float | None = None


def _robust(calc: Calculator) -> Calculator | None:
    """A variant of ``calc`` for retrying a failed self-consistent field, when the adapter has one."""
    robust = getattr(calc, "robust", None)
    return robust() if callable(robust) else None


def _fallback(calc: Calculator, exc: BaseException) -> tuple[Calculator | None, str]:
    """The variant of ``calc`` that answers a failure and what it changes: the damped mixer for a
    self-consistent field that did not converge, and no point-group symmetry for a structure that
    lost the symmetry its starting geometry had. Both keep the Hamiltonian and the cache key."""
    if is_symmetry_failure(exc):
        without = getattr(calc, "without_symmetry", None)
        return (without() if callable(without) else None), "without point-group symmetry"
    return _robust(calc), "with the damped mixer"


MAX_FALLBACKS = 2
GPAW_ASSERTIONS = frozenset({"findroot", "iterate"})
SYMMETRY_FAILURE_NAMES = frozenset({"SymmetryBrokenError"})
SCF_FAILURE_NAMES = frozenset(
    {"CalculationFailed", "KohnShamConvergenceError", "ConvergenceError", "TooFewBandsError"}
)


def is_scf_failure(exc: BaseException) -> bool:
    """Whether an exception reports a self-consistent field that did not converge: ASE's
    ``CalculationFailed`` (tblite) or GPAW's convergence errors, matched by class name so that
    the engines stay optional imports, and GPAW's collective assertions on a field that diverged or whose
    convergence its ranks judge differently."""
    if isinstance(exc, CalculationFailed):
        return True
    if isinstance(exc, AssertionError):
        # Two assertions of GPAW that every rank raises together: its Fermi-level search does not
        # end on diverged (NaN) eigenvalues, and the ranks disagree on whether a step converged.
        frames = [(f.f_code.co_filename, f.f_code.co_name) for f, _ in walk_tb(exc.__traceback__)]
        return bool(frames) and "gpaw" in frames[-1][0] and frames[-1][1] in GPAW_ASSERTIONS
    return any(c.__name__ in SCF_FAILURE_NAMES for c in type(exc).__mro__)


def is_symmetry_failure(exc: BaseException) -> bool:
    """Whether an engine reports that a structure no longer has the symmetry it started with."""
    return any(c.__name__ in SYMMETRY_FAILURE_NAMES for c in type(exc).__mro__)


RANK_FAILURE_EXIT = 43
MAX_RANK_FAILURES = 2


def rank_failures(cache_dir: Path | None, key: str) -> int:
    """How many earlier runs this calculation ended by an engine error outside the collective
    failures, counted by rank 0 so that every rank takes the same path."""
    if cache_dir is None:
        return 0
    n = 0
    if is_master():
        while (cache_dir / f"{key}.rankfail{n}").exists():
            n += 1
    return int(broadcast_array([float(n)])[0])


def stop_every_rank(exc: BaseException, cache_dir: Path | None, key: str, earlier: int) -> None:
    """End the parallel run on an engine error that need not have reached every rank.

    GPAW distributes the k-points, so that each rank solves its own electrostatic problem and one
    rank alone can reject a diverged density; the others wait in a collective call that the failed
    rank never enters. The error is recorded beside the cache entry and every rank ends with
    ``RANK_FAILURE_EXIT``; the next run starts this calculation with the damped mixer and, after a
    second failure, reports it as not converged. Nothing happens in a serial run or for an error
    raised outside the engine."""
    frames = [f.f_code.co_filename for f, _ in walk_tb(exc.__traceback__)]
    if size() == 1 or cache_dir is None or not (frames and "gpaw" in frames[-1]):
        return
    log.error("%s: %s on rank %d: %s", key, type(exc).__name__, rank(), exc)
    (cache_dir / f"{key}.rankfail{earlier}").write_text(
        json.dumps({"error": f"{type(exc).__name__}: {exc}", "rank": rank()})
    )
    abort(RANK_FAILURE_EXIT)


def _start(
    calc: Calculator, kind: str, key: str, earlier: int
) -> tuple[Calculator, bool, set[str]]:
    """The calculator a calculation begins with and whether that is a retry: the damped mixer
    after a run that an engine error ended on one rank."""
    if earlier == 0:
        return calc, False, set()
    robust = _robust(calc)
    if robust is None or earlier >= MAX_RANK_FAILURES:
        raise ConvergenceError(f"{kind} {key}: an engine error ended {earlier} earlier runs")
    log.warning("%s %s: ended by an engine error before, starting with the damped mixer", kind, key)
    return robust, True, {"with the damped mixer"}


def final_magnetic_moments(atoms: Atoms) -> list[float] | None:
    """Converged magnetic moments of a calculation, when the calculator provides them.

    A sum calculator (density functional plus dispersion) implements only the properties common
    to its parts, so the moments are taken from the part that has them.
    """
    try:
        return [float(m) for m in np.atleast_1d(atoms.get_magnetic_moments())]
    except Exception:
        pass
    parts = getattr(getattr(atoms.calc, "mixer", None), "calcs", None) or []
    for part in parts:
        try:
            moments = part.get_property("magmoms", atoms, allow_calculation=False)
            if moments is None:
                moments = part.get_magnetic_moments(atoms)
            return [float(m) for m in np.atleast_1d(moments)]
        except Exception:
            continue
    return None


def final_total_moment(atoms: Atoms) -> float | None:
    """Integrated total magnetic moment of a calculation, taken like the atomic moments from
    the part of a sum calculator that provides it. In a projector-augmented-wave calculation it
    integrates the whole spin density, whereas the atomic moments cover only the augmentation
    spheres, so their sum lies below it."""
    try:
        return float(atoms.get_magnetic_moment())
    except Exception:
        pass
    parts = getattr(getattr(atoms.calc, "mixer", None), "calcs", None) or []
    for part in parts:
        try:
            moment = part.get_property("magmom", atoms, allow_calculation=False)
            if moment is None:
                moment = part.get_magnetic_moment(atoms)
            return float(moment)
        except Exception:
            continue
    return None


def unpaired_electrons(atoms: Atoms) -> int:
    """Nominal number of unpaired electrons: the count ``set_unpaired_electrons`` recorded in
    ``atoms.info``, otherwise the rounded sum of the initial magnetic moments."""
    nominal = atoms.info.get("n_unpaired")
    if nominal is not None:
        return int(nominal)
    return int(round(float(np.sum(atoms.get_initial_magnetic_moments()))))


def moment_tag(atoms: Atoms) -> str:
    """Cache-key suffix for a non-canonical initial-moment distribution (a symmetry-broken start
    or the moments of a previous stage): empty when the moments are the placement
    ``set_unpaired_electrons`` makes for the nominal count, so that results of the canonical
    start keep their keys."""
    moments = np.asarray(atoms.get_initial_magnetic_moments(), dtype=float)
    canonical = atoms.copy()
    set_unpaired_electrons(canonical, unpaired_electrons(atoms))
    if np.allclose(moments, canonical.get_initial_magnetic_moments(), atol=5e-3):
        return ""
    return "_m" + hashlib.sha256(np.round(moments, 2).tobytes()).hexdigest()[:8]


def constraint_tag(constraints: Sequence[Any] | None) -> str:
    """Short deterministic tag of a list of ASE constraints (from their ``todict`` forms)."""
    if not constraints:
        return ""
    payload = json.dumps(
        [c.todict() for c in constraints], sort_keys=True, default=lambda o: o.tolist()
    )
    return "_c" + hashlib.sha256(payload.encode()).hexdigest()[:8]


def _cache_key(
    atoms: Atoms,
    spec: CalculatorSpec,
    fmax: float,
    fixed_cell: bool,
    constraints: Sequence[Any] | None = None,
) -> str:
    return (
        f"{structure_hash(atoms)}_{spec.settings_hash}_f{fmax:g}_{int(fixed_cell)}"
        f"_u{unpaired_electrons(atoms)}{moment_tag(atoms)}{constraint_tag(constraints)}"
    )


def _cached(meta_p: Path) -> bool:
    """Whether a cache entry exists, decided by rank 0 so that every rank takes the same path."""
    return bool(broadcast_array([float(meta_p.exists())])[0])


def _store(cache_dir: Path, key: str, atoms: Atoms, meta: dict) -> None:
    """Write the cache entry. ``ase.io.write`` and ``ase.io.read`` are collective under an MPI
    world (rank 0 performs the I/O and broadcasts), so every rank must call them; only the plain
    JSON write is restricted to rank 0."""
    out = atoms.copy()
    out.info = {}
    out.calc = None
    write(cache_dir / f"{key}.extxyz", out)
    if is_master():
        (cache_dir / f"{key}.json").write_text(json.dumps(meta))
    barrier()


def relax(
    atoms: Atoms,
    calc: Calculator,
    cache_dir: Path | None = None,
    fmax: float = 0.05,
    steps: int = 400,
    optimizer: str = "BFGS",
    fixed_cell: bool = True,
    constraints: Sequence[Any] | None = None,
) -> tuple[Atoms, RelaxResult]:
    """Relax ``atoms`` with ``calc``; results are cached by structure, settings and spin state.

    The returned structure keeps ``atoms.info`` (recipe metadata) and its initial magnetic
    moments; only positions change. ``constraints`` (ASE constraint objects, for example a fixed
    bond length or a fixed plane along a reaction coordinate) replace any constraint carried by
    ``atoms``; they are part of the cache key and the reported maximum force is the constrained
    one.
    """
    spec = CalculatorSpec(calc.name, calc.tier, calc.settings())
    key = _cache_key(atoms, spec, fmax, fixed_cell, constraints)
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        if is_master():
            cache_dir.mkdir(parents=True, exist_ok=True)
        barrier()
        meta_p = cache_dir / f"{key}.json"
        if _cached(meta_p):
            meta = json.loads(meta_p.read_text())
            stored = meta.pop("positions", None)
            relaxed = atoms.copy()
            if stored is None:
                stored = read(cache_dir / f"{key}.extxyz").positions
            relaxed.positions = np.asarray(stored, dtype=float)
            return relaxed, RelaxResult(**{**meta, "cached": True})
    a = atoms.copy()
    if constraints is not None:
        a.set_constraint(list(constraints))
    earlier = rank_failures(cache_dir, key)
    current, retried, used = _start(calc, "relax", key, earlier)
    current.attach(a)
    t0 = time.perf_counter()
    done = 0
    for attempt in range(MAX_FALLBACKS + 1):
        opt = (BFGS if optimizer == "BFGS" else FIRE)(a, logfile=None)
        try:
            converged = bool(opt.run(fmax=fmax, steps=max(steps - done, 1 if attempt else 0)))
            break
        except Exception as exc:
            if not (is_scf_failure(exc) or is_symmetry_failure(exc)):
                stop_every_rank(exc, cache_dir, key, earlier)
                raise
            nxt, what = _fallback(current, exc)
            if nxt is None or what in used:
                after = f" (after the retry {what})" if attempt else ""
                raise ConvergenceError(f"relax {key}: {exc}{after}") from exc
            log.warning("relax %s: %s, retrying %s", key, type(exc).__name__, what)
            retried = True
            used.add(what)
            done += int(opt.get_number_of_steps())
            current = nxt
            current.attach(a)
    e = float(a.get_potential_energy())
    fmax_final = float(np.linalg.norm(a.get_forces(), axis=1).max()) if len(a) > 1 else 0.0
    moments = final_magnetic_moments(a)
    total = final_total_moment(a)
    a.calc = None
    # Under MPI every rank holds rank 0's result, whatever the calculator's own parallelism.
    a.positions = broadcast_array(a.positions)
    scalars = broadcast_array([e, fmax_final, float(opt.get_number_of_steps()), float(converged)])
    if moments is not None:
        moments = [float(m) for m in broadcast_array(moments)]
    if total is not None:
        total = float(broadcast_array([total])[0])
    res = RelaxResult(
        float(scalars[0]),
        float(scalars[1]),
        done + int(scalars[2]),
        bool(scalars[3]),
        structure_hash(atoms),
        spec.settings_hash,
        time.perf_counter() - t0,
        False,
        retried,
        moments,
        total,
    )
    log.info(
        "relax %s n=%d steps=%d fmax=%.3f converged=%s wall=%.1fs",
        key,
        len(a),
        res.n_steps,
        res.max_force_eV_A,
        res.converged,
        res.wall_s,
    )
    if cache_dir is not None:
        # The structure file holds eight decimals; a resumed workflow continues from the positions
        # of the uninterrupted one only if they are kept in full.
        meta = {k: v for k, v in asdict(res).items() if k != "cached"}
        _store(cache_dir, key, a, {**meta, "positions": a.positions.tolist()})
    return a, res


def single_point(
    atoms: Atoms, calc: Calculator, cache_dir: Path | None = None
) -> SinglePointResult:
    """Total energy of ``atoms`` with ``calc`` without relaxation, cached like :func:`relax`."""
    spec = CalculatorSpec(calc.name, calc.tier, calc.settings())
    key = (
        f"{structure_hash(atoms)}_{spec.settings_hash}_sp_u{unpaired_electrons(atoms)}"
        f"{moment_tag(atoms)}"
    )
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        if is_master():
            cache_dir.mkdir(parents=True, exist_ok=True)
        barrier()
        meta_p = cache_dir / f"{key}.json"
        if _cached(meta_p):
            meta = json.loads(meta_p.read_text())
            return SinglePointResult(**{**meta, "cached": True})
    a = atoms.copy()
    earlier = rank_failures(cache_dir, key)
    current, retried, used = _start(calc, "single point", key, earlier)
    current.attach(a)
    t0 = time.perf_counter()
    for attempt in range(MAX_FALLBACKS + 1):
        try:
            e_local = a.get_potential_energy()
            break
        except Exception as exc:
            if not (is_scf_failure(exc) or is_symmetry_failure(exc)):
                stop_every_rank(exc, cache_dir, key, earlier)
                raise
            nxt, what = _fallback(current, exc)
            if nxt is None or what in used:
                after = f" (after the retry {what})" if attempt else ""
                raise ConvergenceError(f"single point {key}: {exc}{after}") from exc
            log.warning("single point %s: %s, retrying %s", key, type(exc).__name__, what)
            retried = True
            used.add(what)
            current = nxt
            current.attach(a)
    e = float(broadcast_array([e_local])[0])
    moments = final_magnetic_moments(a)
    total = final_total_moment(a)
    if moments is not None:
        moments = [float(m) for m in broadcast_array(moments)]
    if total is not None:
        total = float(broadcast_array([total])[0])
    res = SinglePointResult(
        e,
        structure_hash(atoms),
        spec.settings_hash,
        time.perf_counter() - t0,
        False,
        retried,
        moments,
        total,
    )
    log.info("single point %s n=%d wall=%.1fs", key, len(a), res.wall_s)
    if cache_dir is not None:
        _store(cache_dir, key, a, {k: v for k, v in asdict(res).items() if k != "cached"})
    a.calc = None
    return res


def reference_energies(
    calc: Calculator, cache_dir: Path | None = None, pbc: bool = False
) -> dict[str, float]:
    """Relaxed energies of H2 and the H atom with the same calculator."""
    h2, r2 = relax(hydrogen_molecule(pbc=pbc), calc, cache_dir, fmax=0.01)
    h, r1 = relax(hydrogen_atom(pbc=pbc), calc, cache_dir, fmax=0.01, steps=0)
    return {"E_H2": r2.energy_eV, "E_H": r1.energy_eV, "H2_bond_A": float(h2.get_distance(0, 1))}


def binding_energies(
    E_sub: float, E_sub_ads: float, refs: dict[str, float], adsorbate: str = "H", n: int = 1
) -> dict[str, float]:
    """Binding energy per adsorbed entity for ``n`` H atoms or one H2 molecule."""
    if adsorbate == "H":
        return {
            "E_bind_H_half_H2": (E_sub_ads - E_sub - 0.5 * n * refs["E_H2"]) / n,
            "E_bind_H_atom": (E_sub_ads - E_sub - n * refs["E_H"]) / n,
        }
    if adsorbate == "H2":
        return {"E_bind_H2": E_sub_ads - E_sub - refs["E_H2"]}
    raise ValueError(adsorbate)


def relax_tube_radius(
    atoms: Atoms,
    calc: Calculator,
    cache_dir: Path | None = None,
    step: float = 0.005,
    tol: float = 1e-4,
    max_iter: int = 4,
) -> tuple[Atoms, dict[str, Any]]:
    """Minimize the energy of a tube along its uniform radial breathing coordinate.

    A per-atom force criterion does not resolve this collective strain: in a wide tube rolled at
    the graphene bond length the radial force on every atom is small while the strain energy of
    the whole tube is of order N F^2 / 2k, a few tenths of an eV for several hundred atoms, and a
    hydrogenated tube relaxes part of it during its own relaxation while the clean tube does not.
    Single points at the radial scales s - step, s and s + step are interpolated by a parabola,
    the scale is moved to its minimum (at most two steps at a time) until the move is below
    ``tol``, and the lowest sampled scale is kept. Returns the scaled structure and a record with
    the scale, the energy change from the unscaled tube and the number of single points.
    """
    energies: dict[float, float] = {}

    def energy(scale: float) -> float:
        key = round(scale, 8)
        if key not in energies:
            energies[key] = single_point(scale_tube_radius(atoms, key), calc, cache_dir).energy_eV
        return energies[key]

    s = 1.0
    e_ref = energy(1.0)
    for _ in range(max_iter):
        e_m, e_0, e_p = energy(s - step), energy(s), energy(s + step)
        curvature = e_m - 2.0 * e_0 + e_p
        if curvature <= 0.0:
            s_new = s - step if e_m < e_p else s + step
        else:
            s_new = s + 0.5 * step * (e_m - e_p) / curvature
            s_new = min(max(s_new, s - 2.0 * step), s + 2.0 * step)
        moved = abs(s_new - s)
        s = s_new
        if moved < tol:
            break
    energy(s)
    best = min(energies, key=lambda k: energies[k])
    record = {
        "scale": float(best),
        "dE_eV": float(energies[best] - e_ref),
        "n_single_points": len(energies),
    }
    return scale_tube_radius(atoms, best), record


__all__ = [
    "SCF_FAILURE_NAMES",
    "is_scf_failure",
    "final_magnetic_moments",
    "final_total_moment",
    "moment_tag",
    "constraint_tag",
    "relax_tube_radius",
    "relax",
    "single_point",
    "RelaxResult",
    "SinglePointResult",
    "reference_energies",
    "binding_energies",
    "unpaired_electrons",
]

"""Located first-order saddles of the barrier pathways (manual C2, Governing principles).

A path maximum, whether the highest point of a constrained scan or the climbing image of a band,
is a saddle-point energy only when a structure is found at which

1. the largest force on any atom is below the force tolerance of the tier;
2. the partial Hessian over the hydrogen atoms of the pathway and their carbon neighbours (central
   differences of the forces with displacements of ``DELTA_A``) has exactly one imaginary mode
   beyond ``IMAGINARY_THRESHOLD_CM1``;
3. the structures displaced by ``IRC_STEP_A`` along that mode in either direction relax, one into
   the initial state of the pathway and the other into its product (each is classified every
   ``RELAX_CHUNK`` steps and its relaxation stops once it lies in either basin: both hydrogens
   back on their carbons, or the molecule formed).

The search (:func:`locate_saddle`) is a partitioned rational-function optimization (P-RFO; Baker,
J. Comput. Chem. 7, 385 (1986)) in the Cartesian coordinates of every atom from a single starting
structure. The mode followed uphill is the eigenvector of the model Hessian with the largest
overlap with the mode followed at the previous step, starting from the lowest mode of the exact
partial Hessian of the starting structure. The model Hessian starts as that exact block on the
active atoms and a bond-spring model elsewhere (``bond_spring_hessian``) and is updated after every
step by Bofill's combination of the symmetric rank-one and Powell updates (Int. J. Quantum Chem.
49, 13 (1994)). The step is limited by a trust radius on the largest atomic displacement, shrunk
when the energy change departs from the quadratic prediction and grown when it agrees.

Every energy and force evaluation is cached by structure, calculator settings and spin state, so
that an interrupted search replays its finished steps from the cache and continues where it
stopped (the algorithm is deterministic given the evaluations). Under MPI every rank runs the
same algorithm on the broadcast results of rank 0.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from sitewindow.atomistic.calculators.base import Calculator, CalculatorSpec
from sitewindow.atomistic.parallel import barrier, broadcast_array, is_master
from sitewindow.atomistic.structures.builders import structure_hash
from sitewindow.atomistic.workflows.adsorption import (
    _fallback,
    _start,
    is_scf_failure,
    is_symmetry_failure,
    moment_tag,
    rank_failures,
    relax,
    stop_every_rank,
    unpaired_electrons,
)
from sitewindow.atomistic.workflows.zpe import (
    M_D_AMU,
    frequencies_cm1,
    zero_point_energy_eV,
)
from sitewindow.constants import AMU_KG, C_LIGHT, M_H_AMU
from sitewindow.errors import ConvergenceError

log = logging.getLogger(__name__)

DELTA_A = 0.01
"""Finite-difference displacement of the partial Hessian (A)."""
IMAGINARY_THRESHOLD_CM1 = 50.0
"""A mode counts as imaginary when its frequency is below minus this value; numerical noise of
the finite differences and soft collective modes stay above it."""
IRC_STEP_A = 0.10
"""Largest atomic displacement of the two structures relaxed from the saddle along its mode."""
ACTIVE_CUTOFF_A = 1.8
"""A carbon within this distance of a pathway hydrogen at the starting structure belongs to the
active set, besides the carbon each hydrogen is bound to in the initial state."""
BOUND_CH_A = 1.35
"""Carbon-hydrogen distance below which a hydrogen is bound to that carbon (the intact-bond limit
of the barrier workflow)."""
RELAX_CHUNK = 25
"""Steps between the classifications of a structure relaxing from the saddle."""
TRUST_START_A = 0.10
TRUST_MIN_A = 0.01
TRUST_MAX_A = 0.20
SPRING_CC_EV_A2 = 30.0
SPRING_CH_EV_A2 = 30.0
SPRING_HH_EV_A2 = 35.0
ISOTROPIC_EV_A2 = 2.0
EV_J = 1.602176634e-19


# --------------------------------------------------------------------------- evaluations


class Evaluator:
    """Energy and forces of one structure template at given positions, cached and robust.

    One calculator stays attached to a working copy of the template, so that an engine with a
    self-consistent field starts each evaluation from the previous solution. An evaluation whose
    field does not converge is repeated once with the engine's damped variant (the same
    Hamiltonian and cache key), after which it raises.
    """

    def __init__(self, template: Atoms, calc: Calculator, cache_dir: Path | None = None) -> None:
        self.template = template.copy()
        self.template.calc = None
        self.calc = calc
        self.spec = CalculatorSpec(calc.name, calc.tier, calc.settings())
        self.cache_dir = None if cache_dir is None else Path(cache_dir) / "saddle"
        if self.cache_dir is not None and is_master():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        barrier()
        self._atoms: Atoms | None = None
        self.n_computed = 0
        self.n_cached = 0

    def _key(self, a: Atoms) -> str:
        return (
            f"{structure_hash(a)}_{self.spec.settings_hash}_ef_u{unpaired_electrons(a)}"
            f"{moment_tag(a)}"
        )

    def __call__(self, positions: np.ndarray) -> tuple[float, np.ndarray]:
        a = self.template.copy()
        a.positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        key = self._key(a)
        path = None if self.cache_dir is None else self.cache_dir / f"{key}.json"
        if path is not None and bool(broadcast_array([float(path.exists())])[0]):
            doc = json.loads(path.read_text())
            self.n_cached += 1
            return float(doc["energy_eV"]), np.asarray(doc["forces_eV_A"], dtype=float)
        earlier = rank_failures(self.cache_dir, key)
        current, retried, used = _start(self.calc, "evaluation", key, earlier)
        if self._atoms is None or retried:
            self._atoms = self.template.copy()
            current.attach(self._atoms)
        self._atoms.positions = a.positions
        while True:
            try:
                e = float(self._atoms.get_potential_energy())
                f = np.asarray(self._atoms.get_forces(), dtype=float)
                break
            except Exception as exc:
                if not (is_scf_failure(exc) or is_symmetry_failure(exc)):
                    stop_every_rank(exc, self.cache_dir, key, earlier)
                    raise
                nxt, what = _fallback(current, exc)
                if nxt is None or what in used:
                    raise ConvergenceError(f"evaluation {key}: {exc}") from exc
                log.warning("evaluation %s: %s, retrying %s", key, type(exc).__name__, what)
                used.add(what)
                current = nxt
                self._atoms = self.template.copy()
                self._atoms.positions = a.positions
                current.attach(self._atoms)
        e = float(broadcast_array([e])[0])
        f = np.asarray(broadcast_array(f), dtype=float).reshape(-1, 3)
        self.n_computed += 1
        if path is not None and is_master():
            path.write_text(json.dumps({"energy_eV": e, "forces_eV_A": f.tolist()}))
        barrier()
        return e, f


# --------------------------------------------------------------------------- Hessians and modes


def active_atoms(
    atoms: Atoms,
    hydrogens: Sequence[int],
    initial: Atoms | None = None,
    cutoff_A: float = ACTIVE_CUTOFF_A,
) -> list[int]:
    """The hydrogens of the pathway and their carbon neighbours: every carbon within ``cutoff_A``
    of one of the hydrogens in ``atoms`` and the carbon each hydrogen is bound to (its nearest
    carbon) in ``initial``."""
    carbons = [k for k in range(len(atoms)) if atoms.numbers[k] == 6]
    if not carbons:
        return [int(h) for h in hydrogens]
    chosen: set[int] = set()
    for h in hydrogens:
        d = atoms.get_distances(int(h), carbons, mic=True)
        chosen.update(int(carbons[k]) for k in np.flatnonzero(d <= cutoff_A))
        if initial is not None:
            d0 = initial.get_distances(int(h), carbons, mic=True)
            chosen.add(int(carbons[int(np.argmin(d0))]))
    return [int(h) for h in hydrogens] + sorted(chosen)


def partial_hessian(
    evaluate: Evaluator, positions: np.ndarray, active: Sequence[int], delta_A: float = DELTA_A
) -> np.ndarray:
    """Hessian block (eV A^-2) over the Cartesian coordinates of ``active`` by central differences
    of the forces on those atoms; symmetrized."""
    x0 = np.asarray(positions, dtype=float).reshape(-1, 3)
    idx = list(active)
    n = len(idx)
    H = np.zeros((3 * n, 3 * n))
    for a, i in enumerate(idx):
        for k in range(3):
            fp = _shifted(evaluate, x0, i, k, +delta_A)[idx].ravel()
            fm = _shifted(evaluate, x0, i, k, -delta_A)[idx].ravel()
            H[:, 3 * a + k] = -(fp - fm) / (2.0 * delta_A)
    return 0.5 * (H + H.T)


def _shifted(evaluate: Evaluator, x0: np.ndarray, i: int, k: int, d: float) -> np.ndarray:
    x = x0.copy()
    x[i, k] += d
    return evaluate(x)[1]


@dataclass(frozen=True)
class Modes:
    """Harmonic modes of a partial Hessian: frequencies (cm^-1, imaginary ones negative) in
    ascending order and the Cartesian displacement of each mode (columns, unit norm)."""

    frequencies_cm1: np.ndarray
    vectors: np.ndarray

    def n_imaginary(self, threshold_cm1: float = IMAGINARY_THRESHOLD_CM1) -> int:
        return int(np.sum(self.frequencies_cm1 < -threshold_cm1))


def normal_modes(hessian_eV_A2: np.ndarray, masses_amu: Sequence[float]) -> Modes:
    """Mass-weighted diagonalization of a Hessian block."""
    m = np.repeat(np.asarray(masses_amu, dtype=float), 3)
    D = hessian_eV_A2 / np.sqrt(np.outer(m, m))
    lam, q = np.linalg.eigh(D)
    scale = EV_J / 1.0e-20 / AMU_KG
    omega = np.sign(lam) * np.sqrt(np.abs(lam) * scale)
    freqs = omega / (2.0 * np.pi * C_LIGHT * 100.0)
    x = q / np.sqrt(m)[:, None]
    x /= np.linalg.norm(x, axis=0)[None, :]
    return Modes(freqs, x)


def bond_spring_hessian(atoms: Atoms, positions: np.ndarray | None = None) -> np.ndarray:
    """Model Hessian (eV A^-2) of springs along the bonds of ``atoms`` and a weak isotropic term:
    stiff along carbon-carbon and carbon-hydrogen bonds, soft across them, which is the
    anisotropy a diagonal guess misses for a puckering sheet."""
    x = atoms.positions if positions is None else np.asarray(positions).reshape(-1, 3)
    n = len(atoms)
    H = ISOTROPIC_EV_A2 * np.eye(3 * n)
    a = atoms.copy()
    a.positions = x
    limits = {(6, 6): 1.75, (1, 6): 1.35, (6, 1): 1.35, (1, 1): 1.0}
    springs = {
        (6, 6): SPRING_CC_EV_A2,
        (1, 6): SPRING_CH_EV_A2,
        (6, 1): SPRING_CH_EV_A2,
        (1, 1): SPRING_HH_EV_A2,
    }
    for i in range(n - 1):
        d = a.get_distances(i, list(range(i + 1, n)), mic=True, vector=True)
        r = np.linalg.norm(d, axis=1)
        for off, (vec, dist) in enumerate(zip(d, r)):
            j = i + 1 + off
            pair = (int(a.numbers[i]), int(a.numbers[j]))
            if pair not in limits or dist > limits[pair]:
                continue
            u = vec / dist
            block = springs[pair] * np.outer(u, u)
            si, sj = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            H[si, si] += block
            H[sj, sj] += block
            H[si, sj] -= block
            H[sj, si] -= block
    return H


def bofill_update(B: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bofill's update of a model Hessian for a step ``s`` with gradient change ``y``."""
    xi = y - B @ s
    ss = float(s @ s)
    xs = float(xi @ s)
    xx = float(xi @ xi)
    if ss < 1e-16 or xx < 1e-20:
        return B
    psb = (np.outer(xi, s) + np.outer(s, xi)) / ss - xs * np.outer(s, s) / ss**2
    if abs(xs) < 1e-12:
        return B + psb
    sr1 = np.outer(xi, xi) / xs
    phi = xs * xs / (xx * ss)
    return B + phi * sr1 + (1.0 - phi) * psb


def _rfo_shift(b: np.ndarray, g: np.ndarray) -> float:
    """Lowest root of lambda = sum g_i^2 / (lambda - b_i), which lies below min(b): the shift
    of the rational-function step on the minimized modes (the lowest eigenvalue of the
    augmented Hessian, found by bisection on its secular equation)."""
    if len(b) == 0:
        return 0.0
    g2 = g * g
    b_min = float(np.min(b))

    def f(lam: float) -> float:
        return float(lam + np.sum(g2 / (b - lam)))

    hi = b_min - 1e-8 * max(1.0, abs(b_min))
    if f(hi) <= 0.0:
        # No sign change: the gradient vanishes on the lowest mode, whose eigenvalue is the root.
        return hi
    lo = min(b_min, 0.0) - 1.0 - float(np.sqrt(np.sum(g2)))
    while f(lo) > 0.0:
        lo = 2.0 * lo - 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-12 * max(1.0, abs(lo)):
            break
    return 0.5 * (lo + hi)


def prfo_step(
    B: np.ndarray, g: np.ndarray, mode: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """One P-RFO step: maximize along the eigenvector of ``B`` with the largest overlap with
    ``mode`` and minimize along the others. Returns the step, the followed eigenvector, its
    eigenvalue and the predicted energy change."""
    w, V = np.linalg.eigh(B)
    gt = V.T @ g
    k = int(np.argmax(np.abs(V.T @ mode)))
    b, f = float(w[k]), float(gt[k])
    lam_p = 0.5 * b + 0.5 * np.sqrt(b * b + 4.0 * f * f)
    h = np.zeros_like(gt)
    h[k] = -f / (b - lam_p) if abs(b - lam_p) > 1e-12 else 0.0
    others = np.array([i for i in range(len(w)) if i != k], dtype=int)
    lam_n = _rfo_shift(w[others], gt[others])
    h[others] = -gt[others] / (w[others] - lam_n)
    step = V @ h
    predicted = float(g @ step + 0.5 * step @ B @ step)
    v = V[:, k]
    if float(v @ mode) < 0:
        v = -v
    return step, v, b, predicted


# --------------------------------------------------------------------------- search


@dataclass
class SaddleSearch:
    """Outcome of a P-RFO search."""

    positions: np.ndarray
    energy_eV: float
    max_force_eV_A: float
    converged: bool
    n_steps: int
    n_evaluations: int
    history: list[dict[str, float]] = field(default_factory=list)


def prfo_search(
    evaluate: Evaluator,
    start: Atoms,
    active: Sequence[int],
    fmax: float = 0.05,
    max_steps: int = 150,
    hessian_active: np.ndarray | None = None,
    delta_A: float = DELTA_A,
) -> SaddleSearch:
    """P-RFO search for a first-order saddle from ``start`` (module docstring)."""
    x = start.positions.copy()
    n = len(start)
    idx = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in active])
    Ha = partial_hessian(evaluate, x, active, delta_A) if hessian_active is None else hessian_active
    B = bond_spring_hessian(start, x)
    B[np.ix_(idx, idx)] = Ha
    wa, va = np.linalg.eigh(Ha)
    mode = np.zeros(3 * n)
    mode[idx] = va[:, 0]
    e, f = evaluate(x)
    g = -f.ravel()
    trust = TRUST_START_A
    history: list[dict[str, float]] = []
    converged = False
    k = 0
    for k in range(1, max_steps + 1):
        fnorm = float(np.linalg.norm(f, axis=1).max())
        if fnorm < fmax:
            converged = True
            k -= 1
            break
        step, mode, curv, predicted = prfo_step(B, g, mode)
        longest = float(np.linalg.norm(step.reshape(-1, 3), axis=1).max())
        if longest > trust:
            step *= trust / longest
            predicted = float(g @ step + 0.5 * step @ B @ step)
        x_new = x + step.reshape(-1, 3)
        x_new = np.asarray(broadcast_array(x_new), dtype=float).reshape(-1, 3)
        e_new, f_new = evaluate(x_new)
        g_new = -f_new.ravel()
        actual = e_new - e
        ratio = actual / predicted if abs(predicted) > 1e-8 else 1.0
        if abs(ratio - 1.0) < 0.25 and longest >= trust * 0.99:
            trust = min(TRUST_MAX_A, 1.5 * trust)
        elif abs(ratio - 1.0) > 0.75:
            trust = max(TRUST_MIN_A, 0.5 * trust)
        B = bofill_update(B, step, g_new - g)
        history.append(
            {
                "step": float(k),
                "energy_eV": float(e_new),
                "max_force_eV_A": float(np.linalg.norm(f_new, axis=1).max()),
                "curvature_eV_A2": float(curv),
                "ratio": float(ratio),
                "trust_A": float(trust),
            }
        )
        x, e, f, g = x_new, e_new, f_new, g_new
    return SaddleSearch(
        x,
        float(e),
        float(np.linalg.norm(f, axis=1).max()),
        converged,
        k,
        evaluate.n_computed + evaluate.n_cached,
        history,
    )


# --------------------------------------------------------------------------- verification


@dataclass
class SaddleResult:
    """A saddle search with its verification (module docstring)."""

    structure: Atoms
    energy_eV: float
    max_force_eV_A: float
    search_converged: bool
    n_steps: int
    active: list[int]
    frequencies_cm1: list[float]
    n_imaginary: int
    imaginary_cm1: float | None
    endpoints: dict[str, str]
    endpoint_energies_eV: dict[str, float | None]
    endpoint_relax_converged: dict[str, bool]
    located: bool
    caveat: str | None
    zpe: dict[str, Any] | None
    wall_s: float
    n_evaluations: int
    start_label: str
    history: list[dict[str, float]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "energy_eV": self.energy_eV,
            "max_force_eV_A": self.max_force_eV_A,
            "search_converged": self.search_converged,
            "n_steps": self.n_steps,
            "active_atoms": self.active,
            "frequencies_cm1": self.frequencies_cm1,
            "n_imaginary": self.n_imaginary,
            "imaginary_cm1": self.imaginary_cm1,
            "imaginary_threshold_cm1": IMAGINARY_THRESHOLD_CM1,
            "endpoints": self.endpoints,
            "endpoint_energies_eV": self.endpoint_energies_eV,
            "endpoint_relax_converged": self.endpoint_relax_converged,
            "saddle_located": self.located,
            "saddle_caveat": self.caveat,
            "zpe": self.zpe,
            "wall_s": self.wall_s,
            "n_evaluations": self.n_evaluations,
            "start": self.start_label,
            "history": self.history,
        }


Classifier = Callable[[Atoms], str]


def recombination_classifier(
    initial: Atoms, hydrogens: Sequence[int], h2_bond_A: float, product_factor: float = 1.3
) -> Classifier:
    """Classify a relaxed structure of a recombination pathway: ``product`` when the two
    hydrogens form a molecule (within ``product_factor`` of the engine's bond length),
    ``initial`` when each is bound to the carbon it is bound to in ``initial``, ``other``
    otherwise."""
    carbons = [k for k in range(len(initial)) if initial.numbers[k] == 6]
    home = {
        int(h): int(carbons[int(np.argmin(initial.get_distances(int(h), carbons, mic=True)))])
        for h in hydrogens
    }
    h1, h2 = (int(h) for h in hydrogens)

    def classify(a: Atoms) -> str:
        if a.get_distance(h1, h2, mic=True) <= product_factor * h2_bond_A:
            return "product"
        if all(a.get_distance(c, h, mic=True) <= BOUND_CH_A for h, c in home.items()):
            return "initial"
        return "other"

    return classify


def sticking_classifier(
    carbon: int, hydrogen: int, far_distance_A: float, bound_A: float = BOUND_CH_A
) -> Classifier:
    """Classify a relaxed structure of a sticking pathway: ``initial`` (the reference of a
    sticking barrier is the separated reactants) when the hydrogen is beyond 1 A short of the far
    end of the grid, ``product`` when it is bound to its carbon."""

    def classify(a: Atoms) -> str:
        d = a.get_distance(carbon, hydrogen, mic=True)
        if d <= bound_A:
            return "product"
        if d >= far_distance_A - 1.0:
            return "initial"
        return "other"

    return classify


def endpoint_structures(
    saddle: Atoms, vector: np.ndarray, step_A: float = IRC_STEP_A
) -> dict[str, Atoms]:
    """The saddle displaced along its mode (Cartesian displacement of every atom, ``vector``)
    in both directions, scaled so that the largest atomic displacement is ``step_A``."""
    v = np.asarray(vector, dtype=float).reshape(-1, 3)
    v = v * (step_A / float(np.linalg.norm(v, axis=1).max()))
    out = {}
    for sign, label in ((+1.0, "plus"), (-1.0, "minus")):
        a = saddle.copy()
        a.positions = saddle.positions + sign * v
        out[label] = a
    return out


def locate_saddle(
    start: Atoms,
    calc: Calculator,
    hydrogens: Sequence[int],
    classify: Classifier,
    cache_dir: Path | None,
    initial: Atoms | None = None,
    fmax: float = 0.05,
    max_steps: int = 150,
    relax_steps: int = 300,
    start_label: str = "",
    zpe_hydrogens: Sequence[int] | None = None,
) -> SaddleResult:
    """Search for the saddle from ``start`` and verify it (module docstring). ``classify`` names
    a relaxed structure ``initial``, ``product`` or ``other``. With ``zpe_hydrogens`` the
    zero-point energies of the hydrogen block at the saddle are returned for H and D (the lowest
    mode, the reaction coordinate, dropped), for the deuterium shift of the barrier."""
    t0 = time.perf_counter()
    evaluate = Evaluator(start, calc, cache_dir)
    active = active_atoms(start, hydrogens, initial)
    search = prfo_search(evaluate, start, active, fmax=fmax, max_steps=max_steps)
    saddle = start.copy()
    saddle.positions = search.positions
    saddle.calc = None
    active = active_atoms(saddle, hydrogens, initial)
    H = partial_hessian(evaluate, saddle.positions, active)
    masses = [float(start.get_masses()[i]) for i in active]
    modes = normal_modes(H, masses)
    n_imag = modes.n_imaginary()
    imag = float(modes.frequencies_cm1[0]) if modes.frequencies_cm1[0] < 0 else None
    vec = np.zeros((len(start), 3))
    for a, i in enumerate(active):
        vec[i] = modes.vectors[3 * a : 3 * a + 3, 0]
    endpoints: dict[str, str] = {}
    energies: dict[str, float | None] = {}
    relaxed_ok: dict[str, bool] = {}
    for label, disp in endpoint_structures(saddle, vec).items():
        # Relaxed in chunks of RELAX_CHUNK steps and classified after each, so that a structure is
        # not relaxed further once it lies in the basin of the initial state or of the product.
        end, used, kind = disp, 0, "other"
        try:
            while used < relax_steps:
                chunk = min(RELAX_CHUNK, relax_steps - used)
                end, res = relax(end, calc, cache_dir, fmax=fmax, steps=chunk)
                used += chunk
                kind = classify(end)
                if kind != "other" or res.converged:
                    break
        except (ConvergenceError, RuntimeError) as exc:
            log.warning("relaxation from the saddle (%s) failed: %s", label, exc)
            endpoints[label], energies[label], relaxed_ok[label] = "failed", None, False
            continue
        endpoints[label] = kind
        energies[label] = float(res.energy_eV)
        relaxed_ok[label] = bool(res.converged)
    reasons = []
    if not search.converged:
        reasons.append(f"the search did not converge in {search.n_steps} steps")
    if n_imag != 1:
        reasons.append(f"{n_imag} imaginary modes in the partial Hessian")
    if sorted(endpoints.values()) != ["initial", "product"]:
        reasons.append(
            "the saddle relaxes into "
            + " and ".join(f"{endpoints[k]} ({k})" for k in sorted(endpoints))
        )
    caveat = "; ".join(reasons) or None
    zpe = None
    if zpe_hydrogens:
        zpe = _zpe_at_saddle(H, active, zpe_hydrogens)
    result = SaddleResult(
        structure=saddle,
        energy_eV=search.energy_eV,
        max_force_eV_A=search.max_force_eV_A,
        search_converged=search.converged,
        n_steps=search.n_steps,
        active=list(active),
        frequencies_cm1=[float(v) for v in modes.frequencies_cm1],
        n_imaginary=n_imag,
        imaginary_cm1=imag,
        endpoints=endpoints,
        endpoint_energies_eV=energies,
        endpoint_relax_converged=relaxed_ok,
        located=caveat is None,
        caveat=caveat,
        zpe=zpe,
        wall_s=time.perf_counter() - t0,
        n_evaluations=evaluate.n_computed + evaluate.n_cached,
        start_label=start_label,
        history=search.history,
    )
    log.info(
        "saddle from %s: E=%.4f eV fmax=%.3f steps=%d imaginary=%d (%s cm^-1) endpoints=%s "
        "located=%s%s wall=%.0fs",
        start_label or "start",
        result.energy_eV,
        result.max_force_eV_A,
        result.n_steps,
        n_imag,
        "none" if imag is None else f"{imag:.0f}",
        endpoints,
        result.located,
        "" if caveat is None else ": " + caveat,
        result.wall_s,
    )
    return result


def hydrogen_block(H: np.ndarray, active: Sequence[int], hydrogens: Sequence[int]) -> np.ndarray:
    """The rows and columns of ``hydrogens`` in a partial Hessian over ``active``."""
    pos = [list(active).index(int(h)) for h in hydrogens]
    idx = np.concatenate([[3 * p, 3 * p + 1, 3 * p + 2] for p in pos])
    return H[np.ix_(idx, idx)]


def _zpe_at_saddle(
    H: np.ndarray, active: Sequence[int], hydrogens: Sequence[int]
) -> dict[str, Any]:
    block = hydrogen_block(H, active, hydrogens)
    out: dict[str, Any] = {"hydrogen_indices": [int(h) for h in hydrogens]}
    for iso, mass in (("H", M_H_AMU), ("D", M_D_AMU)):
        f = frequencies_cm1(block, np.full(len(hydrogens), mass))
        out[iso] = {
            "frequencies_cm1": f.tolist(),
            "zpe_eV": zero_point_energy_eV(f, drop_lowest=True),
        }
    return out


def initial_state_zpe(
    initial: Atoms,
    calc: Calculator,
    hydrogens: Sequence[int],
    cache_dir: Path | None,
    delta_A: float = DELTA_A,
) -> dict[str, Any]:
    """Zero-point energies of the hydrogen block at the relaxed initial state for H and D."""
    evaluate = Evaluator(initial, calc, cache_dir)
    block = partial_hessian(evaluate, initial.positions, hydrogens, delta_A)
    out: dict[str, Any] = {"hydrogen_indices": [int(h) for h in hydrogens]}
    for iso, mass in (("H", M_H_AMU), ("D", M_D_AMU)):
        f = frequencies_cm1(block, np.full(len(hydrogens), mass))
        out[iso] = {"frequencies_cm1": f.tolist(), "zpe_eV": zero_point_energy_eV(f)}
    return out


def deuterium_shift(zpe_initial: dict[str, Any], zpe_saddle: dict[str, Any]) -> dict[str, float]:
    """Zero-point corrections of the barrier for H and D and the shift of the deuterium barrier
    (DERIVATIONS 4.8): [ZPE_TS(D) - ZPE_init(D)] - [ZPE_TS(H) - ZPE_init(H)]."""
    cH = zpe_saddle["H"]["zpe_eV"] - zpe_initial["H"]["zpe_eV"]
    cD = zpe_saddle["D"]["zpe_eV"] - zpe_initial["D"]["zpe_eV"]
    return {
        "zpe_barrier_correction_H_eV": float(cH),
        "zpe_barrier_correction_D_eV": float(cD),
        "delta_barrier_D_minus_H_eV": float(cD - cH),
    }


def channel_check(
    structure: Atoms, hydrogens: Sequence[int], limit_A: float = 2.5
) -> tuple[bool, str | None]:
    """Whether a recombination transition structure lies in the recombination channel: each
    hydrogen of the pair within ``limit_A`` of a carbon or of the other hydrogen. A band whose
    highest image holds a hydrogen farther from both sits on the plateau of a detached atom,
    where the forces vanish without a saddle."""
    carbons = [k for k in range(len(structure)) if structure.numbers[k] == 6]
    h1, h2 = (int(h) for h in hydrogens)
    hh = float(structure.get_distance(h1, h2, mic=True))
    far = []
    for h in (h1, h2):
        dc = float(np.min(structure.get_distances(h, carbons, mic=True)))
        if min(dc, hh) > limit_A:
            far.append(f"H{h} {dc:.2f} A from the nearest carbon")
    if far:
        return False, (
            "the transition structure leaves the recombination channel ("
            + ", ".join(far)
            + f", H-H {hh:.2f} A)"
        )
    return True, None


def transplant(
    target: Atoms,
    source: Atoms,
    target_anchor: Sequence[int],
    source_anchor: Sequence[int],
    moved: Sequence[int],
    source_moved: Sequence[int],
    target_normal: Sequence[float] = (0.0, 0.0, 1.0),
    source_normal: Sequence[float] = (0.0, 0.0, 1.0),
    radius_A: float = 4.0,
    source_initial: Atoms | None = None,
) -> Atoms:
    """``target`` with the local geometry of ``source`` around a pathway.

    With ``source_initial`` (the initial state of the pathway of ``source``) the displacements of
    ``source`` from that state are transplanted instead of its positions: every atom of ``target``
    within ``radius_A`` of the anchor midpoint is matched, by frame coordinates in the two initial
    states, to the atom of the same element in ``source_initial`` (within 0.5 A) and moves by that
    atom's displacement, rotated into the target frame; the hydrogens ``moved`` move by those of
    ``source_moved``. A curved target then keeps its own curvature, which a transplant of the
    positions of a flat source would remove.

    Each structure gets a local frame at the midpoint of its two anchor carbons: the first axis
    along the anchor vector (first to second anchor) projected onto the surface plane, the third
    along the surface normal. The hydrogens ``moved`` take the positions of ``source_moved``
    expressed in the target frame, and every carbon of ``target`` within ``radius_A`` of the
    anchor midpoint takes the position of its counterpart in ``source`` (the source carbon
    nearest to the same frame coordinates, within 0.5 A). On a sheet any two bonds, or two para
    pairs, are related by a lattice symmetry, so the frames map the environment exactly; on a tube
    the map is exact for pairs of the same orientation to the axis."""
    out: Atoms = target.copy()
    if source_initial is not None:
        return _transplant_displacements(
            target,
            source,
            source_initial,
            target_anchor,
            source_anchor,
            moved,
            source_moved,
            target_normal,
            source_normal,
            radius_A,
        )
    t_mid = _midpoint(target, target_anchor)
    s_mid = _midpoint(source, source_anchor)
    t_frame = _frame(target, target_anchor, target_normal)
    s_frame = _frame(source, source_anchor, source_normal)
    s_carbons = [k for k in range(len(source)) if source.numbers[k] == 6]
    cand = np.array([s_frame @ _mic(source, source.positions[c] - s_mid) for c in s_carbons])
    for k in range(len(target)):
        if target.numbers[k] != 6:
            continue
        off = t_frame @ _mic(target, target.positions[k] - t_mid)
        if np.linalg.norm(off) > radius_A:
            continue
        j = int(np.argmin(np.linalg.norm(cand - off, axis=1)))
        if np.linalg.norm(cand[j] - off) < 0.5:
            out.positions[k] = t_mid + t_frame.T @ cand[j]
    for h_t, h_s in zip(moved, source_moved):
        local = s_frame @ _mic(source, source.positions[int(h_s)] - s_mid)
        out.positions[int(h_t)] = t_mid + t_frame.T @ local
    return out


def _transplant_displacements(
    target: Atoms,
    source: Atoms,
    source_initial: Atoms,
    target_anchor: Sequence[int],
    source_anchor: Sequence[int],
    moved: Sequence[int],
    source_moved: Sequence[int],
    target_normal: Sequence[float],
    source_normal: Sequence[float],
    radius_A: float,
) -> Atoms:
    out: Atoms = target.copy()
    t_mid = _midpoint(target, target_anchor)
    s_mid = _midpoint(source_initial, source_anchor)
    t_frame = _frame(target, target_anchor, target_normal)
    s_frame = _frame(source_initial, source_anchor, source_normal)
    s_local = np.array(
        [s_frame @ _mic(source_initial, p - s_mid) for p in source_initial.positions]
    )

    def shift(j: int) -> np.ndarray:
        d = s_frame @ _mic(source, source.positions[j] - source_initial.positions[j])
        return np.asarray(t_frame.T @ d)

    for k in range(len(target)):
        off = t_frame @ _mic(target, target.positions[k] - t_mid)
        if np.linalg.norm(off) > radius_A:
            continue
        same = np.flatnonzero(source_initial.numbers == target.numbers[k])
        dist = np.linalg.norm(s_local[same] - off, axis=1)
        j = int(same[int(np.argmin(dist))])
        if float(dist.min()) < 0.5:
            out.positions[k] = target.positions[k] + shift(j)
    for h_t, h_s in zip(moved, source_moved, strict=True):
        out.positions[int(h_t)] = target.positions[int(h_t)] + shift(int(h_s))
    return out


def _frame(a: Atoms, anchor: Sequence[int], normal: Sequence[float]) -> np.ndarray:
    """Rows: the in-plane anchor direction, the second in-plane axis and the normal."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    v = _mic(a, a.positions[int(anchor[1])] - a.positions[int(anchor[0])])
    e1 = v - np.dot(v, n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.vstack([e1, e2, n])


def _midpoint(a: Atoms, idx: Sequence[int]) -> np.ndarray:
    p0 = a.positions[int(idx[0])]
    return np.asarray(p0 + np.mean([_mic(a, a.positions[int(i)] - p0) for i in idx], axis=0))


def _mic(a: Atoms, v: np.ndarray) -> np.ndarray:
    from ase.geometry import find_mic

    d, _ = find_mic(np.asarray(v, dtype=float)[None, :], a.cell, a.pbc)
    return np.asarray(d[0])


__all__ = [
    "DELTA_A",
    "IMAGINARY_THRESHOLD_CM1",
    "IRC_STEP_A",
    "Evaluator",
    "Modes",
    "SaddleResult",
    "SaddleSearch",
    "active_atoms",
    "bofill_update",
    "bond_spring_hessian",
    "channel_check",
    "deuterium_shift",
    "endpoint_structures",
    "hydrogen_block",
    "initial_state_zpe",
    "locate_saddle",
    "normal_modes",
    "partial_hessian",
    "prfo_search",
    "prfo_step",
    "recombination_classifier",
    "sticking_classifier",
    "transplant",
]

"""Zero-point corrections of the Tier-1 barrier pathways and of the Tier-1 anchors (manual C2,
Assumptions, as registered: zero-point corrections estimated from finite-difference C-H stretch
frequencies for Tier-1 anchors and applied as class-level corrections; C4, isotope rules).

Barriers. For every pathway of a Tier-1 barrier profile the hydrogen block of the Hessian is
computed by central finite differences of the forces (six evaluations per hydrogen, displacements
of ``DELTA_A``) at the relaxed initial state and at the transition structure, with the Tier-1 LCAO
calculator. The block is diagonalized with the hydrogen mass and with the deuterium mass (the
carbon framework held, which is the usual partial-Hessian treatment of the light adsorbate); the
zero-point energy is half the sum of the real modes, and at the transition structure the lowest
mode (the reaction coordinate) is dropped. The corrections of the barrier are

    c_H = ZPE_TS(H) - ZPE_init(H),   c_D = ZPE_TS(D) - ZPE_init(D),

and the deuterium shift delta_D = c_D - c_H (DERIVATIONS 4.8). Both corrections are recorded for
every pathway and summarized per class over the pathways that break a C-H bond (recombination,
transformation, desorption); a sticking pathway, whose initial state is the free atom, is
summarized apart and not applied to the release steps.

Anchors (binding energies). For every Tier-1 anchor the C-H stretch frequency of each of its
hydrogens is the second derivative of the energy along the C-H bond, from the forces at two
displacements of ``DELTA_A`` of the hydrogen along the bond with its carbon held (two evaluations
per hydrogen; the hydrogen mass, as for the barriers), and the H2 stretch from two displacements
of one atom of the relaxed molecule (reduced mass m_H/2). The correction of the binding energy
per hydrogen against one half H2 is (1/2) h c nu_CH - (1/4) h c nu_HH; against the free atom it is
(1/2) h c nu_CH. A class-level correction is the mean over the class's anchors. The registered
estimate is the stretch; the two bending modes of the bound hydrogen are outside it.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read as ase_read

from sitewindow import __version__
from sitewindow.atomistic.calculators.base import Calculator
from sitewindow.atomistic.parallel import is_master
from sitewindow.atomistic.structures.builders import set_unpaired_electrons, structure_hash
from sitewindow.constants import AMU_KG, C_LIGHT, H_PLANCK, M_H_AMU

log = logging.getLogger(__name__)

M_D_AMU = 2.014101778
DELTA_A = 0.01
EV_J = 1.602176634e-19


def hydrogen_hessian_block(
    atoms: Atoms,
    calc: Calculator,
    h_indices: list[int],
    delta_A: float = DELTA_A,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """Hessian block (eV A^-2) over the Cartesian coordinates of ``h_indices`` by central
    differences of the forces on those atoms; symmetrized."""
    n = len(h_indices)
    H = np.zeros((3 * n, 3 * n))
    for a, i in enumerate(h_indices):
        for k in range(3):
            fp = _forces_on(atoms, calc, i, k, +delta_A, h_indices, cache_dir)
            fm = _forces_on(atoms, calc, i, k, -delta_A, h_indices, cache_dir)
            H[:, 3 * a + k] = -(fp - fm) / (2.0 * delta_A)
    return 0.5 * (H + H.T)


def _forces_on(
    atoms: Atoms,
    calc: Calculator,
    i: int,
    k: int,
    delta: float,
    h_indices: list[int],
    cache_dir: Path | None,
) -> np.ndarray:
    a = atoms.copy()
    a.positions[i, k] += delta
    key = None
    if cache_dir is not None:
        settings = json.dumps(calc.settings(), sort_keys=True, default=str)
        key = hashlib.sha256(f"{structure_hash(a)}:{calc.name}:{settings}".encode()).hexdigest()[
            :20
        ]
        p = Path(cache_dir) / "zpe" / f"{key}.json"
        if p.exists():
            return np.asarray(json.loads(p.read_text())["forces_eV_A"], dtype=float)
    calc.attach(a)
    f = np.asarray(a.get_forces())[h_indices].ravel()
    a.calc = None
    if cache_dir is not None and key is not None and is_master():
        p = Path(cache_dir) / "zpe" / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"forces_eV_A": f.tolist()}))
    return f


def frequencies_cm1(hessian_eV_A2: np.ndarray, masses_amu: np.ndarray) -> np.ndarray:
    """Harmonic frequencies (cm^-1) of a Hessian block; imaginary modes carry a negative sign."""
    m = np.repeat(np.asarray(masses_amu, dtype=float), 3) * AMU_KG
    D = hessian_eV_A2 * EV_J / 1.0e-20 / np.sqrt(np.outer(m, m))
    lam = np.linalg.eigvalsh(D)
    omega = np.sign(lam) * np.sqrt(np.abs(lam))
    return omega / (2.0 * np.pi * C_LIGHT * 100.0)


def zero_point_energy_eV(freqs_cm1: np.ndarray, drop_lowest: bool = False) -> float:
    """Half the sum of the real modes (eV); with ``drop_lowest`` the lowest mode is excluded
    (the reaction coordinate at a transition structure)."""
    f = np.sort(np.asarray(freqs_cm1, dtype=float))
    if drop_lowest and len(f):
        f = f[1:]
    f = f[f > 0]
    return float(0.5 * np.sum(H_PLANCK * C_LIGHT * 100.0 * f) / EV_J)


def pathway_zpe(
    initial: Atoms,
    transition: Atoms,
    h_indices: list[int],
    calc: Calculator,
    cache_dir: Path | None = None,
    delta_A: float = DELTA_A,
) -> dict[str, Any]:
    """Zero-point energies of the hydrogen block at the initial and transition structures for
    H and D, and the deuterium shift of the barrier."""
    out: dict[str, Any] = {"hydrogen_indices": list(h_indices), "delta_A": delta_A}
    blocks = {}
    for label, atoms in (("initial", initial), ("transition", transition)):
        t0 = time.perf_counter()
        blocks[label] = hydrogen_hessian_block(atoms, calc, h_indices, delta_A, cache_dir)
        out[f"wall_{label}_s"] = time.perf_counter() - t0
    for iso, mass in (("H", M_H_AMU), ("D", M_D_AMU)):
        masses = np.full(len(h_indices), mass)
        f_init = frequencies_cm1(blocks["initial"], masses)
        f_ts = frequencies_cm1(blocks["transition"], masses)
        z_init = zero_point_energy_eV(f_init)
        z_ts = zero_point_energy_eV(f_ts, drop_lowest=True)
        out[iso] = {
            "frequencies_initial_cm1": f_init.tolist(),
            "frequencies_transition_cm1": f_ts.tolist(),
            "zpe_initial_eV": z_init,
            "zpe_transition_eV": z_ts,
            "zpe_barrier_correction_eV": z_ts - z_init,
            "stretch_initial_cm1": float(np.max(f_init)) if len(f_init) else None,
        }
    out["delta_barrier_D_minus_H_eV"] = (
        out["D"]["zpe_barrier_correction_eV"] - out["H"]["zpe_barrier_correction_eV"]
    )
    out["imaginary_modes_transition"] = int(
        np.sum(np.asarray(out["H"]["frequencies_transition_cm1"]) < 0)
    )
    return out


def barrier_zpe_corrections(
    profiles_path: Path,
    calc: Calculator,
    cache_dir: Path,
    out_path: Path,
    pathways: list[str] | None = None,
    method: str = "constrained_scan",
) -> dict[str, Any]:
    """Zero-point corrections for every pathway of a barrier profile file; resumable."""
    profiles = json.loads(Path(profiles_path).read_text())
    results: dict[str, Any] = {}
    if Path(out_path).exists():
        results = json.loads(Path(out_path).read_text()).get("pathways", {})
    t_start = time.perf_counter()
    for prof in profiles:
        key = prof["pathway"]
        name = key.split("/")[-1]
        if pathways and key not in pathways and name not in pathways:
            continue
        if key in results:
            continue
        m = (prof.get("methods") or {}).get(method)
        if not m or not m.get("transition_structure"):
            log.warning("pathway %s has no %s transition structure; skipped", key, method)
            continue
        init = ase_read(io.StringIO(prof["initial_structure"]), format="extxyz")
        ts = ase_read(io.StringIO(m["transition_structure"]), format="extxyz")
        n_unp = int(np.sum(init.numbers)) % 2
        for a in (init, ts):
            set_unpaired_electrons(a, n_unp)
        h_idx = [int(h) for h in prof["hydrogen_indices"]]
        log.info("zero-point corrections of %s (%d hydrogen atoms)", key, len(h_idx))
        r = pathway_zpe(init, ts, h_idx, calc, cache_dir)
        r.update(
            {
                "site_class": key.split("/")[0],
                "name": name,
                "method": method,
                "barrier_eV": m.get("barrier_eV"),
                "saddle_located": m.get("saddle_located"),
                "engine": f"{calc.name}",
            }
        )
        results[key] = r
        log.info(
            "%s: C-H stretch %.0f cm^-1, ZPE correction H %+.3f eV, D %+.3f eV, shift D-H %+.3f eV",
            key,
            r["H"]["stretch_initial_cm1"] or 0.0,
            r["H"]["zpe_barrier_correction_eV"],
            r["D"]["zpe_barrier_correction_eV"],
            r["delta_barrier_D_minus_H_eV"],
        )
        _write(out_path, results, t_start)
    return _write(out_path, results, t_start)


def saddle_zpe_corrections(
    profiles_path: Path | list[Path] | tuple[Path, ...], out_path: Path
) -> dict[str, Any]:
    """Zero-point corrections from the verified saddles of a barrier profile file: the hydrogen
    blocks recorded by the saddle search at the saddle (lowest mode dropped) and at the initial
    state, for every pathway whose saddle search located a saddle with them. The document has the
    layout of ``barrier_zpe_corrections`` with ``source`` set to ``saddle_search``."""
    t_start = time.perf_counter()
    results: dict[str, Any] = {}
    files = [profiles_path] if isinstance(profiles_path, (str, Path)) else list(profiles_path)
    every = [prof for f in files for prof in json.loads(Path(f).read_text())]
    for prof in every:
        r = (prof.get("methods") or {}).get("saddle_search") or {}
        z = r.get("zpe")
        if not r.get("saddle_located") or not z:
            continue
        key = prof["pathway"]
        results[key] = {
            "site_class": key.split("/")[0],
            "name": key.split("/")[-1],
            "method": "saddle_search",
            "barrier_eV": r.get("barrier_eV"),
            "saddle_located": True,
            "imaginary_cm1": r.get("imaginary_cm1"),
            "H": {"zpe_barrier_correction_eV": z["zpe_barrier_correction_H_eV"]},
            "D": {"zpe_barrier_correction_eV": z["zpe_barrier_correction_D_eV"]},
            "delta_barrier_D_minus_H_eV": z["delta_barrier_D_minus_H_eV"],
            "zpe_initial": z["initial"],
            "zpe_saddle": z["saddle"],
        }
    doc = _write(out_path, results, t_start, source="saddle_search")
    return doc


def is_sticking(name: str) -> bool:
    """A sticking pathway starts from the free atom; its correction is not that of a release."""
    return name.endswith("_stick")


def _summary(values: list[float]) -> dict[str, Any]:
    return {
        "mean_eV": float(np.mean(values)),
        "sd_eV": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "n": len(values),
    }


def class_corrections(results: dict[str, Any]) -> dict[str, Any]:
    """Per class: the D-H shift over every pathway (the earlier summary), and the H and D
    corrections and the D-H shift over the pathways that break a C-H bond, with the sticking
    pathways apart."""
    by_class: dict[str, dict[str, list[float]]] = {}
    for r in results.values():
        c = by_class.setdefault(
            r["site_class"],
            {"all": [], "H": [], "D": [], "shift": [], "stick_H": [], "stick_D": []},
        )
        c["all"].append(float(r["delta_barrier_D_minus_H_eV"]))
        h = float(r["H"]["zpe_barrier_correction_eV"])
        d = float(r["D"]["zpe_barrier_correction_eV"])
        if is_sticking(str(r.get("name", ""))):
            c["stick_H"].append(h)
            c["stick_D"].append(d)
        else:
            c["H"].append(h)
            c["D"].append(d)
            c["shift"].append(d - h)
    out: dict[str, Any] = {}
    for cls, v in by_class.items():
        out[cls] = {
            "delta_barrier_D_minus_H_eV": float(np.mean(v["all"])),
            "sd_eV": float(np.std(v["all"], ddof=1)) if len(v["all"]) > 1 else None,
            "n_pathways": len(v["all"]),
            "bond_breaking": None
            if not v["H"]
            else {
                "H": _summary(v["H"]),
                "D": _summary(v["D"]),
                "D_minus_H": _summary(v["shift"]),
            },
            "sticking": None
            if not v["stick_H"]
            else {"H": _summary(v["stick_H"]), "D": _summary(v["stick_D"])},
        }
    return out


def _write(
    out_path: Path, results: dict[str, Any], t_start: float, source: str = "constrained_scan"
) -> dict[str, Any]:
    classes = class_corrections(results)
    doc = {
        "package_version": __version__,
        "method": "finite-difference hydrogen Hessian block, lowest transition mode dropped",
        "source": source,
        "pathways": results,
        "classes": classes,
        "wall_s": time.perf_counter() - t_start,
    }
    if is_master():
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(doc, indent=1, default=float))
    return doc


def _projected_force(
    atoms: Atoms,
    calc: Calculator,
    i: int,
    unit: np.ndarray,
    delta: float,
    cache_dir: Path | None,
) -> float:
    """Force on atom ``i`` along ``unit`` with that atom displaced by ``delta`` along it."""
    a = atoms.copy()
    a.positions[i] += delta * unit
    p = None
    if cache_dir is not None:
        settings = json.dumps(calc.settings(), sort_keys=True, default=str)
        key = hashlib.sha256(
            f"stretch:{i}:{structure_hash(a)}:{calc.name}:{settings}".encode()
        ).hexdigest()[:20]
        p = Path(cache_dir) / "zpe" / f"stretch_{key}.json"
        if p.exists():
            f = np.asarray(json.loads(p.read_text())["forces_eV_A"], dtype=float)
            return float(f @ unit)
    calc.attach(a)
    f = np.asarray(a.get_forces())[i]
    a.calc = None
    if p is not None and is_master():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"forces_eV_A": f.tolist()}))
    return float(f @ unit)


def stretch_frequency_cm1(
    atoms: Atoms,
    calc: Calculator,
    moving: int,
    fixed: int,
    reduced_mass_amu: float,
    delta_A: float = DELTA_A,
    cache_dir: Path | None = None,
) -> float:
    """Harmonic stretch frequency (cm^-1) of the bond ``fixed``-``moving`` from the forces on the
    moving atom displaced by +-``delta_A`` along the bond; negative for a negative curvature."""
    v = atoms.positions[moving] - atoms.positions[fixed]
    if any(atoms.pbc):
        v = atoms.get_distance(fixed, moving, mic=True, vector=True)
    unit = np.asarray(v, dtype=float) / float(np.linalg.norm(v))
    fp = _projected_force(atoms, calc, moving, unit, +delta_A, cache_dir)
    fm = _projected_force(atoms, calc, moving, unit, -delta_A, cache_dir)
    k = -(fp - fm) / (2.0 * delta_A)  # eV A^-2
    omega = np.sqrt(abs(k) * EV_J / 1.0e-20 / (reduced_mass_amu * AMU_KG))
    return float(np.sign(k) * omega / (2.0 * np.pi * C_LIGHT * 100.0))


def nearest_carbon(atoms: Atoms, h: int) -> int:
    carbons = [k for k in range(len(atoms)) if atoms.numbers[k] == 6]
    d = atoms.get_distances(h, carbons, mic=True)
    return int(carbons[int(np.argmin(d))])


def half_hnu_eV(freq_cm1: float) -> float:
    return float(0.5 * H_PLANCK * C_LIGHT * 100.0 * max(freq_cm1, 0.0) / EV_J)


def anchor_stretch_zpe(
    anchors: list[dict[str, Any]],
    calc: Calculator,
    h2: Atoms,
    molecule_calc: Calculator,
    cache_dir: Path,
    out_path: Path,
    delta_A: float = DELTA_A,
) -> dict[str, Any]:
    """Class-level zero-point corrections of the binding energies from the C-H stretch of the
    Tier-1 anchors (module docstring); resumable. Each anchor is a dict with ``key``,
    ``site_class``, ``n_H`` and the relaxed ``atoms``, whose last ``n_H`` hydrogens are the
    anchor's own; ``h2`` is the relaxed molecule."""
    t_start = time.perf_counter()
    doc: dict[str, Any] = json.loads(Path(out_path).read_text()) if Path(out_path).exists() else {}
    results: dict[str, Any] = doc.get("anchors", {})
    ref = doc.get("H2")
    if ref is None:
        nu_hh = stretch_frequency_cm1(h2, molecule_calc, 1, 0, M_H_AMU / 2.0, delta_A, cache_dir)
        ref = {"stretch_cm1": nu_hh, "zpe_eV": half_hnu_eV(nu_hh)}
        log.info("H2 stretch %.0f cm^-1, zero-point energy %.3f eV", nu_hh, ref["zpe_eV"])
    for a in anchors:
        if a["key"] in results:
            continue
        atoms: Atoms = a["atoms"]
        hs = [k for k in range(len(atoms)) if atoms.numbers[k] == 1][-int(a["n_H"]) :]
        rows = []
        for h in hs:
            c = nearest_carbon(atoms, h)
            nu = stretch_frequency_cm1(atoms, calc, h, c, M_H_AMU, delta_A, cache_dir)
            rows.append(
                {"hydrogen": h, "carbon": c, "stretch_cm1": nu, "zpe_stretch_eV": half_hnu_eV(nu)}
            )
        z = float(np.mean([r["zpe_stretch_eV"] for r in rows]))
        results[a["key"]] = {
            "site_class": a["site_class"],
            "hydrogens": rows,
            "correction_H_atom_eV": z,
            "correction_half_H2_eV": z - 0.5 * ref["zpe_eV"],
        }
        log.info(
            "%s: C-H stretch %s cm^-1, correction against 1/2 H2 %+.3f eV",
            a["key"],
            ", ".join(f"{r['stretch_cm1']:.0f}" for r in rows),
            results[a["key"]]["correction_half_H2_eV"],
        )
        _write_anchor_doc(out_path, results, ref, t_start)
    return _write_anchor_doc(out_path, results, ref, t_start)


def _write_anchor_doc(
    out_path: Path, results: dict[str, Any], ref: dict[str, Any], t_start: float
) -> dict[str, Any]:
    by_class: dict[str, list[float]] = {}
    for r in results.values():
        by_class.setdefault(r["site_class"], []).append(float(r["correction_half_H2_eV"]))
    allv = [v for vs in by_class.values() for v in vs]
    doc = {
        "package_version": __version__,
        "method": "finite-difference C-H stretch of each anchor hydrogen (carbon held) and H2 "
        "stretch; correction per H against 1/2 H2 = (1/2) h c nu_CH - (1/4) h c nu_HH",
        "registered_protocol": "manual C2 Assumptions (registered): zero-point energy corrections "
        "estimated from finite-difference C-H stretch frequencies for Tier-1 anchors and applied "
        "as class-level corrections",
        "H2": ref,
        "anchors": results,
        "classes": {c: _summary(v) for c, v in by_class.items()},
        "pooled": None if not allv else _summary(allv),
        "wall_s": time.perf_counter() - t_start,
    }
    if is_master():
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(doc, indent=1, default=float))
    return doc


__all__ = [
    "DELTA_A",
    "M_D_AMU",
    "anchor_stretch_zpe",
    "class_corrections",
    "is_sticking",
    "nearest_carbon",
    "stretch_frequency_cm1",
    "barrier_zpe_corrections",
    "frequencies_cm1",
    "hydrogen_hessian_block",
    "pathway_zpe",
    "saddle_zpe_corrections",
    "zero_point_energy_eV",
]

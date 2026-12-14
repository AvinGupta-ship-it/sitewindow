"""Tier-1 physisorption anchors (manual C2, Tier 1 and acceptance criterion (iii)).

The registered Tier 1 treats physisorption with the vdW-DF family (optB88-vdW). The registry gives
one anchor to every physisorption class of the catalogue that has no chemisorption configuration
(slit pore, tube interior, the interstitial channel and the groove of a tube bundle): H2 at the
class's site on a rigid carbon substrate, its position and bond relaxed with optB88-vdW in the
LCAO double-zeta polarized basis, and the binding energy corrected for the basis-set
superposition error by the counterpoise method,

    E_bind(H2) = E(AB) - E(A in the AB basis) - E(B in the AB basis),

with A the substrate and B the molecule at the relaxed geometry, in the same cell and k-mesh, so
that the interaction of the molecule with its periodic images cancels as well. The uncorrected
binding energy, with A and B in their own bases, is recorded beside it.

The plane-wave form of optB88-vdW does not converge in the GPAW build of the environment: the
self-consistent field of an isolated H2 diverges from the third iteration with either GPAW
calculator, at 300 and 500 eV and on a finer real-space grid, while vdW-DF and optPBE-vdW (the
same nonlocal correlation with other exchange) converge in plane waves and optB88-vdW converges in
the LCAO and real-space modes. The real-space mode exceeds the workstation's memory at these cell
sizes, hence the localized basis with the counterpoise correction (manual C2, Tier-1
physisorption protocol).

The substrates are periodic forms of the catalogue's sites: a slit of two sheets; an isolated
armchair tube; the hexagonal lattice of a bundle with one tube per cell, whose triangular channel
is the interstitial site; and a raft of parallel tubes, whose groove outside the row is the groove
site. Tube walls are separated by the catalogue's van der Waals gap. The classical minimum of
every registered pair potential on the same substrate is recorded beside the Tier-1 value, so
that the anchor checks the potential tier on an identical structure.
"""

from __future__ import annotations

import io
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write as ase_write
from numpy.typing import NDArray

from sitewindow.atomistic import physisorption as ph
from sitewindow.atomistic.calculators.base import CalculatorSpec
from sitewindow.atomistic.calculators.gpaw_adapter import GPAWCalculator
from sitewindow.atomistic.parallel import is_master
from sitewindow.atomistic.structures import builders as b
from sitewindow.atomistic.workflows.adsorption import relax, single_point
from sitewindow.constants import EV_TO_KJ_PER_MOL

log = logging.getLogger(__name__)

H2_BOND_A = 0.7414
GEOMETRIES = ("slit", "tube_interior", "bundle_lattice", "raft")
SITE_NAMES = {
    "slit": "h2_pore_centre",
    "tube_interior": "h2_interior",
    "bundle_lattice": "h2_interstitial",
    "raft": "h2_groove",
}
ENGINE_LABEL = "gpaw:optB88-vdW(LCAO dzp, counterpoise)"


@dataclass(frozen=True)
class PhysisorptionAnchor:
    """One registry entry: the class, the substrate geometry and its size."""

    round: int
    site_class: str
    geometry: str
    width_nm: float | None = None
    supercell: int | None = None
    diameter_nm: float | None = None
    length: int | None = None
    gap_A: float = 3.2

    def __post_init__(self) -> None:
        if self.geometry not in GEOMETRIES:
            raise ValueError(f"physisorption anchor geometry must be one of {GEOMETRIES}")
        if self.geometry == "slit" and (self.width_nm is None or self.supercell is None):
            raise ValueError("a slit anchor needs width_nm and supercell")
        if self.geometry != "slit" and (self.diameter_nm is None or self.length is None):
            raise ValueError("a tube anchor needs diameter_nm and length")

    @classmethod
    def from_entry(cls, entry: dict[str, Any]) -> PhysisorptionAnchor:
        keys = {"round", "site_class", "geometry", "width_nm", "supercell", "diameter_nm"}
        keys |= {"length", "gap_A"}
        unknown = set(entry) - keys
        if unknown:
            raise KeyError(f"unknown keys {sorted(unknown)} in a physisorption anchor entry")
        return cls(**{"round": 1, **entry})

    @property
    def chirality(self) -> tuple[int, int]:
        if self.diameter_nm is None:
            raise ValueError("a slit anchor has no chirality")
        return b.chirality_for_diameter(float(self.diameter_nm), "armchair")

    @property
    def substrate_name(self) -> str:
        if self.geometry == "slit":
            return f"slit_pore_{self.width_nm:.2f}nm_{self.supercell}x{self.supercell}"
        n, m = self.chirality
        suffix = {"tube_interior": "", "bundle_lattice": "_bundle_lattice", "raft": "_raft"}
        return f"swcnt_{n}_{m}_x{self.length}{suffix[self.geometry]}"

    @property
    def configuration(self) -> str:
        return SITE_NAMES[self.geometry]

    @property
    def key(self) -> str:
        return f"{self.site_class}/{self.substrate_name}/{self.configuration}"

    @property
    def tag(self) -> str:
        return f"{self.site_class}__{self.substrate_name}__{self.configuration}"

    @property
    def site_id(self) -> str:
        if self.geometry == "slit":
            return f"slit_{self.width_nm:.2f}nm"
        kind = {"tube_interior": "tube_interior", "bundle_lattice": "interstitial"}
        return f"{kind.get(self.geometry, 'groove')}_{self.diameter_nm:.2f}nm"

    def n_atoms(self) -> int:
        return len(substrate(self)) + 2


@dataclass(frozen=True)
class PhysisorptionSettings:
    """Tier-1 physisorption protocol (registry ``physisorption_protocol``)."""

    xc: str = "optB88-vdW"
    basis: str = "dzp"
    grid_spacing_A: float = 0.18
    convergence_energy_eV: float = 1.0e-5
    fmax_eV_A: float = 0.02
    relax_steps: int = 150
    kmesh: tuple[int, int, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_registry(cls, registry: dict[str, Any]) -> PhysisorptionSettings:
        p = registry.get("physisorption_protocol") or {}
        return cls(
            xc=str(p.get("functional", cls.xc)),
            basis=str(p.get("basis", cls.basis)),
            grid_spacing_A=float(p.get("grid_spacing_A", cls.grid_spacing_A)),
            convergence_energy_eV=float(p.get("convergence_energy_eV", cls.convergence_energy_eV)),
            fmax_eV_A=float(p.get("fmax_eV_A", cls.fmax_eV_A)),
            relax_steps=int(p.get("relax_steps", cls.relax_steps)),
        )

    def calculator(self, ghost: str | None = None, txt: str | None = None) -> GPAWCalculator:
        """The LCAO optB88-vdW calculator; with ``ghost`` the atoms of that element carry their
        basis functions without their nuclei and electrons (the counterpoise partner)."""
        extra = dict(self.extra)
        if ghost is not None:
            extra["setups"] = {ghost: "ghost"}
        return GPAWCalculator(
            mode="lcao",
            basis=self.basis,
            grid_spacing_A=self.grid_spacing_A,
            xc=self.xc,
            dispersion=None,
            spin_polarized=False,
            kmesh=self.kmesh,
            convergence_energy_eV=self.convergence_energy_eV,
            txt=txt,
            extra=extra,
        )


def physisorption_anchors(registry: dict[str, Any]) -> list[PhysisorptionAnchor]:
    """The registry's physisorption anchors, ordered by round and size."""
    out = [PhysisorptionAnchor.from_entry(e) for e in registry.get("physisorption_anchors") or []]
    return sorted(out, key=lambda a: (a.round, a.n_atoms(), a.key))


def _tube_axis(t: Atoms) -> tuple[NDArray[np.float64], float]:
    xy = t.positions[:, :2]
    centre = xy.mean(axis=0)
    return centre, float(np.mean(np.linalg.norm(xy - centre, axis=1)))


def substrate(anchor: PhysisorptionAnchor) -> Atoms:
    """The carbon substrate of an anchor (builder geometry, kept rigid)."""
    if anchor.geometry == "slit":
        a = b.slit_pore(float(anchor.width_nm or 0.0), n=int(anchor.supercell or 0))
        a.info.update(site_geometry="slit")
        return a
    n, m = anchor.chirality
    t = b.swcnt(n, m, length=int(anchor.length or 0))
    if anchor.geometry == "tube_interior":
        t.info.update(site_geometry="tube_interior")
        return t
    centre, radius = _tube_axis(t)
    d = 2.0 * radius + anchor.gap_A
    c = float(t.cell[2, 2])
    if anchor.geometry == "bundle_lattice":
        cell = np.array([[d, 0.0, 0.0], [0.5 * d, 0.5 * np.sqrt(3.0) * d, 0.0], [0.0, 0.0, c]])
        pos = t.positions - np.array([centre[0], centre[1], 0.0])
        pbc = (True, True, True)
    else:
        ly = 2.0 * radius + b.VACUUM_A
        cell = np.diag([d, ly, c])
        pos = t.positions - np.array([centre[0], centre[1] - 0.5 * ly, 0.0])
        pbc = (True, False, True)
    a = Atoms(t.get_chemical_symbols(), positions=pos, cell=cell, pbc=pbc)
    a.wrap()
    a.info.update(
        geometry="tube",
        site_geometry=anchor.geometry,
        chirality=(n, m),
        diameter_nm=float(t.info["diameter_nm"]),
        length=int(anchor.length or 0),
        radius_A=radius,
        lattice_A=d,
        gap_A=anchor.gap_A,
    )
    return a


def locate_site(
    sub: Atoms, anchor: PhysisorptionAnchor, p: ph.PairPotential
) -> tuple[float, NDArray[np.float64]]:
    """Classical minimum (kJ mol^-1) and position of the pair potential ``p`` at the anchor's site."""
    if anchor.geometry == "slit":
        return ph.pore_site_energy(sub, p)
    if anchor.geometry == "tube_interior":
        e, q = ph.tube_site_energy(sub, p, True)
        return e, np.asarray(q, dtype=float)
    cell = np.array(sub.cell)
    zs = np.linspace(0.0, cell[2, 2], 4, endpoint=False)
    if anchor.geometry == "bundle_lattice":
        pts = np.array(
            [
                f0 * cell[0] + f1 * cell[1] + (0.0, 0.0, z)
                for f0, f1 in ((1 / 3, 1 / 3),)
                for z in zs
            ]
        )
        pts = np.vstack([pts + (dx, dy, 0.0) for dx in (-0.2, 0.0, 0.2) for dy in (-0.2, 0.0, 0.2)])
    else:
        radius = float(sub.info["radius_A"])
        y0 = 0.5 * cell[1, 1]
        pts = np.array(
            [(0.5 * cell[0, 0], y0 + h, z) for h in np.linspace(1.5, radius + 4.0, 9) for z in zs]
        )
    return ph.minimize_site_energy(sub, pts, p)


def initial_complex(sub: Atoms, anchor: PhysisorptionAnchor, centre: NDArray[np.float64]) -> Atoms:
    """The substrate with H2 at ``centre``, the bond along the tube axis or, in a slit, along x."""
    axis = np.array([1.0, 0.0, 0.0]) if anchor.geometry == "slit" else np.array([0.0, 0.0, 1.0])
    h2 = Atoms(
        "H2",
        positions=[centre - 0.5 * H2_BOND_A * axis, centre + 0.5 * H2_BOND_A * axis],
    )
    out: Atoms = sub.copy()
    out.info = dict(sub.info)
    out += h2
    out.set_initial_magnetic_moments(np.zeros(len(out)))
    return out


def _part(atoms: Atoms, indices: list[int]) -> Atoms:
    out = atoms[indices]
    out.info = dict(atoms.info)
    out.set_constraint()
    out.set_initial_magnetic_moments(np.zeros(len(out)))
    return out


def anchor_physisorption(
    anchor: PhysisorptionAnchor,
    settings: PhysisorptionSettings,
    cache_dir: Path,
    out_dir: Path,
    log_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute one physisorption anchor and write ``anchors/<tag>.json``; returns the record."""
    t0 = time.perf_counter()
    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    sub = substrate(anchor)
    if set(sub.get_chemical_symbols()) != {"C"}:
        raise ValueError("the counterpoise partners are taken by element: carbon substrates only")
    potentials = ph.all_potentials()
    e_locate, centre = locate_site(sub, anchor, ph.STEELE_BUCH)
    start = initial_complex(sub, anchor, centre)
    n_sub = len(sub)
    txt = None if log_dir is None else str(Path(log_dir) / f"{anchor.tag}.txt")
    calc = settings.calculator(txt=txt)
    log.info("physisorption anchor %s (%d atoms) relaxing", anchor.key, len(start))
    relaxed, res = relax(
        start,
        calc,
        cache_dir,
        fmax=settings.fmax_eV_A,
        steps=settings.relax_steps,
        constraints=[FixAtoms(indices=list(range(n_sub)))],
    )
    mol_idx = [n_sub, n_sub + 1]
    e_ab = float(res.energy_eV)
    e_a_cp = single_point(
        _part(relaxed, list(range(len(relaxed)))), settings.calculator("H"), cache_dir
    )
    e_b_cp = single_point(
        _part(relaxed, list(range(len(relaxed)))), settings.calculator("C"), cache_dir
    )
    e_a = single_point(_part(relaxed, list(range(n_sub))), calc, cache_dir)
    e_b = single_point(_part(relaxed, mol_idx), calc, cache_dir)
    bind_cp = e_ab - e_a_cp.energy_eV - e_b_cp.energy_eV
    bind_raw = e_ab - e_a.energy_eV - e_b.energy_eV
    h_pos = relaxed.positions[mol_idx]
    centre_t1 = h_pos.mean(axis=0)
    d_c = relaxed.get_distances(n_sub, list(range(n_sub)), mic=True)
    d_c2 = relaxed.get_distances(n_sub + 1, list(range(n_sub)), mic=True)
    images = ph.carbon_images(sub)
    pot: dict[str, Any] = {}
    for name, p in potentials.items():
        e_min, q = locate_site(sub, anchor, p)
        pot[name] = {
            "E_site_min_kJ_mol": float(e_min),
            "position_A": np.round(q, 4).tolist(),
            "E_at_tier1_centre_kJ_mol": float(ph.probe_energy_kJ_mol(centre_t1, images, p)[0]),
        }
    buf = io.StringIO()
    ase_write(buf, relaxed, format="extxyz")
    spec = CalculatorSpec(calc.name, calc.tier, calc.settings())
    result: dict[str, Any] = {
        "kind": "physisorption",
        "key": anchor.key,
        "tag": anchor.tag,
        "round": anchor.round,
        "site_class": anchor.site_class,
        "site_id": anchor.site_id,
        "substrate": anchor.substrate_name,
        "configuration": anchor.configuration,
        "geometry": anchor.geometry,
        "n_H": 0,
        "n_atoms": len(relaxed),
        "config_hash": b.structure_hash(sub),
        "settings_hash": spec.settings_hash,
        "protocol": {
            "functional": settings.xc,
            "mode": "lcao",
            "basis": settings.basis,
            "grid_spacing_A": settings.grid_spacing_A,
            "convergence_energy_eV": settings.convergence_energy_eV,
            "fmax_eV_A": settings.fmax_eV_A,
            "substrate": "rigid builder geometry",
            "counterpoise": True,
            "kpoints": list(calc.kpoints(relaxed)),
        },
        "energies_eV": {
            "complex": e_ab,
            "substrate_in_complex_basis": e_a_cp.energy_eV,
            "H2_in_complex_basis": e_b_cp.energy_eV,
            "substrate": e_a.energy_eV,
            "H2_in_cell": e_b.energy_eV,
        },
        "binding_eV": {
            "E_bind_H2_counterpoise": bind_cp,
            "E_bind_H2_uncorrected": bind_raw,
            "basis_superposition_eV": bind_cp - bind_raw,
        },
        "binding_kJ_mol": {
            "E_bind_H2_counterpoise": bind_cp * EV_TO_KJ_PER_MOL,
            "E_bind_H2_uncorrected": bind_raw * EV_TO_KJ_PER_MOL,
        },
        "h2": {
            "centre_A": np.round(centre_t1, 4).tolist(),
            "bond_A": float(np.linalg.norm(h_pos[1] - h_pos[0])),
            "nearest_carbon_A": float(min(d_c.min(), d_c2.min())),
            "start_centre_A": np.round(centre, 4).tolist(),
            "start_potential_kJ_mol": float(e_locate),
        },
        "potential_tier": pot,
        "relaxation": {
            "converged": res.converged,
            "max_force_eV_A": res.max_force_eV_A,
            "n_steps": res.n_steps,
            "scf_retried": res.scf_retried,
            "cached": res.cached,
        },
        "converged": bool(res.converged),
        "structure": buf.getvalue(),
        "wall_s": time.perf_counter() - t0,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    log.info(
        "physisorption anchor %s: E_bind(H2) %.2f kJ/mol counterpoise, %.2f uncorrected",
        anchor.key,
        bind_cp * EV_TO_KJ_PER_MOL,
        bind_raw * EV_TO_KJ_PER_MOL,
    )
    if is_master():
        (out_dir / "anchors").mkdir(parents=True, exist_ok=True)
        (out_dir / "anchors" / f"{anchor.tag}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


__all__ = [
    "ENGINE_LABEL",
    "GEOMETRIES",
    "PhysisorptionAnchor",
    "PhysisorptionSettings",
    "anchor_physisorption",
    "initial_complex",
    "locate_site",
    "physisorption_anchors",
    "substrate",
]

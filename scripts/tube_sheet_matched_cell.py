"""Graphene limit of the Tier-2 tube series under matched cells (manual C2, acceptance (v) and
limiting cases): the basal monomer on flat sheets whose periodic cell is the unrolled cell of the
widest tube of each chirality, against the 12x12 sheet of the landscape and the tube itself.

The flat sheets are orthogonal graphene cells at the builder's lattice constant, with the tube's
circumference along one axis and its axial period along the other: the (18,18) tube of six unit
cells unrolls to 6 x 18 orthogonal cells (432 carbons, axial period 14.76 A), the (32,0) tube of
four unit cells to 32 x 4 (512 carbons, axial period 17.04 A). Every structure is computed with
the full-tier Tier-2 protocol of the landscape (GFN2-xTB, 6000 K, spin-polarized, relaxation to
0.05 eV/A, zero-temperature extrapolated energies E0 against the extrapolated H atom) and the
landscape cache, so that the 12x12 sheet and the tubes reproduce their table values. A sheet of
twice the axial period of each matched cell separates the axial period from the cell shape.

Output: data/processed/full/diagnostics/tube_sheet_matched_cell.json.
Usage: python scripts/tube_sheet_matched_cell.py [--skip-doubled]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import Atoms

from sitewindow.atomistic.calculators import make_calculator
from sitewindow.atomistic.structures import builders as b
from sitewindow.atomistic.workflows.adsorption import relax, relax_tube_radius
from sitewindow.atomistic.workflows.smearing import (
    extrapolated_reference_energies,
    smearing_single_point,
)

CACHE = Path("data/raw/cache_full_tblite")
OUT = Path("data/processed/full/diagnostics/tube_sheet_matched_cell.json")
FMAX, STEPS = 0.05, 400


def orthogonal_sheet(nx: int, ny: int, vacuum: float = b.VACUUM_A) -> Atoms:
    """Flat graphene of nx x ny orthogonal cells (a along x, the zigzag direction; sqrt(3) a
    along y, the armchair direction; four carbons per cell), periodic in-plane."""
    a = b.GRAPHENE_LATTICE_A
    bond = a / np.sqrt(3.0)
    basis = np.array([[0.0, 0.0], [a / 2, bond / 2], [a / 2, 1.5 * bond], [0.0, 2.0 * bond]])
    pos = [
        (i * a + x, j * 3.0 * bond + y, 0.0) for i in range(nx) for j in range(ny) for x, y in basis
    ]
    g = Atoms("C" * len(pos), positions=pos, cell=[nx * a, ny * 3.0 * bond, vacuum], pbc=True)
    g.pbc = (True, True, False)
    g.center(axis=2)
    g.info.update(geometry="sheet", supercell=(nx, ny), orthogonal=True)
    return g


def _bonds_ok(g: Atoms) -> bool:
    d = g.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return bool(np.all(np.sum(np.abs(d - b.GRAPHENE_CC_BOND_A) < 0.01, axis=1) == 3))


def monomer_binding(sub: Atoms, carbon: int, calc, side: str = "up") -> dict:
    """E0 binding energy of one H on ``carbon`` against the H atom, both structures relaxed."""
    t0 = time.perf_counter()
    s = sub.copy()
    b.set_unpaired_electrons(s, int(np.sum(s.numbers)) % 2)
    if s.info.get("geometry") == "tube":
        s, _rad = relax_tube_radius(s, calc, CACHE)
    s_rel, s_res = relax(s, calc, CACHE, fmax=FMAX, steps=STEPS)
    h = b.add_hydrogens(s_rel, [(carbon, side)])
    h_rel, h_res = relax(h, calc, CACHE, fmax=FMAX, steps=STEPS)
    refs = extrapolated_reference_energies(calc, CACHE)
    e_sub = smearing_single_point(s_rel, calc, CACHE)["E0_eV"]
    e_h = smearing_single_point(h_rel, calc, CACHE)["E0_eV"]
    return {
        "n_carbon": int(np.sum(sub.numbers == 6)),
        "cell_A": [float(x) for x in np.diag(sub.cell)[:3]],
        "E_bind_H_atom_eV": float(e_h - e_sub - refs["E_H"]),
        "converged": bool(s_res.converged and h_res.converged),
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-doubled", action="store_true")
    args = ap.parse_args()
    calc = make_calculator(
        "tblite",
        method="GFN2-xTB",
        accuracy=1.0,
        electronic_temperature=6000.0,
        max_iterations=300,
        spin_polarized=True,
    )
    out: dict = json.loads(OUT.read_text()) if OUT.exists() else {}

    def done(key: str, fn) -> None:
        if key not in out:
            out[key] = fn()
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(out, indent=1))
        print(key, json.dumps(out[key]))

    g12 = b.graphene_supercell(12)
    done("sheet_12x12", lambda: monomer_binding(g12, b.central_atom_index(g12), calc))
    for (n, m), length in (((18, 18), 6), ((32, 0), 4)):
        t = b.swcnt(n, m, length=length)
        c0 = b.tube_middle_atom(t)
        name = f"swcnt_{n}_{m}_x{length}"
        done(f"{name}_exterior", lambda t=t, c0=c0: monomer_binding(t, c0, calc, "up"))
        done(f"{name}_interior", lambda t=t, c0=c0: monomer_binding(t, c0, calc, "down"))
        # Unrolled cell: armchair tubes have their axis along the zigzag direction (period a),
        # zigzag tubes along the armchair direction (period sqrt(3) a).
        nx, ny = (length, n) if m == n else (n, length)
        variants = [("matched", nx, ny)]
        if not args.skip_doubled:
            variants.append(
                ("matched_axial_x2", 2 * nx, ny) if m == n else ("matched_axial_x2", nx, 2 * ny)
            )
        for label, ax, ay in variants:
            g = orthogonal_sheet(ax, ay)
            assert _bonds_ok(g), f"{label} sheet of {name} is not a graphene lattice"
            done(
                f"sheet_{label}_{name}",
                lambda g=g: monomer_binding(g, b.central_atom_index(g), calc),
            )


if __name__ == "__main__":
    main()

"""Diagnostic of the first tube pathway construction (manual C4, revision "saddle verification and
the tube construction"): Tier-2 single points on the Tier-3 structures of the (18,18) ortho
cluster-edge pathway, and the registry of every tube pathway under the first and the registered
construction.

The Tier-3 profiles of the first construction are read from
data/processed/superseded/tube_construction; the output is written beside them as
tube_construction_diagnostic.json. Usage: python scripts/tube_construction_diagnostic.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from ase.io import read

from sitewindow.atomistic.calculators import make_calculator
from sitewindow.atomistic.structures import builders as b
from sitewindow.landscape.classes import pair_axis_angle_deg, tube_saturation_configurations
from sitewindow.schema import SiteClassName

ROOT = Path("data/processed/superseded/tube_construction")
PROFILES = ROOT / "verify/tier3/tube_saturation/cnt_armchair_d2.44/barrier_profiles_verify.json"
PATHWAY = "cluster_ortho_recomb"
TUBES = {
    "cnt_armchair": ((0.54, 0.81, 0.95, 1.22, 1.36, 1.76, 2.03, 2.44), (4, 6)),
    "cnt_zigzag": ((0.63, 0.78, 1.02, 1.17, 1.41, 1.72, 2.04, 2.51), (3, 4)),
}


def _xyz(text: str):
    return read(io.StringIO(text), format="extxyz")


def tier2_single_points() -> dict:
    """Tier-2 energies (GFN2-xTB, 3000 K, the barrier protocol) of the initial state and of the
    transition and final structures of every method of the Tier-3 profile, relative to the
    initial state."""
    calc = make_calculator("tblite", electronic_temperature=3000.0)
    profile = next(p for p in json.loads(PROFILES.read_text()) if p["pathway"].endswith(PATHWAY))
    structures = {"initial": _xyz(profile["initial_structure"])}
    tier3 = {}
    for method, rec in profile["methods"].items():
        if rec.get("transition_structure"):
            structures[f"{method}:transition"] = _xyz(rec["transition_structure"])
            structures[f"{method}:final"] = _xyz(rec["final_structure"])
            tier3[method] = rec.get("barrier_eV")
    energies = {}
    for key, atoms in structures.items():
        b.set_unpaired_electrons(atoms, int(np.sum(atoms.numbers)) % 2)
        calc.attach(atoms)
        energies[key] = float(atoms.get_potential_energy())
    e0 = energies["initial"]
    return {
        "pathway": profile["pathway"],
        "tier3_barrier_eV": tier3,
        "tier2_relative_eV": {k: v - e0 for k, v in energies.items()},
    }


def registry() -> dict:
    """Angle of each pathway's pair vector to the tube axis under the first construction (the
    hexagon of the middle atom in the builder's order) and under the registered one."""
    out: dict[str, dict] = {}
    for cls, (diameters, lengths) in TUBES.items():
        for d in diameters:
            cfg = tube_saturation_configurations(SiteClassName(cls), d, *lengths)
            chair, ring = cfg["graphane"]
            tet, cluster = cfg["tetramer"]
            sides = {int(c): s for c, s in chair.placements}
            first = b.hexagon(chair.substrate, b.tube_middle_atom(chair.substrate))
            if sides[first[0]] != "up":
                first = first[1:] + first[:1]
            first_t = b.hexagon(tet.substrate, b.tube_middle_atom(tet.substrate))
            angle = pair_axis_angle_deg
            out[f"{cls}_d{d:.2f}"] = {
                "pair_deg": {
                    "first": angle(chair.substrate, first[0], first[2]),
                    "registered": angle(chair.substrate, ring[0], ring[2]),
                },
                "ortho_deg": {
                    "first": angle(tet.substrate, first_t[0], first_t[1]),
                    "registered": angle(tet.substrate, cluster[0], cluster[1]),
                },
                "para_deg": {
                    "first": angle(tet.substrate, first_t[0], first_t[3]),
                    "registered": angle(tet.substrate, cluster[0], cluster[3]),
                },
            }
    return out


if __name__ == "__main__":
    result = {"single_points": tier2_single_points(), "registry": registry()}
    (ROOT / "tube_construction_diagnostic.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["single_points"], indent=1))

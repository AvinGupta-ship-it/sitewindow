"""Tier-1 physisorption anchors: registry coverage of the C2 class list, substrates, the
counterpoise binding energy and the anchor table, on an effective-medium stand-in for GPAW."""

from dataclasses import dataclass

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.calculators.calculator import Calculator as AseCalculator
from ase.calculators.calculator import all_changes
from ase.calculators.emt import EMT

from sitewindow.atomistic import physisorption as ph
from sitewindow.atomistic.workflows import tier1_physisorption as tp
from sitewindow.atomistic.workflows.tier1 import (
    ANCHOR_REGISTRY,
    Tier1Settings,
    anchor_class_coverage,
    collect_anchor_table,
    load_anchor_registry,
    resolve_anchors,
    run_anchor_set,
)
from sitewindow.io import read_table
from sitewindow.landscape.classes import catalogue


class _GhostEMT(AseCalculator):
    """EMT of the atoms that are not of the ghost element; ghost atoms carry no force."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, ghost: str | None) -> None:
        super().__init__()
        self.ghost = ghost

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        keep = [i for i, s in enumerate(self.atoms.get_chemical_symbols()) if s != self.ghost]
        part = self.atoms[keep]
        part.calc = EMT()
        forces = np.zeros((len(self.atoms), 3))
        forces[keep] = part.get_forces()
        self.results = {"energy": part.get_potential_energy(), "forces": forces}


@dataclass
class GhostCalc:
    ghost: str | None = None
    name: str = "emt"
    tier: str = "T1"

    def attach(self, atoms: Atoms) -> None:
        atoms.calc = _GhostEMT(self.ghost)

    def settings(self) -> dict:
        return {"model": "emt", "ghost": self.ghost}

    def kpoints(self, atoms: Atoms) -> tuple[int, int, int]:
        return (1, 1, 1)


@pytest.fixture
def emt_calculator(monkeypatch):
    monkeypatch.setattr(
        tp.PhysisorptionSettings,
        "calculator",
        lambda self, ghost=None, txt=None: GhostCalc(ghost),
    )


def test_registry_gives_every_class_of_the_c2_list_a_tier1_anchor():
    reg = load_anchor_registry(ANCHOR_REGISTRY)
    phys = tp.physisorption_anchors(reg)
    cat = catalogue()
    without_configurations = sorted(k for k, d in cat.items() if "T1" not in d.tiers)
    assert sorted(a.site_class for a in phys) == without_configurations
    assert {a.round for a in phys} == {1}
    covered = {cfg.site_class.value for _, cfg in resolve_anchors(reg)} | {
        a.site_class for a in phys
    }
    assert covered == set(cat)
    assert 40 <= len(resolve_anchors(reg)) + len(phys) <= 60
    assert all(a.n_atoms() <= 105 for a in phys)
    s = tp.PhysisorptionSettings.from_registry(reg)
    assert s.xc == "optB88-vdW" and s.basis == "dzp"


def test_substrates_keep_the_catalogue_wall_gap_and_bind_at_their_sites():
    reg = load_anchor_registry(ANCHOR_REGISTRY)
    by_geometry = {a.geometry: a for a in tp.physisorption_anchors(reg)}
    lattice = tp.substrate(by_geometry["bundle_lattice"])
    assert lattice.pbc.all()
    assert lattice.info["lattice_A"] - 2 * lattice.info["radius_A"] == pytest.approx(3.2)
    raft = tp.substrate(by_geometry["raft"])
    assert list(raft.pbc) == [True, False, True]
    for geometry, a in by_geometry.items():
        sub = tp.substrate(a)
        e, q = tp.locate_site(sub, a, ph.STEELE_BUCH)
        assert e < 0.0, geometry
    e, q = tp.locate_site(lattice, by_geometry["bundle_lattice"], ph.STEELE_BUCH)
    cell = np.array(lattice.cell)
    centre = (cell[0] + cell[1])[:2] / 3.0
    assert np.linalg.norm(q[:2] - centre) < 0.3


def test_class_coverage_lists_the_classes_without_an_anchor():
    cov = anchor_class_coverage([{"site_class": "basal"}, {"site_class": "pore_slit"}])
    assert cov["n_registered_classes"] == len(catalogue())
    assert "basal" in cov["with_tier1_anchor"] and "pore_slit" in cov["with_tier1_anchor"]
    assert "cnt_groove" in cov["without_tier1_anchor"] and not cov["criterion_iii_met"]


def test_physisorption_anchor_writes_a_counterpoise_record_and_table(tmp_path, emt_calculator):
    anchor = tp.PhysisorptionAnchor(
        round=1, site_class="pore_slit", geometry="slit", width_nm=0.7, supercell=3
    )
    settings = tp.PhysisorptionSettings(fmax_eV_A=0.5, relax_steps=3)
    res = tp.anchor_physisorption(anchor, settings, tmp_path / "cache", tmp_path / "out")
    assert res["kind"] == "physisorption" and res["n_H"] == 0
    b = res["binding_eV"]
    # the stand-in drops ghost atoms, so the counterpoise and uncorrected energies coincide
    assert b["E_bind_H2_counterpoise"] == pytest.approx(b["E_bind_H2_uncorrected"], abs=1e-9)
    assert set(res["potential_tier"]) == set(ph.all_potentials())
    assert (tmp_path / "out" / "anchors" / f"{anchor.tag}.json").exists()
    out = collect_anchor_table(tmp_path / "out")
    m = out["manifest"]
    assert m["n_anchors"] == 0 and m["n_physisorption_anchors"] == 1
    assert m["class_coverage"]["with_tier1_anchor"] == ["pore_slit"]
    frame, _ = read_table(tmp_path / "out" / "anchors_tier1_physisorption.parquet")
    assert list(frame["quantity"]) == ["E_bind_H2"] and list(frame["tier"]) == ["T1"]


def test_run_anchor_set_plans_and_runs_physisorption_entries(tmp_path, emt_calculator):
    registry = {
        "anchors": [
            {
                "round": 2,
                "site_class": "basal",
                "configuration": "monomer",
                "recipe": {"supercell": 3},
            }
        ],
        "physisorption_protocol": {"fmax_eV_A": 0.5, "relax_steps": 3},
        "physisorption_anchors": [
            {
                "round": 1,
                "site_class": "pore_slit",
                "geometry": "slit",
                "width_nm": 0.7,
                "supercell": 3,
            }
        ],
    }
    reg_path = tmp_path / "anchors.yaml"
    reg_path.write_text(yaml.safe_dump(registry))
    settings = Tier1Settings(fmax_eV_A=0.3, relax_steps=10, prerelax_tier2=False)
    plan = run_anchor_set(settings, tmp_path / "cache", tmp_path / "out", reg_path, dry_run=True)
    assert [p["kind"] for p in plan["plan"]] == ["chemisorption", "physisorption"]
    key = plan["plan"][1]["key"]
    res = run_anchor_set(
        settings, tmp_path / "cache", tmp_path / "out", reg_path, keys=[key], engine=object()
    )
    assert [p["status"] for p in res["plan"]] == ["pending", "done"]
    assert res["manifest"]["n_physisorption_anchors"] == 1


def test_c2_iii_runner_reports_the_classes_without_an_anchor():
    import pandas as pd

    from sitewindow.validation.runners import evaluate_anchor_coverage

    frames = {"T2": pd.DataFrame({"tier": ["T2", "T2"]}), "T3": pd.DataFrame({"tier": ["T3"]})}
    chem = [{"site_class": k} for k, d in catalogue().items() if "T1" in d.tiers]
    r = evaluate_anchor_coverage(chem, frames)
    assert r["id"] == "C2(iii)" and r["passed"] is False
    assert r["predicted"]["class_coverage"]["without_tier1_anchor"] == [
        "cnt_groove",
        "cnt_interior",
        "cnt_interstitial",
        "pore_slit",
    ]
    phys = [{"site_class": k, "kind": "physisorption"} for k in ("cnt_groove", "cnt_interior")]
    phys += [{"site_class": k, "kind": "physisorption"} for k in ("cnt_interstitial", "pore_slit")]
    assert evaluate_anchor_coverage(chem + phys, frames)["passed"] is True
    frames["T3"] = pd.DataFrame({"tier": ["T2"]})
    assert evaluate_anchor_coverage(chem + phys, frames)["passed"] is False


def test_tier1_cross_check_of_the_potential_sets(tmp_path):
    """Manual C2 (Tier 1 for physisorption cross-checks): each set is compared with every anchor
    on the identical structure within the anchor's standard uncertainty, and the validation row
    is reported without a pass criterion."""
    import json

    from sitewindow.evaluate.potential_sets import tier1_cross_check
    from sitewindow.validation.runners import evaluate_physisorption_cross_check

    def anchor(name, t1, bsse, sets):
        return {
            "kind": "physisorption",
            "converged": True,
            "site_class": name,
            "site_id": name,
            "binding_kJ_mol": {"E_bind_H2_counterpoise": t1},
            "binding_eV": {"basis_superposition_eV": bsse},
            "potential_tier": {k: {"E_site_min_kJ_mol": v} for k, v in sets.items()},
        }

    # sigma = sqrt(0.005^2 + (bsse/2)^2) eV: 2.6 kJ/mol for bsse 0.053 eV
    recs = [
        anchor("pore_slit", -9.84, 0.053, {"steele_buch": -6.61, "steele_buch_b3": -9.64}),
        anchor("cnt_groove", -9.14, 0.081, {"steele_buch": -6.25, "steele_buch_b3": -9.11}),
    ]
    for r in recs:
        (tmp_path / f"{r['site_class']}.json").write_text(json.dumps(r))
    (tmp_path / "chem.json").write_text(json.dumps({"kind": "chemisorption", "converged": True}))
    cross = tier1_cross_check(tmp_path)
    assert cross["by_set"]["LJ:steele_buch_b3"]["n_within_sigma"] == 2
    assert cross["by_set"]["LJ:steele_buch"]["n_within_sigma"] == 1
    sigma = cross["anchors"][0]["sigma_kJ_mol"]
    assert 3.8 < sigma < 4.0 or 2.5 < sigma < 2.7
    row = evaluate_physisorption_cross_check(cross)
    assert row is not None and row["passed"] is None and "steele_buch_b3 2/2" in row["summary"]
    assert evaluate_physisorption_cross_check({"by_set": {}}) is None

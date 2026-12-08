"""Scan construction of the recombination pathways and the inputs of the validity test (manual
C2, scan construction; C4, validity of path maxima and the Tier-2 discrepancy reference)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import BFGS

from sitewindow.atomistic.structures.builders import add_hydrogens, surface_normal
from sitewindow.atomistic.workflows import barriers as b
from sitewindow.kinetics import barrier_sources as bs


def _initial(name, recipes=None):
    spec = b.BarrierSpec(tier="verify", pathways=[name], recipes=recipes or {})
    (pw,) = b.pathways(spec)
    init = add_hydrogens(pw.config.substrate, pw.config.placements)
    hs = list(pw.hydrogens)
    carbons = b._bound_carbons(init, hs)
    normal = surface_normal(init, pw.site_carbons[0], pw.side)
    return pw, init, hs, carbons, normal


@pytest.mark.parametrize("name", ["para_recomb", "cluster_para_recomb", "graphane_pair_recomb"])
def test_pair_coordinate_places_every_grid_value_and_ends_in_the_own_product(name):
    pw, init, hs, carbons, _ = _initial(name)
    normal = b.departure_normal(init, pw)
    lattice = [k for k in range(len(init)) if init.numbers[k] == 6]
    q0 = b.pair_coordinate(init, hs)
    end = 0.75
    for q in np.linspace(q0, end, 12):
        a = b.set_pair_coordinate(init, carbons, hs, q, normal, 3.0)
        assert b.pair_coordinate(a, hs) == pytest.approx(q, abs=1e-6)
        # only the pair moves, and it never passes through the lattice
        moved = np.flatnonzero(np.linalg.norm(a.positions - init.positions, axis=1) > 1e-9)
        assert set(moved.tolist()) <= set(hs)
        for h in hs:
            assert np.min(a.get_distances(h, lattice, mic=True)) > 1.0
    d, ok = b.product_distance(b.RECOMB, a, (carbons[0], hs[0]), hs, 3.6, 0.75)
    assert ok
    # each hydrogen has left its own carbon: the end is H2 of the designated pair
    for c, h in zip(carbons, hs, strict=True):
        assert a.get_distance(c, h, mic=True) > 2.5


def test_pair_is_placed_at_grid_values_outside_the_lines_from_its_start():
    """A refinement point on the reactant side of the point it starts from, and a value below
    the H2 placed above the pair, are both reached by moving the pair along its axis."""
    pw, init, hs, carbons, _ = _initial("para_recomb")
    normal = b.departure_normal(init, pw)
    mid = b.set_pair_coordinate(init, carbons, hs, 1.20, normal, 3.0)
    for q in (1.22, 1.28, 1.40):
        a = b.set_pair_coordinate(mid, carbons, hs, q, normal, 3.0)
        assert b.pair_coordinate(a, hs) == pytest.approx(q, abs=1e-9)
        centre = 0.5 * (a.positions[hs[0]] + a.positions[hs[1]])
        assert np.allclose(centre, 0.5 * (mid.positions[hs[0]] + mid.positions[hs[1]]))
    low = b.set_pair_coordinate(mid, carbons, hs, 0.70, normal, 3.0)
    assert b.pair_coordinate(low, hs) == pytest.approx(0.70, abs=1e-9)


def test_pair_evaluator_places_every_refinement_point_at_its_grid_value():
    pw, init, hs, carbons, _ = _initial("para_recomb", {"basal": {"supercell": 3}})
    normal = b.departure_normal(init, pw)
    seen = []

    def relax(atoms, constraints):
        seen.append(b.pair_coordinate(atoms, hs))
        return atoms, type("R", (), {"energy_eV": 0.0, "converged": True})()

    evaluate = b._pair_evaluator(init, carbons, hs, normal, 3.0, relax)
    top = evaluate(1.20, None)
    for q in (1.12, 1.18, 1.22, 1.28):
        evaluate(q, top)
    assert seen == pytest.approx([1.20, 1.12, 1.18, 1.22, 1.28], abs=1e-9)


def test_dangling_pair_leaves_along_the_sheet_normal():
    pw, init, _, _, in_plane = _initial("dangling_pair_recomb")
    assert pw.side == "hole" and abs(in_plane[2]) < 1e-9
    assert np.allclose(b.departure_normal(init, pw), [0.0, 0.0, 1.0])


def test_pair_constraint_holds_the_coordinate_while_the_cell_relaxes():
    _, init, hs, carbons, normal = _initial("para_recomb", {"basal": {"supercell": 3}})
    q = b.pair_coordinate(init, hs) - 1.0
    a = b.set_pair_coordinate(init, carbons, hs, q, normal, 3.0)
    a.set_constraint(b.pair_constraint(hs, q))
    a.calc = EMT()
    BFGS(a, logfile=None).run(fmax=0.5, steps=15)
    assert b.pair_coordinate(a, hs) == pytest.approx(q, abs=1e-4)


def test_recombination_product_is_h2_detached_from_the_surface():
    _, init, hs, carbons, normal = _initial("para_recomb", {"basal": {"supercell": 3}})
    # H2 held at its bond length but still on the carbons is not the product
    close = b.set_pair_coordinate(init, carbons, hs, 0.75, normal, 0.6)
    assert not b.product_distance(b.RECOMB, close, (carbons[0], hs[0]), hs, 3.6, 0.75)[1]
    far = b.set_pair_coordinate(init, carbons, hs, 0.75, normal, 3.0)
    assert b.product_distance(b.RECOMB, far, (carbons[0], hs[0]), hs, 3.6, 0.75)[1]


def test_profile_label_of_the_pair_construction_is_the_one_the_records_read():
    assert bs.PAIR_SCAN_CONSTRUCTION == b.PAIR_COORDINATE_LABEL
    assert b.BarrierSpec().recomb_coordinate == b.RECOMB_PAIR
    with pytest.raises(ValueError):
        b.build_barriers(
            b.BarrierSpec(tier="verify", pathways=["para_recomb"], recomb_coordinate="angle"),
            None,
            "unused",
            "unused",
        )


def _scan_table(path, value, coordinate, structure, created="2026-12-07"):
    path.mkdir(parents=True, exist_ok=True)
    key = "basal/graphene_9x9/para_recomb"
    pd.DataFrame(
        [{"identifier": f"{key}@constrained_scan", "tier": "T3", "engine": "mace", "value_eV": value,
          "sigma_eV": 0.05, "converged": False, "quantity": "E_barrier_recomb",
          "created": created, "settings_hash": "s"}]
    ).to_parquet(path / "barriers_verify.parquet")  # fmt: skip
    prof = {
        "pathway": key,
        "kind": "recomb",
        "coordinate": coordinate,
        "hydrogen_indices": [2, 3],
        "methods": {
            "constrained_scan": {"product_reached": True, "transition_structure": structure}
        },
    }
    (path / "barrier_profiles_verify.json").write_text(json.dumps([prof]))


def _maximum(h_height):
    """Two carbons and a pair: H2 sits ``h_height`` above its carbon, 2.6 A from H3."""
    import io

    from ase.io import write

    a = Atoms(
        "C2H2",
        positions=[(0, 0, 0), (1.42, 0, 0), (0, 0, h_height), (2.6, 0, 1.1)],
        cell=[20, 20, 20],
        pbc=False,
    )
    buf = io.StringIO()
    write(buf, a, format="extxyz")
    return buf.getvalue()


def test_first_construction_record_is_kept_on_record_and_superseded_by_the_pair_scan(tmp_path):
    _scan_table(tmp_path / "old", 1.5, "C-H distance", _maximum(1.1), created="2026-12-01")
    _scan_table(tmp_path / "new", 1.7, b.PAIR_COORDINATE_LABEL, _maximum(1.1))
    roots = [tmp_path / "old", tmp_path / "new"]
    every = bs.load_barrier_records(roots, path_maxima_tested=False)
    assert sorted(r.value_eV for r in every) == [1.5, 1.7]
    kept = bs.load_barrier_records(roots)
    assert [r.value_eV for r in kept] == [1.7]
    aside = bs.path_maxima_set_aside(roots)
    assert [(a["value_eV"], a["reason"].split(" (")[0]) for a in aside] == [
        (1.5, "superseded by the pair-distance scan of the same pathway")
    ]
    # without a successor the first construction is tested like any record
    assert [r.value_eV for r in bs.load_barrier_records([tmp_path / "old"])] == [1.5]


def test_channel_radius_changes_the_verdict_inside_its_block_only(tmp_path):
    _scan_table(tmp_path, 1.5, b.PAIR_COORDINATE_LABEL, _maximum(2.75))
    assert bs.active_channel_limit() == bs.CHANNEL_LIMIT_A
    assert bs.load_barrier_records([tmp_path]) == []
    with bs.channel_limit(3.0):
        assert bs.active_channel_limit() == 3.0
        assert [r.value_eV for r in bs.load_barrier_records([tmp_path])] == [1.5]
    assert bs.active_channel_limit() == bs.CHANNEL_LIMIT_A
    table = bs.channel_radius_verdicts([tmp_path])
    (row,) = table["records"]
    assert row["verdicts"] == {"2": "channel", "2.5": "channel", "3": "pass"}
    assert table["changed_against_registered"]["3"][0]["value_eV"] == 1.5
    assert table["changed_against_registered"]["2"] == []


def _rec(name, tier, value):
    return bs.BarrierRecord(
        pathway=f"basal/sheet/{name}", site_class="basal", name=name, substrate="sheet",
        method="constrained_scan", tier=tier, engine="e", value_eV=value, sigma_eV=0.05,
        saddle_located=False, quantity="E_barrier_recomb", reaction_energy_eV=None,
        reverse_barrier_eV=None, diameter_nm=None, created="2026-12-07", source_file="t",
        product_reached=True,
    )  # fmt: skip


def test_tier2_discrepancy_is_measured_against_tier1_however_few_the_pairs():
    names = ["a", "b", "c", "d", "e"]
    recs = [_rec(n, "T2", 1.0 + 0.1 * k) for k, n in enumerate(names)]
    recs += [_rec(n, "T3", 0.2 + 0.1 * k) for k, n in enumerate(names)]
    recs += [_rec("a", "T1", 0.5), _rec("b", "T1", 0.9)]
    registered = bs.tier_discrepancy(recs)["T2"]
    assert registered["against"] == "T1" and registered["n_pairs"] == 2
    assert registered["below_min_pairs"] and registered["basis"] == "measured"
    assert registered["rms_eV"] == pytest.approx(np.sqrt((0.5**2 + 0.2**2) / 2))
    fallback = bs.tier_discrepancy(recs, reference=bs.DISCREPANCY_REFERENCE_TIER3_FALLBACK)["T2"]
    assert fallback["against"] == "T3" and fallback["n_pairs"] == 5
    assert fallback["rms_eV"] == pytest.approx(0.8)
    none = bs.tier_discrepancy([r for r in recs if r.tier != "T1"])["T2"]
    assert none["basis"] == "prior" and none["extra_sd_eV"] == bs.CLASS_OFFSET_PRIOR_SD_EV


def test_detachment_test_compares_the_maximum_with_the_removal_of_one_hydrogen(tmp_path):
    rows, profs = [], []
    for name, e_init, top in (("monomer_stick", -10.0, 0.2), ("ortho_recomb", -14.0, 2.6)):
        key = f"basal/graphene_5x5/{name}"
        rows.append(
            {"identifier": f"{key}@constrained_scan", "tier": "T1", "engine": "gpaw",
             "value_eV": top, "sigma_eV": 0.05, "converged": False,
             "quantity": "E_barrier_recomb", "created": "2026-12-07", "settings_hash": "s"}
        )  # fmt: skip
        profs.append(
            {"pathway": key, "kind": "recomb" if "recomb" in name else "stick",
             "E_substrate_eV": -8.0, "E_H_eV": -1.0, "E_initial_eV": e_init,
             "methods": {"constrained_scan": {"barrier_from_initial_eV": top,
                                              "saddle_located": False}}}
        )  # fmt: skip
    pd.DataFrame(rows).to_parquet(tmp_path / "barriers_full.parquet")
    (tmp_path / "barrier_profiles_full.json").write_text(json.dumps(profs))
    (row,) = bs.detachment_test([tmp_path])
    # dimer binding 4 eV, monomer binding 1 eV: removing one hydrogen costs 3 eV
    assert row["detachment_energy_eV"] == pytest.approx(3.0)
    assert row["maximum_minus_detachment_eV"] == pytest.approx(-0.4)
    assert row["belongs_to"] == "recombination" and row["same_cell"]

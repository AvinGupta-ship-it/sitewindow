"""Validity of path maxima (manual C4): a record entering as a flagged path maximum is the barrier
of its pathway only if its path reaches the pathway's product and its maximum lies inside the
recombination channel; a record that fails is set aside with its reason, its pathway has no value
at that tier and enters from the next tier through that tier's calibration."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.io import write

from sitewindow.atomistic.workflows.saddles import channel_check
from sitewindow.kinetics import barrier_sources as bs
from sitewindow.kinetics.workflow import provisional_inputs


def _structure(h_height, shift=0.0):
    """Two carbons and the recombining pair, the first hydrogen ``h_height`` above its carbon and
    moved by ``shift`` away from the other."""
    a = Atoms(
        "C2H2",
        positions=[(0, 0, 0), (1.42, 0, 0), (-shift, 0, h_height), (1.42, 0, 1.1)],
        cell=[20, 20, 20],
        pbc=True,
    )
    buf = io.StringIO()
    write(buf, a, format="extxyz")
    return a, buf.getvalue()


def _profile(key, methods, kind="recomb"):
    return {"pathway": key, "kind": kind, "hydrogen_indices": [2, 3], "methods": methods}


def _table(path, rows, profiles, tier, engine):
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"identifier": f"{k}@{m}", "tier": tier, "engine": engine, "value_eV": v,
             "sigma_eV": 0.05, "converged": c, "quantity": "E_barrier_recomb",
             "created": "2026-12-06", "settings_hash": "s"}
            for k, m, v, c in rows
        ]
    ).to_parquet(path / "barriers_full.parquet")  # fmt: skip
    (path / "barrier_profiles_full.json").write_text(json.dumps(profiles))


def test_channel_of_the_records_is_the_saddle_search_test():
    inside, s_in = _structure(1.1)
    outside, s_out = _structure(2.6, shift=2.0)
    assert channel_check(inside, [2, 3])[0] and not channel_check(outside, [2, 3])[0]
    # the records are tested as the saddle search tests its starts
    for a in (inside, outside):
        ok, why = channel_check(a, [2, 3])
        mine = bs.channel_violation(a, [2, 3])
        assert (mine is None) == ok
        assert mine is None or mine == why.replace("the transition structure", "the maximum")
    ok = _profile("basal/g/ortho_recomb", {"constrained_scan": {"transition_structure": s_in}})
    bad = _profile("basal/g/ortho_recomb", {"constrained_scan": {"transition_structure": s_out}})
    assert bs._channel_violation(ok, "constrained_scan") is None
    why = bs._channel_violation(bad, "constrained_scan")
    assert why.startswith("the maximum leaves the recombination channel")
    # a refined record is judged on the structure of the path it refines at the same coordinate
    refined = _profile(
        "basal/g/ortho_recomb",
        {
            "constrained_scan": {"transition_structure": s_out, "transition_coordinate_A": 2.54},
            "constrained_scan_refined": {
                "structures_from": "constrained_scan",
                "transition_coordinate_A": 2.54,
            },
        },
    )
    assert bs._channel_violation(refined, "constrained_scan_refined") == why
    refined["methods"]["constrained_scan_refined"]["transition_coordinate_A"] = 2.40
    assert bs._channel_violation(refined, "constrained_scan_refined") == (
        "the structure at the maximum is not recorded"
    )
    # pathways that are not recombinations have no channel
    hop = _profile("basal/g/monomer_hop", {"constrained_scan": {}}, kind="migration")
    assert bs._channel_violation(hop, "constrained_scan") is None


def _rec(located, product, kind="recomb", channel=None):
    return bs.BarrierRecord(
        pathway="basal/g/ortho_recomb", site_class="basal", name="ortho_recomb", substrate="g",
        method="constrained_scan", tier="T1", engine="e", value_eV=2.5, sigma_eV=0.05,
        saddle_located=located, quantity="E", reaction_energy_eV=None, reverse_barrier_eV=None,
        diameter_nm=None, created="", source_file="barriers_full.parquet",
        product_reached=product, kind=kind, channel_violation=channel,
    )  # fmt: skip


def test_the_validity_test_of_a_path_maximum():
    # a located saddle is not a path maximum and is not tested
    assert bs.path_maximum_failure(_rec(True, False, channel="out")) is None
    assert bs.path_maximum_failure(_rec(False, True)) is None
    assert bs.path_maximum_failure(_rec(False, False)) == (
        "the path does not reach the pathway's product"
    )
    assert bs.path_maximum_failure(_rec(False, None)) == "the path's product is not recorded"
    assert bs.path_maximum_failure(_rec(False, True, channel="out of channel")) == "out of channel"
    assert bs.path_maximum_failure(_rec(False, True, kind="migration", channel="x")) is None


def test_failed_path_maxima_are_set_aside_and_their_pathway_enters_from_the_next_tier(tmp_path):
    _, s_in = _structure(1.1)
    _, s_out = _structure(2.6, shift=2.0)
    ortho, para = "basal/g5/ortho_recomb", "basal/g5/para_recomb"
    stick = "basal/g5/monomer_stick"
    # Tier 1: the ortho scan maximum leaves the channel; para and sticking are valid
    _table(
        tmp_path / "tier1",
        [(ortho, "constrained_scan", 2.5, False), (para, "constrained_scan", 1.6, False),
         (stick, "constrained_scan", 0.14, True)],
        [_profile(ortho, {"constrained_scan": {"product_reached": True, "transition_structure": s_out},
                          "saddle_search": {"saddle_located": False}}),
         _profile(para, {"constrained_scan": {"product_reached": True, "transition_structure": s_in}}),
         _profile(stick, {"constrained_scan": {"product_reached": True}}, kind="stick")],
        "T1", "gpaw:PBE",
    )  # fmt: skip
    # Tier 2: located saddles of the three pathways, and a monovacancy scan missing its product
    vac = "monovacancy/v9/dangling_pair_recomb"
    _table(
        tmp_path / "verify",
        [(ortho.replace("g5", "g9"), "ci_neb", 1.6, True), (para.replace("g5", "g9"), "ci_neb", 1.3, True),
         (stick.replace("g5", "g10"), "constrained_scan", 0.25, True), (vac, "constrained_scan", 2.2, False)],
        [_profile(vac, {"constrained_scan": {"product_reached": False, "transition_structure": s_in}})],
        "T2", "tblite:GFN2-xTB",
    )  # fmt: skip
    roots = [tmp_path / "tier1", tmp_path / "verify"]
    every = bs.load_barrier_records(roots, path_maxima_tested=False)
    recs = bs.load_barrier_records(roots)
    assert len(every) == len(recs) + 2
    aside = bs.path_maxima_set_aside(roots)
    assert [(a["tier"], a["pathway"]) for a in aside] == [("T1", ortho), ("T2", vac)]
    assert aside[0]["reason"].startswith("the maximum leaves the recombination channel")
    assert aside[0]["saddle_search"] is False
    assert aside[1]["reason"] == "the path does not reach the pathway's product"
    # the offsets and the discrepancy are formed from the records that pass
    req = [bs.BarrierRequest("basal", n) for n in ("ortho_recomb", "para_recomb", "monomer_stick")]
    req.append(bs.BarrierRequest("monovacancy", "dangling_pair_recomb"))
    cal = bs.barrier_calibration(recs, req)
    basal = cal["T2"]["classes"]["basal"]
    assert basal["n_pairs"] == 2 and basal["mean_eV"] == pytest.approx(np.mean([0.3, -0.11]))
    est = bs.estimate_barriers(recs, req, {"ortho_recomb", "para_recomb"})
    # ortho enters from Tier 2 through the calibration; the monovacancy pair has no value
    assert est["basal/ortho_recomb"].tier == "T2"
    assert est["basal/ortho_recomb"].value_eV == pytest.approx(1.6 + basal["mean_eV"])
    assert "monovacancy/dangling_pair_recomb" not in est
    # the ortho pathway is settled at Tier 1 without a value there; para is pending its search
    settled = bs.tier1_settled_without_value(aside)
    assert settled == {"basal/ortho_recomb"}
    queue = {"ortho_recomb", "para_recomb"}
    assert bs.tier1_saddles_pending(est, queue) == ["basal/ortho_recomb", "basal/para_recomb"]
    assert bs.tier1_saddles_pending(est, queue, settled) == ["basal/para_recomb"]
    prov = provisional_inputs({"status": "applied"}, est, {}, queue, aside)
    assert prov["tier1_verified_saddles_pending"] == ["basal/para_recomb"]

"""Admission of Tier-3 barriers (manual C2, Tier 3; C3; C4, admission of Tier-3 barriers): a
Tier-3 value enters only for a class whose Tier-3 barriers passed the per-class validation
against Tier 1, and its pathway otherwise takes its Tier-1 or Tier-2 value or no estimate."""

import pytest

from sitewindow.kinetics import barrier_sources as bs
from sitewindow.kinetics import saturation as sat


def _rec(cls, name, tier, value, located=True, substrate="sheet"):
    return bs.BarrierRecord(
        pathway=f"{cls}/{substrate}/{name}", site_class=cls, name=name, substrate=substrate,
        method="ci_neb", tier=tier, engine=f"e_{tier}", value_eV=value, sigma_eV=0.05,
        saddle_located=located, quantity="E_barrier_recomb", reaction_energy_eV=None,
        reverse_barrier_eV=None, diameter_nm=None, created="2026", source_file="t.parquet",
    )  # fmt: skip


def _paired(cls, diffs):
    """Tier-1 and Tier-3 records whose differences (Tier 1 minus Tier 3) are ``diffs``."""
    recs, reqs = [], []
    for i, d in enumerate(diffs):
        recs += [_rec(cls, f"p{i}", "T1", 2.0 + d), _rec(cls, f"p{i}", "T3", 2.0)]
        reqs.append(bs.BarrierRequest(cls, f"p{i}"))
    return recs, reqs


def test_a_class_with_fewer_than_three_pairs_has_no_passed_validation():
    recs, reqs = _paired("basal", [0.1, 0.12])
    v = bs.tier3_validation(recs, reqs)["basal"]
    assert v["n_pairs"] == 2 and not v["passed"] and v["coverage"] is None
    assert bs.TIER3_VALIDATION_MIN_PAIRS == bs.DISCREPANCY_MIN_PAIRS == 3
    # a class with a Tier-3 record and no pair at all is listed as not passed
    alone = bs.tier3_validation(
        [_rec("monovacancy", "pair", "T3", 2.7)], [bs.BarrierRequest("monovacancy", "pair")]
    )
    assert alone["monovacancy"]["n_pairs"] == 0 and not alone["monovacancy"]["passed"]


def test_leave_one_out_coverage_decides_the_validation():
    recs, reqs = _paired("basal", [0.10, 0.12, 0.08])
    ok = bs.tier3_validation(recs, reqs)["basal"]
    assert ok["passed"] and ok["coverage"] == pytest.approx(1.0) and len(ok["held_out"]) == 3
    recs, reqs = _paired("basal", [0.10, 0.12, 0.08, 1.5])
    bad = bs.tier3_validation(recs, reqs)["basal"]
    outlier = next(h for h in bad["held_out"] if h["difference_eV"] == pytest.approx(1.5))
    assert not outlier["covered"]
    assert bad["coverage"] == pytest.approx(0.75) and not bad["passed"]


def test_an_unvalidated_tier3_value_does_not_enter():
    recs, reqs = _paired("basal", [0.1, 0.12])
    recs += [
        _rec("basal", "edge", "T3", 2.5),  # Tier 3 only
        _rec("basal", "meta", "T3", 1.0), _rec("basal", "meta", "T2", 1.8),
    ]  # fmt: skip
    reqs += [bs.BarrierRequest("basal", "edge"), bs.BarrierRequest("basal", "meta")]
    est = bs.estimate_barriers(recs, reqs)
    assert "basal/edge" not in est  # no estimate: its class takes the barrier prior
    assert est["basal/meta"].tier == "T2"
    assert all(e.tier != "T3" for e in est.values())
    withheld = {
        w["pathway"]: w for w in bs.tier3_withheld(recs, reqs, bs.tier3_validation(recs, reqs))
    }
    assert withheld["basal/edge"]["with_validation"] is None
    assert withheld["basal/edge"]["selection_changed"]
    assert not withheld["basal/meta"]["selection_changed"]
    # a validated class admits its Tier-3 values with its Tier-3 class offset
    recs3, reqs3 = _paired("basal", [0.10, 0.12, 0.08])
    recs3.append(_rec("basal", "edge", "T3", 2.5))
    reqs3.append(bs.BarrierRequest("basal", "edge"))
    edge = bs.estimate_barriers(recs3, reqs3)["basal/edge"]
    assert edge.tier == "T3" and edge.value_eV == pytest.approx(2.5 + 0.1)


def test_a_tier3_tube_set_is_still_reported_beside_the_decision():
    d = 0.68
    sub = "swcnt_5_5_x6"
    recs = [
        bs.BarrierRecord(
            pathway=f"cnt_armchair/{sub}/{n}",
            site_class="cnt_armchair",
            name=n,
            substrate=sub,
            method="ci_neb",
            tier="T3",
            engine="mace",
            value_eV=v,
            sigma_eV=0.05,
            saddle_located=True,
            quantity="E_barrier_recomb",
            reaction_energy_eV=None,
            reverse_barrier_eV=None,
            diameter_nm=d,
            created="2026",
            source_file="t.parquet",
        )  # fmt: skip
        for n, v in ((sat.PAIR, 2.0), (sat.CLUSTER[0], 1.5), (sat.CLUSTER[1], 1.0))
    ]
    ts = sat.resolve("cnt_armchair", d, recs, {})
    assert ts.source == sat.SHEET_PROXY and ts.reported_tier == "T3"
    assert set(ts.reported_estimates) == set(sat.PATHWAYS)

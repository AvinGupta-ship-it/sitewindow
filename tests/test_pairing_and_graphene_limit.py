"""The pairing rule of the class offsets and of the measured tier discrepancy (manual C4), the
registered limiting case of the curvature series with its extrapolation diagnostic (manual C2),
and the provisional marking of the kinetics benchmarks (manual C8)."""

import numpy as np
import pandas as pd
import pytest

from sitewindow.kinetics import barrier_sources as bs
from sitewindow.validation import runners
from sitewindow.validation.report import render_markdown


def _rec(name, tier, value, located=True, product=None, substrate="graphene_9x9"):
    return bs.BarrierRecord(
        pathway=f"basal/{substrate}/{name}", site_class="basal", name=name, substrate=substrate,
        method="ci_neb", tier=tier, engine=f"e_{tier}", value_eV=value, sigma_eV=0.05,
        saddle_located=located, quantity="E_barrier_recomb", reaction_energy_eV=None,
        reverse_barrier_eV=None, diameter_nm=None, created="2026", source_file="x.parquet",
        product_reached=product,
    )  # fmt: skip


def test_one_pairing_rule_governs_the_offset_and_the_discrepancy():
    recs = [
        _rec("a", "T1", 1.0), _rec("a", "T2", 0.8), _rec("a", "T3", 0.5),
        _rec("b", "T1", 1.5), _rec("b", "T2", 1.0, located=False), _rec("b", "T3", 2.0),
        _rec("c", "T1", 2.0, located=False), _rec("c", "T2", 1.9), _rec("c", "T3", 1.0),
        _rec("d", "T2", 1.0), _rec("d", "T3", 1.4, product=False),
    ]  # fmt: skip
    req = [bs.BarrierRequest("basal", n) for n in "abcd"]
    reg = bs.class_offsets(recs, req)["basal"]
    assert reg["n_pairs"] == 3 and reg["mean_eV"] == pytest.approx(np.mean([0.2, 0.5, 0.1]))
    loc = bs.class_offsets(recs, req, bs.PAIRING_LOCATED)["basal"]
    assert loc["n_pairs"] == 1 and loc["spread_eV"] == pytest.approx(0.1)
    d_reg = bs.tier_discrepancy(recs)
    d_loc = bs.tier_discrepancy(recs, rule=bs.PAIRING_LOCATED, min_pairs=1)
    assert d_reg["T3"]["n_pairs"] == 4 and d_reg["T3"]["pairing_rule"] == bs.PAIRING_REGISTERED
    assert d_loc["T3"]["n_pairs"] == 2 and d_loc["T3"]["pairing_rule"] == bs.PAIRING_LOCATED
    # the estimates use the rule's offset
    est = bs.estimate_barriers(
        [*recs, _rec("e", "T2", 1.0)], [*req, bs.BarrierRequest("basal", "e")]
    )["basal/e"]
    assert est.offset_applied_eV == pytest.approx(reg["mean_eV"])
    with pytest.raises(ValueError):
        bs.pairable(recs[0], "nearest")


def test_verdicts_can_be_left_out_for_the_sensitivity():
    recs = [_rec("pair", "T3", 1.0), _rec("pair", "T2", 2.0)]
    withdrawn = bs.apply_saddle_verdicts(recs, {("basal/graphene_9x9/pair", "T3"): False})
    assert not withdrawn[0].saddle_located and withdrawn[1].saddle_located


def _series(values, e_inf=-0.8, a=-0.5):
    return [(d, e_inf + a / d) for d in values]


def test_monotone_convergence_of_a_curvature_series():
    good = runners.monotone_convergence(_series([0.6, 1.0, 1.5, 2.5]), -0.8)
    assert good["status"] == "met" and good["one_side_of_sheet"]
    overshoot = runners.monotone_convergence([(0.6, -1.2), (1.0, -0.9), (2.5, -0.7)], -0.8)
    assert overshoot["status"] == "not met" and not overshoot["one_side_of_sheet"]
    wiggle = runners.monotone_convergence([(0.6, -1.2), (1.0, -0.9), (2.5, -1.0)], -0.8)
    assert wiggle["status"] == "not met" and not wiggle["strictly_monotone"]
    assert runners.monotone_convergence([(0.68, -1.5)], -0.8)["status"].startswith("not assess")


def test_limit_fit_recovers_the_sheet_and_flags_an_offset():
    rng = np.random.default_rng(0)
    pts = [(d, e + rng.normal(0, 0.002)) for d, e in _series(np.linspace(0.6, 2.5, 8))]
    fit = runners.limit_fit(pts, -0.8)
    assert fit["1/d"]["sheet_within_95"] and fit["1/d"]["E_inf_eV"] == pytest.approx(-0.8, abs=0.01)
    assert not runners.limit_fit(pts, -0.7)["1/d"]["sheet_within_95"]
    assert set(fit) == set(runners.LIMIT_FIT_MODELS)


def test_monotone_convergence_row_over_the_tiers():
    def frame(tier_sheet, sup):
        rows = [
            {"quantity": "E_bind_H_atom", "n_H": 1, "site_class": "basal", "supercell": sup,
             "site_id": "top", "value_eV": tier_sheet, "curvature_inv_nm": 0.0}
        ]  # fmt: skip
        for d in (0.6, 1.0, 2.5):
            for site, sign in (("exterior_top", -1.0), ("interior_top", 1.0)):
                rows.append(
                    {"quantity": "E_bind_H_atom", "n_H": 1, "site_class": "cnt_zigzag",
                     "supercell": f"t{d}", "site_id": site,
                     "value_eV": tier_sheet + sign * 0.3 / d, "curvature_inv_nm": 1.0 / d}
                )  # fmt: skip
        return pd.DataFrame(rows)

    row = runners.evaluate_monotone_convergence(
        {"T1": frame(-0.82, "graphene_5x5"), "T2": frame(-0.81, "graphene_12x12")}
    )
    assert row["passed"] is True and set(row["predicted"]) == {"T1", "T2"}
    assert row["predicted"]["T2"]["series"]["cnt_zigzag/interior_top"]["status"] == "met"


def test_kinetics_benchmarks_are_marked_provisional():
    report = {
        "provisional_inputs": {
            "zero_point_barriers": "pending",
            "tier1_verified_saddles_pending": ["basal/para_recomb"],
            "tubes_on_sheet_proxy": ["cnt_armchair_d0.68"],
        }
    }
    reasons = runners.provisional_reasons(report, tubes=True)
    assert len(reasons) == 3
    assert len(runners.provisional_reasons(report)) == 2
    done = {"provisional_inputs": {"zero_point_barriers": "applied"}}
    assert runners.provisional_reasons(done) == []
    r = runners._with_provisional({"id": "B6", "passed": False, "summary": "s"}, report, True)
    assert r["provisional"] and "provisional:" in r["summary"]
    md = render_markdown({"benchmarks": [r]})
    assert "| B6 | fail (provisional) |" in md
    # a benchmark without a decision is not marked
    n = runners._with_provisional({"id": "B5", "passed": None, "summary": "s"}, report)
    assert not n["provisional"]


def test_matched_cell_comparison_moves_the_reference_sheet():
    matched = {
        "sheet_12x12": {"E_bind_H_atom_eV": -0.82},
        "sheet_matched_swcnt_18_18_x6": {"E_bind_H_atom_eV": -0.88},
    }
    tubes = {"swcnt_18_18_x6": {"difference_eV": {"exterior_top": -0.22, "interior_top": 0.14}}}
    r = runners.matched_cell_comparison(matched, tubes)["tubes"]["swcnt_18_18_x6"]
    assert r["cell_shift_eV"] == pytest.approx(-0.06)
    assert r["difference_from_matched_sheet_eV"]["exterior_top"] == pytest.approx(-0.16)
    assert r["difference_from_matched_sheet_eV"]["interior_top"] == pytest.approx(0.20)
    assert r["mean_exterior_interior_eV"] == pytest.approx(0.02) and not r["within_tolerance"]
    assert runners.matched_cell_comparison({}, tubes)["tubes"] == {}

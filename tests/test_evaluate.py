"""Capacity evaluation (C7): site tables, class capacity, heterogeneity, controls, workflow."""

import json

import numpy as np
import pandas as pd
import pytest

from sitewindow.constants import M_C_AMU, M_H_AMU
from sitewindow.evaluate import capacity as cap
from sitewindow.evaluate import counterfactual as cf
from sitewindow.evaluate import heterogeneity as het
from sitewindow.evaluate import sites
from sitewindow.theory.window import W1, OperatingWindow


def test_landscapes_follow_the_catalogue_and_the_tier1_offset():
    L = sites.chemisorption_landscapes()
    assert "basal" in L and L["basal"].whole_material and L["basal"].network is not None
    # The basal site carries the calibrated Tier-1-scale energy of its table row, shifted by the
    # half-H2 offset; the calibrated value moves with every anchor, so it is checked against the
    # Tier-1 basal binding (-0.828 eV, PBE-D3) within three posterior standard deviations.
    t = pd.read_parquet(sites.LANDSCAPE_CALIBRATED)
    row = t[
        (t["quantity"] == "E_bind_H_atom")
        & (t["n_H"] == 1)
        & (t["tier"] == "T2")
        & (t["site_class"] == "basal")
    ].iloc[0]
    basal = L["basal"].sites[0]
    # and by the class-level binding zero-point correction once the anchor stretches exist
    zp_info = sites.anchor_zero_point()
    zp = float(zp_info["classes"].get("basal", zp_info["pooled_eV"] or 0.0))
    assert basal.eps_mean_eV == pytest.approx(
        float(row["calibrated_mean_T1_eV"]) + sites.HALF_H2_OFFSET_EV + zp, abs=1e-12
    )
    assert abs(basal.eps_mean_eV - sites.HALF_H2_OFFSET_EV - zp + 0.828) < 3.0 * basal.eps_sd_eV
    assert L["monovacancy"].delta_mass_per_defect_amu < 0 and L["monovacancy"].sites_per_defect == 3
    tubes = [k for k in L if k.startswith("cnt_armchair_d")]
    assert len(tubes) == 8 and all(L[k].whole_material and L[k].diameter_nm for k in tubes)
    assert (
        "barrier_prior_no_pathway" in L["divacancy_585"].barrier_flags
        and L["divacancy_585"].barrier_prior == sites.BARRIER_PRIOR_RANGE_EV
    )
    # the statuses of Calibration.status: a slope once a class holds MIN_ANCHORS_FOR_SLOPE anchors
    assert {v.anchor_status for v in L.values()} <= {
        "awaiting_anchors",
        "offset_calibrated",
        "calibrated",
    }
    assert all(L[k].saturation_source in {"own", "sheet_proxy"} for k in tubes)


def test_dissociative_occupancy_limits_and_entropy_sign():
    ds = cap.atomic_entropy_eV_K(298.15, 1.0)
    assert -1.0e-3 < ds < -5.0e-4
    th = cap.dissociative_occupancy(np.array([-2.0, 0.0, 2.0]), 298.15, 100.0, ds)
    assert th[0] > 0.999 and th[2] < 1e-6 and 0.0 < th[1] < 1.0
    # Stronger binding fills the site; the swing between 100 and 5 bar is largest near zero free energy.
    eps = np.linspace(-1.0, 1.0, 201)
    sw = cap.dissociative_occupancy(eps, 298.15, 100.0, ds) - cap.dissociative_occupancy(
        eps, 298.15, 5.0, ds
    )
    assert sw.max() > 0.3 and abs(eps[np.argmax(sw)] - 298.15 * ds) < 0.15


def _landscape(name="test", whole=False, eps=(-1.5,), g=(3,), dm=-12.0, prior=(1.3, 2.6)):
    s = [
        sites.SiteEnergy(f"s{i}", e, 0.1, m, "offset_calibrated")
        for i, (e, m) in enumerate(zip(eps, g))
    ]
    return sites.ClassLandscape(
        name,
        name,
        s,
        dm,
        whole,
        None,
        None,
        ("barrier_prior_no_pathway",),
        False,
        "offset_calibrated",
        prior,
    )


def test_class_capacity_respects_the_bound_and_the_admissibility_threshold():
    cl = _landscape()
    w4 = OperatingWindow(
        "W4_473", T_c=300.0, P_c=0.0, T_r=473.15, P_r=5.0, charging_mode="atomic_H_source"
    )
    n = 50
    eps = np.full((n, 1), -1.5)
    rel = np.linspace(0.0, 1.0, n)
    bound = 100.0 * M_H_AMU / (M_C_AMU + M_H_AMU)
    d = cap.class_capacity(cl, w4, 0.008, eps, rel, bound)
    assert np.all(d.D_wt[rel < 0.9] == 0.0) and np.all(d.D_wt[rel >= 0.9] > 0.0)
    assert np.all(d.D_wt <= d.D_upper_wt + 1e-12) and d.D_wt.max() < bound
    expected = 100.0 * 0.008 * 3 * 1.0 * M_H_AMU / (M_C_AMU + 0.008 * -12.0 + 0.008 * 3 * M_H_AMU)
    assert d.D_wt[-1] == pytest.approx(expected, rel=1e-9)
    # H2-gas window: a strongly bound site has no thermodynamic swing.
    d1 = cap.class_capacity(cl, W1, 0.008, eps, np.ones(n), bound)
    assert d1.D_upper_wt.max() < 1e-6 and d1.limiting_mechanism in {
        "thermodynamic",
        "kinetic_release",
        "mass_limited",
        "kinetic_charge",
    }
    with pytest.raises(AssertionError):
        cap.class_capacity(cl, w4, 0.008, eps, rel, 0.001)


def test_release_sampler_prior_and_evaluation_table():
    L = {"a": _landscape("a"), "b": _landscape("b", whole=True, eps=(0.05,), g=(1,), dm=0.0)}
    settings = cap.EvalSettings(n_samples=40, seed=1, x_grid_points=3)
    sampler = cap.ReleaseSampler(L, settings)
    f = sampler.release_fraction(L["a"], 473.15, 1.0e3)
    assert f.shape == (40,) and np.all((f >= 0) & (f <= 1)) and 0.0 < f.mean() < 1.0
    assert np.array_equal(f, sampler.release_fraction(L["a"], 473.15, 1.0e3))
    windows = [
        W1,
        OperatingWindow(
            "W4_473", T_c=300.0, P_c=0.0, T_r=473.15, P_r=5.0, charging_mode="atomic_H_source"
        ),
    ]
    table, at_bounds = cap.evaluate_classes(L, windows, settings, sampler)
    assert set(table["class"]) == {"a", "b"} and "L_D_min_1nm" in set(table["x_label"])
    assert set(at_bounds["a"]["W1"]) == {"L_D_min_1nm", "L_D_min_2nm"} and set(
        at_bounds["b"]["W1"]
    ) == {"whole"}
    row = table[(table["class"] == "b") & (table.window == "W1")].iloc[0]
    assert row["D_upper_q50"] >= row["D_q50"] >= 0.0 and row["x_c"] == 1.0


def test_heterogeneity_capacity_and_threshold_direction():
    n_total = het.basal_sites_per_C()
    from sitewindow.theory.selection import selected_areal_density

    assert 0.2 < n_total < 0.7 and n_total == pytest.approx(
        selected_areal_density() * 2630.0e18 / 6.02214076e23 * 12.011, rel=1e-3
    )  # sites per C at the selected areal density on both faces
    from sitewindow.theory.entropy import ConstantEntropy

    eps1 = -0.04
    d0 = het.capacity_two_site(eps1, -0.09, 0.0, W1, ConstantEntropy(), n_total)
    d1 = het.capacity_two_site(eps1, -0.09, 0.1, W1, ConstantEntropy(), n_total)
    assert d1 > d0 > 0.0  # a stronger site below eps_c raises the capacity
    windows = cap.load_windows()
    res = het.heterogeneity_analysis(windows[:2], n_samples=30, seed=0)
    assert set(res["H3"]) >= {"W1", "W2"}
    assert 0.0 <= res["H3"]["W1"]["p_delta_D_below_half_wt_all_adjacent_classes"] <= 1.0
    t = res["table"]
    assert set(t["kind"]) == {"adjacent", "surface"}
    surf = t[t.kind == "surface"]
    assert (
        surf["D_surface_q50"] > surf["D_basal_q50"]
    ).all()  # stronger whole-surface sites give more capacity
    adj = t[t.kind == "adjacent"]
    assert (adj["delta_D_g6_q95"] < 0.5).all() and adj["site_fraction_g6"].max() < 0.2
    # the pooled draws split by potential set give the H3 summary of each set alone, and the
    # sensitivity analysis reads them instead of rerunning E5 (manual C2, physisorption potentials)
    from sitewindow.evaluate.potential_sets import potential_set_sensitivity
    from sitewindow.evaluate.sites import PHYSISORPTION_SETS

    assert set(res["H3_by_set"]) == set(PHYSISORPTION_SETS)
    for h in res["H3_by_set"].values():
        assert set(h) == set(res["H3"])
        assert h["W1"]["max_delta_D_g6_q95"] <= res["H3"]["W1"]["max_delta_D_g6_q95"] + 1e-12
    cfm = pd.DataFrame(cf.molecular_counterfactuals())
    sens = potential_set_sensitivity(
        windows[:2], cfm, cf.negative_controls(), n_samples=30, seed=0, het=res
    )
    assert set(sens["by_set"]) == set(PHYSISORPTION_SETS)
    b3 = sens["by_set"]["LJ:steele_buch_b3"]
    assert b3["H3"]["status"] in ("supported", "undetermined")
    assert set(b3["capacities_selected_model_wt"]) >= {"W1", "W2"}
    bound = sens["per_area_bound"]["W1"]
    assert (
        set(bound["D_max_by_set_density_wt"]) == set(PHYSISORPTION_SETS)
        or not bound["D_max_by_set_density_wt"]
    )


def test_per_area_bound_spans_the_admissible_monolayer_densities():
    # sensitivity of the headline per-area bound to the areal density (manual C1): it rises with
    # the density, slightly less than in proportion because the charged hydrogen adds to the mass
    from sitewindow.evaluate.potential_sets import MONOLAYER_DENSITY_RANGE_NM2, per_area_bound
    from sitewindow.theory.selection import selected_areal_density
    from sitewindow.theory.window import W1, W2

    out = per_area_bound([W1, W2], {})
    lo, hi = MONOLAYER_DENSITY_RANGE_NM2
    assert lo <= selected_areal_density() < hi
    for w in ("W1", "W2"):
        s = out[w]["areal_density_sensitivity"]
        d = list(s["D_max_by_density_wt"].values())
        assert d == sorted(d) and s["range_nm2"] == [lo, hi]
        assert s["D_max_by_density_wt"][f"{selected_areal_density():.3f}"] == pytest.approx(
            out[w]["D_max_selected_density_wt"]
        )
        assert (
            0.97 * hi / selected_areal_density()
            < s["ratio_at_upper_end"]
            < hi / selected_areal_density()
        )


def test_negative_controls_and_regime_labels():
    c = cf.negative_controls()
    assert c["homogeneous_optimum_recovers_bound"]
    # The pristine sheet delivers 1 to 2 wt% at W1 under the model (the two-faced monolayer at
    # 2630 m2/g with a swing of about 0.14 per site), so the near-zero control as registered fails
    # and the report records it as such.
    assert not c["pristine_graphene_near_zero"]
    assert all(0.5 < v < 3.0 for v in c["pristine_graphene_W1_wt_percent"].values())
    assert c["homogeneous_optimum_W1_wt_percent"] == pytest.approx(
        c["D_max_W1_wt_percent"], rel=1e-3
    )
    r = cf.regime_diagram(n_eps=5, n_E=5)
    assert set(r["mechanism_W4"]) <= {"kinetic_release", "mass_limited", "thermodynamic"}
    assert set(r["mechanism_W1"]) <= {"thermodynamic", "kinetic_release", "kinetic_charge"}
    assert (r["D_dischargeable_W4_wt"] <= 100.0 * M_H_AMU / (M_C_AMU + M_H_AMU) + 1e-9).all()
    low = r[(r.E_release_eV == r.E_release_eV.min())]
    assert (low["release_W4_473K"] > 0.99).all()


def test_sobol_models_and_small_study():
    pytest.importorskip("SALib")
    from sitewindow.evaluate import sobol as sb

    X = np.array([[-8.0, -8.0, 298.15, 5.0, 10.0], [-12.0, -8.0, 298.15, 5.0, 10.0]])
    y = sb.model_a(X)
    assert y.shape == (2,) and (y > 0).all()
    yb = sb.model_b(np.array([[1.3, 1.6, 1.4, 13.0, 473.15, 0.5]]))
    assert 0.0 < yb[0] < 8.0
    study = sb.sobol_study(sb.PROBLEM_A, sb.model_a, powers=(4,), n_boot=10)
    assert study == sb.sobol_study(sb.PROBLEM_A, sb.model_a, powers=(4,), n_boot=10)
    assert (
        set(study["stability"]) == set(sb.PROBLEM_A["names"])
        and len(study["top_three_total_order"]) == 3
    )


def test_pareto_frontiers_mark_the_undominated_points():
    from sitewindow.evaluate.pareto import _frontier, pareto_frontiers

    f = _frontier(np.array([1.0, 2.0, 2.0, 0.5, 0.0]), np.array([0.0, 1.0, 0.5, 0.0, -1.0]))
    assert f.tolist() == [True, False, True, False, False]
    x_am = 1.0 / (np.pi * 38.2)
    rows = []
    for cls, whole, xs, D in (
        ("a", False, [0.0, x_am / 2, x_am], [0.0, 0.1, 0.2]),
        ("b", True, [1.0], [0.05]),
    ):
        for x, d in zip(xs, D):
            rows.append(
                {
                    "window": "W4_473",
                    "charging_mode": "atomic_H_source",
                    "class": cls,
                    "x_c": x,
                    "x_label": "x1" if whole else ("L_D_min_1nm" if x == x_am else f"x{x}"),
                    "whole_material": whole,
                    "T_r_K": 473.15,
                    "D_q50": d,
                    "D_q95": d,
                    "D_dischargeable_q50": d,
                    "D_dischargeable_q95": d,
                    "pending_tier1": False,
                    "barrier_flags": "",
                }
            )
    p = pareto_frontiers(pd.DataFrame(rows))
    sm = p[p.kind == "stability_margin"].set_index(["class", "x_c"])["frontier"]
    assert (
        sm[("a", x_am)] and sm[("b", 1.0)] and not sm[("a", 0.0)]
    )  # the full-margin whole material and the largest D are undominated; a point without capacity never is
    assert set(p.kind) == {"stability_margin", "release_temperature"}


def test_workflow_runs_end_to_end(tmp_path):
    from sitewindow.evaluate.workflow import run_evaluation

    settings = cap.EvalSettings(n_samples=25, seed=2, x_grid_points=3)
    report = run_evaluation(tmp_path, settings, maps_grid=(4, 4), skip_sobol=True)
    assert (tmp_path / "class_capacity.parquet").exists() and (
        tmp_path / "hypotheses.json"
    ).exists()
    hyp = json.loads((tmp_path / "hypotheses.json").read_text())
    assert set(hyp) >= {"H1", "H2", "H3", "H4", "H5", "H6"}
    assert hyp["H1"]["n_classes"] >= 15 and hyp["H1"]["form"].startswith(
        "H1 is supported for a class if P(D_class(W1) < 1 wt%) > 0.95"
    )
    assert (
        report["bound_never_violated_G3"]
        and report["negative_controls"]["homogeneous_optimum_recovers_bound"]
    )
    assert "W1" in report["best_class_by_window"] and "W4_473" in report["best_class_by_window"]
    assert all(h["status"] for h in report["hypotheses"].values())
    assert (tmp_path / "theory_window_tables.parquet").exists() and (
        tmp_path / "regime_diagram.parquet"
    ).exists()
    assert (tmp_path / "pareto.parquet").exists() and all(
        v >= 1 for v in report["pareto_frontier_points"].values()
    )


def _population_rows(d_mix, d_best, p_hold=1.0):
    return pd.DataFrame(
        {
            "window": ["W1"] * len(d_mix),
            "material": ["graphene"] * len(d_mix),
            "E_keV": [100.0] * len(d_mix),
            "ID_IG_q50": np.linspace(0.1, 1.0, len(d_mix)),
            "p_admissible": [1.0] * len(d_mix),
            "p_mixture_bound_holds": [p_hold] * len(d_mix),
            "D_mixture_q50": d_mix,
            "D_mixture_q95": [x + 0.01 for x in d_mix],
            "D_best_single_class_q50": d_best,
        }
    )


def _mixed(q_mixed, q_pure, p_exceed=0.0):
    return {
        "mixed_class": "mixed_vacancy_cnt",
        "window": "W1",
        "per_site_delivered_mixed_q50": q_mixed,
        "per_site_delivered_best_pure_q50": q_pure,
        "p_mixed_exceeds_best_pure_by_20_percent": p_exceed,
        "both_zero": q_mixed == 0.0 and q_pure == 0.0,
    }


def test_h6_clause_comparing_zero_with_zero_is_not_tested():
    from sitewindow.evaluate.hypotheses import h6_statement

    vacuous = h6_statement(_population_rows([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), [_mixed(0, 0)])
    assert vacuous["status_as_first_reported"] == "supported"
    assert vacuous["status"] == "not tested"
    assert vacuous["clauses"]["mixture_bound"]["outcome"] == "not tested"
    assert vacuous["clauses"]["mixture_bound"]["n_conditions_both_medians_zero"] == 3
    assert vacuous["clauses"]["mixed_class"]["outcome"] == "not tested"

    informative = h6_statement(
        _population_rows([0.0, 0.1, 0.2], [0.0, 0.12, 0.25]), [_mixed(0.1, 0.2, 0.01)]
    )
    assert informative["status"] == "supported"
    assert informative["clauses"]["mixture_bound"]["outcome"] == "holds"
    assert informative["clauses"]["mixed_class"]["outcome"] == "does not falsify"

    falsified = h6_statement(_population_rows([0.0, 0.0], [0.0, 0.0]), [_mixed(0.3, 0.1, 0.95)])
    assert falsified["status"] == "falsified"

    failing = h6_statement(_population_rows([0.1, 0.2], [0.1, 0.1], p_hold=0.5), [_mixed(0, 0)])
    assert failing["clauses"]["mixture_bound"]["outcome"] == "does not hold"
    assert failing["status"] == "undetermined"

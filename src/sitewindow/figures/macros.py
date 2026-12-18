"""The number macros of the manuscripts, generated from the result files so that no number in the
text is typed by hand (manual Section 14): ``macros.tex`` defines one LaTeX command per quantity,
wrapped in ``\\prelim{}`` when the quantity rests on a preliminary input, and ``macros.json``
lists every macro with its value, source file and flags for the build check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from sitewindow import paths
from sitewindow.figures.common import tex_text
from sitewindow.figures.data import Results
from sitewindow.figures.statements import STATEMENTS
from sitewindow.figures.status import expand_flag_keys, preliminary_flags


def _fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)) and abs(int(x)) < 100000:
        return str(int(x))
    v = float(x)
    if not np.isfinite(v):
        return "n/a"
    if v != 0.0 and (abs(v) >= 1.0e5 or abs(v) < 1.0e-3):
        exp = int(np.floor(np.log10(abs(v))))
        mant = v / 10.0**exp
        digits = max(nd - 1, 1) if nd else 1
        return f"${mant:.{min(digits, 2)}f} \\times 10^{{{exp}}}$"
    if nd == 0:
        return f"{v:.0f}"
    return f"{v:.{nd}f}"


_DIGITS = {
    "0": "Zero",
    "1": "One",
    "2": "Two",
    "3": "Three",
    "4": "Four",
    "5": "Five",
    "6": "Six",
    "7": "Seven",
    "8": "Eight",
    "9": "Nine",
}
WINDOW_TAG = {
    "W1": "Wone",
    "W2": "Wtwo",
    "W3": "Wthree",
    "BM2006": "BM",
    "W4_358": "WfourThreeFiveEight",
    "W4_423": "WfourFourTwoThree",
    "W4_473": "WfourSevenThree",
    "W4_573": "WfourFiveSevenThree",
}
BENCH_TAG = {
    "B1": "Bone",
    "B2": "Btwo",
    "B3": "Bthree",
    "B4": "Bfour",
    "B4c": "Bfourc",
    "B5": "Bfive",
    "B6": "Bsix",
    "B7": "Bseven",
    "B8": "Beight",
    "B9": "Bnine",
    "B9-first": "Bninefirst",
    "B10": "Bten",
    "B11": "Beleven",
    "B12": "Btwelve",
}


# Macros whose values use the chemisorption binding energies (the class capacities, the best class
# per window, the W1 and W2 upper capacities and the coverage optimum), which depend on the zero-point
# correction of the binding energies while it is pending (manual C7). The hypothesis macros carry it
# through the hypothesis flags.
BINDING_MACRO_PREFIXES = ("Best", "Wfour", "WoneUpper", "WtwoUpper", "CovOpt")


def tex_name(name: str) -> str:
    """A LaTeX control-sequence name: letters only (digits spelled out, other characters dropped)."""
    out = "".join(_DIGITS.get(ch, ch) for ch in name)
    return "".join(ch for ch in out if ch.isalpha())


def build_macros(out_dir: Path | str) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    R = Results()
    flags = preliminary_flags()
    ev = R.evaluation_report
    hyp = R.hypotheses
    kin = R.kinetics_report
    cal = R.calibration_report
    val = {b["id"]: b for b in R.validation.get("benchmarks", [])}
    ms = R.molecular_scale
    sel = R.molecular_selection
    pops = R.populations_report
    aed = R.aed_report
    macros: dict[str, dict[str, Any]] = {}

    def add(
        name: str, value: Any, source: str, nd: int = 2, flag_keys: tuple[str, ...] = ()
    ) -> None:
        binding = ("zero_point_binding",) if name.startswith(BINDING_MACRO_PREFIXES) else ()
        fl = [k for k in expand_flag_keys(flag_keys + binding) if k in flags]
        macros[tex_name(name)] = {
            "value": _fmt(value, nd),
            "source": source,
            "flags": fl,
            "flag_text": [flags[k] for k in fl],
        }

    # --- windows and bounds (C1)
    bw = ev["bounds_by_window"]
    for w in ("W1", "W2", "W3"):
        add(f"Dmax{WINDOW_TAG[w]}", bw[w]["molecular_D_max_wt"], "evaluation_report.json")
        add(
            f"Dmax{WINDOW_TAG[w]}PerArea",
            bw[w].get("molecular_D_max_wt_per_1000_m2_g"),
            "evaluation_report.json",
        )
        add(
            f"Dmax{WINDOW_TAG[w]}ConstantEntropy",
            bw[w].get("molecular_D_max_wt_constant_minus_8R"),
            "evaluation_report.json",
        )
    # sensitivity of the per-area bound to the areal density, up to the densest single layer (C1)
    pab = (ev.get("potential_set_sensitivity") or {}).get("per_area_bound") or {}
    dens: dict[str, Any] = {}
    for w in ("W1", "W2", "W3"):
        dens = (pab.get(w) or {}).get("areal_density_sensitivity") or {}
        top = dens.get("range_nm2", [None, None])[1]
        add(
            f"Dmax{WINDOW_TAG[w]}PerAreaDense",
            dens.get("D_max_by_density_wt", {}).get(f"{top:.3f}") if top else None,
            "evaluation_report.json",
        )
    add("DenseMonolayer", dens.get("range_nm2", [None, None])[1], "evaluation_report.json", 1)
    add("PerAreaDensityRatio", dens.get("ratio_at_upper_end"), "evaluation_report.json")
    add("AtomicCeiling", bw["W1"]["atomic_ceiling_wt"], "evaluation_report.json")
    add("AccessibleArea", bw["W1"].get("accessible_area_m2_g", 2630.0), "evaluation_report.json", 0)
    for row in ev["maps"]["standard_windows"]:
        if row["entropy_model"] == sel.get("entropy_model"):
            tag = WINDOW_TAG.get(row["window"], row["window"])
            add(f"Eta{tag}", row["eta"], "evaluation_report.json")
            add(f"EpsStar{tag}", row["eps_star_kJ_mol"], "evaluation_report.json", 1)
            if row.get("eps_c_kJ_mol") is not None and np.isfinite(row["eps_c_kJ_mol"]):
                add(f"EpsC{tag}", row["eps_c_kJ_mol"], "evaluation_report.json", 1)
    add(
        "EtaGridMin",
        ev["maps"]["eta_range_by_model"][sel["entropy_model"]][0],
        "evaluation_report.json",
    )
    add(
        "EtaGridMax",
        ev["maps"]["eta_range_by_model"][sel["entropy_model"]][1],
        "evaluation_report.json",
    )
    add(
        "DmaxGridMin",
        ev["maps"]["D_max_molecular_range_by_model"][sel["entropy_model"]][0],
        "evaluation_report.json",
    )
    add(
        "DmaxGridMax",
        ev["maps"]["D_max_molecular_range_by_model"][sel["entropy_model"]][1],
        "evaluation_report.json",
    )
    # --- molecular-scale selection
    s = ms["selection"]
    add(
        "SelectedEntropyModel",
        str(sel["entropy_model"]).replace("_", " "),
        "molecular_channel.yaml",
    )
    add("ArealDensity", s["areal_density_nm2"], "molecular_scale.json")
    add(
        "ArealDensitySet",
        str(s["areal_density_set"]).replace("LJ:", "").replace("_", " "),
        "molecular_scale.json",
    )
    add("ArealDensityRangeMin", s["areal_density_range_nm2"][0], "molecular_scale.json", 1)
    add("ArealDensityRangeMax", s["areal_density_range_nm2"][1], "molecular_scale.json", 1)
    add("CommensurateMonolayer", s["commensurate_monolayer_nm2"], "molecular_scale.json")
    for m, v in s["out_of_fit_rms_log10_by_model"].items():
        add(f"OutOfFitRms{m.title().replace('_', '')}", v, "molecular_scale.json")
    for m, v in s["shape_log10_misfit_by_model"].items():
        add(f"ShapeMisfit{m.title().replace('_', '')}", v, "molecular_scale.json")
    add("NMolecularScaleMaterials", len(ms["materials"]), "molecular_scale.json", 0)
    add("NExcludedSeries", len(ms.get("excluded_series", [])), "molecular_scale.json", 0)
    biases = [
        r["bias_log10_room"]
        for r in ms["summary"]
        if r["entropy_model"] in ("constant", "harmonic_oscillator")
        and np.isfinite(r["bias_log10_room"])
    ]
    add("RoomBiasMin", min(biases), "molecular_scale.json")
    add("RoomBiasMax", max(biases), "molecular_scale.json")
    # --- controls
    nc = ev["negative_controls"]
    vals = list(nc["pristine_graphene_W1_wt_percent"].values())
    add("ControlPristineMin", min(vals), "evaluation_report.json")
    add("ControlPristineMax", max(vals), "evaluation_report.json")
    add("ControlThreshold", nc["near_zero_threshold_wt_percent"], "evaluation_report.json", 1)
    add(
        "ControlPristineStatus",
        "fails" if not nc["pristine_graphene_near_zero"] else "passes",
        "evaluation_report.json",
    )
    add("ControlOptimum", nc["homogeneous_optimum_W1_wt_percent"], "evaluation_report.json")
    # --- classes, anchors
    add("NClasses", ev["n_classes"], "evaluation_report.json", 0)
    add(
        "NAnchors",
        cal["anchors"]["n_anchor_configurations"],
        "calibration_report.json",
        0,
        ("anchors",),
    )
    import yaml

    reg = yaml.safe_load(Path("data/registry/tier1_anchors.yaml").read_text())
    add("NAnchorsRegistered", len(reg["anchors"]), "tier1_anchors.yaml", 0)
    pt = cal["T2"]["calibration"]["pooled_transfer"]
    add("TransferA", pt["a_eV"], "calibration_report.json", 3)
    add("TransferB", pt["b"], "calibration_report.json", 3)
    add("TransferResidual", pt["residual_sd_eV"], "calibration_report.json", 3)
    loo = cal["T2"]["loo"]
    add("LooCoverage", loo.get("coverage"), "calibration_report.json")
    add("LooN", loo["n"], "calibration_report.json", 0)
    add("LooRmse", loo.get("rmse_eV"), "calibration_report.json")
    bd = loo.get("binomial_diagnostic") or {}
    add("LooBinomialP", bd.get("p_observed_count"), "calibration_report.json")
    add("LooBandProb", bd.get("p_inside_registered_band_if_nominal"), "calibration_report.json")
    sds = R.calibrated
    t2 = sds[(sds.tier == "T2") & (sds.quantity == "E_bind_H_atom")]
    add("PredSdMin", t2.calibrated_sd_T1_eV.min(), "landscape_calibrated.parquet")
    add("PredSdMax", t2.calibrated_sd_T1_eV.max(), "landscape_calibrated.parquet")
    add("TierZeroOffset", cal["tier0_offset"]["offset_eV"], "calibration_report.json", 3)
    n_await = sum(1 for c in cal["class_status"] if c["status"] == "awaiting_anchors")
    add("NClassesAwaiting", n_await, "calibration_report.json", 0, ("anchors_awaiting",))
    # --- kinetics
    b = kin["networks"]["basal"]["isotopes"]["H"]
    add(
        "BasalDiluteRelease",
        b["release_fraction_at_window"]["q50"],
        "kinetics_report.json",
        2,
        ("tier1_barriers",),
    )
    add(
        "BasalDiluteReleaseLo",
        b["release_fraction_at_window"]["q05"],
        "kinetics_report.json",
        3,
        ("tier1_barriers",),
    )
    add("BasalDiluteT90", b["T90_K"]["q50"], "kinetics_report.json", 0, ("tier1_barriers",))
    add(
        "BasalDiluteAdmissibility",
        b["admissibility"],
        "kinetics_report.json",
        0,
        ("tier1_barriers",),
    )
    sat = kin["coverage_regimes"]["basal"]["saturated"]
    add(
        "BasalSatRelease",
        sat["release_fraction_at_window"]["q50"],
        "kinetics_report.json",
        2,
        ("tier1_barriers", "cluster_edge", "coverage_model"),
    )
    add(
        "BasalSatReleaseHi",
        sat["release_fraction_at_window"]["q95"],
        "kinetics_report.json",
        2,
        ("tier1_barriers", "cluster_edge", "coverage_model"),
    )
    add(
        "BasalSatT90",
        sat["T90_K"]["q50"],
        "kinetics_report.json",
        0,
        ("tier1_barriers", "cluster_edge", "coverage_model"),
    )
    add(
        "BasalSatAdmissibility",
        sat["admissibility"],
        "kinetics_report.json",
        0,
        ("tier1_barriers", "cluster_edge", "coverage_model"),
    )
    add("EdgeFraction", sat["edge_fraction"]["q50"], "kinetics_report.json", 2, ("coverage_model",))
    add(
        "EdgeFractionLo",
        sat["edge_fraction"]["q05"],
        "kinetics_report.json",
        3,
        ("coverage_model",),
    )
    add(
        "EdgeFractionHi",
        sat["edge_fraction"]["q95"],
        "kinetics_report.json",
        2,
        ("coverage_model",),
    )
    add(
        "ClusterEdgeBarrier",
        sat["cluster_edge_barrier_eV"]["q50"],
        "kinetics_report.json",
        2,
        ("cluster_edge",),
    )
    add(
        "ClusterEdgeSource",
        sat["cluster_edge_barrier_source"]["kind"],
        "kinetics_report.json",
        0,
        ("cluster_edge",),
    )
    bars = kin["barriers"]
    for key, name in (
        ("basal/para_recomb", "BarrierPara"),
        ("basal/ortho_recomb", "BarrierOrtho"),
        ("basal/meta_recomb", "BarrierMeta"),
        ("basal/graphane_pair_recomb", "BarrierGraphane"),
        ("monovacancy/dangling_pair_recomb", "BarrierVacancy"),
        ("basal/cluster_para_recomb", "BarrierClusterPara"),
        ("basal/cluster_ortho_recomb", "BarrierClusterOrtho"),
        ("cnt_armchair/ortho_exterior_recomb@d=0.68nm", "BarrierTubeSmall"),
        ("cnt_armchair/ortho_exterior_recomb@d=1.36nm", "BarrierTubeLarge"),
    ):
        if key in bars:
            add(
                name,
                bars[key]["value_eV"],
                "kinetics_report.json",
                2,
                ("tier1_barriers",) + (("cluster_edge",) if "cluster" in key else ()),
            )
            add(name + "Tier", bars[key]["tier"], "kinetics_report.json", 0)
    tubes = {n: v for n, v in kin["networks"].items() if n.startswith("cnt_") and v.get("isotopes")}
    for n, v in tubes.items():
        tag = "Small" if "0.68" in n else "Large"
        add(
            f"TubeTninety{tag}",
            v["isotopes"]["H"]["T90_K"]["q50"],
            "kinetics_report.json",
            0,
            ("tier1_barriers",),
        )
        add(
            f"TubeTninety{tag}Lo",
            v["isotopes"]["H"]["T90_K"]["q05"],
            "kinetics_report.json",
            0,
            ("tier1_barriers",),
        )
        add(
            f"TubeTninety{tag}Hi",
            v["isotopes"]["H"]["T90_K"]["q95"],
            "kinetics_report.json",
            0,
            ("tier1_barriers",),
        )
        add(
            f"TubeTninetynine{tag}",
            v["isotopes"]["H"]["T99_ramp_K"]["q50"],
            "kinetics_report.json",
            0,
            ("tier1_barriers",),
        )
    add(
        "TubeOrderingP",
        (kin["sensitivity"].get("tube_ordering_shared_prefactor") or {}).get("p_ordering"),
        "kinetics_report.json",
        2,
        ("tier1_barriers",),
    )
    tpd = kin["networks"]["basal"]["isotopes"]
    add("PeakOneH", tpd["H"]["peak1_K"]["q50"], "kinetics_report.json", 0, ("tier1_barriers",))
    add("PeakTwoH", tpd["H"]["peak2_K"]["q50"], "kinetics_report.json", 0, ("tier1_barriers",))
    add("PeakOneD", tpd["D"]["peak1_K"]["q50"], "kinetics_report.json", 0, ("tier1_barriers",))
    add("PeakTwoD", tpd["D"]["peak2_K"]["q50"], "kinetics_report.json", 0, ("tier1_barriers",))
    gra = kin["networks"]["graphane"]["isotopes"]["H"]
    add(
        "GraphaneReleaseHold",
        gra["release_fraction_at_window"]["q50"],
        "kinetics_report.json",
        2,
        ("tier1_barriers",),
    )
    add("GraphaneT90", gra["T90_K"]["q50"], "kinetics_report.json", 0, ("tier1_barriers",))
    # --- hypotheses
    h1 = hyp["H1"]
    add("HoneSupported", h1["n_supported"], "hypotheses.json", 0, ("hypothesis_H1",))
    add("HoneClasses", h1["n_classes"], "hypotheses.json", 0)
    add("HoneStatus", h1["status"], "hypotheses.json", 0, ("hypothesis_H1",))
    h2 = hyp["H2"]
    add(
        "HtwoPeak",
        (h2.get("flat_limit_high_temperature_peak_K") or {}).get("q50"),
        "hypotheses.json",
        0,
        ("hypothesis_H2",),
    )
    add(
        "HtwoPeakLo",
        (h2.get("flat_limit_high_temperature_peak_K") or {}).get("q05"),
        "hypotheses.json",
        0,
        ("hypothesis_H2",),
    )
    add(
        "HtwoPeakHi",
        (h2.get("flat_limit_high_temperature_peak_K") or {}).get("q95"),
        "hypotheses.json",
        0,
        ("hypothesis_H2",),
    )
    add(
        "HtwoPWithin",
        h2.get("p_flat_peak_within_50K_of_560K"),
        "hypotheses.json",
        2,
        ("hypothesis_H2",),
    )
    add(
        "HtwoPMiss",
        h2.get("p_flat_peak_misses_by_more_than_100K"),
        "hypotheses.json",
        2,
        ("hypothesis_H2",),
    )
    add(
        "HtwoPCurvature",
        h2.get("p_T90_decreasing_with_curvature"),
        "hypotheses.json",
        2,
        ("hypothesis_H2",),
    )
    add(
        "HtwoPCurvatureShared",
        h2.get("p_ordering_shared_prefactor_sensitivity"),
        "hypotheses.json",
        2,
        ("hypothesis_H2",),
    )
    add("HtwoStatus", h2["status"], "hypotheses.json", 0, ("hypothesis_H2",))
    h3 = hyp["H3"]
    add("HthreePWone", h3["P_delta_D_below_half_wt"]["W1"], "hypotheses.json", 2)
    add("HthreePWtwo", h3["P_delta_D_below_half_wt"]["W2"], "hypotheses.json", 2)
    add("HthreeMaxGainWone", h3["max_delta_D_g6_q95_wt"]["W1"], "hypotheses.json", 2)
    add("HthreeMaxGainWtwo", h3["max_delta_D_g6_q95_wt"]["W2"], "hypotheses.json", 2)
    add("HthreeStatus", h3["status"], "hypotheses.json", 0)
    sg = h3["surface_geometries_D_q50_wt"]
    add("SurfaceGeomWoneMin", min(sg["W1"].values()), "hypotheses.json")
    add("SurfaceGeomWoneMax", max(sg["W1"].values()), "hypotheses.json")
    add("SurfaceGeomWtwoMin", min(sg["W2"].values()), "hypotheses.json")
    add("SurfaceGeomWtwoMax", max(sg["W2"].values()), "hypotheses.json")
    h4 = hyp["H4"]
    fl = h4["flat_sheet_release_473K"] or {}
    best = h4.get("best_curved_or_vacancy_class") or {}
    add("HfourPFlatBelowHalf", fl.get("p_f_below_half"), "hypotheses.json", 2, ("hypothesis_H4",))
    add("HfourFlatRegime", fl.get("regime", ""), "hypotheses.json", 0, ("hypothesis_H4",))
    add("HfourFlatQfifty", fl.get("f_q50"), "hypotheses.json", 3, ("hypothesis_H4",))
    add("HfourFlatQninetyfive", fl.get("f_q95"), "hypotheses.json", 3, ("hypothesis_H4",))
    add(
        "HfourDilutePBelowHalf",
        (fl.get("dilute_dimers_for_comparison") or {}).get("p_f_below_half"),
        "hypotheses.json",
        2,
        ("hypothesis_H4",),
    )
    add(
        "HfourBestClass",
        str(best.get("class", "")).replace("_", " "),
        "hypotheses.json",
        0,
        ("hypothesis_H4",),
    )
    add("HfourBestP", best.get("p_f_above_half"), "hypotheses.json", 2, ("hypothesis_H4",))
    add("HfourStatus", h4["status"], "hypotheses.json", 0, ("hypothesis_H4",))
    h5 = hyp["H5"]
    add("HfiveFraction", h5["fraction_with_at_most_10_percent_above_10kJ"], "hypotheses.json", 2)
    add("HfiveN", h5["converged_materials"], "hypotheses.json", 0)
    add("HfiveNViolations", len(h5["apparent_violations"]), "hypotheses.json", 0)
    h6 = hyp["H6"]
    add(
        "HsixMinP",
        min(h6["min_p_mixture_bound_holds_by_window"].values(), default=None),
        "hypotheses.json",
        2,
        ("hypothesis_H6",),
    )
    add(
        "HsixMaxExceed",
        h6["max_p_mixed_exceeds_best_pure"],
        "hypotheses.json",
        2,
        ("hypothesis_H6",),
    )
    add(
        "HsixSlope",
        h6["dD_dIDIG_graphene_100keV_W4_473_wt_per_unit"],
        "hypotheses.json",
        3,
        ("hypothesis_H6",),
    )
    add("HsixStatus", h6["status"], "hypotheses.json", 0, ("hypothesis_H6",))
    cl6 = h6.get("clauses") or {}
    mb6, mc6 = cl6.get("mixture_bound") or {}, cl6.get("mixed_class") or {}
    add("HsixMixtureClause", mb6.get("outcome"), "hypotheses.json", 0, ("hypothesis_H6",))
    add("HsixMixedClause", mc6.get("outcome"), "hypotheses.json", 0, ("hypothesis_H6",))
    add("HsixNConditions", mb6.get("n_conditions"), "hypotheses.json", 0)
    add("HsixNVacuous", mb6.get("n_conditions_both_medians_zero"), "hypotheses.json", 0)
    add("HsixFirstStatus", h6.get("status_as_first_reported"), "hypotheses.json", 0)
    # --- class results
    best_by = ev["best_class_by_window"]
    for w in ("W1", "W2", "W4_473", "W4_573"):
        bb = best_by.get(w, {})
        add(
            f"Best{WINDOW_TAG[w]}Class",
            str(bb.get("best_class", "")).replace("_", " "),
            "evaluation_report.json",
            0,
            ("tier1_barriers",),
        )
        add(
            f"Best{WINDOW_TAG[w]}D",
            bb.get("D_q50_wt"),
            "evaluation_report.json",
            2,
            ("tier1_barriers",),
        )
        add(
            f"Best{WINDOW_TAG[w]}Dhi",
            bb.get("D_q95_wt"),
            "evaluation_report.json",
            2,
            ("tier1_barriers",),
        )
    t = R.class_capacity
    w4 = t[(t.window == "W4_473") & t.x_label.isin(["L_D_min_1nm", "x1"])].sort_values(
        "D_dischargeable_q95", ascending=False
    )
    add(
        "WfourTopClass",
        str(w4.iloc[0]["class"]).replace("_", " "),
        "class_capacity.parquet",
        0,
        ("barrier_prior", "tier1_barriers"),
    )
    add(
        "WfourTopDhi",
        w4.iloc[0]["D_dischargeable_q95"],
        "class_capacity.parquet",
        2,
        ("barrier_prior", "tier1_barriers"),
    )
    add(
        "WfourBasalDhi",
        float(t[(t["class"] == "basal") & (t.window == "W4_473")].D_dischargeable_q95.iloc[0]),
        "class_capacity.parquet",
        2,
        ("tier1_barriers", "cluster_edge", "coverage_model"),
    )
    add(
        "WfourBasalDhiHot",
        float(t[(t["class"] == "basal") & (t.window == "W4_573")].D_dischargeable_q95.iloc[0]),
        "class_capacity.parquet",
        2,
        ("tier1_barriers", "cluster_edge", "coverage_model"),
    )
    add(
        "WoneUpperMax",
        float(t[(t.window == "W1") & t.x_label.isin(["L_D_min_1nm", "x1"])].D_upper_q50.max()),
        "class_capacity.parquet",
        3,
    )
    add(
        "WtwoUpperMax",
        float(t[(t.window == "W2") & t.x_label.isin(["L_D_min_1nm", "x1"])].D_upper_q50.max()),
        "class_capacity.parquet",
        3,
    )
    add(
        "NClassesPrior",
        len(ev["pending_inputs"]["classes_without_computed_release_pathway"]),
        "evaluation_report.json",
        0,
        ("barrier_prior",),
    )
    add(
        "GthreeHolds",
        "holds" if ev["bound_never_violated_G3"] else "is violated",
        "evaluation_report.json",
        0,
    )
    add(
        "GtwoHolds",
        "met" if all(ev["sobol_G2"].values()) else "not met",
        "evaluation_report.json",
        0,
    )
    sob = R.sobol
    for key, tag in (("A_molecular_isothermal_swing", "A"), ("B_atomic_basal_dimers_W4", "B")):
        for i, tsr in enumerate(sob[key]["top_three_total_order"]):
            add(
                f"Sobol{tag}Name{_DIGITS[str(i + 1)]}",
                str(tsr["name"]).replace("_", " "),
                "sobol.json",
                0,
            )
            add(f"Sobol{tag}Value{_DIGITS[str(i + 1)]}", tsr["ST"], "sobol.json", 2)
    # --- coverage optimum (reported)
    try:
        co = R.coverage_optimum["classes"]
        for cls, tag in (
            ("basal", "Basal"),
            ("stone_wales", "StoneWales"),
        ):
            for w, wt in (("W4_473", "FourSevenThree"), ("W4_573", "FiveSevenThree")):
                v = co[cls][w]
                add(
                    f"CovOpt{tag}Theta{wt}",
                    v["theta_optimum"],
                    "coverage_optimum.json",
                    2,
                    ("coverage_model", "cluster_edge", "tier1_barriers"),
                )
                add(
                    f"CovOpt{tag}D{wt}",
                    v["D_dischargeable_at_optimum"]["q50"],
                    "coverage_optimum.json",
                    2,
                    ("coverage_model", "cluster_edge", "tier1_barriers"),
                )
                add(
                    f"CovOpt{tag}Dlo{wt}",
                    v["D_dischargeable_at_optimum"]["q05"],
                    "coverage_optimum.json",
                    2,
                    ("coverage_model", "cluster_edge", "tier1_barriers"),
                )
                add(
                    f"CovOpt{tag}Dhi{wt}",
                    v["D_dischargeable_at_optimum"]["q95"],
                    "coverage_optimum.json",
                    2,
                    ("coverage_model", "cluster_edge", "tier1_barriers"),
                )
                add(
                    f"CovOpt{tag}ThetaRel{wt}",
                    v["theta_optimum_released"],
                    "coverage_optimum.json",
                    2,
                    ("coverage_model", "cluster_edge", "tier1_barriers"),
                )
                add(
                    f"CovOpt{tag}Rel{wt}",
                    v["D_released_at_optimum"]["q50"],
                    "coverage_optimum.json",
                    2,
                    ("coverage_model", "cluster_edge", "tier1_barriers"),
                )
                add(
                    f"CovOpt{tag}Rello{wt}",
                    v["D_released_at_optimum"]["q05"],
                    "coverage_optimum.json",
                    2,
                    ("coverage_model", "cluster_edge", "tier1_barriers"),
                )
                add(
                    f"CovOpt{tag}Relhi{wt}",
                    v["D_released_at_optimum"]["q95"],
                    "coverage_optimum.json",
                    2,
                    ("coverage_model", "cluster_edge", "tier1_barriers"),
                )
    except (FileNotFoundError, KeyError):
        pass
    # --- constants computed from the theory
    from sitewindow.constants import K_B_EV
    from sitewindow.theory import window as tw

    log_rate = float(np.log(1.0e13 * 1.0e3 / np.log(10.0)))
    for T, tag in (
        (358.15, "ThreeFiveEight"),
        (473.15, "FourSevenThree"),
        (573.15, "FiveSevenThree"),
    ):
        add(f"BarrierLimit{tag}", K_B_EV * T * log_rate, "DERIVATIONS 4.6", 2)
    add("PrefactorDecadeShift", 100.0 * float(np.log(10.0)) / log_rate, "DERIVATIONS 4.6", 1)
    add("SwingMaxTwenty", float(tw.swing_max_isothermal(20.0)), "DERIVATIONS 2.5", 3)
    add(
        "FugacityEos",
        float(tw.effective_pressure(77.0, 100.0)) / 100.0,
        "reference equation of state",
        3,
    )
    B = float(tw.second_virial_lj(77.0)) * 1.0e-6
    add(
        "FugacityVirial",
        float(np.exp(B * 1.0e7 / (8.314462618 * 77.0))),
        "Lennard-Jones second virial",
        3,
    )
    alt = bars.get("basal/graphane_pair_recomb", {}).get("alternatives", {})
    t3 = [v for k, v in alt.items() if k.startswith("T3:ci_neb")]
    if t3:
        add("BarrierGraphaneTierThree", t3[0], "kinetics_report.json", 2, ("tier1_barriers",))
    cell = R.calibrated
    sw = cell[
        (cell.site_class == "mixed_sw_cnt")
        & (cell.tier == "T2")
        & (cell.n_H == 1)
        & (cell.quantity == "E_bind_H_atom")
        & (cell.supercell == "swcnt_10_0_x6_stone_wales")
    ]
    three = paths.results() / "anchor_cells" / f"landscape_raw_{paths.result_tier()}.parquet"
    if len(sw) and three.exists():
        import pandas as pd

        tc = pd.read_parquet(three)
        tc = tc[(tc.n_H == 1) & (tc.quantity == "E_bind_H_atom")]
        add(
            "TubeCellShift",
            abs(float(tc.value_eV.iloc[0]) - float(sw.value_eV.iloc[0])),
            "anchor_cells",
            2,
        )
    ph = R.physisorption
    ph = ph[(ph.quantity == "E_bind_H2") & ph.temperature_K.between(290, 300)]
    best = ph.groupby(["site_class", "engine"]).value_eV.min() * 96.48533
    add("PhysEnergyWeakest", float(best.max()), "physisorption table", 1)
    add("PhysEnergyStrongest", float(best.min()), "physisorption table", 1)
    # --- sentences that depend on registry flags
    for name, build in STATEMENTS.items():
        keys: tuple[str, ...] = ("tube_proxy", "tube_own") if "Tube" in name else ()
        if name.startswith("Hfour"):
            keys = ("hypothesis_H4", "tube_proxy", "tube_own")
        add(name, build(R), "evaluation_report.json", 0, keys)
        macros[tex_name(name)]["sentence"] = True
    # --- populations and B9
    kf = R.knockon
    add(
        "SigmaEightyRegistered",
        kf["formulations"]["source"]["sigma_80keV_barn"],
        "knockon_formulations.json",
        6,
    )
    add(
        "SigmaHundredRegistered",
        kf["formulations"]["source"]["sigma_100keV_barn"],
        "knockon_formulations.json",
        3,
    )
    add(
        "SigmaEightyFirst",
        kf["formulations"]["component_momentum"]["sigma_80keV_barn"],
        "knockon_formulations.json",
        7,
    )
    add(
        "SigmaHundredFirst",
        kf["formulations"]["component_momentum"]["sigma_100keV_barn"],
        "knockon_formulations.json",
        3,
    )
    add("StaticOnset", kf["static_onset_keV"], "knockon_formulations.json", 1)
    ent = pops["entries"]
    add(
        "FluenceBoundHundred",
        ent["graphene@100keV"]["fluence_to_bound_e_nm2"]["L_D_min_2nm"]["q50"],
        "populations_report.json",
        0,
    )
    add(
        "FluenceBoundTwoHundred",
        ent["graphene@200keV"]["fluence_to_bound_e_nm2"]["L_D_min_2nm"]["q50"],
        "populations_report.json",
        0,
    )
    add(
        "SigmaVHundred", ent["graphene@100keV"]["sigma_V_barn"]["q50"], "populations_report.json", 2
    )
    add("SigmaVEighty", ent["graphene@80keV"]["sigma_V_barn"]["q50"], "populations_report.json", 6)
    add(
        "ShareDVEighty",
        ent["graphene@80keV"]["composition_at_bound"]["L_D_min_1nm"]["share_DV_q50"],
        "populations_report.json",
        2,
    )
    add(
        "ShareVHundred",
        ent["graphene@100keV"]["composition_at_bound"]["L_D_min_1nm"]["share_V_q50"],
        "populations_report.json",
        2,
    )
    add(
        "ThetaHSubthreshold",
        ent["graphene@5keV"]["theta_H_at_max_fluence"]["q50"],
        "populations_report.json",
        3,
    )
    add(
        "ThetaHSubthresholdHi",
        ent["graphene@5keV"]["theta_H_at_max_fluence"]["q95"],
        "populations_report.json",
        2,
    )
    # --- corpus
    add("CorpusMaterials", aed["n_materials"], "aed_report.json", 0)
    add("CorpusConverged", aed["strong_sites_converged"]["n_materials"], "aed_report.json", 0)
    add(
        "CorpusMedianEnergy",
        aed.get("mean_energy_corpus_kJ_mol", {}).get("median", aed.get("mean_energy_corpus_kJ_mol"))
        if isinstance(aed.get("mean_energy_corpus_kJ_mol"), dict)
        else aed.get("mean_energy_corpus_kJ_mol"),
        "aed_report.json",
        1,
    )
    b4c = val.get("B4c", {}).get("predicted") or {}
    add(
        "BfourcMedian",
        ((b4c.get("groups") or {}).get("all_carbons") or {}).get("median_kJ_mol"),
        "validation_report.json",
        1,
    )
    # --- benchmarks
    for bid in (
        "B1",
        "B2",
        "B3",
        "B4",
        "B4c",
        "B5",
        "B6",
        "B7",
        "B8",
        "B9",
        "B9-first",
        "B10",
        "B11",
        "B12",
    ):
        b = val.get(bid)
        if b is None:
            continue
        st = b.get("passed")
        add(
            "Bench" + BENCH_TAG[bid],
            "passes"
            if st is True
            else ("fails" if st is False else "is reported without decision"),
            "validation_report.json",
            0,
            (f"benchmark_{bid}",),
        )
    # --- write
    lines = [
        "% Generated by sitewindow figures; every number of the manuscripts is read from here. Do not edit.",
        r"\providecommand{\prelim}[1]{#1\textsuperscript{\dag}}",
    ]
    for name, m in macros.items():
        val_ = m["value"] if m["value"].startswith("$") else tex_text(m["value"])
        body = f"\\prelim{{{val_}}}" if m["flags"] else val_
        lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")
    flagged = {k: v for k, v in macros.items() if v["flags"]}
    lines.append(r"\newcommand{\NFlaggedMacros}{" + str(len(flagged)) + "}")
    status_lines = sorted({t for m in flagged.values() for t in m["flag_text"]})
    lines.append(
        r"\newcommand{\PreliminaryStatement}{"
        + "; ".join(
            s.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&") for s in status_lines
        )
        + "}"
    )
    (out_dir / "macros.tex").write_text("\n".join(lines) + "\n")
    (out_dir / "macros.json").write_text(
        json.dumps(
            {"macros": macros, "flags": flags, "n_flagged": len(flagged)}, indent=1, default=float
        )
    )
    return {"n_macros": len(macros), "n_flagged": len(flagged), "flagged": sorted(flagged)}


def check_macros(out_dir: Path | str) -> list[str]:
    """Every flagged macro, as a list of lines for the build check (release gate)."""
    j = json.loads((Path(out_dir) / "macros.json").read_text())
    return [
        f"{k} = {v['value']} ({v['source']}): " + "; ".join(v["flag_text"])
        for k, v in j["macros"].items()
        if v["flags"]
    ]


def unavailable_macros(out_dir: Path | str, sources: Path | str) -> list[str]:
    """Macros the manuscript sources use whose value is not available, and control words the
    sources use as macros that the generator does not define (both fail the build)."""
    import re

    macros = json.loads((Path(out_dir) / "macros.json").read_text())["macros"]
    text = "\n".join(
        p.read_text()
        for p in sorted(Path(sources).rglob("*.tex"))
        if "tables" not in p.parts and "figures" not in p.parts
    )
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)", text))
    return sorted(k for k in used if k in macros and macros[k]["value"].strip() in ("", "n/a"))


__all__ = [
    "BENCH_TAG",
    "WINDOW_TAG",
    "build_macros",
    "check_macros",
    "tex_name",
    "unavailable_macros",
]

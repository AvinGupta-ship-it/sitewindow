"""The C7 workflow: window maps (E3), class-resolved capacity versus defect density with its Pareto frontiers (E4), the
heterogeneity threshold (E5), the population-resolved capacity and mixture bound (E7), the
counterfactual and regime analysis with the negative controls (E9), Sobol sensitivity, and the
hypothesis statements H1 to H6, written under ``data/processed/full/evaluation``.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from sitewindow import __version__, paths
from sitewindow.constants import GRAPHENE_SSA_M2_G, M_C_AMU, M_H_AMU
from sitewindow.evaluate.capacity import (
    EvalSettings,
    ReleaseSampler,
    evaluate_classes,
    load_windows,
)
from sitewindow.evaluate.counterfactual import (
    barrier_counterfactual,
    molecular_counterfactuals,
    negative_controls,
    regime_diagram,
)
from sitewindow.evaluate.coverage_map import coverage_map, write_coverage_map
from sitewindow.evaluate.heterogeneity import heterogeneity_analysis
from sitewindow.evaluate.hypotheses import hypotheses
from sitewindow.evaluate.irradiation import mixed_class_test, mixture_capacity_draws
from sitewindow.evaluate.maps import run_maps
from sitewindow.evaluate.pareto import write_pareto
from sitewindow.evaluate.potential_sets import potential_set_sensitivity
from sitewindow.evaluate.sites import chemisorption_landscapes
from sitewindow.evaluate.sobol import run_sobol
from sitewindow.evaluate.zero_point import zero_point_binding_bound
from sitewindow.theory.deliverable import bound_wt_percent
from sitewindow.theory.entropy import ConstantEntropy
from sitewindow.theory.selection import load_selection, model_set_selected_first, selected_entropy

log = logging.getLogger(__name__)
POPULATIONS_DRAWS = paths.results() / "populations_draws.parquet"


def run_evaluation(
    out_dir: Path | str = paths.results() / "evaluation",
    settings: EvalSettings | None = None,
    maps_grid: tuple[int, int] = (60, 60),
    sobol_powers: tuple[int, ...] = (10, 12, 14),
    populations_draws: Path | str = POPULATIONS_DRAWS,
    skip_sobol: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    settings = settings or EvalSettings()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = load_windows()
    log.info("E3 window maps")
    maps = run_maps(out_dir, *maps_grid, models=model_set_selected_first())
    log.info("E4 class capacities")
    landscapes = chemisorption_landscapes()
    sampler = ReleaseSampler(landscapes, settings)
    table, at_bounds = evaluate_classes(landscapes, windows, settings, sampler)
    table.to_parquet(out_dir / "class_capacity.parquet", index=False)
    log.info("bound on the pending zero-point correction of the binding energies (H1)")
    zp_bound = zero_point_binding_bound(landscapes, windows, settings, sampler)
    (out_dir / "zero_point_binding_bound.json").write_text(
        json.dumps(zp_bound, indent=1, default=float)
    )
    pareto = write_pareto(table, out_dir)
    log.info("W4 capacity versus charging coverage")
    cov_table, cov_opt = coverage_map(landscapes, windows, settings, sampler)
    write_coverage_map(cov_table, cov_opt, out_dir)
    log.info("E5 heterogeneity")
    het = heterogeneity_analysis(windows, n_samples=settings.n_samples, seed=settings.seed)
    het["table"].to_parquet(out_dir / "heterogeneity.parquet", index=False)
    het["thresholds"].to_parquet(out_dir / "heterogeneity_thresholds.parquet", index=False)
    log.info("E7 populations and the mixture bound")
    pops = (
        pd.read_parquet(populations_draws) if Path(populations_draws).exists() else pd.DataFrame()
    )
    mix = (
        mixture_capacity_draws(pops, at_bounds, landscapes, windows)
        if len(pops)
        else pd.DataFrame()
    )
    if len(mix):
        mix.to_parquet(out_dir / "population_capacity.parquet", index=False)
    mixed_tests = mixed_class_test(at_bounds, landscapes, windows)
    log.info("E9 counterfactuals, controls and the regime diagram")
    w4 = next(w for w in windows if w.name == "W4_473")
    cf_barriers = pd.DataFrame(
        barrier_counterfactual(
            landscapes,
            sampler,
            w4,
            {k: v.as_dict() for k, v in sampler.estimates.items()},
            n=settings.n_samples,
        )
    )
    cf_barriers.to_parquet(out_dir / "counterfactual_barriers.parquet", index=False)
    cf_mol = pd.DataFrame(molecular_counterfactuals())
    cf_mol.to_parquet(out_dir / "counterfactual_molecular.parquet", index=False)
    controls = negative_controls()
    log.info("potential sets: the molecular channel under each set alone (sensitivity analysis)")
    sens = potential_set_sensitivity(
        windows, cf_mol, controls, n_samples=settings.n_samples, seed=settings.seed, het=het
    )
    (out_dir / "potential_set_sensitivity.json").write_text(
        json.dumps(sens, indent=1, default=float)
    )
    regime = regime_diagram(T_r=w4.T_r, tau=w4.tau_r, eta=w4.eta_r)
    regime.to_parquet(out_dir / "regime_diagram.parquet", index=False)
    sob = None if skip_sobol else run_sobol(settings.seed, sobol_powers)
    if sob is not None:
        (out_dir / "sobol.json").write_text(json.dumps(sob, indent=1, default=float))
    log.info("hypotheses")
    hyp = hypotheses(
        table, landscapes, het, mix, mixed_tests, sampler=sampler, zero_point_bound=zp_bound
    )
    hyp["H3"]["sensitivity_by_potential_set"] = {k: v["H3"] for k, v in sens["by_set"].items()}
    hyp["H3"]["tier1_cross_check"] = {
        k: {"n_within_sigma": v["n_within_sigma"], "n_anchors": v["n_anchors"]}
        for k, v in sens["tier1_cross_check"]["by_set"].items()
    }
    (out_dir / "hypotheses.json").write_text(json.dumps(hyp, indent=1, default=float))
    # Bound check over every computed value (acceptance G3) and the best class per window.
    bound_atomic = 100.0 * M_H_AMU / (M_C_AMU + M_H_AMU)
    bounds = {
        w.name: {
            "atomic_ceiling_wt": bound_atomic,
            "molecular_D_max_wt": bound_wt_percent(w, "molecular", selected_entropy())[
                "D_max_wt_percent"
            ]
            if w.charging_mode == "H2_gas"
            else None,
            "molecular_D_max_wt_constant_minus_8R": bound_wt_percent(
                w, "molecular", ConstantEntropy()
            )["D_max_wt_percent"]
            if w.charging_mode == "H2_gas"
            else None,
            "molecular_D_max_wt_per_1000_m2_g": bound_wt_percent(
                w, "molecular", selected_entropy(), ssa_m2_g=1000.0
            )["D_max_wt_percent"]
            if w.charging_mode == "H2_gas"
            else None,
            "accessible_area_m2_g": GRAPHENE_SSA_M2_G,
        }
        for w in windows
    }
    best = {}
    for w in windows:
        rows = table[(table["window"] == w.name) & (table["x_label"].isin(["L_D_min_1nm", "x1"]))]
        col = "D_dischargeable_q50" if w.charging_mode == "atomic_H_source" else "D_q50"
        if rows.empty:
            continue
        r = rows.sort_values(col, ascending=False).iloc[0]
        ru = rows.sort_values("D_upper_q50", ascending=False).iloc[0]
        best[w.name] = {
            "best_class": r["class"],
            "D_q50_wt": float(r[col]),
            "D_q95_wt": float(r[col.replace("q50", "q95")]),
            "limiting_mechanism": r["limiting_mechanism"],
            "pending_tier1": bool(r["pending_tier1"]),
            "barrier_flags": r["barrier_flags"],
            "best_class_upper_bound": ru["class"],
            "D_upper_q50_wt": float(ru["D_upper_q50"]),
        }
    mix_ok = (
        bool((mix["D_mixture_q95"].dropna() <= bound_atomic * (1 + 1e-9)).all())
        if len(mix)
        else True
    )
    g3 = bool(
        (table["D_q95"] <= bound_atomic * (1 + 1e-9)).all()
        and (table["D_upper_q95"] <= bound_atomic * (1 + 1e-9)).all()
        and mix_ok
    )
    report = {
        "package_version": __version__,
        "settings": asdict(settings),
        "windows": [w.name for w in windows],
        "molecular_channel_selection": load_selection(),
        "n_classes": len(landscapes),
        "classes": {k: v.as_dict() for k, v in landscapes.items()},
        "tube_saturation": {
            k: v.saturation.as_dict() for k, v in landscapes.items() if v.saturation is not None
        },
        "maps": maps,
        "bounds_by_window": bounds,
        "best_class_by_window": best,
        "coverage_optimum": {
            c: {
                w: {
                    k: v[k]
                    for k in (
                        "theta_optimum",
                        "D_dischargeable_at_optimum",
                        "theta_optimum_released",
                        "D_released_at_optimum",
                        "gain_over_saturation_q50",
                    )
                }
                for w, v in d.items()
            }
            for c, d in cov_opt.items()
            if c
            in ("basal", "cnt_armchair_d1.36", "cnt_zigzag_d0.78", "monovacancy", "stone_wales")
        },
        "pareto_frontier_points": {
            k: int(v) for k, v in pareto[pareto["frontier"]].groupby("kind").size().items()
        }
        if len(pareto)
        else {},
        "heterogeneity": {
            "H3": het["H3"],
            "x_amorph": het["x_amorph"],
            "basal_sites_per_C": het["basal_sites_per_C"],
        },
        "mixture_bound": {
            "n_conditions": int(len(mix)),
            "min_p_holds": float(mix["p_mixture_bound_holds"].min()) if len(mix) else None,
            "mixed_class_tests": mixed_tests,
        },
        "negative_controls": controls,
        "potential_set_sensitivity": {
            "label": sens["label"],
            "registered_treatment": sens["registered_treatment"],
            "tier1_cross_check": sens["tier1_cross_check"]["by_set"],
            "H3_by_set": {k: v["H3"]["status"] for k, v in sens["by_set"].items()},
            "per_area_bound": sens["per_area_bound"],
        },
        "sobol_G2": None
        if sob is None
        else {k: v["G2_top_three_ci_width_below_0.1"] for k, v in sob.items()},
        "bound_never_violated_G3": g3,
        "hypotheses": hyp["summary"],
        "zero_point_binding_bound": {
            k: zp_bound.get(k)
            for k in ("status", "bound_eV", "grid_eV", "windows", "unchanged", "changed")
        },
        "pending_inputs": {
            "anchors": sorted(
                {k for k, v in landscapes.items() if v.anchor_status == "awaiting_anchors"}
            ),
            "tier1_barrier_scans": sorted({k for k, v in landscapes.items() if v.pending_tier1}),
            "classes_without_computed_release_pathway": sorted(
                {k for k, v in landscapes.items() if "barrier_prior_no_pathway" in v.barrier_flags}
            ),
            "zero_point_binding_energies": sorted(
                {k for k, v in landscapes.items() if v.zero_point_status == "pending"}
            ),
            "zero_point_barriers": sorted(
                {
                    k
                    for k, v in landscapes.items()
                    if v.network is not None and v.barrier_zero_point_status == "pending"
                }
            ),
            "tubes_on_sheet_proxy": sorted(k for k, v in landscapes.items() if v.on_sheet_proxy),
        },
        "wall_s": time.perf_counter() - t0,
    }
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


__all__ = ["run_evaluation"]

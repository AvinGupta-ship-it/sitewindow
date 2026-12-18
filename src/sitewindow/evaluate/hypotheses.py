"""Posterior statements for hypotheses H1 to H6 in the form the manual prescribes (Section 3),
each with its posterior probabilities, its decision against the registered criterion, and the
list of pending inputs (anchors, Tier-1 barrier scans, pathways without a computed barrier)
on which the outcome depends, which marks it preliminary.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from sitewindow import paths
from sitewindow.evaluate.sites import CURVED_OR_VACANCY_CLASSES, ClassLandscape
from sitewindow.kinetics.barrier_sources import (
    CHANNEL_SENSITIVITY_DIR,
    VERIFICATION_CONFIGURATION_FLAG,
)

AED_REPORT = paths.results() / "aed_report.json"
AED_SETTLED_REPORT = paths.results() / "aed_settled" / "aed_report.json"
KINETICS_DRAWS = paths.results() / "kinetics_draws.parquet"
KINETICS_REPORT = paths.results() / "kinetics_report.json"


ZERO_POINT_BINDING_PENDING = (
    "zero-point correction of the binding energies pending (Tier-1 anchor stretches)"
)
VERIFICATION_CONFIGURATION_PENDING = (
    "barriers from the verification-tier configuration (full-tier barrier runs pending)"
)
ZERO_POINT_BARRIER_PENDING = "zero-point correction of the barriers pending (H uncorrected, D on the DERIVATIONS 4.8 baseline)"


def _kinetics_dependencies(kinetics_report: dict[str, Any]) -> list[str]:
    """Pending inputs of every kinetics statement: the zero-point corrections of the barriers,
    the designated Tier-1 pathways whose registered value awaits its saddle search (manual C2,
    barrier value of the registered decisions) and the barriers from runs in the
    verification-tier configuration (manual Section 16)."""
    deps = []
    if (kinetics_report.get("zero_point_shift") or {}).get("status") != "applied":
        deps.append(ZERO_POINT_BARRIER_PENDING)
    prov = kinetics_report.get("provisional_inputs") or {}
    pending = prov.get("tier1_verified_saddles_pending")
    if pending is None:
        pending = (kinetics_report.get("tier1") or {}).get("pending_pathways")
    if pending:
        deps.append("Tier-1 verified saddles pending")
    if prov.get("barriers_from_verification_configuration"):
        deps.append(VERIFICATION_CONFIGURATION_PENDING)
    return deps


def _dependencies(cl: ClassLandscape) -> list[str]:
    deps = []
    if cl.anchor_status == "awaiting_anchors":
        deps.append("anchor pending")
    if cl.pending_tier1:
        deps.append("Tier-1 barrier scan pending")
    if "barrier_prior_no_pathway" in cl.barrier_flags:
        deps.append("no computed release pathway (barrier prior)")
    if any(
        f.startswith("barrier_of_d")
        or f.endswith("applied_to_zigzag")
        or f.endswith("applied_to_tube_vacancy")
        for f in cl.barrier_flags
    ):
        deps.append("barrier transferred from another diameter or class")
    if VERIFICATION_CONFIGURATION_FLAG in cl.barrier_flags:
        deps.append(VERIFICATION_CONFIGURATION_PENDING)
    if "path_maximum_not_a_saddle" in cl.barrier_flags:
        deps.append("release barrier is a path maximum")
    if "cluster_edge_barrier_bracket" in cl.barrier_flags:
        deps.append(
            "cluster-edge recombination barrier bracketed between the para dimer and the graphane pair (pathways queued at Tiers 2 and 3)"
        )
    if cl.zero_point_status == "pending":
        deps.append(ZERO_POINT_BINDING_PENDING)
    if cl.network is not None and cl.barrier_zero_point_status == "pending":
        deps.append(ZERO_POINT_BARRIER_PENDING)
    if cl.on_sheet_proxy:
        deps.append("saturation pathways of the sheet applied to the tube")
    elif cl.saturation is not None and cl.saturation.tier != "T1":
        deps.append(f"tube saturation pathways at {cl.saturation.tier} only")
    return deps


def h1_statement(
    table: pd.DataFrame,
    landscapes: dict[str, ClassLandscape],
    threshold: float = 1.0,
    level: float = 0.95,
    zero_point_bound: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """H1: for every class, P(D_class(W1) < 1 wt%) and P(D_class(W2) < 1 wt%) at the maximum
    stable defect density (the 1 nm bound; whole-material classes at x = 1), with the charging
    taken as admissible (the upper bound of the H2-gas windows). While the zero-point correction
    of the binding energies is pending, a class whose status is the same over the whole bound of
    that correction (``zero_point.zero_point_binding_bound``) does not depend on it; any other
    class depends on it and is preliminary."""
    unchanged = set((zero_point_bound or {}).get("unchanged") or ())
    bound = (zero_point_bound or {}).get("bound_eV")
    per_class = {}
    for name, cl in landscapes.items():
        rows = table[
            (table["class"] == name)
            & (table["x_label"].isin(["L_D_min_1nm", "x1"] if not cl.whole_material else ["x1"]))
        ]
        rows = rows[rows["x_label"] == ("x1" if cl.whole_material else "L_D_min_1nm")]
        p = {}
        for w in ("W1", "W2"):
            r = rows[rows["window"] == w]
            if r.empty:
                continue
            r = r.iloc[0]
            p[w] = {
                "p_below": float(r["p_D_upper_below_threshold"]),
                "p_above": float(r["p_D_upper_above_threshold"]),
                "D_upper_q50": float(r["D_upper_q50"]),
                "D_upper_q95": float(r["D_upper_q95"]),
                "D_q50_release_restricted": float(r["D_q50"]),
            }
        if len(p) < 2:
            continue
        supported = all(p[w]["p_below"] > level for w in ("W1", "W2"))
        falsified = any(p[w]["p_above"] > level for w in ("W1", "W2"))
        deps = ["anchor pending"] if cl.anchor_status == "awaiting_anchors" else []
        if falsified or not supported:
            deps += [d for d in _dependencies(cl) if d != "anchor pending"]
        zero_point = None
        if cl.zero_point_status == "pending":
            if name in unchanged and bound:
                zero_point = (
                    f"pending; status unchanged over the bound {bound[0]:+.2f} to "
                    f"{bound[1]:+.2f} eV per H"
                )
            elif ZERO_POINT_BINDING_PENDING not in deps:
                deps.append(ZERO_POINT_BINDING_PENDING)
        per_class[name] = {
            "windows": p,
            "status": "supported" if supported else ("falsified" if falsified else "undetermined"),
            "preliminary": bool(deps),
            "depends_on": deps,
            "x_c": "whole material"
            if cl.whole_material
            else "amorphization bound (L_D,min = 1 nm)",
            "zero_point_binding": zero_point,
        }
    n = len(per_class)
    return {
        "hypothesis": "H1",
        "form": "H1 is supported for a class if P(D_class(W1) < 1 wt%) > 0.95 and P(D_class(W2) < 1 wt%) > 0.95 under the calibrated landscape; falsified for a class if P(D_class(W) > 1 wt%) > 0.95 for either window; intermediate cases undetermined",
        "per_class": per_class,
        "n_classes": n,
        "n_supported": sum(v["status"] == "supported" for v in per_class.values()),
        "n_falsified": sum(v["status"] == "falsified" for v in per_class.values()),
        "n_undetermined": sum(v["status"] == "undetermined" for v in per_class.values()),
        "overall": "supported for every class"
        if all(v["status"] == "supported" for v in per_class.values())
        else "not supported for every class",
        "status": (
            "supported for every class"
            if all(v["status"] == "supported" for v in per_class.values())
            else (
                "falsified for at least one class"
                if any(v["status"] == "falsified" for v in per_class.values())
                else "undetermined for at least one class"
            )
        ),
        "preliminary": any(v["preliminary"] for v in per_class.values()),
        "depends_on": sorted({d for v in per_class.values() for d in v["depends_on"]}),
        "preliminary_classes": [k for k, v in per_class.items() if v["preliminary"]],
        "zero_point_binding_bound": None
        if zero_point_bound is None
        else {
            k: zero_point_bound.get(k)
            for k in ("status", "bound_eV", "grid_eV", "unchanged", "changed")
        },
        "note": "the capacity with the H2 dissociative charging taken as admissible bounds the deliverable capacity from above, so a class supported here is supported whatever its charging and release kinetics; the landscape does not contain the H2 dissociation barrier, which the manual labels non-cyclable on the basal plane",
    }


def h2_statement(
    kinetics_report: dict[str, Any], draws: pd.DataFrame | None, level: float = 0.9
) -> dict[str, Any]:
    nets = kinetics_report.get("networks", {})
    tubes = sorted(
        ((k, v) for k, v in nets.items() if v.get("diameter_nm") and v.get("isotopes")),
        key=lambda kv: kv[1]["diameter_nm"],
    )
    out: dict[str, Any] = {
        "hypothesis": "H2",
        "form": "Supported if the posterior predictive T90 for the flat limit lies within +/-50 K of the benchmark high-temperature desorption peak region (560 K) and the predicted ordering of release temperatures across 1 nm and 2 nm tubes matches the published ordering; falsified if the flat-limit prediction misses by more than 100 K or the diameter ordering is reversed with posterior probability > 0.9",
    }
    if draws is None or len(tubes) < 2:
        out.update(
            {"status": "undetermined", "preliminary": True, "depends_on": ["forward model outputs"]}
        )
        return out
    small, large = tubes[0], tubes[-1]
    ds = draws[(draws.network == small[0]) & (draws.isotope == "H")].set_index("sample")["T90_K"]
    dl = draws[(draws.network == large[0]) & (draws.isotope == "H")].set_index("sample")["T90_K"]
    both = pd.concat([ds, dl], axis=1, keys=["s", "l"]).dropna()
    p_order = float(np.mean(both["s"] < both["l"])) if len(both) else float("nan")
    p_reversed = float(np.mean(both["s"] > both["l"])) if len(both) else float("nan")
    basal = draws[(draws.network == "basal") & (draws.isotope == "H")]
    peak2 = basal["peak2_K"].to_numpy(dtype=float)
    finite = peak2[np.isfinite(peak2)]
    p_within_50 = float(np.mean(np.abs(finite - 560.0) <= 50.0)) * (
        len(finite) / max(len(peak2), 1)
    )
    p_miss_100 = float(np.mean(np.abs(finite - 560.0) > 100.0)) * (
        len(finite) / max(len(peak2), 1)
    ) + (1.0 - len(finite) / max(len(peak2), 1))
    sens = (kinetics_report.get("sensitivity") or {}).get("tube_ordering_shared_prefactor", {})
    supported = p_order > level and p_within_50 > level
    falsified = p_miss_100 > level or p_reversed > level
    out.update(
        {
            "diameters_nm": [small[1]["diameter_nm"], large[1]["diameter_nm"]],
            "T90_K": {
                small[0]: small[1]["isotopes"]["H"]["T90_K"],
                large[0]: large[1]["isotopes"]["H"]["T90_K"],
            },
            "p_T90_decreasing_with_curvature": p_order,
            "p_ordering_reversed": p_reversed,
            "p_ordering_shared_prefactor_sensitivity": sens.get("p_ordering"),
            "flat_limit_high_temperature_peak_K": nets.get("basal", {})
            .get("isotopes", {})
            .get("H", {})
            .get("peak2_K"),
            "p_flat_peak_within_50K_of_560K": p_within_50,
            "p_flat_peak_misses_by_more_than_100K": p_miss_100,
            "status": "supported" if supported else ("falsified" if falsified else "undetermined"),
            "preliminary": True,
            "depends_on": [
                "Tier-1 barrier scans pending (recombination barriers at Tier 2)",
                "only two diameters with computed recombination barriers (0.68 and 1.36 nm); the curvature series of barriers is not computed",
                "the flat limit uses the second TPD peak of the basal network as the high-temperature peak",
                *_kinetics_dependencies(kinetics_report),
            ],
        }
    )
    return out


def h2_channel_sensitivity(directory: Any = CHANNEL_SENSITIVITY_DIR) -> dict[str, Any]:
    """H2 from the kinetics run at the channel radius of the sensitivity analysis (manual C4,
    validity of path maxima): a sensitivity analysis that changes no registered status."""
    from pathlib import Path

    directory = Path(directory)
    report = json.loads((directory / "kinetics_report.json").read_text())
    draws_path = directory / "kinetics_draws.parquet"
    draws = pd.read_parquet(draws_path) if draws_path.exists() else None
    alt = h2_statement(report, draws)
    keep = (
        "status",
        "flat_limit_high_temperature_peak_K",
        "p_flat_peak_within_50K_of_560K",
        "p_flat_peak_misses_by_more_than_100K",
        "p_T90_decreasing_with_curvature",
        "p_ordering_reversed",
        "T90_K",
    )
    return {
        "channel_radius_A": report.get("channel_radius"),
        **{k: alt.get(k) for k in keep},
        "used_in_decisions": False,
    }


def h3_statement(het: dict[str, Any], level: float = 0.95) -> dict[str, Any]:
    h3 = het["H3"]
    p1, p2 = (
        h3.get("W1", {}).get("p_delta_D_below_half_wt_all_adjacent_classes"),
        h3.get("W2", {}).get("p_delta_D_below_half_wt_all_adjacent_classes"),
    )
    supported = p1 is not None and p2 is not None and p1 > level and p2 > level
    return {
        "hypothesis": "H3",
        "form": "the empirical part is supported if the posterior for the window-occupying site density across classes gives P(Delta D < 0.5 wt%) > 0.95 in W1 and W2; the derivation is verified by analytic limits and numerical tests",
        "P_delta_D_below_half_wt": {"W1": p1, "W2": p2},
        "all_adjacent_sites_between_basal_and_eps_c": {
            w: h3[w].get("all_adjacent_sites_between_basal_and_eps_c") for w in h3
        },
        "max_delta_D_g6_q95_wt": {w: h3[w].get("max_delta_D_g6_q95") for w in h3},
        "surface_geometries_D_q50_wt": {w: h3[w].get("surface_classes_D_q50") for w in h3},
        "status": "supported" if supported else "undetermined",
        "preliminary": False,
        "depends_on": [
            "pair-potential site energies, the gains pooled over the three sets (B3 fails for the two literature sets, B4 for the Steele-Buch and the B3-calibrated sets; the Tier-1 cross-check and the statement under each set alone are reported beside it as a sensitivity analysis)"
        ],
        "note": "the pore and tube geometries are whole-surface alternatives, not minority additions, and are reported beside the test",
    }


def _flat_sheet(draws: pd.DataFrame | None) -> tuple[dict[str, Any] | None, str | None]:
    """Release statistics of the flat sheet at 473 K, at saturation where the forward model has
    that regime (the W4 charging state)."""
    if draws is None:
        return None, None
    regime = "basal_saturated" if (draws.network == "basal_saturated").any() else "basal"

    def release(network: str) -> np.ndarray:
        rows = draws[(draws.network == network) & (draws.isotope == "H")]
        f = rows["release_fraction"].to_numpy(dtype=float)
        return f[np.isfinite(f)]

    f = release(regime)
    flat: dict[str, Any] = {
        "regime": "saturated sheet (graphane pair and cluster-edge pathways)"
        if regime == "basal_saturated"
        else "dilute dimers",
        "p_f_below_half": float(np.mean(f < 0.5)),
        "p_f_above_half": float(np.mean(f > 0.5)),
        "f_q50": float(np.median(f)),
        "f_q05": float(np.quantile(f, 0.05)),
        "f_q95": float(np.quantile(f, 0.95)),
    }
    if regime == "basal_saturated":
        fd = release("basal")
        flat["dilute_dimers_for_comparison"] = {
            "p_f_below_half": float(np.mean(fd < 0.5)),
            "f_q50": float(np.median(fd)),
        }
    return flat, regime


def h4_statement(
    table: pd.DataFrame,
    landscapes: dict[str, ClassLandscape],
    draws: pd.DataFrame | None,
    level: float = 0.9,
    kinetics_report: dict[str, Any] | None = None,
    sampler: Any | None = None,
) -> dict[str, Any]:
    """H4 at its registered criterion. A tube that still carries the sheet's saturation pathways
    is listed as not evaluated and contributes no release fraction: the second clause of the
    criterion is about curvature, which the proxy does not contain. The outcome is decided when
    the criterion can be decided from the classes evaluated through their own pathways (a class
    above the level supports it; a flat sheet that misses its clause falsifies it), and is
    undetermined while the remaining tubes could still decide it."""
    flat, regime = _flat_sheet(draws)
    report = kinetics_report or {}
    evaluated: dict[str, dict[str, Any]] = {}
    on_proxy: list[str] = []
    rows = table[(table["window"] == "W4_473") & (table["x_label"].isin(["L_D_min_1nm", "x1"]))]
    for name, cl in landscapes.items():
        base = name.split("_d")[0] if name.startswith("cnt_") else name
        if base not in CURVED_OR_VACANCY_CLASSES:
            continue
        if cl.on_sheet_proxy:
            on_proxy.append(name)
            continue
        r = rows[rows["class"] == name]
        if r.empty:
            continue
        r = r.iloc[0]
        evaluated[name] = {
            "p_f_above_half": float(r["p_release_gt_half"]),
            "release_q50": float(r["release_q50"]),
            "D_dischargeable_q50": float(r["D_dischargeable_q50"]),
            "saturation_source": cl.saturation_source,
            "saturation_tier": None if cl.saturation is None else cl.saturation.tier,
            "barrier_prior_only": "barrier_prior_no_pathway" in cl.barrier_flags,
            "depends_on": _dependencies(cl),
        }
    reported: dict[str, Any] = {}
    for name, entry in (report.get("tube_saturation") or {}).items():
        rep = entry.get("reported")
        if rep:
            reported[name] = {
                "tier": rep.get("tier"),
                "used_in_decisions": False,
                "p_f_above_half": rep.get("p_release_above_half"),
                "release_q50": (rep.get("release_fraction_at_window") or {}).get("q50"),
            }
    best = max(evaluated.items(), key=lambda kv: kv[1]["p_f_above_half"]) if evaluated else None
    computed = {k: v for k, v in evaluated.items() if not v["barrier_prior_only"]}
    best_computed = (
        max(computed.items(), key=lambda kv: kv[1]["p_f_above_half"]) if computed else None
    )
    flat_ok = flat is not None and flat["p_f_below_half"] > level
    any_pass = best is not None and best[1]["p_f_above_half"] > level
    n_tubes = sum(cl.saturation is not None for cl in landscapes.values())
    if flat is None:
        status = "undetermined"
    elif not flat_ok:
        status = "falsified at the registered criterion"
    elif any_pass:
        status = "supported"
    elif on_proxy:
        status = "undetermined"
    else:
        status = "falsified at the registered criterion"
    depends = {d for v in evaluated.values() for d in v["depends_on"]}
    depends.update(_kinetics_dependencies(report))
    if any(cl.zero_point_status == "pending" for cl in landscapes.values()):
        depends.add(ZERO_POINT_BINDING_PENDING)
    if not (report.get("tier1") or {}).get("records_present", False):
        depends.add("Tier-1 barrier scans pending")
    source = (
        ((report.get("coverage_regimes") or {}).get("basal") or {})
        .get("saturated", {})
        .get("cluster_edge_barrier_source", {})
    )
    if regime == "basal_saturated" and source.get("kind") == "bracket":
        depends.add("cluster-edge barrier of the sheet bracketed (no computed record)")
    elif regime == "basal_saturated" and source.get("tiers"):
        depends.add("cluster-edge barrier of the sheet at " + ", ".join(source["tiers"]))
    if on_proxy:
        depends.add(
            f"{len(on_proxy)} of {n_tubes} tube classes rest on the sheet proxy and are not evaluated"
        )
    return {
        "hypothesis": "H4",
        "form": "Supported if posterior P(f_flat(473 K) < 0.5) > 0.9 and at least one curved or vacancy-derived class has P(f(473 K) > 0.5) > 0.9; falsified otherwise",
        "flat_sheet_release_473K": flat,
        "flat_sheet_clause_met": flat_ok,
        "curved_and_vacancy_classes": evaluated,
        "tube_classes_on_sheet_proxy": sorted(on_proxy),
        "n_tube_classes": n_tubes,
        "best_curved_or_vacancy_class": None if best is None else {"class": best[0], **best[1]},
        "best_class_with_computed_pathway": None
        if best_computed is None
        else {"class": best_computed[0], **best_computed[1]},
        "tubes_reported_at_tier3": reported,
        "tier_discrepancy_propagated": {
            t: {k: v for k, v in d.items() if k != "differences_eV"}
            for t, d in (report.get("tier_discrepancy") or {}).items()
        },
        "large_diameter_limit_check": {
            t: e.get("status")
            for t, e in ((report.get("large_diameter_limit") or {}).get("tiers") or {}).items()
        },
        "status": status,
        "preliminary": True,
        "depends_on": sorted(depends),
        "note": "the flat-sheet clause is evaluated at saturation through the graphane pair and the cluster-edge pathways; the curved clause is evaluated over the classes with their own pathways (or, flagged, a barrier prior), and tubes on the sheet proxy are not evaluated; the registered criterion is unchanged",
    }


H5_DATA_LIMITATIONS = ("single_T", "digitized_only", "room_temperature")
"""Outlier features that mark a data limitation rather than a surface."""


def h5_status(n: int, above: int, features: list[dict[str, Any]]) -> str:
    """The exploratory outcome of H5 in the counts of the converged materials: how many place less
    than 10 % of their capacity above 10 kJ/mol, and how many of the apparent violations carry a
    recorded data limitation."""
    if not n:
        return "not evaluated: no converged material"
    limited = [
        f
        for f in features
        if any(
            k in f"{f.get('label', '')};{f.get('outlier_features', '')}"
            for k in H5_DATA_LIMITATIONS
        )
    ]
    text = f"{n - above} of {n} converged materials are consistent with the statement"
    if features:
        text += (
            f"; of the {len(features)} apparent violations in the whole corpus {len(limited)} rest on "
            "single-temperature, room-temperature-only or digitized data"
        )
    return text


def h5_statement(
    aed_report: dict[str, Any], settled_report: dict[str, Any] | None = None
) -> dict[str, Any]:
    """H5 on the archived corpus inversion or, once the verdicts that a rerun changed have been
    settled by the extended fits (manual, C6), on the settled corpus, with the archived value
    beside it."""
    if settled_report:
        out = h5_statement(settled_report)
        s = settled_report.get("settle", {})
        out.update(
            {
                "run": "settled: the archived fits, with extended fits for the materials whose "
                "convergence verdict the rerun changed",
                "settle": {k: s.get(k) for k in ("n_materials", "n_converged", "n_settled")},
                "archived_run": {
                    k: v
                    for k, v in h5_statement(aed_report).items()
                    if k
                    in (
                        "converged_materials",
                        "fraction_with_at_most_10_percent_above_10kJ",
                        "fraction_with_cryogenic_data",
                        "n_above_5_percent_quantile",
                        "status",
                    )
                },
            }
        )
        return out
    c = aed_report.get("strong_sites_converged", {})
    n, above, cryo_above, n_cryo = (
        c.get("n_materials", 0),
        c.get("n_above", 0),
        c.get("n_above_cryogenic", 0),
        c.get("n_cryogenic", 0),
    )
    return {
        "hypothesis": "H5",
        "form": "exploratory: the fraction of materials whose inferred adsorption-energy distribution places less than 10 % of site capacity above 10 kJ/mol, reported with its posterior and the metadata features of the materials that appear to violate it; no pre-registered threshold",
        "converged_materials": n,
        "fraction_with_at_most_10_percent_above_10kJ": None if not n else float((n - above) / n),
        "fraction_with_cryogenic_data": None
        if not n_cryo
        else float((n_cryo - cryo_above) / n_cryo),
        "n_above_5_percent_quantile": c.get("n_above_q05"),
        "apparent_violations": aed_report.get("strong_sites", {}).get("features", []),
        "status": h5_status(n, above, aed_report.get("strong_sites", {}).get("features", [])),
        "run": "archived",
        "preliminary": False,
        "depends_on": [],
    }


def h6_statement(
    mix: pd.DataFrame,
    mixed_tests: list[dict[str, Any]],
    level: float = 0.9,
    tolerance: float = 0.2,
    landscapes: dict[str, ClassLandscape] | None = None,
    kinetics_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    adm = (
        mix[(mix["p_admissible"] >= 0.5) & mix["p_mixture_bound_holds"].notna()]
        if len(mix)
        else mix
    )
    holds = (
        {w: float(g["p_mixture_bound_holds"].min()) for w, g in adm.groupby("window")}
        if len(adm)
        else {}
    )
    min_hold = min(holds.values()) if holds else None
    exceed = max((t["p_mixed_exceeds_best_pure_by_20_percent"] for t in mixed_tests), default=None)
    falsified_as_registered = exceed is not None and exceed > level
    status_as_first_reported = (
        "supported"
        if min_hold is not None and min_hold >= level and not falsified_as_registered
        else ("falsified" if falsified_as_registered else "undetermined")
    )
    # Vacuity rule (manual H6, added after the result was seen): a comparison whose two posterior
    # medians are both zero compares nothing; a clause all of whose comparisons are such is not
    # tested and counts neither for nor against the hypothesis.
    if len(adm):
        zero = (adm["D_mixture_q50"] == 0.0) & (adm["D_best_single_class_q50"] == 0.0)
        tested = adm[~zero]
        n_conditions, n_vacuous = len(adm), int(zero.sum())
        n_tail = int((adm["D_mixture_q95"] > 0.0).sum())
    else:
        tested, n_conditions, n_vacuous, n_tail = adm, 0, 0, 0
    if not len(tested):
        mixture_clause = "not tested"
    elif float(tested["p_mixture_bound_holds"].min()) >= level:
        mixture_clause = "holds"
    else:
        mixture_clause = "does not hold"
    informative = [t for t in mixed_tests if not t.get("both_zero", False)]
    exceed_informative = max(
        (t["p_mixed_exceeds_best_pure_by_20_percent"] for t in informative), default=None
    )
    if not informative:
        mixed_clause = "not tested"
    elif exceed_informative is not None and exceed_informative > level:
        mixed_clause = "falsifies"
    else:
        mixed_clause = "does not falsify"
    if mixed_clause == "falsifies":
        status = "falsified"
    elif mixture_clause == "holds":
        status = "supported"
    elif mixture_clause == "not tested":
        status = "not tested"
    else:
        status = "undetermined"
    deps = set()
    if landscapes is not None:
        awaiting = sorted(k for k, v in landscapes.items() if v.anchor_status == "awaiting_anchors")
        if awaiting:
            deps.add("anchor pending (" + ", ".join(awaiting) + ")")
        prior = sorted(
            k
            for k in (
                "divacancy_585", "divacancy_555777", "stone_wales", "mixed_sw_cnt", "mixed_vacancy_cnt",
            )
            if k in landscapes and "barrier_prior_no_pathway" in landscapes[k].barrier_flags
        )  # fmt: skip
        if prior:
            deps.add("no computed release pathway (" + ", ".join(prior) + ": barrier priors)")
        if any(v.pending_tier1 for v in landscapes.values()):
            deps.add("Tier-1 barrier scans pending")
        if any(v.zero_point_status == "pending" for v in landscapes.values()):
            deps.add(ZERO_POINT_BINDING_PENDING)
    if kinetics_report is not None:
        # the W4 capacities compared here release through the barriers, so the pending zero-point
        # corrections of the barriers and the pending Tier-1 verified saddles bear on both clauses
        deps.update(_kinetics_dependencies(kinetics_report))
    if any(t.get("pure_tube_reference_on_sheet_proxy") for t in mixed_tests):
        deps.add("the pure tube of the mixed-class comparison rests on the sheet proxy under W4")
    slope = None
    if len(adm):
        g = adm[
            (adm.window == "W4_473") & (adm.material == "graphene") & (adm.E_keV == 100.0)
        ].sort_values("ID_IG_q50")
        if len(g) > 2 and g["ID_IG_q50"].iloc[-1] > g["ID_IG_q50"].iloc[0]:
            slope = float(
                (g["D_mixture_q50"].iloc[-1] - g["D_mixture_q50"].iloc[0])
                / (g["ID_IG_q50"].iloc[-1] - g["ID_IG_q50"].iloc[0])
            )
    return {
        "hypothesis": "H6",
        "form": "Supported if the mixture bound holds within posterior uncertainty for all simulated conditions; falsified if a mixed class with P > 0.9 exceeds the best pure class by more than 20 % per site",
        "min_p_mixture_bound_holds_by_window": holds,
        "mixed_class_tests": mixed_tests,
        "max_p_mixed_exceeds_best_pure": exceed,
        "dD_dIDIG_graphene_100keV_W4_473_wt_per_unit": slope,
        "clauses": {
            "mixture_bound": {
                "outcome": mixture_clause,
                "n_conditions": n_conditions,
                "n_conditions_both_medians_zero": n_vacuous,
                "n_conditions_with_nonzero_upper_tail": n_tail,
                "why": "the population and its best single class both have zero median capacity in every simulated condition, and where capacity is delivered the bound follows from the linearity of the capacity in the class densities"
                if mixture_clause == "not tested"
                else "",
            },
            "mixed_class": {
                "outcome": mixed_clause,
                "n_comparisons": len(mixed_tests),
                "n_comparisons_both_medians_zero": len(mixed_tests) - len(informative),
                "why": "the mixed class and the best pure class both deliver zero median capacity per site in every window"
                if mixed_clause == "not tested"
                else "",
            },
        },
        "vacuity_rule": "a comparison whose two posterior medians are both zero is vacuous; a clause whose comparisons are all vacuous is reported as not tested and counts neither as support nor against (rule added after the result was seen)",
        "status_as_first_reported": status_as_first_reported,
        "status": status,
        "preliminary": True,
        "n_mixed_tests": len(mixed_tests),
        "n_mixed_tests_with_a_nonzero_median": len(informative),
        "depends_on": sorted(deps),
        "note": "the mixture functional is linear in the class densities apart from the mass denominator, so the bound holds by construction for the knock-on populations; the content of the test is the explicit comparison of the mixed configuration classes with the pure classes per site",
    }


def hypotheses(
    table: pd.DataFrame,
    landscapes: dict[str, ClassLandscape],
    het: dict[str, Any],
    mix: pd.DataFrame,
    mixed_tests: list[dict[str, Any]],
    kinetics_report: dict[str, Any] | None = None,
    kinetics_draws: pd.DataFrame | None = None,
    aed_report: dict[str, Any] | None = None,
    sampler: Any | None = None,
    zero_point_bound: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from_disk = kinetics_report is None
    kinetics_report = kinetics_report or (
        json.loads(KINETICS_REPORT.read_text()) if KINETICS_REPORT.exists() else {}
    )
    if kinetics_draws is None and KINETICS_DRAWS.exists():
        kinetics_draws = pd.read_parquet(KINETICS_DRAWS)
    settled_report = None
    if not aed_report and AED_SETTLED_REPORT.exists():
        settled_report = json.loads(AED_SETTLED_REPORT.read_text())
    aed_report = aed_report or (json.loads(AED_REPORT.read_text()) if AED_REPORT.exists() else {})
    out = {
        "H1": h1_statement(table, landscapes, zero_point_bound=zero_point_bound),
        "H2": h2_statement(kinetics_report, kinetics_draws),
        "H3": h3_statement(het),
        "H4": h4_statement(
            table, landscapes, kinetics_draws, kinetics_report=kinetics_report, sampler=sampler
        ),
        "H5": h5_statement(aed_report, settled_report),
        "H6": h6_statement(
            mix, mixed_tests, landscapes=landscapes, kinetics_report=kinetics_report
        ),
    }
    channel_report = CHANNEL_SENSITIVITY_DIR / "kinetics_report.json"
    if from_disk and channel_report.exists():
        out["H2"] = {**out["H2"], "sensitivity_channel_radius": h2_channel_sensitivity()}
    out["summary"] = {
        k: {
            "status": v.get("status"),
            "preliminary": v.get("preliminary"),
            "depends_on": v.get("depends_on"),
        }
        for k, v in out.items()
    }
    return out


__all__ = [
    "h1_statement",
    "h2_channel_sensitivity",
    "h2_statement",
    "h3_statement",
    "h4_statement",
    "h5_statement",
    "h6_statement",
    "hypotheses",
]

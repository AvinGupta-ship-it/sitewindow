"""Sentences of the manuscripts that depend on registry flags, generated from the result files.

Every statement about a tube at or near saturation says whether it rests on the tube's own
saturated-regime pathways or on the sheet's as a proxy, and quotes a number only for tubes on
their own pathways; the H4 statements cite release fractions only from classes evaluated through
their own pathways or, marked as such, a barrier prior."""

from __future__ import annotations

from typing import Any

import numpy as np

from sitewindow.figures.data import Results

OWN = "own"
PROXY_SENTENCE = (
    "rest on the saturation pathways of the sheet as a proxy, which carries no information "
    "about curvature"
)


def tube_status(R: Results) -> dict[str, dict[str, Any]]:
    """Saturation record per tube class of the evaluation; a tube without one is on the proxy."""
    ev = R.evaluation_report
    recorded = ev.get("tube_saturation") or {}
    out = {}
    for name, cl in (ev.get("classes") or {}).items():
        if not name.startswith("cnt_"):
            continue
        rec = recorded.get(name) or {}
        out[name] = {
            "source": rec.get("source", "sheet_proxy"),
            "tier": rec.get("tier"),
            "diameter_nm": cl.get("diameter_nm"),
            "detail": rec.get("detail", ""),
        }
    return out


def on_proxy(R: Results, name: str) -> bool:
    st = tube_status(R).get(name)
    return st is not None and st["source"] != OWN


def _label(name: str) -> str:
    cls, d = name.rsplit("_d", 1)
    return f"{cls.replace('cnt_', '')} {d} nm"


def _join(names: list[str]) -> str:
    labels = [_label(n) for n in sorted(names)]
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def _split(R: Results) -> tuple[list[str], list[str], list[str]]:
    st = tube_status(R)
    own = [n for n, v in st.items() if v["source"] == OWN]
    proxy = [n for n, v in st.items() if v["source"] != OWN]
    tiers = sorted({str(st[n]["tier"]) for n in own})
    return own, proxy, tiers


def proxy_flag(R: Results) -> str | None:
    """The flag of captions and tables that show tubes at or near saturation, or None once every
    tube is on its own pathways."""
    own, proxy, _ = _split(R)
    if not proxy:
        return None
    if not own:
        return f"all {len(proxy)} tube classes at or near saturation {PROXY_SENTENCE}"
    return f"{len(proxy)} of {len(own) + len(proxy)} tube classes at or near saturation ({_join(proxy)}) {PROXY_SENTENCE}"


def own_flag(R: Results) -> str | None:
    """Tubes on their own pathways at a tier below Tier 1."""
    own, _, tiers = _split(R)
    if not own or tiers == ["T1"]:
        return None
    return f"tube saturation pathways at {', '.join(tiers)} for {_join(own)}"


def saturation_status(R: Results) -> str:
    own, proxy, tiers = _split(R)
    n = len(own) + len(proxy)
    if not own:
        return f"All {n} tube classes {PROXY_SENTENCE}: no tube result at or near saturation is evidence about curvature."
    s = f"{len(own)} of {n} tube classes use their own saturated-regime pathways, the pair of the chair-hydrogenated tube and the two cluster-edge pairs, at {', '.join(tiers)} ({_join(own)})"
    if not proxy:
        return s + "."
    return s + f"; the other {len(proxy)} ({_join(proxy)}) {PROXY_SENTENCE}."


def _range(values: list[float], nd: int = 2) -> str:
    lo, hi = min(values), max(values)
    return f"{lo:.{nd}f}" if f"{lo:.{nd}f}" == f"{hi:.{nd}f}" else f"{lo:.{nd}f} to {hi:.{nd}f}"


def w4_statement(R: Results) -> str:
    own, proxy, tiers = _split(R)
    t = R.class_capacity
    parts = []
    if own:
        r = t[(t.window == "W4_473") & t["class"].isin(own)]
        hot = t[(t.window == "W4_573") & t["class"].isin(own)]
        parts.append(
            f"The saturated tubes on their own pathways ({_join(own)}; {', '.join(tiers)}) release a median fraction of {_range(list(r.release_q50))} of their hydrogen at 473 K and {_range(list(hot.release_q50))} at 573 K, with median registered dischargeable capacities of {_range(list(r.D_dischargeable_q50))} and {_range(list(hot.D_dischargeable_q50))} wt%."
        )
    if proxy:
        who = "Every tube class" if not own else f"The other {len(proxy)} tube classes"
        verb = "rests" if not own else "rest"
        parts.append(
            f"{who} at saturation {verb} on the saturation pathways of the sheet as a proxy and repeat{'s' if not own else ''} the sheet's release; no number is quoted, because the proxy carries no information about curvature."
        )
    return " ".join(parts)


def coverage_statement(R: Results) -> str:
    own, proxy, tiers = _split(R)
    parts = []
    if own:
        try:
            co = R.coverage_optimum["classes"]
            rel = [co[n]["W4_473"]["D_released_at_optimum"]["q50"] for n in own if n in co]
            th = [
                co[n]["W4_473"]["theta_optimum_released"]
                for n in own
                if n in co and co[n]["W4_473"]["theta_optimum_released"] is not None
            ]
            if rel and th:
                parts.append(
                    f"The tubes on their own pathways ({_join(own)}; {', '.join(tiers)}) release at most {_range(rel)} wt% at 473 K, at coverages of {_range(th)}."
                )
        except (FileNotFoundError, KeyError):
            pass
    if proxy:
        parts.append(
            f"The coverage dependence of {'every tube class' if not own else 'the other ' + str(len(proxy)) + ' tube classes'} rests on the sheet proxy and is not reported as a tube result."
        )
    return " ".join(parts)


def counterfactual_statement(R: Results) -> str:
    cf = R.counterfactual_barriers
    sheet = cf[cf["class"] == "basal"]
    s_rel = float(sheet[sheet.delta_eV == sheet.delta_eV.max()].release_q50.iloc[0])
    dmax = float(sheet.delta_eV.max())
    head = f"lowering the saturation release barrier of the sheet by {dmax:.1f} eV leaves its median release at 473 K at {s_rel:.2f}"
    own, proxy, _ = _split(R)
    if own:
        g = cf[cf["class"].isin(own) & (cf.delta_eV == dmax)]
        head += f", and that of the tubes on their own pathways at {_range(list(g.release_q50))}"
    if proxy:
        head += "; the curve of the tubes on the sheet proxy repeats the sheet's and is not a tube result"
    return head


def _class_phrase(best: dict[str, Any]) -> str:
    name = str(best.get("class", ""))
    label = _label(name) + " tube" if name.startswith("cnt_") else name.replace("_", " ")
    if best.get("barrier_prior_only"):
        return f"{label} class on its barrier prior"
    tier = best.get("saturation_tier")
    return f"{label} class" + (f" on its own pathways at {tier}" if tier else "")


def h4_results(R: Results) -> str:
    h = R.hypotheses["H4"]
    fl = h.get("flat_sheet_release_473K") or {}
    best = h.get("best_curved_or_vacancy_class") or {}
    n_proxy = len(h.get("tube_classes_on_sheet_proxy") or [])
    n_tubes = h.get("n_tube_classes") or 0
    n_eval = len(h.get("curved_and_vacancy_classes") or {})
    s = f"The flat-sheet clause of H4 is {'met' if h.get('flat_sheet_clause_met', fl.get('p_f_below_half', 0) > 0.9) else 'not met'}, with a posterior probability of {fl.get('p_f_below_half', float('nan')):.2f} that the saturated sheet releases less than half of its hydrogen at 473 K. "
    if best:
        s += f"Of the {n_eval} curved or vacancy-derived classes evaluated, the largest probability of releasing a majority is {best.get('p_f_above_half', float('nan')):.2f}, for the {_class_phrase(best)}. "
    disc = h.get("tier_discrepancy_propagated") or {}
    if disc:
        parts = [
            f"Tier {t[1]} against Tier {d['against'][1]}, {d['rms_eV']:.2f} eV over {d['n_pairs']} pathways"
            for t, d in sorted(disc.items())
        ]
        s += (
            "Every Tier-2 and Tier-3 barrier enters the release with the measured inter-tier discrepancy of its tier (root mean square of the paired differences: "
            + "; ".join(parts)
            + "). "
        )
    rep = h.get("tubes_reported_at_tier3") or {}
    if rep:
        s += f"{len(rep)} tubes have a complete set of pathways at Tier 3 only; their release is reported and does not replace the sheet proxy. "
    lim = h.get("large_diameter_limit_check") or {}
    off = [t for t, v in sorted(lim.items()) if v == "not met"]
    met = [t for t, v in sorted(lim.items()) if v == "met"]
    if off:
        s += f"The registered graphene limit of the curvature series (within 0.05 eV at 2.5 nm) is not met by the saturation barriers of the widest tubes at {', '.join('Tier ' + t[1] for t in off)}. "
    if met:
        s += f"The registered graphene limit of the curvature series is met by the saturation barriers at {', '.join('Tier ' + t[1] for t in met)}. "
    if not off and not met and lim:
        s += "The registered graphene limit of the curvature series is not assessable for the saturation barriers at any tier, no widest tube having a verified saddle comparable with the sheet's. "
    if n_proxy:
        s += f"{n_proxy} of {n_tubes} tube classes rest on the sheet proxy and are not evaluated. "
    return s + f"H4 is {h['status']}."


def h4_abstract(R: Results) -> str:
    h = R.hypotheses["H4"]
    fl = h.get("flat_sheet_release_473K") or {}
    best = h.get("best_curved_or_vacancy_class") or {}
    n_proxy = len(h.get("tube_classes_on_sheet_proxy") or [])
    s = f"the posterior probability that the saturated flat sheet releases less than half of its hydrogen is {fl.get('p_f_below_half', float('nan')):.2f}"
    if best:
        s += f", the largest probability that an evaluated curved or vacancy-derived class releases a majority is {best.get('p_f_above_half', float('nan')):.2f}"
    if n_proxy:
        s += f", {n_proxy} of {h.get('n_tube_classes')} tube classes rest on the sheet proxy and are not evaluated"
    return s + f", and H4 is {h['status']}"


def h4_discussion(R: Results) -> str:
    h = R.hypotheses["H4"]
    status = str(h["status"])
    proxy = h.get("tube_classes_on_sheet_proxy") or []
    if status == "undetermined" and proxy:
        return f"H4 is undetermined: its flat-sheet clause holds, no evaluated class releases a majority with the registered probability, and the {len(proxy)} tube classes that could decide the curved clause rest on the sheet proxy."
    if status == "supported":
        best = h.get("best_curved_or_vacancy_class") or {}
        return f"H4 is supported at its registered criterion through the {_class_phrase(best)}, and the outcome is preliminary at the tiers stated."
    return "H4 is falsified at its registered criterion by the classes evaluated through their own pathways."


def h6_tube(R: Results) -> str:
    tests = R.hypotheses["H6"].get("mixed_class_tests") or []
    n, zero = len(tests), sum(bool(t.get("both_zero")) for t in tests)
    s = f"in {zero} of the {n} class and window comparisons both medians are zero, so that those comparisons carry no information"
    if any(t.get("pure_tube_reference_on_sheet_proxy", True) for t in tests):
        s += ", and the pure tube of the comparison rests on the sheet proxy under atomic-hydrogen charging"
    return s


def h6_abstract(R: Results) -> str:
    """Abstract clause on H6 that does not present a comparison of zeros as a result."""
    h = R.hypotheses["H6"]
    cl = h.get("clauses") or {}
    mb = cl.get("mixture_bound") or {}
    mc = cl.get("mixed_class") or {}
    if mb.get("outcome") == "not tested":
        return (
            "Irradiation populations and their best single classes both deliver zero median capacity in"
            f" every simulated condition, so neither clause of H6 is tested and H6 is {h['status']}"
        )
    if mc.get("outcome") == "not tested":
        return (
            "Irradiation populations deliver no more than their best single class wherever they deliver"
            f" capacity (H6 {h['status']} on its mixture-bound clause; the mixed configurations compare"
            " zero with zero and are not tested)"
        )
    return (
        f"Irradiation populations deliver no more than their best single class (H6 {h['status']})"
    )


def _wt(x: Any) -> str:
    """A capacity in wt% as prose: two decimals, three below 0.01, and a bound below 0.001."""
    v = float(x)
    if v == 0.0:
        return "0"
    if v < 1.0e-3:
        return "below 0.001"
    return f"{v:.3f}" if v < 0.01 else f"{v:.2f}"


def _window_label(w: str) -> str:
    name, _, temp = str(w).partition("_")
    return f"{name} at {temp} K" if temp else name


def h6_mixture(R: Results) -> str:
    """Results sentence on the mixture-bound clause of H6: how many conditions compare zero with
    zero, and where the others lie (the selection of ``evaluate.hypotheses.h6_statement``)."""
    h = R.hypotheses["H6"]
    mb = (h.get("clauses") or {}).get("mixture_bound") or {}
    n = int(mb.get("n_conditions", 0))
    n_zero = int(mb.get("n_conditions_both_medians_zero", 0))
    head = (
        f"In {n_zero} of the {n} simulated population conditions the median capacity of the"
        " population and that of its best single class are both zero"
    )
    bound = (
        "the mixture bound, which follows from the linearity of the capacity in the class"
        " densities wherever capacity is delivered,"
    )
    if mb.get("outcome") == "not tested":
        return f"{head}, and {bound} is therefore not tested"
    mix = R.population_capacity
    adm = mix[(mix["p_admissible"] >= 0.5) & mix["p_mixture_bound_holds"].notna()]
    tested = adm[~((adm["D_mixture_q50"] == 0.0) & (adm["D_best_single_class_q50"] == 0.0))]
    windows = sorted(str(w) for w in tested["window"].unique())
    where = (
        "all in " + " and ".join(_window_label(w) for w in windows)
        if len(windows) <= 2
        else f"in {len(windows)} windows"
    )
    verb = "holds" if mb.get("outcome") == "holds" else "does not hold"
    return (
        f"{head}; in the other {len(tested)}, {where}, the population delivers a median of at most"
        f" {_wt(tested['D_mixture_q50'].max())} wt% and its best single class at most"
        f" {_wt(tested['D_best_single_class_q50'].max())} wt%, and {bound} {verb} with posterior"
        f" probability of at least {float(tested['p_mixture_bound_holds'].min()):.2f} in each"
    )


def h6_synergy(R: Results) -> str:
    """Discussion sentence on whether irradiation creates a synergy, by the clauses of H6."""
    h = R.hypotheses["H6"]
    cl = h.get("clauses") or {}
    mb = (cl.get("mixture_bound") or {}).get("outcome")
    mc = (cl.get("mixed_class") or {}).get("outcome")
    if mc == "not tested" and mb == "holds":
        return (
            "Whether irradiation creates a synergy is not tested by these results: H6 is"
            f" {h['status']} at its registered criterion through its mixture-bound clause alone,"
            " while its mixed-class clause compares zero with zero"
        )
    if mc == "not tested":
        return f"Whether irradiation creates a synergy is not tested by these results (H6 {h['status']})"
    return f"The mixed configurations test whether irradiation creates a synergy (H6 {h['status']})"


def basal_coverage(R: Results) -> str:
    """Results sentence on the basal plane charged below saturation (W4 at 473 K); it states
    whether the registered dischargeable capacity has a defined optimum."""
    v = R.coverage_optimum["classes"]["basal"]["W4_473"]
    rel = v["D_released_at_optimum"]
    gate = "released hydrogen counted only when the release fraction reaches 0.9"
    released = (
        "the released hydrogen without the admissibility gate is largest at"
        f" θ = {float(v['theta_optimum_released']):.2f} with {_wt(rel['q50'])} wt% (90 % interval"
        f" {_wt(rel['q05'])} to {_wt(rel['q95'])})"
    )
    if v.get("theta_optimum") is None:
        return (
            "Charged to a coverage θ instead of to saturation, the registered dischargeable capacity"
            f" of the basal plane ({gate}) has a zero median at every coverage of the grid at 473 K,"
            f" so it has no optimum, and {released}"
        )
    d = v["D_dischargeable_at_optimum"]
    return (
        "Charged to a coverage θ instead of to saturation, the registered dischargeable capacity of"
        f" the basal plane ({gate}) peaks at θ = {float(v['theta_optimum']):.3g} with {_wt(d['q50'])}"
        f" wt% (90 % interval {_wt(d['q05'])} to {_wt(d['q95'])}) at 473 K, and {released}"
    )


def basal_coverage_discussion(R: Results) -> str:
    """Discussion clause on what charging below saturation changes for the basal plane."""
    v = R.coverage_optimum["classes"]["basal"]["W4_473"]
    reg = R.kinetics_report["coverage_regimes"]["basal"]
    dilute = float(reg["dilute"]["release_fraction_at_window"]["q50"])
    sat = float(reg["saturated"]["release_fraction_at_window"]["q50"])
    theta_rel = float(v["theta_optimum_released"])
    if theta_rel < 1.0:
        s = (
            "the released hydrogen of the basal plane peaks at an intermediate coverage, where isolated"
            " dimers and domain edges coexist"
        )
    else:
        s = (
            f"the isolated dimers release a median fraction of {dilute:.2g} at 473 K against"
            f" {sat:.2g} for the saturated sheet, so the released hydrogen of the basal plane is"
            " largest at saturation"
        )
    if v.get("theta_optimum") is None:
        return s + ", and the registered dischargeable capacity has a zero median at every coverage"
    return (
        s
        + ", and the registered dischargeable capacity peaks at low coverage where only the dimers exist"
    )


def b5_statement(R: Results) -> str:
    """Results clause on benchmark B5 from the validation report."""
    b = next(x for x in R.validation["benchmarks"] if x.get("id") == "B5")
    iso = (b.get("predicted") or {}).get("isotopes") or {}
    central = all(
        abs(m - r) <= 50.0
        for d in iso.values()
        for m, r in zip(d["peak_median_K"], d["reference_K"], strict=False)
    )
    p_max = max((p for d in iso.values() for p in d["p_within_tolerance"]), default=float("nan"))
    where = "lie within" if central else "lie outside"
    verdict = (
        "passes" if b.get("passed") else ("fails" if b.get("passed") is False else "is undecided")
    )
    return (
        f"the central positions {where} the 50 K tolerance and the posterior probability of each"
        f" peak lying within it is at most {p_max:.2f}, against the registered 0.9, so benchmark B5"
        f" {verdict}"
    )


def raman_slope(R: Results) -> str:
    v = R.hypotheses["H6"].get("dD_dIDIG_graphene_100keV_W4_473_wt_per_unit")
    if v is None or not np.isfinite(v):
        return "the dependence on the Raman coordinate is not resolved"
    if abs(v) < 5.0e-4:
        return "the registered dischargeable capacity does not change with the Raman coordinate, because the saturated host releases no registered capacity"
    return f"the registered dischargeable capacity {'falls' if v < 0 else 'rises'} by {abs(v):.3f} wt% per unit of I_D/I_G"


def vacancy_role(R: Results) -> str:
    """Discussion sentence on what a vacancy does to the dischargeable capacity."""
    v = R.hypotheses["H6"].get("dD_dIDIG_graphene_100keV_W4_473_wt_per_unit")
    if v is not None and np.isfinite(v) and abs(v) >= 5.0e-4:
        return "in the atomic channel each vacancy replaces releasing host sites by non-releasing dangling bonds, and the capacity follows the Raman coordinate accordingly"
    return "in the atomic channel neither the saturated host nor the vacancies have a registered dischargeable capacity, so the Raman coordinate carries no capacity signal at saturation"


def landscape_position(R: Results) -> str:
    """Where the calibrated class energies lie relative to one half H2."""
    cal = R.calibrated
    sub = cal[(cal.quantity == "E_bind_H_half_H2") & (cal.tier == "T2") & (cal.n_H == 1)]
    med = sub.groupby("site_class").calibrated_mean_T1_eV.median()
    bound = sorted(k.replace("_", " ") for k in med.index if med[k] < -0.3)
    unbound = sorted(k.replace("_", " ") for k in med.index if med[k] > 0.3)
    between = sorted(k.replace("_", " ") for k in med.index if -0.3 <= med[k] <= 0.3)
    s = f"The calibrated monomer energies straddle the window on the per-hydrogen scale, from {med.min():.2f} to {med.max():.2f} eV relative to one half H₂ (class medians)"
    if bound:
        s += f"; bound by more than 0.3 eV: {', '.join(bound)}"
    if unbound:
        s += f"; unbound by more than 0.3 eV: {', '.join(unbound)}"
    if between:
        s += f"; within 0.3 eV of zero: {', '.join(between)}"
    return s + "."


def median_capacity(R: Results) -> str:
    """Which evaluated classes have a positive median registered capacity under W4."""
    own, proxy, _ = _split(R)
    t = R.class_capacity
    t = t[t.window.str.startswith("W4") & t.x_label.isin(["L_D_min_1nm", "x1"])]
    t = t[~t["class"].isin(proxy)]
    positive = t[t.D_dischargeable_q50 > 0.0]
    scope = (
        "no class"
        if not proxy
        else "no class evaluated through its own pathways or a barrier prior"
    )
    if positive.empty:
        return f"{scope} has a positive median registered dischargeable capacity at any registered release temperature"
    best = positive.sort_values("D_dischargeable_q50", ascending=False).iloc[0]
    name = str(best["class"])
    label = _label(name) + " tube" if name.startswith("cnt_") else name.replace("_", " ")
    return f"{positive['class'].nunique()} evaluated classes have a positive median registered dischargeable capacity, the largest {float(best.D_dischargeable_q50):.2f} wt% for the {label} class at {float(best.T_r_K):.0f} K"


def pareto_statement(R: Results) -> str:
    points = (R.evaluation_report.get("pareto_frontier_points") or {}).get("stability_margin", 0)
    if not points:
        return "The Pareto frontier of capacity against stability margin is empty under W4 because no class has a positive median capacity"
    return f"The Pareto frontier of capacity against stability margin holds {points} points over the windows"


STATEMENTS = {
    "MedianCapacityStatement": median_capacity,
    "ParetoStatement": pareto_statement,
    "TubeSaturationStatus": saturation_status,
    "TubeWfourStatement": w4_statement,
    "TubeCoverageStatement": coverage_statement,
    "CounterfactualStatement": counterfactual_statement,
    "HfourResults": h4_results,
    "HfourAbstract": h4_abstract,
    "HfourDiscussion": h4_discussion,
    "HsixTubeStatement": h6_tube,
    "HsixAbstract": h6_abstract,
    "HsixMixtureStatement": h6_mixture,
    "HsixSynergyStatement": h6_synergy,
    "BasalCoverageStatement": basal_coverage,
    "BasalCoverageDiscussion": basal_coverage_discussion,
    "BfiveStatement": b5_statement,
    "RamanSlopeStatement": raman_slope,
    "VacancyRoleStatement": vacancy_role,
    "LandscapePositionStatement": landscape_position,
}

__all__ = ["OWN", "STATEMENTS", "on_proxy", "own_flag", "proxy_flag", "tube_status"]

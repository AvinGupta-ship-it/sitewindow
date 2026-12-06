"""Manuscript tables (manual Section 13.2) as LaTeX (booktabs) and CSV, generated from the
cached result files with captions that carry the result hashes and the tier label."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sitewindow.figures.common import caption, tex_text
from sitewindow.figures.data import Results
from sitewindow.figures.statements import OWN, h4_results, h6_tube, tube_status
from sitewindow.figures.status import flags_for
from sitewindow.landscape import catalogue

LONG_TABLE_ROWS = 24
"""Tables with more rows than this break across pages."""
_GLYPH_EM = 0.52
"""Mean glyph width in em, used to size columns from their longest unbreakable token."""
_FONT_PT = {r"\footnotesize": 9.0, r"\scriptsize": 8.0, r"\tiny": 6.0}
TEXT_WIDTH_PT = 477.0
"""Text width of the manuscripts (letter paper, 2.4 cm margins)."""
_BREAK_AFTER = "/_.;,=+@:-"


def breakable(text: str) -> str:
    """LaTeX cell text in which long tokens (identifiers, paths, DOIs) may break after punctuation."""
    out = []
    for token in str(text).split(" "):
        if len(token) <= 12:
            out.append(tex_text(token))
            continue
        pieces, start = [], 0
        for k, ch in enumerate(token):
            if ch in _BREAK_AFTER and 2 <= k < len(token) - 2:
                pieces.append(token[start : k + 1])
                start = k + 1
        pieces.append(token[start:])
        out.append(r"\allowbreak{}".join(tex_text(q) for q in pieces if q))
    return " ".join(out)


def _unbreakable(text: str) -> int:
    """Length of the longest piece of a cell that cannot be broken."""
    longest = 0
    for token in str(text).split(" "):
        if len(token) <= 12:
            longest = max(longest, len(token))
        else:
            parts = [token]
            for ch in _BREAK_AFTER:
                parts = [q for x in parts for q in x.replace(ch, ch + "\0").split("\0")]
            longest = max(longest, *(len(q) for q in parts))
    return longest


def column_widths(df: pd.DataFrame, font: str) -> list[float]:
    """Column widths as fractions of the text width: every column at least as wide as its longest
    unbreakable piece, the rest shared in proportion to the square root of the mean cell length."""
    n = len(df.columns)
    gap = 12.0 / TEXT_WIDTH_PT  # two column separators
    usable = 1.0 - n * gap
    char = _GLYPH_EM * _FONT_PT.get(font, 9.0) / TEXT_WIDTH_PT
    floor, want = [], []
    for c in df.columns:
        cells = [str(c), *(str(v) for v in df[c])]
        floor.append(1.08 * char * max(_unbreakable(x) for x in cells) + 0.004)
        want.append(float(np.sqrt(np.mean([max(len(x), 3) for x in cells]))))
    spare = usable - sum(floor)
    if spare <= 0.0:
        return [f * usable / sum(floor) for f in floor]
    return [f + spare * w / sum(want) for f, w in zip(floor, want)]


def _write(
    df: pd.DataFrame,
    stem: str,
    out: Path,
    cap: str,
    label: str,
    font: str = r"\footnotesize",
) -> dict[str, Any]:
    """CSV and LaTeX of a table. Every column wraps within a computed width, so that no row
    exceeds the text width, and long tables break across pages with a repeated header."""
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{stem}.csv", index=False)
    widths = column_widths(df, font)
    cols = "".join(
        r">{\raggedright\arraybackslash}p{" + f"{w:.4f}" + r"\textwidth}" for w in widths
    )
    header = " & ".join(breakable(c) for c in df.columns) + r" \\"
    body = [" & ".join(breakable(v) for v in row.tolist()) + r" \\" for _, row in df.iterrows()]
    caption_tex = r"\caption{" + breakable(cap) + "}"
    if len(df) > LONG_TABLE_ROWS:
        lines = [
            "{" + font,
            r"\begin{longtable}{" + cols + "}",
            caption_tex + r"\label{" + label + r"}\\",
            r"\toprule",
            header,
            r"\midrule",
            r"\endfirsthead",
            r"\toprule",
            header,
            r"\midrule",
            r"\endhead",
            r"\bottomrule",
            r"\endfoot",
            *body,
            r"\end{longtable}",
            "}",
            "",
        ]
    else:
        lines = [
            r"\begin{table}[tp]",
            r"\centering",
            font,
            caption_tex,
            r"\label{" + label + "}",
            r"\begin{tabular}{" + cols + "}",
            r"\toprule",
            header,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    (out / f"{stem}.tex").write_text("\n".join(lines))
    (out / f"{stem}.caption.txt").write_text(cap + "\n")
    return {
        "stem": stem,
        "kind": "table",
        "tex": str(out / f"{stem}.tex"),
        "csv": str(out / f"{stem}.csv"),
        "caption": cap,
        "n_rows": int(len(df)),
    }


def _f(x: Any, nd: int = 2) -> str:
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return ""
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def t1_windows(R: Results, out: Path) -> dict[str, Any]:
    rows = []
    for w in R.windows_registry["windows"]:
        rows.append(
            {
                "Window": w["name"],
                "T_c (K)": _f(w["T_c"], 1),
                "P_c (bar)": _f(w["P_c"], 0),
                "T_r (K)": _f(w["T_r"], 1),
                "P_r (bar)": _f(w["P_r"], 0),
                "tau_r (s)": str(int(w["tau_r"])),
                "eta_r": _f(w["eta_r"], 1),
                "Charging": w["charging_mode"].replace("_", " "),
            }
        )
    return _write(
        pd.DataFrame(rows),
        "tab1_windows",
        out,
        caption(
            "Operating windows of the hypothesis tests (configuration data; manual Section 3).",
            R.inputs,
        ),
        "tab:windows",
    )


def t2_catalogue(R: Results, out: Path) -> dict[str, Any]:
    rows = []
    for name, d in catalogue().items():
        sc = d.site_class("full")
        rows.append(
            {
                "Class": name.replace("_", " "),
                "Channel": sc.channel.value if hasattr(sc.channel, "value") else str(sc.channel),
                "Sites": "; ".join(s.site_id.replace("_", " ") for s in sc.sites),
                "Multiplicity": "; ".join(str(s.multiplicity) for s in sc.sites),
                "n_max": "; ".join(str(s.max_occupancy) for s in sc.sites),
                "Delta m (amu)": _f(sc.delta_mass_per_defect_amu, 1),
                "Recipe": ", ".join(f"{k} {v}" for k, v in sc.recipe.items()),
            }
        )
    return _write(
        pd.DataFrame(rows),
        "tab2_site_class_catalogue",
        out,
        caption(
            "Site-class catalogue: channel, enumerated sites with multiplicity and maximum occupancy per defect, lattice mass change per defect and the full-tier construction recipe.",
            R.inputs,
        ),
        "tab:catalogue",
        font=r"\scriptsize",
    )


def t3_class_energies(R: Results, out: Path) -> dict[str, Any]:
    cal = R.calibrated
    kin = R.kinetics_report
    rows = []
    for cls, g in cal[(cal.quantity == "E_bind_H_half_H2") & (cal.tier == "T2")].groupby(
        "site_class"
    ):
        rng = np.random.default_rng(0)
        draws = np.concatenate(
            [rng.normal(m, s, 300) for m, s in zip(g.calibrated_mean_T1_eV, g.calibrated_sd_T1_eV)]
        )
        status = str(g.calibration_status.iloc[0]).replace("_", " ")
        n_anchor = int(g.n_anchors_class.iloc[0]) if "n_anchors_class" in g else 0
        rows.append(
            {
                "Class": cls.replace("_", " "),
                "eps median (eV per H)": _f(np.median(draws)),
                "90 % interval": f"[{_f(np.quantile(draws, 0.05))}, {_f(np.quantile(draws, 0.95))}]",
                "Records": str(len(g)),
                "Tier-1 anchors": str(n_anchor),
                "Calibration": status,
            }
        )
    bar_rows = []
    for k, v in kin.get("barriers", {}).items():
        if k.startswith("physisorption"):
            continue
        bar_rows.append(
            {
                "Class": k.split("/")[0].replace("_", " "),
                "eps median (eV per H)": "",
                "90 % interval": "",
                "Records": k.split("/")[1].replace("_", " "),
                "Tier-1 anchors": f"{v['value_eV']:.2f} ± {v.get('sigma_independent_eV', 0):.2f} eV ({v['tier']}, {'saddle' if v.get('saddle_located') else 'path maximum'})",
                "Calibration": "; ".join(v.get("flags", []))[:60],
            }
        )
    for name, rec in sorted((kin.get("tube_saturation") or {}).items()):
        ts = rec.get("saturation") or {}
        for k, v in (ts.get("barriers") or {}).items():
            bar_rows.append(
                {
                    "Class": name.replace("_", " "),
                    "eps median (eV per H)": "",
                    "90 % interval": "",
                    "Records": k.replace("_", " "),
                    "Tier-1 anchors": f"{v['value_eV']:.2f} ± {v.get('sigma_independent_eV', 0):.2f} eV ({v['tier']}, {'saddle' if v.get('saddle_located') else 'path maximum'})",
                    "Calibration": "own saturation pathway",
                }
            )
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(bar_rows)], ignore_index=True)
    return _write(
        df,
        "tab3_class_energies_barriers",
        out,
        caption(
            "Calibrated class energies on the Tier-1 scale (per H relative to ½H₂; pooled over the class's records) and the release barriers entering the forward model with their tier, saddle status and flags.",
            R.inputs,
            flags_for(
                [
                    "anchors",
                    "anchors_awaiting",
                    "tier1_barriers",
                    "cluster_edge",
                    "tube_proxy",
                    "tube_own",
                    "zero_point_binding",
                ]
            ),
        ),
        "tab:energies",
        font=r"\scriptsize",
    )


def t4_bounds(R: Results, out: Path) -> dict[str, Any]:
    th = R.theory_tables
    ev = R.evaluation_report
    rows = []
    for _, r in th[th.window.isin(["W1", "W2", "W3"])].iterrows():
        rows.append(
            {
                "Window": r.window,
                "Entropy model": str(r.entropy_model).replace("_", " "),
                "eta": _f(r.eta, 3),
                "eps* (kJ/mol)": _f(r.eps_star_kJ_mol, 1),
                "eps_c (kJ/mol)": _f(r.eps_c_kJ_mol, 1),
                "D_max, 2630 m2/g (wt%)": _f(r.D_max_molecular_wt_percent),
                "D_max per 1000 m2/g (wt%)": _f(
                    r.get("D_max_molecular_per_1000_m2_g_wt_percent", np.nan)
                ),
            }
        )
    rows.append(
        {
            "Window": "W4",
            "Entropy model": "atomic channel",
            "eta": "",
            "eps* (kJ/mol)": "",
            "eps_c (kJ/mol)": "",
            "D_max, 2630 m2/g (wt%)": _f(ev["bounds_by_window"]["W4_473"]["atomic_ceiling_wt"]),
            "D_max per 1000 m2/g (wt%)": "ceiling, 1 H per C",
        }
    )
    sel = R.molecular_selection
    cap = caption(
        f"Window efficiency, optimum and threshold energies and the variational bound D_max per window and entropy model, on the two-faced monolayer of 2630 m² g⁻¹ at the selected areal density ({sel.get('areal_density_nm2')} nm⁻², {str(sel.get('entropy_model')).replace('_', ' ')} selected) and per 1000 m² g⁻¹ of accessible area; the atomic ceiling of one hydrogen per carbon for W4.",
        R.inputs,
    )
    return _write(pd.DataFrame(rows), "tab4_bounds", out, cap, "tab:bounds", font=r"\scriptsize")


def _h6_text(h6: dict[str, Any]) -> str:
    holds = min(h6["min_p_mixture_bound_holds_by_window"].values(), default=None)
    exceed = h6["max_p_mixed_exceeds_best_pure"]
    bound = "not evaluated" if holds is None else f"{holds:.2f}"
    mixed = "no mixed class in the landscape" if exceed is None else f"{exceed:.2f}"
    cl = h6.get("clauses") or {}
    mb, mc = cl.get("mixture_bound") or {}, cl.get("mixed_class") or {}
    tail = ""
    if mb:
        tail = (
            f"; mixture bound {mb['outcome']} ({mb['n_conditions_both_medians_zero']} of"
            f" {mb['n_conditions']} conditions compare zero with zero); mixed-class comparison"
            f" {mc.get('outcome', 'not evaluated')} ({mc.get('n_comparisons_both_medians_zero', 0)}"
            f" of {mc.get('n_comparisons', 0)} compare zero with zero)"
        )
    return f"min P(mixture bound holds) = {bound}; max P(mixed class exceeds best pure by 20 %) = {mixed}{tail}"


def t5_hypotheses(R: Results, out: Path) -> dict[str, Any]:
    h = R.hypotheses
    rows = []

    def add(name, statement, status, prelim, deps):
        rows.append(
            {
                "Hypothesis": name,
                "Posterior statement": statement,
                "Status": status,
                "Preliminary": "yes" if prelim else "no",
                "Depends on": "; ".join(deps),
            }
        )

    h1 = h["H1"]
    add(
        "H1",
        f"P(D < 1 wt%) in W1 and W2: supported for {h1['n_supported']} of {h1['n_classes']} classes, {h1['n_falsified']} falsified, {h1['n_undetermined']} undetermined",
        h1["status"],
        h1["preliminary"],
        h1["depends_on"],
    )
    h2 = h["H2"]
    add(
        "H2",
        "not evaluated: fewer than two tube diameters with a release barrier"
        if "flat_limit_high_temperature_peak_K" not in h2
        else f"flat-limit peak {h2['flat_limit_high_temperature_peak_K']['q50']:.0f} K, P(within 50 K of 560 K) = {h2['p_flat_peak_within_50K_of_560K']:.2f}; P(T90 decreases with curvature) = {h2['p_T90_decreasing_with_curvature']:.2f}",
        h2["status"],
        h2["preliminary"],
        h2["depends_on"],
    )
    h3 = h["H3"]
    add(
        "H3",
        f"P(ΔD < 0.5 wt%) = {h3['P_delta_D_below_half_wt']['W1']:.2f} (W1), {h3['P_delta_D_below_half_wt']['W2']:.2f} (W2)",
        h3["status"],
        h3["preliminary"],
        h3["depends_on"],
    )
    h4 = h["H4"]
    add("H4", h4_results(R), h4["status"], h4["preliminary"], h4["depends_on"])
    h5 = h["H5"]
    add(
        "H5",
        "no converged material"
        if h5["fraction_with_at_most_10_percent_above_10kJ"] is None
        else f"{h5['fraction_with_at_most_10_percent_above_10kJ']:.2f} of {h5['converged_materials']} converged materials place at most 10 % of site capacity above 10 kJ/mol",
        h5["status"],
        h5["preliminary"],
        h5["depends_on"],
    )
    h6 = h["H6"]
    add(
        "H6",
        _h6_text(h6) + f"; {h6_tube(R)}",
        h6["status"],
        h6["preliminary"],
        h6["depends_on"],
    )
    return _write(
        pd.DataFrame(rows),
        "tab5_hypotheses",
        out,
        caption(
            "Hypothesis outcomes with their posterior statements in the forms of manual Section 3, their status, and the pending inputs on which the preliminary ones depend.",
            R.inputs,
            flags_for(
                [
                    "tier1_barriers",
                    "anchors_awaiting",
                    "cluster_edge",
                    "tube_proxy",
                    "tube_own",
                    "zero_point_binding",
                ]
            ),
        ),
        "tab:hypotheses",
        font=r"\scriptsize",
    )


def t6_benchmarks(R: Results, out: Path) -> dict[str, Any]:
    rows = []
    for b in R.validation.get("benchmarks", []):
        st = b.get("passed")
        rows.append(
            {
                "Benchmark": b["id"],
                "Result": "pass" if st is True else ("fail" if st is False else "reported"),
                "Summary": str(b.get("summary", ""))[:230],
            }
        )
    return _write(
        pd.DataFrame(rows),
        "tab6_benchmarks",
        out,
        caption(
            "Benchmark report B1 to B12 at the current state of the inputs, with residuals as the runners report them; the thresholds are those of the registry, unchanged after any result.",
            R.inputs,
            flags_for(["tier1_barriers", "benchmark_B5", "benchmark_B6", "benchmark_B12"]),
        ),
        "tab:benchmarks",
        font=r"\tiny",
    )


def st_convergence(R: Results, out: Path) -> dict[str, Any]:
    v = R.convergence.get("variants", {})
    rows = [
        {
            "Variant": k.replace("_", " "),
            "Cell": str(x["settings"]["supercell"]),
            "k-mesh": "x".join(str(i) for i in x["settings"]["kmesh_used"]),
            "Cutoff (eV)": _f(x["settings"]["ecut_eV"], 0),
            "Vacuum (A)": _f(x["settings"]["vacuum_A"], 0),
            "E_bind PBE (eV)": _f(x["E_bind_H_atom_PBE"], 4),
            "Change (eV)": _f(x["delta_vs_base_PBE_eV"], 4),
        }
        for k, x in v.items()
    ]
    return _write(
        pd.DataFrame(rows),
        "tabS1_convergence",
        out,
        caption(
            "Tier-1 convergence of the basal-monomer binding energy (acceptance criterion B1, bound 0.02 eV).",
            R.inputs,
        ),
        "tab:convergence",
        font=r"\scriptsize",
    )


def st_published(R: Results, out: Path) -> dict[str, Any]:
    rows = [
        {
            "Id": r["id"],
            "System": str(r.get("system", ""))[:40],
            "Class": str(r.get("site_class", "")).replace("_", " "),
            "Quantity": str(r.get("quantity", "")),
            "Value": f"{r['value']} {r.get('unit', '')}",
            "Reference state": str(r.get("reference_state", "")),
            "Identifier": r.get("doi") or (f"arXiv:{r['arxiv']}" if r.get("arxiv") else ""),
        }
        for r in R.published_values
    ]
    return _write(
        pd.DataFrame(rows),
        "tabS2_published_values",
        out,
        caption(
            "Registry of published values entering the meta-analysis and the benchmarks, each with its identifier.",
            R.inputs,
        ),
        "tab:published",
        font=r"\tiny",
    )


def _temps(v: Any) -> str:
    import ast

    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    try:
        return ", ".join(f"{float(t):.0f}" for t in v)
    except TypeError:
        return _f(v, 0)


def st_corpus(R: Results, out: Path) -> dict[str, Any]:
    c = R.aed_corpus
    {m["adsorbent_hashkey"]: m for m in R.material_metadata.get("materials", [])}
    rows = []
    for _, r in c.iterrows():
        rows.append(
            {
                "Material": str(r.adsorbent_name)[:28],
                "Class": str(r.material_class).replace("_", " "),
                "DOI": str(r.doi),
                "Temperatures (K)": _temps(r.temperatures_K),
                "Points": str(int(r.n_points)),
                "Label": str(r.label).replace("_", " "),
                "Mean energy (kJ/mol)": _f(r.mean_energy_kJ_mol, 1),
                "Strong fraction": _f(r.strong_fraction_q50),
            }
        )
    excl = R.molecular_scale.get("excluded_series", [])
    cap = caption(
        f"Corpus materials of the adsorption-energy-distribution inversion with their metadata and posterior summaries; {len(excl)} database series are excluded from the per-area comparison of C1 for the unit inconsistency logged in the molecular-scale report.",
        R.inputs,
    )
    return _write(
        pd.DataFrame(rows), "tabS3_corpus_materials", out, cap, "tab:corpus", font=r"\tiny"
    )


def st_sobol(R: Results, out: Path) -> dict[str, Any] | None:
    sob = R.sobol
    if not sob:
        return None
    rows = []
    for key, study in sob.items():
        big = study["results_by_N"][max(study["results_by_N"], key=int)]
        for n in big["ST"]:
            rows.append(
                {
                    "Problem": key.replace("_", " "),
                    "Input": n.replace("_", " "),
                    "S1": _f(big["S1"][n], 3),
                    "S1 CI half-width": _f(big["S1_conf"][n], 3),
                    "ST": _f(big["ST"][n], 3),
                    "ST CI half-width": _f(big["ST_conf"][n], 3),
                }
            )
    return _write(
        pd.DataFrame(rows),
        "tabS4_sobol",
        out,
        caption(
            "Sobol first- and total-order indices with 95 % bootstrap half-widths at the largest sample size (criterion G2).",
            R.inputs,
        ),
        "tab:sobol",
        font=r"\scriptsize",
    )


def _saturation_label(name: str, tubes: dict[str, Any]) -> str:
    if name not in tubes:
        return "sheet" if name == "basal" else "coverage independent"
    t = tubes[name]
    return f"own ({t['tier']})" if t["source"] == OWN else "sheet proxy"


def st_coverage_optimum(R: Results, out: Path) -> dict[str, Any] | None:
    try:
        opt = R.coverage_optimum
    except FileNotFoundError:
        return None
    tubes = tube_status(R)
    rows = []
    for cls, d in opt.get("classes", {}).items():
        for _w, v in d.items():
            rows.append(
                {
                    "Class": cls.replace("_", " "),
                    "T_r (K)": _f(v["T_r_K"], 0),
                    "theta* (dischargeable)": _f(v["theta_optimum"]),
                    "D at theta* (wt%) median [90 %]": f"{_f(v['D_dischargeable_at_optimum']['q50'])} [{_f(v['D_dischargeable_at_optimum']['q05'])}, {_f(v['D_dischargeable_at_optimum']['q95'])}]",
                    "theta* (released)": _f(v["theta_optimum_released"]),
                    "Released at theta* (wt%) median [90 %]": f"{_f(v['D_released_at_optimum']['q50'])} [{_f(v['D_released_at_optimum']['q05'])}, {_f(v['D_released_at_optimum']['q95'])}]",
                    "Saturation (wt%)": _f(v["D_dischargeable_at_saturation"]["q50"]),
                    "Saturation pathways": _saturation_label(cls, tubes),
                }
            )
    return _write(
        pd.DataFrame(rows),
        "tabS5_coverage_optimum",
        out,
        caption(
            "W4 dischargeable capacity against charging coverage: the optimum coverage and the capacity there with 90 % intervals per class and release temperature, beside the registered saturation value (reported quantity; the H4 decision rests on saturation). No optimum is given where the median capacity is zero at every coverage. Rows marked sheet proxy repeat the saturation pathways of the sheet and are not results about the tube.",
            R.inputs,
            flags_for(
                [
                    "tier1_barriers",
                    "cluster_edge",
                    "coverage_model",
                    "barrier_prior",
                    "tube_proxy",
                    "tube_own",
                    "zero_point_binding",
                ]
            ),
        ),
        "tab:coverage",
        font=r"\tiny",
    )


MAIN = (t1_windows, t2_catalogue, t3_class_energies, t4_bounds, t5_hypotheses, t6_benchmarks)
SUPPLEMENTARY = (st_convergence, st_published, st_corpus, st_sobol, st_coverage_optimum)


def make_all(out: Path) -> list[dict[str, Any]]:
    records = []
    for fn in (*MAIN, *SUPPLEMENTARY):
        rec = fn(Results(), out)
        if rec is not None:
            records.append(rec)
    return records


__all__ = ["MAIN", "SUPPLEMENTARY", "make_all"]

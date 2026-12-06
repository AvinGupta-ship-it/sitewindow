"""Manuscript 1 figures (manual Section 13.1) and the supplementary figures, each generated from
the cached result files with a caption that carries the result hashes, the tier label and the
preliminary inputs taken from the status flags."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sitewindow.constants import EV_TO_KJ_PER_MOL, K_B_EV, M_C_AMU, M_H_AMU
from sitewindow.defects.raman import id_ig_ratio
from sitewindow.figures.common import (
    COLUMN_IN,
    DOUBLE_IN,
    OKABE_ITO,
    apply_style,
    band,
    caption,
    panel_label,
    save,
)
from sitewindow.figures.data import Results
from sitewindow.figures.statements import OWN, on_proxy, tube_status
from sitewindow.figures.status import flags_for
from sitewindow.theory.entropy import DEFAULT_MODEL_SET
from sitewindow.theory.selection import selected_entropy
from sitewindow.theory.window import (
    W1,
    W2,
    W3,
    heterogeneity_threshold,
    occupancy,
    optimum_energy,
    swing,
)

W4_T = (358.15, 423.15, 473.15, 573.15)
CLASS_ORDER = (
    "basal",
    "monovacancy",
    "divacancy_585",
    "divacancy_555777",
    "stone_wales",
    "edge_zigzag",
    "edge_armchair",
    "epoxide",
    "hydroxyl",
    "carbonyl_pair",
    "carboxyl",
    "cnt_armchair",
    "cnt_zigzag",
    "mixed_vacancy_cnt",
    "mixed_sw_cnt",
)
CLASS_LABEL = {
    "basal": "basal",
    "monovacancy": "monovacancy",
    "divacancy_585": "divacancy 5-8-5",
    "divacancy_555777": "divacancy 5-5-7-7",
    "stone_wales": "Stone-Wales",
    "edge_zigzag": "zigzag edge",
    "edge_armchair": "armchair edge",
    "epoxide": "epoxide",
    "hydroxyl": "hydroxyl",
    "carbonyl_pair": "carbonyl pair",
    "carboxyl": "carboxyl",
    "cnt_armchair": "armchair tubes",
    "cnt_zigzag": "zigzag tubes",
    "mixed_vacancy_cnt": "tube vacancy",
    "mixed_sw_cnt": "tube Stone-Wales",
}


def _curve_label(R: Results, name: str) -> str:
    """Legend label of a class, stating the saturation source of a tube."""
    label = CLASS_LABEL.get(_base(name), name)
    if not name.startswith("cnt_"):
        return label
    st = tube_status(R).get(name, {})
    source = "sheet proxy" if st.get("source") != OWN else f"own pathways, {st.get('tier')}"
    return f"{label.replace('tubes', 'tube')} {name.rsplit('_d', 1)[1]} nm ({source})"


def _tube_curves(R: Results) -> list[tuple[str, str]]:
    """The narrowest tube of each chirality with its colour, grey while on the sheet proxy."""
    st = tube_status(R)
    out = []
    for cls, c in (("cnt_armchair", OKABE_ITO[2]), ("cnt_zigzag", OKABE_ITO[6])):
        names = sorted(
            (n for n in st if n.startswith(cls)), key=lambda n: float(n.rsplit("_d", 1)[1])
        )
        if names:
            out.append((names[0], "0.6" if on_proxy(R, names[0]) else c))
    return out


def _base(name: str) -> str:
    return name.split("_d")[0] if name.startswith("cnt_") else name


def _release_boundary(T: np.ndarray, nu: float, tau: float = 1.0e3, eta: float = 0.9) -> np.ndarray:
    """Barrier at which a first-order step releases eta within tau at T."""
    return K_B_EV * T * np.log(nu * tau / -np.log(1.0 - eta))


# ----------------------------------------------------------------------------- figure 1
def fig1(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    model = selected_entropy()
    fig, axes = plt.subplots(
        1, 3, figsize=(DOUBLE_IN, 3.1), gridspec_kw={"width_ratios": [1.2, 1.0, 1.2]}
    )
    ax = axes[0]
    eps = np.linspace(-30.0, 0.0, 400) / EV_TO_KJ_PER_MOL
    for w, c in zip((W1, W2, W3), OKABE_ITO):
        ds = np.array([float(swing(e, w, model)) for e in eps])
        ax.plot(eps * EV_TO_KJ_PER_MOL, ds, color=c, label=w.name)
        es, eta = optimum_energy(w, model)
        ax.plot([es * EV_TO_KJ_PER_MOL], [eta], "o", color=c, ms=4)
        ec = heterogeneity_threshold(-5.8 / EV_TO_KJ_PER_MOL, w, model)
        if ec is not None:
            ax.axvline(ec * EV_TO_KJ_PER_MOL, color=c, lw=0.7, ls=":")
    ax.set_xlabel(r"site energy $\varepsilon$ (kJ mol$^{-1}$ per H$_2$)")
    ax.set_ylabel(r"swing $\Delta\theta$")
    ax.legend(loc="upper left")
    panel_label(ax, "a")
    ax = axes[1]
    T = np.linspace(250.0, 700.0, 200)
    for nu, ls, lab in (
        (1e12, ":", r"$\nu=10^{12}$ s$^{-1}$"),
        (1e13, "-", r"$10^{13}$"),
        (1e14, "--", r"$10^{14}$"),
    ):
        ax.plot(T, _release_boundary(T, nu), color=OKABE_ITO[4], ls=ls, label=lab)
    ax.fill_between(T, 0, _release_boundary(T, 1e13), color=OKABE_ITO[4], alpha=0.12)
    ax.set_xlabel(r"release temperature $T_r$ (K)")
    ax.set_ylabel(r"release barrier $E_d^\dagger$ (eV)")
    ax.set_ylim(0.5, 2.6)
    ax.text(300, 0.7, "admissible\n(f ≥ 0.9 in 10³ s)", fontsize=7)
    ax.legend(loc="upper left", title="prefactor")
    panel_label(ax, "b")
    ax = axes[2]
    cal = R.calibrated
    ph = R.physisorption
    rows = []
    for cls in CLASS_ORDER:
        sub = cal[
            (cal.site_class == cls) & (cal.quantity == "E_bind_H_half_H2") & (cal.tier == "T2")
        ]
        if len(sub):
            rows.append(
                (
                    CLASS_LABEL.get(cls, cls),
                    float(sub.calibrated_mean_T1_eV.min()),
                    float(sub.calibrated_mean_T1_eV.max()),
                    "atomic",
                )
            )
    phys = ph[(ph.quantity == "E_bind_H2") & ph.temperature_K.between(290, 300)]
    for cls, g in phys.groupby("site_class"):
        rows.append(
            (f"{cls} (H$_2$)", float(g.value_eV.min()), float(g.value_eV.max()), "molecular")
        )
    y = np.arange(len(rows))
    for i, (_lab, lo, hi, ch) in enumerate(rows):
        ax.plot(
            [lo - 0.01, hi + 0.01],
            [i, i],
            color=OKABE_ITO[0] if ch == "atomic" else OKABE_ITO[1],
            lw=3.5,
            solid_capstyle="butt",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6)
    ax.axvspan(-0.15, 0.0, color=OKABE_ITO[2], alpha=0.15)
    ax.set_xlabel(r"$\varepsilon$ (eV per H vs ½H$_2$, or per H$_2$)")
    ax.set_xlim(-2.8, 1.2)
    panel_label(ax, "c")
    fig.tight_layout()
    text = f"The operating window and the landscape gap. (a) Swing of the Langmuir occupancy between charging and release for W1, W2 and W3 under the selected entropy model ({model.name.replace('_', ' ')}), with the optimum energy marked by a point and the heterogeneity threshold of a basal site by a dotted line. (b) The admissibility boundary of first-order release within 10³ s (release fraction at least 0.9) in the plane of release barrier and release temperature for prefactors of 10¹², 10¹³ and 10¹⁴ s⁻¹. (c) Calibrated site-energy ranges of the chemisorption classes (per H relative to ½H₂, orange) and of the physisorption geometries (per H₂, blue) on one axis; the shaded band marks the molecular window of W1 and W2."
    return save(
        fig,
        "fig1_window_and_landscape",
        out,
        caption(text, R.inputs, flags_for(["anchors", "anchors_awaiting"])),
    )


# ----------------------------------------------------------------------------- figure 2
def fig2(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    cal = R.calibrated
    anchors = R.anchors
    kin = R.kinetics_report
    fig, axes = plt.subplots(
        1, 3, figsize=(DOUBLE_IN, 2.7), gridspec_kw={"width_ratios": [1.5, 1.0, 0.9]}
    )
    ax = axes[0]
    labels = []
    for cls in CLASS_ORDER:
        sub = cal[
            (cal.site_class == cls) & (cal.quantity == "E_bind_H_half_H2") & (cal.tier == "T2")
        ]
        if sub.empty:
            continue
        labels.append(CLASS_LABEL.get(cls, cls))
        k = len(labels) - 1
        rng = np.random.default_rng(k)
        draws = np.concatenate(
            [
                rng.normal(m, s, 400)
                for m, s in zip(sub.calibrated_mean_T1_eV, sub.calibrated_sd_T1_eV)
            ]
        )
        parts = ax.violinplot(
            [draws], positions=[k], widths=0.8, showmedians=True, showextrema=False
        )
        for b in parts["bodies"]:
            b.set_facecolor(OKABE_ITO[0])
            b.set_alpha(0.5)
        a = anchors[
            (anchors.site_class == cls)
            & (anchors.quantity == "E_bind_H_half_H2")
            & (anchors.engine.str.contains("D3"))
        ]
        if len(a):
            ax.plot(np.full(len(a), k), a.value_eV, "k_", ms=10, mew=1.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=6.5)
    ax.set_ylabel(r"$\varepsilon$ (eV per H vs ½H$_2$)")
    ax.axhline(0, color="0.6", lw=0.6)
    panel_label(ax, "a")
    ax = axes[1]
    bars = [(k, v) for k, v in kin.get("barriers", {}).items() if not k.startswith("physisorption")]
    bars.sort(key=lambda kv: kv[1]["value_eV"])
    for i, (_k, v) in enumerate(bars):
        col = OKABE_ITO[4] if v.get("saddle_located") else OKABE_ITO[5]
        ax.errorbar(
            v["value_eV"],
            i,
            xerr=v.get("sigma_independent_eV", 0.05),
            fmt="o",
            color=col,
            ms=3,
            capsize=1.5,
        )
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels(
        [
            k.replace("basal/", "")
            .replace("cnt_armchair/", "tube ")
            .replace("monovacancy/", "vacancy ")
            .replace("@d=", " ")
            .replace("_", " ")
            for k, _ in bars
        ],
        fontsize=5.5,
    )
    ax.set_xlabel(r"release barrier $E_d^\dagger$ (eV)")
    panel_label(ax, "b")
    ax = axes[2]
    for cls, c, lab in (
        ("cnt_armchair", OKABE_ITO[2], "armchair exterior"),
        ("cnt_zigzag", OKABE_ITO[6], "zigzag exterior"),
    ):
        sub = cal[
            (cal.site_class == cls)
            & (cal.quantity == "E_bind_H_half_H2")
            & (cal.tier == "T2")
            & (cal.site_id.str.contains("exterior"))
            & (cal.n_H == 1)
        ]
        if len(sub):
            inv = sub.curvature_inv_nm.to_numpy()
            ax.errorbar(
                inv,
                sub.calibrated_mean_T1_eV,
                yerr=1.645 * sub.calibrated_sd_T1_eV,
                fmt="o",
                color=c,
                ms=3,
                label=lab,
                capsize=1.5,
            )
    basal = cal[
        (cal.site_class == "basal")
        & (cal.quantity == "E_bind_H_half_H2")
        & (cal.tier == "T2")
        & (cal.n_H == 1)
    ]
    if len(basal):
        ax.axhline(
            float(basal.calibrated_mean_T1_eV.iloc[0]),
            color="k",
            lw=0.7,
            ls="--",
            label="basal monomer",
        )
    ax.set_xlabel(r"curvature $1/d$ (nm$^{-1}$)")
    ax.set_ylabel(r"$\varepsilon$ (eV per H vs ½H$_2$)")
    ax.legend(fontsize=6)
    panel_label(ax, "c")
    fig.tight_layout()
    text = "Calibrated site-energy landscape. (a) Posterior distributions of the chemisorption site energy per class on the Tier-1 scale (per H relative to ½H₂; every Tier-2 record of the class pooled through its calibrated mean and standard deviation), with the Tier-1 anchors as black ticks. (b) Release barriers entering the forward model with their independent uncertainties; located saddles in blue, path maxima in vermilion. (c) The curvature series of the exterior monomer on armchair and zigzag tubes against inverse diameter, 90 % intervals, with the basal monomer as the dashed line."
    return save(
        fig,
        "fig2_landscape",
        out,
        caption(
            text,
            R.inputs,
            flags_for(
                [
                    "anchors",
                    "anchors_awaiting",
                    "tier1_barriers",
                    "cluster_edge",
                    "zero_point_binding",
                ]
            ),
        ),
    )


# ----------------------------------------------------------------------------- figure 3
def fig3(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    rg = R.regime
    eps = np.sort(rg.eps_half_H2_eV.unique())
    E = np.sort(rg.E_release_eV.unique())
    piv = lambda col: (
        rg.pivot(index="E_release_eV", columns="eps_half_H2_eV", values=col)
        .reindex(index=E, columns=eps)
        .to_numpy()
    )  # noqa: E731
    model = selected_entropy()
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_IN, 2.6), sharey=True)
    panels = [
        ("W1, charging admissible", piv("D_deliverable_W1_upper_wt"), piv("mechanism_W1")),
        ("W2, charging admissible", None, None),
        ("W4 at 473 K, dischargeable", piv("D_dischargeable_W4_wt"), piv("mechanism_W4")),
    ]
    # W2: dissociative swing of a saturated-site landscape from the same grid
    from sitewindow.evaluate.capacity import atomic_entropy_eV_K

    ds_c, ds_r = atomic_entropy_eV_K(W2.T_c, W2.P_c), atomic_entropy_eV_K(W2.T_r, W2.P_r)
    th_c = np.array(
        [
            float(occupancy(e, W2.T_c, W2.P_c, model, channel="atomic", delta_s_atomic_eV_K=ds_c))
            for e in eps
        ]
    )
    th_r = np.array(
        [
            float(occupancy(e, W2.T_r, W2.P_r, model, channel="atomic", delta_s_atomic_eV_K=ds_r))
            for e in eps
        ]
    )
    sw = np.clip(th_c - th_r, 0, None)
    rel = np.array(
        [[-np.expm1(-1e13 * np.exp(-e / (K_B_EV * W2.T_r)) * W2.tau_r) for _ in eps] for e in E]
    )
    D_w2 = 100.0 * sw[None, :] * (rel >= W2.eta_r) * M_H_AMU / (M_C_AMU + th_c[None, :] * M_H_AMU)
    panels[1] = ("W2, charging admissible", D_w2, None)
    vmax = max(np.nanmax(p[1]) for p in panels if p[1] is not None)
    ev = R.evaluation_report
    classes = ev.get("classes", {})
    kin = R.kinetics_report.get("barriers", {})
    for ax, (title, D, mech), lab in zip(axes, panels, "abc"):
        im = ax.pcolormesh(eps, E, D, cmap="viridis", vmin=0, vmax=vmax, shading="auto")
        if mech is not None:
            codes = {
                "thermodynamic": 0,
                "kinetic_charge": 1,
                "kinetic_release": 2,
                "mass_limited": 3,
            }
            M = np.vectorize(lambda s, codes=codes: codes.get(str(s), -1))(mech)
            ax.contour(eps, E, M, levels=[0.5, 1.5, 2.5], colors="white", linewidths=0.6)
        for name, cl in classes.items():
            sites = cl.get("sites", [])
            if not sites:
                continue
            e_mean = float(np.mean([s["eps_mean_eV"] for s in sites]))
            base = _base(name)
            barrier = None
            proxy = False
            if base == "basal" and "basal/graphane_pair_recomb" in kin:
                barrier = kin["basal/graphane_pair_recomb"]["value_eV"]
            elif base in ("cnt_armchair", "cnt_zigzag"):
                own = (ev.get("tube_saturation") or {}).get(name) or {}
                pair = (own.get("barriers") or {}).get("graphane_pair_recomb")
                if pair is not None:
                    barrier = pair["value_eV"]
                elif "basal/graphane_pair_recomb" in kin:
                    barrier = kin["basal/graphane_pair_recomb"]["value_eV"]
                    proxy = True
            elif base == "monovacancy" and "monovacancy/dangling_pair_recomb" in kin:
                barrier = kin["monovacancy/dangling_pair_recomb"]["value_eV"]
            elif cl.get("barrier_prior"):
                barrier = float(np.mean(cl["barrier_prior"]))
            if barrier is not None and eps.min() <= e_mean <= eps.max():
                marker = "o" if barrier <= E.max() else "^"
                ax.plot(
                    e_mean,
                    min(barrier, E.max()),
                    marker,
                    mfc="none" if proxy else "white",
                    mec="0.7" if proxy else "k",
                    ms=3.5,
                    mew=0.6,
                    clip_on=False,
                )
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel(r"$\varepsilon$ (eV per H vs ½H$_2$)")
        panel_label(ax, lab)
    axes[0].set_ylabel(r"$E_d^\dagger$ (eV)")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("capacity (wt%)")
    text = "Deliverable-capacity maps of a homogeneous atomic-channel landscape with one site per carbon over site energy and release barrier. (a) W1 and (b) W2 with the charging taken as admissible (the upper bound of the dissociative swing), (c) W4 at 473 K, the dischargeable capacity. White contours separate the limiting mechanisms (thermodynamic, kinetic charge, kinetic release, mass). Points mark the class centroids: the mean calibrated site energy against the class's W4 release barrier (triangles at the top edge where the barrier exceeds the plotted range; the graphane pair for the sheet at saturation, the tube's own chair pair where computed and otherwise the sheet's as a proxy, drawn open and grey, the dangling-bond pair for the vacancy, the prior midpoint for classes without a computed pathway)."
    return save(
        fig,
        "fig3_capacity_maps",
        out,
        caption(
            text,
            R.inputs,
            flags_for(
                [
                    "tier1_barriers",
                    "cluster_edge",
                    "barrier_prior",
                    "tube_proxy",
                    "tube_own",
                    "zero_point_binding",
                ]
            ),
        ),
    )


# ----------------------------------------------------------------------------- figure 4
def fig4(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    t = R.class_capacity
    pops = R.populations
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.8))
    ax = axes[0]
    sheet = t[
        (~t.whole_material)
        & (t.window == "W4_473")
        & (~t.x_label.isin(["L_D_min_1nm", "L_D_min_2nm"]))
    ]
    for (cls, g), c in zip(sheet.groupby("class"), OKABE_ITO * 2):
        g = g.sort_values("x_c")
        ax.plot(
            g.x_c * 1e3, g.D_dischargeable_q95, color=c, lw=1.0, label=CLASS_LABEL.get(cls, cls)
        )
        ax.plot(g.x_c * 1e3, g.D_dischargeable_q50, color=c, lw=1.6, ls="--")
    x_am = 1.0 / (np.pi * 38.2)
    ax.axvline(x_am * 1e3, color="k", lw=0.7, ls=":")
    ax.axvline(x_am * 1e3 / 4, color="k", lw=0.7, ls=":")
    ax.set_xlabel(r"defect density $x_c$ (10$^{-3}$ per carbon)")
    ax.set_ylabel("dischargeable capacity, W4 473 K (wt%)")
    ax.legend(fontsize=5.5, ncol=2)
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    ticks = np.array([0.5, 1.0, 2.0, 4.0, x_am * 1e3])
    top.set_xticks(ticks)
    top.set_xticklabels(
        [f"{float(id_ig_ratio(1.0 / np.sqrt(np.pi * t * 1e-3 * 38.2), 2.41)):.2f}" for t in ticks],
        fontsize=6.5,
    )
    top.set_xlabel(r"$I_D/I_G$ at 2.41 eV of the mean inter-defect distance", fontsize=7)
    top.spines["top"].set_visible(True)
    panel_label(ax, "a")
    ax = axes[1]
    for E, c in zip((80.0, 100.0, 200.0), OKABE_ITO[3:]):
        g = pops[(pops.material == "graphene") & (pops.E_keV == E)].sort_values("fluence_e_nm2")
        ax.plot(g.fluence_e_nm2, g.x_total_q50 * 1e3, color=c, label=f"{E:.0f} keV")
        band(ax, g.fluence_e_nm2, g.x_total_q05 * 1e3, g.x_total_q95 * 1e3, c)
    ax.axhline(x_am * 1e3, color="k", lw=0.7, ls=":")
    ax.axhline(x_am * 1e3 / 4, color="k", lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 50)
    ax.set_xlabel(r"fluence (e$^-$ nm$^{-2}$)")
    ax.set_ylabel(r"total defect density $x_{tot}$ (10$^{-3}$ per carbon)")
    ax.legend(fontsize=6.5, title="graphene")
    panel_label(ax, "b")
    fig.tight_layout()
    text = "Class-resolved capacity versus defect density and the irradiation populations. (a) Dischargeable capacity under W4 at 473 K of the sheet defect classes against their defect density up to the amorphization bound (dotted lines at L_D,min of 2 and 1 nm): posterior medians dashed and 95th percentiles solid; the top axis gives the Raman I_D/I_G at 2.41 eV of the corresponding mean inter-defect distance. (b) Total defect density of electron-irradiated graphene against fluence at 80, 100 and 200 keV from the rate equations (medians with 90 % bands), with the two amorphization bounds dotted."
    return save(
        fig,
        "fig4_class_capacity_populations",
        out,
        caption(
            text,
            R.inputs,
            flags_for(
                [
                    "tier1_barriers",
                    "cluster_edge",
                    "barrier_prior",
                    "coverage_model",
                    "zero_point_binding",
                ]
            ),
        ),
    )


# ----------------------------------------------------------------------------- figure 5
def fig5(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    rel = R.kinetics_release
    tpd = R.kinetics_tpd
    reg = R.benchmarks_registry
    fig, axes = plt.subplots(
        1, 2, figsize=(DOUBLE_IN, 2.6), gridspec_kw={"width_ratios": [0.8, 1.4]}
    )
    ax = axes[0]
    tubes = rel[rel.network.str.startswith("cnt_") & (rel.isotope == "H")].sort_values(
        "diameter_nm"
    )
    ax.errorbar(
        tubes.diameter_nm,
        tubes.T90_q50_K,
        yerr=[tubes.T90_q50_K - tubes.T90_q05_K, tubes.T90_q95_K - tubes.T90_q50_K],
        fmt="o",
        color=OKABE_ITO[2],
        capsize=2,
        label=r"$T_{90}$ (10³ s)",
    )
    ax.errorbar(
        tubes.diameter_nm,
        tubes.T99_q50_K,
        fmt="s",
        color=OKABE_ITO[5],
        label=r"$T_{99}$ under the ramp",
    )
    ax.axhline(
        float(reg["B6"]["reference"]["complete_release_below_K"]),
        color="k",
        lw=0.8,
        ls="--",
        label="B6: complete release below 900 K",
    )
    ax.set_xlabel("tube diameter (nm)")
    ax.set_ylabel("temperature (K)")
    ax.legend(fontsize=6)
    panel_label(ax, "a")
    ax = axes[1]
    for iso, c in (("H", OKABE_ITO[0]), ("D", OKABE_ITO[1])):
        g = tpd[tpd.isotope == iso]
        if g.empty:
            continue
        ax.plot(g.T_K, g.rate_q50, color=c, label=f"{iso}₂ (median)")
        band(ax, g.T_K, g.rate_q05, g.rate_q95, c)
    for key, c in (("H2", OKABE_ITO[0]), ("D2", OKABE_ITO[1])):
        for Tp in reg["B5"]["reference"][key]:
            ax.axvline(Tp, color=c, lw=0.8, ls=":")
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel(r"H$_2$ release rate per K (arbitrary)")
    ax.set_xlim(300, 800)
    ax.legend(fontsize=6.5)
    panel_label(ax, "b")
    fig.tight_layout()
    text = "Curvature and kinetics against the desorption benchmarks. (a) Release temperature T₉₀ of the exterior ortho dimers of the computed armchair tubes within 10³ s (90 % intervals) and the complete-release temperature under the 1 K s⁻¹ ramp, against the complete-release criterion of benchmark B6. (b) Predicted thermal desorption spectra of H₂ and D₂ from the basal dimer populations of graphite under a 1 K s⁻¹ ramp (median and 90 % band) with the peak temperatures of benchmark B5 as dotted lines."
    return save(
        fig,
        "fig5_kinetics_benchmarks",
        out,
        caption(text, R.inputs, flags_for(["tier1_barriers", "benchmark_B5", "benchmark_B6"])),
    )


# ----------------------------------------------------------------------------- figure 6
def fig6(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    corpus = R.aed_corpus
    dist = R.aed_distributions
    meta = R.material_metadata.get("materials", [])
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_IN, 2.6))
    ax = axes[0]
    conv = corpus[corpus.label.astype(str) != "unconverged"] if "label" in corpus else corpus
    picks = []
    for cls in ("graphitic", "activated_carbon", "SWCNT", "carbon_other"):
        g = conv[conv.material_class == cls]
        if len(g):
            picks.append(g.sort_values("n_temperatures", ascending=False).iloc[0])
    for r, c in zip(picks[:4], OKABE_ITO):
        d = dist[dist.material_id == r.material_id].sort_values("eps_kJ_mol")
        ax.plot(d.eps_kJ_mol, d.w_mean, color=c, label=str(r.adsorbent_name)[:22])
        band(ax, d.eps_kJ_mol, d.w_q05, d.w_q95, c)
    ax.set_xlabel(r"site energy (kJ mol$^{-1}$ per H$_2$)")
    ax.set_ylabel("site-capacity weight")
    ax.legend(fontsize=5.5)
    panel_label(ax, "a")
    ax = axes[1]
    for w, c in (("W1", OKABE_ITO[0]), ("W2", OKABE_ITO[1]), ("W3", OKABE_ITO[2])):
        ax.hist(
            conv[f"occupancy_{w}_mean"].dropna(),
            bins=20,
            range=(0, 1),
            histtype="step",
            color=c,
            label=w,
            lw=1.2,
        )
    ax.set_xlabel("window-occupying fraction of site capacity")
    ax.set_ylabel("materials")
    ax.legend(fontsize=6.5)
    panel_label(ax, "b")
    ax = axes[2]
    cor = R.corpus
    pts = []
    for m in meta:
        if not m.get("bet_area_m2_g"):
            continue
        rows = cor[
            (cor.adsorbent_hashkey == m["adsorbent_hashkey"])
            & (cor.doi.str.lower() == str(m["doi"]).lower())
            & (cor.temperature_K.between(76, 78))
        ]
        best = 0.0
        for _, r in rows.iterrows():
            P = np.asarray(r.pressure_bar)
            L = np.asarray(r.loading_mol_kg)
            if len(P) and P.max() >= 10 and str(r.adsorption_units) != "cm3(STP)/g":
                best = max(best, float(np.max(L[P <= 50])) * 2.016 / 10.0)  # wt%
        if best > 0:
            pts.append(
                (
                    float(m["bet_area_m2_g"]),
                    best,
                    m.get("value_source", "primary"),
                    m["adsorbent_name"],
                )
            )
    for a, wt, src, name in pts:
        ax.plot(a, wt, "o" if src == "primary" else "s", color=OKABE_ITO[4], ms=5)
        ax.annotate(name, (a, wt), fontsize=5.5, xytext=(3, 3), textcoords="offset points")
    A = np.linspace(0, 3200, 10)
    lo, hi = R.benchmarks_registry["B7"]["reference"]["interval"]
    band(
        ax,
        A,
        lo * A / 1000,
        hi * A / 1000,
        OKABE_ITO[7],
        alpha=0.12,
        label=f"B7 interval {lo} to {hi} wt% per 1000 m² g⁻¹",
    )
    ax.set_xlabel(r"BET area (m$^2$ g$^{-1}$)")
    ax.set_ylabel("77 K excess uptake (wt%)")
    ax.set_xlim(0, 3200)
    ax.set_ylim(0, 7)
    ax.legend(fontsize=6)
    panel_label(ax, "c")
    fig.tight_layout()
    text = "Corpus evidence. (a) Posterior adsorption-energy distributions (mean and 90 % band of the site-capacity weights) of representative carbons of the converged corpus, one per material class. (b) Distribution over the converged materials of the fraction of site capacity whose energy lies inside the windows W1, W2 and W3. (c) Excess uptake at 77 K (the largest value at or below 50 bar) against the registered BET area for the materials whose area was read in a primary (circles) or a secondary (square) source, with the interval of benchmark B7 shaded."
    return save(fig, "fig6_corpus", out, caption(text, R.inputs, []))


# ----------------------------------------------------------------------------- figure 7
def fig7(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    par = R.pareto
    th = R.theory_tables
    cf = R.counterfactual_barriers
    ev = R.evaluation_report
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_IN, 2.6))
    ax = axes[0]
    sm = par[(par.kind == "stability_margin") & (par.window == "W4_473")]
    if len(sm):
        ax.scatter(
            sm.stability_margin * 1e3, sm.D_wt, s=8, color="0.6", label="classes at their densities"
        )
        fr = sm[sm.frontier]
        if len(fr):
            ax.scatter(
                fr.stability_margin * 1e3,
                fr.D_wt,
                s=18,
                color=OKABE_ITO[5],
                label="Pareto frontier",
            )
    ax.set_xlabel(r"stability margin $x_{amorph}-x_c$ (10$^{-3}$ per carbon)")
    ax.set_ylabel("dischargeable capacity, W4 473 K (wt%)")
    ax.set_ylim(bottom=-0.02 if len(sm) and sm.D_wt.max() <= 0 else None)
    ax.legend(fontsize=6, loc="upper right")
    panel_label(ax, "a")
    ax = axes[1]
    wins = ["W1", "W2", "W3"]
    width = 0.25
    for j, m in enumerate(DEFAULT_MODEL_SET):
        g = th[th.entropy_model == m.name].set_index("window")
        vals = [
            float(g.loc[w, "D_max_molecular_wt_percent"]) if w in g.index else np.nan for w in wins
        ]
        ax.bar(
            np.arange(len(wins)) + (j - 1) * width,
            vals,
            width,
            color=OKABE_ITO[j],
            label=m.name.replace("_", " "),
        )
    ax.set_xticks(range(len(wins)))
    ax.set_xticklabels(wins)
    ax.set_ylabel(r"$D_{max}$ molecular (wt%, 2630 m$^2$ g$^{-1}$)")
    ax.axhline(
        ev["bounds_by_window"]["W1"]["atomic_ceiling_wt"],
        color="k",
        lw=0.7,
        ls="--",
        label="atomic ceiling (CH)",
    )
    ax.set_ylim(0, ev["bounds_by_window"]["W1"]["atomic_ceiling_wt"] * 1.45)
    ax.legend(fontsize=6, loc="upper right")
    panel_label(ax, "b")
    ax = axes[2]
    for cls, c in (
        ("basal", OKABE_ITO[0]),
        *_tube_curves(R),
        ("monovacancy", OKABE_ITO[5]),
        ("stone_wales", OKABE_ITO[6]),
    ):
        g = cf[cf["class"] == cls].sort_values("delta_eV")
        if len(g):
            ax.plot(
                g.delta_eV,
                g.D_dischargeable_q50,
                "o-",
                color=c,
                label=f"{_curve_label(R, cls)} ({g.barrier_central_eV.iloc[0]:.2f} eV)",
            )
    ax.set_xlabel(r"barrier reduction $\delta$ (eV)")
    ax.set_ylabel("dischargeable capacity, W4 473 K (wt%)")
    ax.legend(fontsize=6)
    panel_label(ax, "c")
    fig.tight_layout()
    text = "Bound, frontier and counterfactuals. (a) Dischargeable capacity under W4 at 473 K of every class at every evaluated defect density against its stability margin to the amorphization bound; undominated points form the Pareto frontier (none when no class has a positive median capacity). (b) The variational bound D_max of the molecular channel for W1, W2 and W3 under the three entropy models at the selected areal density on 2630 m² g⁻¹, with the atomic ceiling of one hydrogen per carbon dashed. (c) Dischargeable capacity under W4 at 473 K when the central release barrier of a class is lowered by δ (the class's W4 barrier in the legend; a tube labelled sheet proxy repeats the barrier of the sheet and is drawn grey)."
    return save(
        fig,
        "fig7_bound_frontier_counterfactuals",
        out,
        caption(
            text,
            R.inputs,
            flags_for(
                [
                    "tier1_barriers",
                    "cluster_edge",
                    "barrier_prior",
                    "tube_proxy",
                    "tube_own",
                    "zero_point_binding",
                ]
            ),
        ),
    )


# ----------------------------------------------------------------------------- supplementary
def figS_convergence(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    v = R.convergence.get("variants", {})
    names = [k for k in v if k != "base"]
    deltas = [v[k]["delta_vs_base_PBE_eV"] for k in names]
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.2))
    ax.bar(range(len(names)), deltas, color=OKABE_ITO[4])
    ax.axhline(0.02, color="k", ls="--", lw=0.7)
    ax.axhline(-0.02, color="k", ls="--", lw=0.7)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("_", " ") for n in names], rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("change of the PBE binding energy (eV)")
    fig.tight_layout()
    text = "Tier-1 convergence of the basal-monomer binding energy from the production protocol (5×5 cell, 500 eV, 4×4×1 k-mesh, 15 Å vacuum): the change for each variant, with the 0.02 eV bound of acceptance criterion B1 dashed."
    return save(fig, "figS1_tier1_convergence", out, caption(text, R.inputs, []))


def figS_calibration(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    cal = R.calibration_report
    pairs = pd.DataFrame(cal["T2"]["anchor_pairs"])
    loo = pd.DataFrame(cal["T2"]["loo"].get("anchors", []))
    pt = cal["T2"]["calibration"]["pooled_transfer"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.6))
    ax = axes[0]
    ax.scatter(pairs.E_t, pairs.E_T1, s=14, color=OKABE_ITO[4])
    for _, r in pairs.iterrows():
        ax.annotate(
            str(r.site_class).replace("_", " "),
            (r.E_t, r.E_T1),
            fontsize=5,
            xytext=(3, 2),
            textcoords="offset points",
        )
    x = np.linspace(min(pairs.E_t.min(), -5.2), 0.5, 10)
    ax.plot(
        x,
        pt["a_eV"] + pt["b"] * x,
        color="k",
        lw=0.8,
        label=f"E_T1 = {pt['a_eV']:.3f} + {pt['b']:.3f} E_T2",
    )
    ax.set_xlabel("Tier-2 energy (eV)")
    ax.set_ylabel("Tier-1 anchor (eV)")
    ax.legend(fontsize=6.5)
    panel_label(ax, "a")
    ax = axes[1]
    ax.set_xlabel("Tier-1 anchor (eV)")
    ax.set_ylabel("leave-one-anchor-out prediction (eV)")
    if len(loo):
        ax.errorbar(
            loo.E_T1,
            loo.predicted,
            yerr=1.645 * loo.sd,
            fmt="o",
            color=OKABE_ITO[2],
            capsize=1.5,
            ms=3,
        )
        lim = [
            min(loo.E_T1.min(), loo.predicted.min()) - 0.3,
            max(loo.E_T1.max(), loo.predicted.max()) + 0.3,
        ]
        ax.plot(lim, lim, color="k", lw=0.7)
        ax.set_title(
            f"coverage {cal['T2']['loo']['coverage']:.2f} over {cal['T2']['loo']['n']} anchors",
            fontsize=7.5,
        )
    else:
        ax.set_title("fewer than two anchor pairs: nothing to withhold", fontsize=7.5)
    panel_label(ax, "b")
    fig.tight_layout()
    text = "Multi-fidelity calibration. (a) Tier-1 anchors against the Tier-2 energy of the same configuration (same-cell pairs where the anchor-cell table holds one) with the pooled linear transfer. (b) Leave-one-anchor-out predictions with 90 % intervals against the withheld anchors."
    return save(
        fig,
        "figS2_calibration",
        out,
        caption(text, R.inputs, flags_for(["anchors", "anchors_awaiting"])),
    )


def figS_sobol(R: Results, out: Path) -> dict[str, Any] | None:
    apply_style()
    sob = R.sobol
    if not sob:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.5))
    for ax, (key, lab) in zip(
        axes, (("A_molecular_isothermal_swing", "a"), ("B_atomic_basal_dimers_W4", "b"))
    ):
        study = sob[key]
        big = study["results_by_N"][max(study["results_by_N"], key=int)]
        names = list(big["ST"])
        y = np.arange(len(names))
        ax.barh(
            y + 0.2,
            [big["ST"][n] for n in names],
            0.4,
            xerr=[big["ST_conf"][n] for n in names],
            color=OKABE_ITO[4],
            label="total order",
        )
        ax.barh(
            y - 0.2,
            [big["S1"][n] for n in names],
            0.4,
            xerr=[big["S1_conf"][n] for n in names],
            color=OKABE_ITO[0],
            label="first order",
        )
        ax.set_yticks(y)
        ax.set_yticklabels([n.replace("_", " ") for n in names], fontsize=6.5)
        ax.set_xlabel("Sobol index")
        ax.set_title(
            ("molecular isothermal swing" if lab == "a" else "basal dimers under W4")
            + f" (N = {max(study['results_by_N'], key=int)})",
            fontsize=7.5,
        )
        ax.legend(fontsize=6)
        panel_label(ax, lab)
    fig.tight_layout()
    text = "Global sensitivity of the capacity: first- and total-order Sobol indices with 95 % bootstrap intervals for (a) the deliverable capacity of a homogeneous physisorption landscape under an isothermal pressure swing and (b) the dischargeable capacity of the basal dimer network under W4."
    return save(fig, "figS3_sobol", out, caption(text, R.inputs, flags_for(["tier1_barriers"])))


def figS_ppc(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    corpus = R.aed_corpus
    pvals, pits = [], []
    for mid in corpus.material_id:
        j = R.aed_material(str(mid))
        if j.get("ppc"):
            pvals.append(j["ppc"].get("chi2_p_value"))
            pits.append(j["ppc"].get("pit_coverage_90"))
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.3))
    axes[0].hist([p for p in pvals if p is not None], bins=20, range=(0, 1), color=OKABE_ITO[4])
    axes[0].set_xlabel("posterior predictive p-value")
    axes[0].set_ylabel("materials")
    panel_label(axes[0], "a")
    axes[1].hist([p for p in pits if p is not None], bins=20, range=(0, 1), color=OKABE_ITO[2])
    axes[1].set_xlabel("PIT coverage of the 90 % interval")
    panel_label(axes[1], "b")
    fig.tight_layout()
    text = "Posterior predictive checks of the corpus inversion over every material set: (a) the chi-squared posterior predictive p-value and (b) the coverage of the 90 % posterior predictive interval by the measured points (probability integral transform)."
    return save(fig, "figS4_posterior_predictive", out, caption(text, R.inputs, []))


def figS_entropy_models(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    wm = R.window_maps
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.4))
    sel = wm[np.isclose(wm.pressure_ratio, 20.0, rtol=0.05)]
    if sel.empty:
        r0 = wm.pressure_ratio.iloc[(wm.pressure_ratio - 20.0).abs().argsort().iloc[0]]
        sel = wm[wm.pressure_ratio == r0]
    for m, c in zip(DEFAULT_MODEL_SET, OKABE_ITO):
        g = sel[sel.entropy_model == m.name].sort_values("T_r_K")
        axes[0].plot(g.T_r_K, g.D_max_molecular_wt_percent, color=c, label=m.name.replace("_", " "))
        axes[1].plot(g.T_r_K, g.eps_star_kJ_mol, color=c)
    axes[0].set_xlabel(r"$T_r$ (K)")
    axes[0].set_ylabel(r"$D_{max}$ (wt%, isothermal, $P_c/P_r$ = 20)")
    axes[0].legend(fontsize=6.5)
    panel_label(axes[0], "a")
    axes[1].set_xlabel(r"$T_r$ (K)")
    axes[1].set_ylabel(r"$\varepsilon^*$ (kJ mol$^{-1}$)")
    panel_label(axes[1], "b")
    fig.tight_layout()
    text = "Entropy-model comparison on the window grid: (a) the molecular bound and (b) the optimum site energy against release temperature at a pressure ratio of 20 for the constant, harmonic-oscillator and two-dimensional-gas models."
    return save(fig, "figS5_entropy_models", out, caption(text, R.inputs, []))


def figS_knockon(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    k = R.knockon
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.5))
    for (name, f), c in zip(k["formulations"].items(), OKABE_ITO):
        E = sorted(float(x) for x in f["sigma_barn"])
        ax.plot(
            E,
            [f["sigma_barn"][str(e) if str(e) in f["sigma_barn"] else f"{e:.1f}"] for e in E],
            "o-",
            color=c,
            ms=3,
            label=name.replace("_", " "),
        )
    ref = k["reference"]
    ax.plot(
        [80, 100],
        [ref["sigma_80keV_barn"], ref["sigma_100keV_barn"]],
        "k*",
        ms=9,
        label="Meyer et al. 2012",
    )
    ax.axvline(k["static_onset_keV"], color="k", lw=0.7, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("beam energy (keV)")
    ax.set_ylabel("knock-on cross section (barn)")
    ax.legend(fontsize=5.5)
    fig.tight_layout()
    text = "Knock-on cross section of graphene against beam energy for the four thermal-smearing formulations at 300 K with the published endpoints of benchmark B9 (stars) and the static onset (dotted). The source's variance convention (corrected derivation 6.2) decides the benchmark; the first form is kept on record."
    return save(fig, "figS6_knockon_B9", out, caption(text, R.inputs, []))


def figS_raman(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    L = np.linspace(1.0, 25.0, 200)
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.4))
    ax.plot(
        L,
        id_ig_ratio(L, 2.41),
        color=OKABE_ITO[4],
        label="I_D/I_G at 2.41 eV (Cançado et al. 2011)",
    )
    ax.axvspan(1.0, 2.0, color=OKABE_ITO[5], alpha=0.15, label="amorphization bound interval")
    ax.set_xlabel(r"$L_D$ (nm)")
    ax.set_ylabel(r"$I_D/I_G$")
    ax.legend(fontsize=6)
    fig.tight_layout()
    text = "The Raman relation of benchmark B10 as implemented: I_D/I_G against the mean inter-defect distance at 2.41 eV, with the interval of the amorphization bound shaded."
    return save(fig, "figS7_raman_B10", out, caption(text, R.inputs, []))


def figS_ablations(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    kin = R.kinetics_report
    cal = R.calibrated
    corpus = R.aed_corpus
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_IN, 2.5))
    ax = axes[0]
    mf = kin["networks"]["basal"].get("model_form", {})
    full = mf.get("central_peaks_with_transformation_K", {}).get("H", [])
    direct = mf.get("central_peaks_direct_recombination_only_K", {}).get("H", [])
    ax.bar(
        np.arange(len(full)) - 0.2, full, 0.4, color=OKABE_ITO[4], label="with dimer transformation"
    )
    ax.bar(
        np.arange(len(direct)) + 0.2,
        direct,
        0.4,
        color=OKABE_ITO[5],
        label="direct recombination only",
    )
    for Tp in R.benchmarks_registry["B5"]["reference"]["H2"]:
        ax.axhline(Tp, color="k", lw=0.7, ls=":")
    ax.set_xticks(range(max(len(full), len(direct))))
    ax.set_xticklabels([f"peak {i + 1}" for i in range(max(len(full), len(direct)))])
    ax.set_ylabel("H₂ peak temperature (K)")
    ax.legend(fontsize=6)
    panel_label(ax, "a")
    ax = axes[1]
    sub = cal[(cal.quantity == "E_bind_H_half_H2") & (cal.tier == "T2")]
    ax.scatter(
        sub.calibrated_mean_T1_eV,
        sub.calibrated_mean_T0_eV - sub.calibrated_mean_T1_eV,
        s=6,
        color=OKABE_ITO[2],
    )
    ax.set_xlabel("Tier-1 scale (eV)")
    ax.set_ylabel("Tier-0 minus Tier-1 (eV)")
    panel_label(ax, "b")
    ax = axes[2]
    x, y = [], []
    for mid in corpus.material_id:
        s1 = R.aed_stage1(str(mid))
        s2 = R.aed_material(str(mid))
        if s1.get("mean_energy") and s2.get("mean_energy"):
            m1 = s1["mean_energy"]
            m2 = s2["mean_energy"]
            x.append(m1["q50"] if isinstance(m1, dict) else m1)
            y.append(m2["q50"] if isinstance(m2, dict) else m2)
    ax.scatter(x, y, s=8, color=OKABE_ITO[0])
    if x:
        lim = [min(min(x), min(y)), max(max(x), max(y))]
        ax.plot(lim, lim, color="k", lw=0.7)
    ax.set_xlabel("mean site energy, free error scales (kJ mol⁻¹)")
    ax.set_ylabel("hierarchical error scales (kJ mol⁻¹)")
    panel_label(ax, "c")
    fig.tight_layout()
    text = "Ablations. (a) Central H₂ peak temperatures of the basal spectra with and without the dimer transformation steps, against the B5 references (dotted). (b) The Tier-0 offset: difference between the Tier-0 and Tier-1 scales of every calibrated chemisorption record. (c) The measurement-error model of the corpus inversion: posterior mean site energy of each material with free error scales (stage 1) against the hierarchical error scales (stage 2)."
    return save(fig, "figS8_ablations", out, caption(text, R.inputs, flags_for(["tier1_barriers"])))


def figS_catalogue(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    cal = R.calibrated
    sub = cal[(cal.quantity == "E_bind_H_half_H2") & (cal.tier == "T2")].copy()
    sub["base"] = sub.site_class.astype(str)
    order = [c for c in CLASS_ORDER if c in set(sub.base)]
    fig, ax = plt.subplots(figsize=(DOUBLE_IN, 2.8))
    for i, cls in enumerate(order):
        g = sub[sub.base == cls]
        ax.errorbar(
            np.full(len(g), i) + np.linspace(-0.25, 0.25, len(g)),
            g.calibrated_mean_T1_eV,
            yerr=1.645 * g.calibrated_sd_T1_eV,
            fmt="o",
            ms=2.5,
            color=OKABE_ITO[i % 8],
            capsize=1,
            lw=0.6,
        )
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(
        [CLASS_LABEL.get(c, c) for c in order], rotation=50, ha="right", fontsize=6.5
    )
    ax.set_ylabel(r"$\varepsilon$ (eV per H vs ½H$_2$), Tier-1 scale")
    ax.axhline(0, color="0.6", lw=0.6)
    fig.tight_layout()
    text = f"The full class catalogue: every calibrated chemisorption record ({len(sub)} records of {len(order)} classes, Tier-2 configurations on the Tier-1 scale) with its 90 % interval."
    return save(
        fig,
        "figS9_class_catalogue",
        out,
        caption(text, R.inputs, flags_for(["anchors", "anchors_awaiting"])),
    )


def figS_coverage_map(R: Results, out: Path) -> dict[str, Any] | None:
    apply_style()
    try:
        cm = R.coverage_map
    except FileNotFoundError:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.6))
    for ax, col, lab, ttl in (
        (axes[0], "D_released", "a", "released hydrogen"),
        (axes[1], "D_dischargeable", "b", "dischargeable (release fraction at least 0.9)"),
    ):
        for cls, c in (
            ("basal", OKABE_ITO[0]),
            *_tube_curves(R),
            ("stone_wales", OKABE_ITO[5]),
        ):
            for T, ls in ((473.15, "-"), (573.15, "--")):
                g = cm[(cm["class"] == cls) & np.isclose(cm.T_r_K, T)].sort_values("theta")
                if g.empty:
                    continue
                ax.plot(
                    g.theta,
                    g[f"{col}_q50"],
                    color=c,
                    ls=ls,
                    label=f"{_curve_label(R, cls)} {T:.0f} K" if lab == "a" else None,
                )
                if T == 473.15:
                    band(ax, g.theta, g[f"{col}_q05"], g[f"{col}_q95"], c, alpha=0.12)
        ax.set_xlabel(r"charging coverage $\theta$ (H per site)")
        ax.set_ylabel(f"{ttl}, W4 (wt%)")
        panel_label(ax, lab)
    axes[0].legend(fontsize=5.5, ncol=2)
    fig.tight_layout()
    text = "W4 capacity against the charging coverage under the coverage model of DERIVATIONS 4.10: (a) released hydrogen and (b) the registered dischargeable capacity, which counts the released hydrogen only when the release fraction reaches 0.9, for the basal plane, the narrowest armchair and zigzag tubes and the Stone-Wales class at 473 K (solid, 90 % band) and 573 K (dashed); a tube labelled sheet proxy repeats the saturation pathways of the sheet and is drawn grey. The registered W4 evaluation is the saturation point θ = 1."
    return save(
        fig,
        "figS10_coverage_map",
        out,
        caption(
            text,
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
    )


def figS_molecular_scale(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    pts = R.molecular_points
    ms = R.molecular_scale
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_IN, 2.5), sharey=True)
    sel_set = ms["selection"]["areal_density_set"]
    for ax, m, lab in zip(axes, DEFAULT_MODEL_SET, "abc"):
        g = pts[
            (pts.entropy_model == m.name)
            & (pts.parameter_set == sel_set)
            & (pts.predicted_excess_nm2 > 0)
            & (pts.measured_excess_nm2 > 0)
        ]
        for reg_, c in (
            ("cryogenic", OKABE_ITO[4]),
            ("intermediate", OKABE_ITO[2]),
            ("room", OKABE_ITO[5]),
        ):
            gg = g[g.regime == reg_]
            ax.scatter(gg.measured_excess_nm2, gg.predicted_excess_nm2, s=9, color=c, label=reg_)
        lim = [0.03, 20]
        ax.plot(lim, lim, color="k", lw=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(m.name.replace("_", " "), fontsize=7.5)
        ax.set_xlabel("measured excess (nm⁻²)")
        panel_label(ax, lab)
    axes[0].set_ylabel("predicted excess (nm⁻²)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    text = f"Per-area isotherm comparison of the molecular channel for the three entropy models with the {sel_set.replace('LJ:', '').replace('_', ' ')} parameter set: predicted against measured Gibbs excess per unit BET area for the materials with a registered area, the areal density fitted to the cryogenic points and the intermediate and room-temperature points predicted."
    return save(fig, "figS11_molecular_scale", out, caption(text, R.inputs, []))


def figS_heterogeneity(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    het = R.heterogeneity
    thr = R.heterogeneity_thresholds
    model = selected_entropy().name
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.5), sharey=True)
    for ax, w, lab in zip(axes, ("W1", "W2"), "ab"):
        g = het[(het.window == w) & (het.entropy_model == model) & (het.kind == "adjacent")]
        for pset, c in zip(sorted(g.parameter_set.unique()), OKABE_ITO):
            gg = g[g.parameter_set == pset]
            ax.errorbar(
                gg.eps_site_kJ_mol,
                gg.delta_D_g6_q50,
                yerr=[np.zeros(len(gg)), np.maximum(gg.delta_D_g6_q95 - gg.delta_D_g6_q50, 0.0)],
                fmt="o",
                ms=3,
                color=c,
                capsize=1.5,
                label=pset.replace("LJ:", "").replace("_", " "),
            )
        t = thr[(thr.window == w) & (thr.entropy_model == model)]
        if len(t):
            ax.axvline(float(t.eps_c_kJ_mol.mean()), color="k", lw=0.7, ls=":")
        ax.set_xlabel("adjacent site energy (kJ mol⁻¹)")
        ax.set_title(w, fontsize=7.5)
        panel_label(ax, lab)
    axes[0].set_ylabel("ΔD at the 1 nm bound, g = 6 (wt%)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    text = "Heterogeneity threshold test: the capacity gain of the physisorption sites adjacent to the monovacancy and the oxygen groups at the 1 nm amorphization bound with six adjacent sites per defect (median and 95th percentile) against the adjacent site energy under W1 and W2, with the threshold energy ε_c dotted; the sites lie between the basal energy and the threshold."
    return save(fig, "figS12_heterogeneity", out, caption(text, R.inputs, []))


MAIN = (fig1, fig2, fig3, fig4, fig5, fig6, fig7)
SUPPLEMENTARY = (
    figS_convergence,
    figS_calibration,
    figS_sobol,
    figS_ppc,
    figS_entropy_models,
    figS_knockon,
    figS_raman,
    figS_ablations,
    figS_catalogue,
    figS_coverage_map,
    figS_molecular_scale,
    figS_heterogeneity,
)


def make_all(out: Path) -> list[dict[str, Any]]:
    records = []
    for fn in (*MAIN, *SUPPLEMENTARY):
        R = Results()
        rec = fn(R, out)
        if rec is not None:
            records.append(rec)
    return records


__all__ = ["MAIN", "SUPPLEMENTARY", "make_all"]

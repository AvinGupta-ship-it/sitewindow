"""Manuscript 2 figures (manual Section 13.3): analytic swing functions and optimum conditions,
the heterogeneity theorem, admissibility surfaces, bound tightness, isotope and prefactor
sensitivity, and the correspondence with the Bhatia-Myers limit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from sitewindow.constants import EV_TO_KJ_PER_MOL, K_B_EV, M_C_AMU
from sitewindow.evaluate.heterogeneity import basal_sites_per_C, capacity_two_site
from sitewindow.figures.common import (
    COLUMN_IN,
    DOUBLE_IN,
    OKABE_ITO,
    apply_style,
    caption,
    panel_label,
    save,
)
from sitewindow.figures.data import Results
from sitewindow.theory.deliverable import (
    SiteTable,
    bound_wt_percent,
    deliverable,
    monolayer_capacity_mol_per_kg,
)
from sitewindow.theory.entropy import DEFAULT_MODEL_SET, ConstantEntropy
from sitewindow.theory.window import (
    BHATIA_MYERS,
    W1,
    OperatingWindow,
    heterogeneity_threshold,
    optimum_energy,
    swing,
    swing_max_isothermal,
)


def figT1_swing(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.5))
    eps = np.linspace(-32, 0, 400) / EV_TO_KJ_PER_MOL
    ax = axes[0]
    for r, c in zip((2, 5, 20, 100), OKABE_ITO):
        w = OperatingWindow(f"r{r}", 298.15, 5.0 * r, 298.15, 5.0, fugacity=False)
        ds = np.array([float(swing(e, w, ConstantEntropy())) for e in eps])
        ax.plot(eps * EV_TO_KJ_PER_MOL, ds, color=c, label=f"$P_c/P_r$ = {r}")
        ax.axhline(swing_max_isothermal(r), color=c, lw=0.6, ls=":")
    ax.set_xlabel(r"$\varepsilon$ (kJ mol$^{-1}$)")
    ax.set_ylabel(r"$\Delta\theta$")
    ax.legend(fontsize=6.5)
    panel_label(ax, "a")
    ax = axes[1]
    T = np.linspace(200, 400, 60)
    for m, c in zip(DEFAULT_MODEL_SET, OKABE_ITO):
        es = [
            optimum_energy(OperatingWindow("w", t, 100.0, t, 5.0), m)[0] * EV_TO_KJ_PER_MOL
            for t in T
        ]
        ax.plot(T, es, color=c, label=m.name.replace("_", " "))
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel(r"$\varepsilon^*$ (kJ mol$^{-1}$), 100 to 5 bar")
    ax.legend(fontsize=6.5)
    panel_label(ax, "b")
    fig.tight_layout()
    text = "Analytic swing functions and optimum conditions. (a) Swing of the Langmuir occupancy under isothermal pressure swings of ratio 2, 5, 20 and 100 at 298 K with the closed-form maximum (√r − 1)/(√r + 1) dotted. (b) The optimum site energy of the 100 to 5 bar isothermal swing against temperature for the three entropy models."
    return save(fig, "figT1_swing_functions", out, caption(text, R.inputs, []))


def figT2_heterogeneity(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    n_total = basal_sites_per_C()
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.5))
    eps1 = -5.8 / EV_TO_KJ_PER_MOL
    eps2 = np.linspace(-30, -3, 120) / EV_TO_KJ_PER_MOL
    for phi, c in zip((0.05, 0.1, 0.2), OKABE_ITO):
        gain = [
            capacity_two_site(eps1, e2, phi, W1, ConstantEntropy(), n_total)
            - capacity_two_site(eps1, eps1, 0.0, W1, ConstantEntropy(), n_total)
            for e2 in eps2
        ]
        ax.plot(eps2 * EV_TO_KJ_PER_MOL, gain, color=c, label=f"strong-site fraction {phi}")
    ec = heterogeneity_threshold(eps1, W1, ConstantEntropy())
    if ec is not None:
        ax.axvline(ec * EV_TO_KJ_PER_MOL, color="k", lw=0.7, ls=":", label=r"$\varepsilon_c$")
    es, _ = optimum_energy(W1, ConstantEntropy())
    ax.axvline(es * EV_TO_KJ_PER_MOL, color="k", lw=0.7, ls="--", label=r"$\varepsilon^*$")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel(r"strong-site energy $\varepsilon_2$ (kJ mol$^{-1}$)")
    ax.set_ylabel("capacity gain under W1 (wt%)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    text = "The heterogeneity theorem: capacity gain under W1 when a fraction of the sites of a basal-like landscape (−5.8 kJ mol⁻¹) is replaced by stronger sites of energy ε₂, for three fractions; sites beyond the threshold ε_c (dotted) reduce the capacity, and the gain peaks at the optimum ε* (dashed)."
    return save(fig, "figT2_heterogeneity_theorem", out, caption(text, R.inputs, []))


def figT3_admissibility(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    E = np.linspace(0.6, 2.8, 120)
    T = np.linspace(250, 800, 120)
    EE, TT = np.meshgrid(E, T)
    k = 1e13 * np.exp(-EE / (K_B_EV * TT))
    f1 = -np.expm1(-k * 1e3)
    f2 = k * 1e3 / (1.0 + k * 1e3)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.5), sharey=True)
    for ax, f, lab, ttl in (
        (axes[0], f1, "a", "first order"),
        (axes[1], f2, "b", "second order, θ₀ = 1"),
    ):
        im = ax.pcolormesh(E, T, f, cmap="viridis", vmin=0, vmax=1, shading="auto")
        ax.contour(E, T, f, levels=[0.9], colors="white", linewidths=1.0)
        ax.set_xlabel(r"$E_d^\dagger$ (eV)")
        ax.set_title(ttl, fontsize=7.5)
        panel_label(ax, lab)
    axes[0].set_ylabel(r"$T_r$ (K)")
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("release fraction in 10³ s")
    text = "Admissibility surfaces: the release fraction within 10³ s over release barrier and temperature for (a) first-order and (b) second-order kinetics at a prefactor of 10¹³ s⁻¹, with the admissibility boundary (release fraction 0.9) in white."
    return save(fig, "figT3_admissibility", out, caption(text, R.inputs, []))


def figT4_bound(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    rng = np.random.default_rng(0)
    model = ConstantEntropy()
    b = bound_wt_percent(W1, "molecular", model)
    n_tot = monolayer_capacity_mol_per_kg() / 1000.0 * M_C_AMU
    D, spread = [], []
    for _ in range(400):
        n = rng.integers(1, 6)
        eps = rng.normal(b["eps_star_eV"], rng.uniform(0.0, 0.08), n)
        w = rng.dirichlet(np.ones(n)) * n_tot
        t = SiteTable(
            eps,
            np.full(n, np.nan),
            np.full(n, 1e13),
            np.ones(n, dtype=int),
            w,
            np.ones(n),
            np.zeros(n),
            np.zeros(n, dtype=int),
        )
        D.append(float(deliverable(t, W1, model).D_wt_percent))
        spread.append(
            float(np.sqrt(np.average((eps - b["eps_star_eV"]) ** 2, weights=w))) * EV_TO_KJ_PER_MOL
        )
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.5))
    ax.scatter(
        spread, D, s=7, color=OKABE_ITO[4], label="random landscapes at the monolayer density"
    )
    ax.axhline(b["D_max_wt_percent"], color="k", lw=0.8, ls="--", label=r"$D_{max}$(W1)")
    ax.set_xlabel(r"energy spread about $\varepsilon^*$ (kJ mol$^{-1}$)")
    ax.set_ylabel("deliverable capacity (wt%)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    text = "Tightness of the variational bound under W1: the deliverable capacity of random landscapes of one to five site energies at the monolayer density against their energy spread about the optimum; the bound is attained only by homogeneous landscapes at the optimum."
    return save(fig, "figT4_bound_tightness", out, caption(text, R.inputs, []))


def figT5_isotope_prefactor(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    E = np.linspace(0.8, 2.6, 100)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.5))
    ax = axes[0]
    for nu, c in zip((1e12, 1e13, 1e14), OKABE_ITO):
        ax.plot(
            E,
            E / (K_B_EV * np.log(nu * 1e3 / np.log(10.0))),
            color=c,
            label=f"ν = 10^{int(np.log10(nu))} s⁻¹",
        )
    ax.set_xlabel(r"$E_d^\dagger$ (eV)")
    ax.set_ylabel(r"$T_{90}$ for 10³ s (K)")
    ax.legend(fontsize=6.5)
    panel_label(ax, "a")
    ax = axes[1]
    T90_H = E / (K_B_EV * np.log(1e13 * 1e3 / np.log(10.0)))
    for dz, c, lab in (
        (0.025, OKABE_ITO[1], "ZPE shift 0.025 eV"),
        (0.040, OKABE_ITO[4], "0.040 eV"),
        (0.055, OKABE_ITO[5], "0.055 eV"),
    ):
        T90_D = (E + dz) / (K_B_EV * np.log(1e13 / np.sqrt(2.0) * 1e3 / np.log(10.0)))
        ax.plot(E, T90_D - T90_H, color=c, label=lab)
    ax.set_xlabel(r"$E_d^\dagger$ (eV)")
    ax.set_ylabel(r"$T_{90}$(D) − $T_{90}$(H) (K)")
    ax.legend(fontsize=6.5)
    panel_label(ax, "b")
    fig.tight_layout()
    text = "Prefactor and isotope dependence of the release temperature: (a) T₉₀ for first-order release within 10³ s against the barrier at three prefactors; (b) the deuterium shift of T₉₀ from the mass scaling of the prefactor and a zero-point barrier shift of 0.025, 0.040 and 0.055 eV."
    return save(fig, "figT5_isotope_prefactor", out, caption(text, R.inputs, []))


def figT6_bhatia_myers(R: Results, out: Path) -> dict[str, Any]:
    apply_style()
    T = np.linspace(100, 400, 80)
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.5))
    es = [
        optimum_energy(
            OperatingWindow("bm", t, BHATIA_MYERS.P_c, t, BHATIA_MYERS.P_r, fugacity=False),
            ConstantEntropy(),
        )[0]
        * EV_TO_KJ_PER_MOL
        for t in T
    ]
    ax.plot(T, es, color=OKABE_ITO[4], label="this theory, ΔS = −8R")
    ax.plot([298.15], [-15.1], "k*", ms=9, label="Bhatia and Myers 2006 (−15.1 kJ mol⁻¹ at 298 K)")
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel(r"optimum $\Delta H$ (kJ mol$^{-1}$), 30 to 1.5 bar")
    ax.legend(fontsize=6)
    fig.tight_layout()
    text = "Correspondence with the Bhatia-Myers limit: the optimum adsorption enthalpy of the 30 to 1.5 bar isothermal swing against temperature under the constant −8R entropy, recovering the published optimum at 298 K."
    return save(fig, "figT6_bhatia_myers", out, caption(text, R.inputs, []))


THEORY = (
    figT1_swing,
    figT2_heterogeneity,
    figT3_admissibility,
    figT4_bound,
    figT5_isotope_prefactor,
    figT6_bhatia_myers,
)


def make_all(out: Path) -> list[dict[str, Any]]:
    return [fn(Results(), out) for fn in THEORY]


__all__ = ["THEORY", "make_all"]

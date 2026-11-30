"""Experiment E3: window maps and bounds (manual C1, C7).

Over the two-dimensional grid of isothermal pressure-swing windows (release temperature T_r
from 233 to 600 K, pressure ratio P_c/P_r from 2 to 100 at P_r = 5 bar) and for each entropy
model of the model set, the window efficiency eta(W) = sup Delta theta, the optimum site energy
eps*(W), the heterogeneity threshold eps_c(W) for the basal physisorption energy, and the
molecular bound D_max(W) of DERIVATIONS 5.4; the atomic ceiling is the graphane limit times
the release fraction, which the capacity evaluation supplies per class. The standard windows
W1-W3 and the Bhatia-Myers window are tabulated with the same quantities (the theory window
tables), and the maps are written as a vector figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sitewindow import paths
from sitewindow.constants import EV_TO_KJ_PER_MOL
from sitewindow.theory.deliverable import bound_wt_percent
from sitewindow.theory.entropy import DEFAULT_MODEL_SET, EntropyModel
from sitewindow.theory.window import (
    BHATIA_MYERS,
    W1,
    W2,
    W3,
    OperatingWindow,
    heterogeneity_threshold,
    optimum_energy,
)

BASAL_EPS_KJ = -5.8
"""Reference weak-site energy for the threshold maps (the AX-21 average of B4, the basal
physisorption energy of the B3-calibrated potential being -5.6 kJ/mol)."""


def window_grid(
    n_T: int = 60,
    n_r: int = 60,
    T_range: tuple[float, float] = (233.15, 600.0),
    r_range: tuple[float, float] = (2.0, 100.0),
    P_r: float = 5.0,
) -> list[OperatingWindow]:
    out = []
    for T in np.linspace(T_range[0], T_range[1], n_T):
        for r in np.logspace(np.log10(r_range[0]), np.log10(r_range[1]), n_r):
            out.append(
                OperatingWindow(
                    f"T{T:.1f}_r{r:.2f}", T_c=float(T), P_c=float(r * P_r), T_r=float(T), P_r=P_r
                )
            )
    return out


def window_row(
    w: OperatingWindow, model: EntropyModel, eps1_kJ: float = BASAL_EPS_KJ
) -> dict[str, Any]:
    eps_star, eta = optimum_energy(w, model)
    b = bound_wt_percent(w, "molecular", model)
    eps_c = heterogeneity_threshold(eps1_kJ / EV_TO_KJ_PER_MOL, w, model)
    return {
        "window": w.name,
        "T_c_K": w.T_c,
        "P_c_bar": w.P_c,
        "T_r_K": w.T_r,
        "P_r_bar": w.P_r,
        "pressure_ratio": w.P_c / w.P_r,
        "entropy_model": model.name,
        "eta": eta,
        "eps_star_kJ_mol": eps_star * EV_TO_KJ_PER_MOL,
        "eps_D_kJ_mol": b["eps_D_eV"] * EV_TO_KJ_PER_MOL,
        "D_max_molecular_wt_percent": b["D_max_wt_percent"],
        "D_max_molecular_per_1000_m2_g_wt_percent": bound_wt_percent(
            w, "molecular", model, ssa_m2_g=1000.0
        )["D_max_wt_percent"],
        "eps_c_kJ_mol": None if eps_c is None else eps_c * EV_TO_KJ_PER_MOL,
        "eps1_kJ_mol": eps1_kJ,
    }


def run_maps(
    out_dir: Path,
    n_T: int = 60,
    n_r: int = 60,
    models: tuple[EntropyModel, ...] = DEFAULT_MODEL_SET,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [window_row(w, m) for m in models for w in window_grid(n_T, n_r)]
    grid = pd.DataFrame(rows)
    grid.to_parquet(out_dir / "window_maps.parquet", index=False)
    std = pd.DataFrame([window_row(w, m) for w in (BHATIA_MYERS, W1, W2, W3) for m in models])
    std.to_parquet(out_dir / "theory_window_tables.parquet", index=False)
    std.to_csv(out_dir / "theory_window_tables.csv", index=False)
    fig = _figure(grid, models[0].name, out_dir / "fig_window_maps.svg")
    summary = {
        "grid": {
            "n_T": n_T,
            "n_r": n_r,
            "T_r_K": [233.15, 600.0],
            "pressure_ratio": [2.0, 100.0],
            "P_r_bar": 5.0,
        },
        "models": [m.name for m in models],
        "standard_windows": std.to_dict(orient="records"),
        "eta_range_by_model": {
            m.name: [
                float(grid[grid.entropy_model == m.name].eta.min()),
                float(grid[grid.entropy_model == m.name].eta.max()),
            ]
            for m in models
        },
        "D_max_molecular_range_by_model": {
            m.name: [
                float(grid[grid.entropy_model == m.name].D_max_molecular_wt_percent.min()),
                float(grid[grid.entropy_model == m.name].D_max_molecular_wt_percent.max()),
            ]
            for m in models
        },
        "figure": str(fig) if fig else None,
    }
    return summary


def _figure(grid: pd.DataFrame, model: str, path: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting optional
        return None
    g = grid[grid.entropy_model == model]
    T = np.sort(g.T_r_K.unique())
    r = np.sort(g.pressure_ratio.unique())
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, col, title in zip(
        axes,
        ("eta", "eps_star_kJ_mol", "D_max_molecular_wt_percent"),
        ("window efficiency eta", "optimum site energy (kJ/mol)", "molecular bound D_max (wt%)"),
    ):
        Z = g.pivot(index="T_r_K", columns="pressure_ratio", values=col).loc[T, r].to_numpy()
        im = ax.pcolormesh(r, T, Z, shading="auto")
        ax.set_xscale("log")
        ax.set_xlabel("pressure ratio P_c / P_r")
        ax.set_ylabel("temperature T (K), isothermal swing, P_r = 5 bar")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"E3 window maps, entropy model {model}", fontsize=10)
    fig.tight_layout()
    tier = paths.TIER_LABEL[paths.result_tier()]
    if paths.result_tier() == "verify":
        fig.text(0.995, 0.002, tier, ha="right", va="bottom", fontsize=7, color="0.4")
    with plt.rc_context({"svg.hashsalt": "sitewindow"}):
        fig.savefig(path, format="svg", metadata={"Description": tier, "Date": None})
    plt.close(fig)
    return path


__all__ = ["BASAL_EPS_KJ", "run_maps", "window_grid", "window_row"]

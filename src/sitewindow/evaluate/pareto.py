"""Pareto frontiers of the class-resolved capacity (manual C7 outputs): deliverable or
dischargeable capacity against the stability margin x_amorph - x_c of the defect density, and
dischargeable capacity against the release temperature of the W4 windows.

A point is on the frontier of a window when no other point of that window has both a larger
capacity and a larger margin (or a lower release temperature). Whole-material classes have no
defect density and carry the full margin.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sitewindow.defects.rates import amorphization_x_max


def _frontier(gain: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """True where no other point has gain >= and cost <= with at least one strict inequality;
    a point without capacity is never on the frontier."""
    n = len(gain)
    out = np.ones(n, dtype=bool)
    for i in range(n):
        dominated = (gain >= gain[i]) & (cost <= cost[i]) & ((gain > gain[i]) | (cost < cost[i]))
        out[i] = bool(gain[i] > 0.0) and not dominated.any()
    return out


def pareto_frontiers(table: pd.DataFrame, L_D_min_nm: float = 1.0) -> pd.DataFrame:
    x_am = amorphization_x_max(L_D_min_nm)
    rows = []
    # Capacity against the stability margin, per window, over classes and defect densities.
    for w, g in table.groupby("window"):
        col = (
            "D_dischargeable_q50"
            if str(g["charging_mode"].iloc[0]) == "atomic_H_source"
            else "D_q50"
        )
        g = g[
            (g["x_label"] != "L_D_min_2nm")
            & (g["whole_material"] | (g["x_c"] <= x_am * (1 + 1e-9)))
        ].copy()
        g["margin"] = np.where(g["whole_material"], x_am, x_am - g["x_c"])
        front = _frontier(g[col].to_numpy(dtype=float), -g["margin"].to_numpy(dtype=float))
        for (_, r), f in zip(g.iterrows(), front):
            rows.append(
                {
                    "kind": "stability_margin",
                    "window": w,
                    "class": r["class"],
                    "x_c": float(r["x_c"]),
                    "stability_margin": float(r["margin"]),
                    "T_r_K": float(r["T_r_K"]),
                    "D_wt": float(r[col]),
                    "D_q95_wt": float(r[col.replace("q50", "q95")]),
                    "frontier": bool(f),
                    "pending_tier1": bool(r["pending_tier1"]),
                    "barrier_flags": r["barrier_flags"],
                }
            )
    # Dischargeable capacity against the release temperature over the W4 windows, per class at its bound.
    w4 = table[
        (table["charging_mode"] == "atomic_H_source") & table["x_label"].isin(["L_D_min_1nm", "x1"])
    ]
    if len(w4):
        front = _frontier(
            w4["D_dischargeable_q50"].to_numpy(dtype=float), w4["T_r_K"].to_numpy(dtype=float)
        )
        for (_, r), f in zip(w4.iterrows(), front):
            rows.append(
                {
                    "kind": "release_temperature",
                    "window": r["window"],
                    "class": r["class"],
                    "x_c": float(r["x_c"]),
                    "stability_margin": float(x_am - r["x_c"]) if not r["whole_material"] else x_am,
                    "T_r_K": float(r["T_r_K"]),
                    "D_wt": float(r["D_dischargeable_q50"]),
                    "D_q95_wt": float(r["D_dischargeable_q95"]),
                    "frontier": bool(f),
                    "pending_tier1": bool(r["pending_tier1"]),
                    "barrier_flags": r["barrier_flags"],
                }
            )
    return pd.DataFrame(rows)


def write_pareto(table: pd.DataFrame, out_dir: Path | str) -> pd.DataFrame:
    p = pareto_frontiers(table)
    p.to_parquet(Path(out_dir) / "pareto.parquet", index=False)
    return p


__all__ = ["pareto_frontiers", "write_pareto"]

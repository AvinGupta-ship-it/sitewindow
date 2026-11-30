"""W4 dischargeable capacity as a function of the charging coverage (manual C7, reported quantity
beside the registered saturation evaluation; DERIVATIONS 4.10).

The registered W4 evaluation charges every site to saturation, the worst case for release. Here
each class is charged to a coverage theta (hydrogen per site, from dilute to saturation) and
released at each registered W4 temperature through the coverage model: the sheet and the tubes
through the dilute dimer, cluster-edge and graphane regimes weighted by theta, the other classes
through their coverage-independent pathway. Two quantities per draw: the released hydrogen
(theta times the release fraction) and the registered dischargeable capacity, which counts the
released hydrogen only when the release fraction reaches eta_r. The optimum coverage of a class at
a temperature is the coverage at which the posterior median of the registered quantity is largest
(the smallest such coverage when tied, and no optimum where the median is zero at every
coverage), reported with the 90 % interval of the capacity there;
the optimum of the released hydrogen is reported beside it. The H4 decision is unchanged and
rests on the saturation evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sitewindow.constants import M_C_AMU, M_H_AMU
from sitewindow.evaluate.capacity import EvalSettings, ReleaseSampler
from sitewindow.evaluate.sites import ClassLandscape
from sitewindow.theory.window import OperatingWindow

THETA_GRID = (
    0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3,
    0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
)  # fmt: skip


def _q(a: np.ndarray) -> dict[str, float]:
    return {
        "q05": float(np.quantile(a, 0.05)),
        "q50": float(np.median(a)),
        "q95": float(np.quantile(a, 0.95)),
    }


def coverage_map(
    landscapes: dict[str, ClassLandscape],
    windows: list[OperatingWindow],
    settings: EvalSettings,
    sampler: ReleaseSampler,
    theta_grid: tuple[float, ...] = THETA_GRID,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    x_am = settings.x_amorph["L_D_min_1nm"]
    rows = []
    optimum: dict[str, Any] = {}
    for name, cl in landscapes.items():
        x_c = 1.0 if cl.whole_material else x_am
        g = sum(s.multiplicity for s in cl.sites) * x_c
        g = min(g, 1.0)  # one hydrogen per carbon is the ceiling of the atomic channel
        dmass = x_c * cl.delta_mass_per_defect_amu
        for w in windows:
            if w.charging_mode != "atomic_H_source":
                continue
            medians, med_rel = [], []
            per_theta = {}
            for th in theta_grid:
                f = sampler.release_fraction(cl, w.T_r, w.tau_r, theta=th)
                h_ch = g * th
                h_rel = h_ch * f
                D_rel = 100.0 * h_rel * M_H_AMU / (M_C_AMU + dmass + h_ch * M_H_AMU)
                D_dis = D_rel * (f >= w.eta_r)
                per_theta[th] = (D_rel, D_dis, f)
                medians.append(float(np.median(D_dis)))
                med_rel.append(float(np.median(D_rel)))
                rows.append(
                    {
                        "class": name,
                        "window": w.name,
                        "T_r_K": w.T_r,
                        "theta": th,
                        "x_c": x_c,
                        **{f"D_released_{k}": v for k, v in _q(D_rel).items()},
                        **{f"D_dischargeable_{k}": v for k, v in _q(D_dis).items()},
                        "release_q50": float(np.median(f)),
                        "p_release_ge_eta": float(np.mean(f >= w.eta_r)),
                        "pending_tier1": cl.pending_tier1,
                        "barrier_flags": ";".join(cl.barrier_flags),
                        "saturation_source": cl.saturation_source,
                    }
                )
            i = int(np.argmax(medians))
            j = int(np.argmax(med_rel))
            th_i, th_j = theta_grid[i], theta_grid[j]
            optimum.setdefault(name, {})[w.name] = {
                "T_r_K": w.T_r,
                "theta_optimum": th_i if medians[i] > 0.0 else None,
                "D_dischargeable_at_optimum": _q(per_theta[th_i][1]),
                "theta_optimum_released": th_j if med_rel[j] > 0.0 else None,
                "D_released_at_optimum": _q(per_theta[th_j][0]),
                "D_dischargeable_at_saturation": _q(per_theta[1.0][1]),
                "D_released_at_saturation": _q(per_theta[1.0][0]),
                "gain_over_saturation_q50": float(medians[i] - medians[-1]),
                "optimum_at_grid_edge": bool(medians[i] > 0.0 and i == 0),
                "saturation_source": cl.saturation_source,
                "pending_tier1": cl.pending_tier1,
                "barrier_flags": list(cl.barrier_flags),
            }
    return pd.DataFrame(rows), optimum


def write_coverage_map(table: pd.DataFrame, optimum: dict[str, Any], out_dir: Path | str) -> None:
    out = Path(out_dir)
    table.to_parquet(out / "coverage_map.parquet", index=False)
    (out / "coverage_optimum.json").write_text(
        json.dumps(
            {
                "theta_grid": list(THETA_GRID),
                "definition": coverage_map.__doc__ or "",
                "classes": optimum,
            },
            indent=1,
            default=float,
        )
    )


__all__ = ["THETA_GRID", "coverage_map", "write_coverage_map"]

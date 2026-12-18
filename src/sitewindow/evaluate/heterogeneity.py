"""Experiment E5: the physisorption landscape and the heterogeneity threshold (manual C7, H3;
DERIVATIONS 2.9).

For each window of the hypothesis tests and each entropy model and pair-potential set, the
weak site is the basal-plane H2 site, eps_c(W) is the threshold on the strong side of the swing
optimum with the same swing as the basal site, and every physisorption class is placed against
it: a class whose site energy lies between the basal energy and eps_c raises the deliverable
capacity when its sites are added. The gain Delta D of the defect- and group-adjacent classes is
evaluated with the class's sites replacing basal sites at the amorphization bound (one adjacent
site per defect, and six as the upper count), while the pore and tube geometries, which are
whole-surface alternatives rather than minority additions, are reported as the capacity of the
substituted surface. Site energies carry a normal uncertainty of 1 kJ/mol (the manual's
physisorption uncertainty) and the model-form spread over the three parameter sets and the
three entropy models; the H3 statement is the posterior probability that Delta D stays below
0.5 wt% in W1 and W2.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sitewindow.constants import EV_TO_KJ_PER_MOL, M_C_AMU
from sitewindow.defects.rates import amorphization_x_max
from sitewindow.evaluate.sites import (
    PHYSISORPTION_SETS,
    PhysisorptionSite,
    physisorption_sites,
    strongest_physisorption_by_class,
)
from sitewindow.theory.deliverable import SiteTable, deliverable, monolayer_capacity_mol_per_kg
from sitewindow.theory.entropy import DEFAULT_MODEL_SET, EntropyModel
from sitewindow.theory.window import OperatingWindow, heterogeneity_threshold, optimum_energy, swing

ADJACENT_CLASSES = ("monovacancy", "epoxide", "hydroxyl", "carbonyl_pair", "carboxyl")
SURFACE_CLASSES = ("pore_slit", "cnt_interior", "cnt_interstitial", "cnt_groove")
SITE_SD_KJ = 1.0
GAIN_THRESHOLD_WT = 0.5


def basal_sites_per_C() -> float:
    return monolayer_capacity_mol_per_kg() / 1000.0 * M_C_AMU


def _table(eps: np.ndarray, weights: np.ndarray) -> SiteTable:
    k = len(eps)
    return SiteTable(
        np.asarray(eps, float),
        np.full(k, np.nan),
        np.full(k, 1e13),
        np.ones(k, dtype=int),
        np.asarray(weights, float),
        np.ones(k),
        np.zeros(k),
        np.zeros(k, dtype=int),
    )


def capacity_two_site(
    eps1: float,
    eps2: float,
    phi: float,
    window: OperatingWindow,
    model: EntropyModel,
    n_total: float,
) -> float:
    t = _table(np.array([eps1, eps2]), np.array([(1.0 - phi) * n_total, phi * n_total]))
    return float(deliverable(t, window, model).D_wt_percent)


def heterogeneity_analysis(
    windows: list[OperatingWindow],
    n_samples: int = 2000,
    seed: int = 0,
    models: tuple[EntropyModel, ...] = DEFAULT_MODEL_SET,
    sets: tuple[str, ...] = PHYSISORPTION_SETS,
    x_amorph: float | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sites = physisorption_sites()
    n_total = basal_sites_per_C()
    x_am = amorphization_x_max(1.0) if x_amorph is None else x_amorph
    rows, thresholds = [], []
    gains_by_window: dict[str, list[np.ndarray]] = {}
    gains_by_set: dict[str, dict[str, list[np.ndarray]]] = {}
    for w in windows:
        if w.charging_mode != "H2_gas":
            continue
        best = strongest_physisorption_by_class(sites, w.T_r)
        for model in models:
            eps_star, eta = optimum_energy(w, model)
            for pset in sets:
                basal = best["basal"][pset]
                eps1 = 0.5 * (basal.eps_at(w.T_c) + basal.eps_at(w.T_r))
                eps_c = heterogeneity_threshold(eps1, w, model)
                thresholds.append(
                    {
                        "window": w.name,
                        "entropy_model": model.name,
                        "parameter_set": pset,
                        "eps_basal_kJ_mol": eps1 * EV_TO_KJ_PER_MOL,
                        "eps_star_kJ_mol": eps_star * EV_TO_KJ_PER_MOL,
                        "eps_c_kJ_mol": None if eps_c is None else eps_c * EV_TO_KJ_PER_MOL,
                        "eta": eta,
                        "swing_basal": float(swing(eps1, w, model)),
                    }
                )
                for cls in (*ADJACENT_CLASSES, *SURFACE_CLASSES):
                    if cls not in best or pset not in best[cls]:
                        continue
                    s2: PhysisorptionSite = best[cls][pset]
                    eps2 = 0.5 * (s2.eps_at(w.T_c) + s2.eps_at(w.T_r))
                    helps = bool(eps_c is not None and eps2 < eps1 and eps2 > eps_c) or bool(
                        eps_c is None and eps2 < eps1
                    )
                    d1 = rng.normal(0.0, SITE_SD_KJ / EV_TO_KJ_PER_MOL, n_samples)
                    d2 = rng.normal(0.0, SITE_SD_KJ / EV_TO_KJ_PER_MOL, n_samples)
                    if cls in ADJACENT_CLASSES:
                        gains = {}
                        for g in (1, 6):
                            phi = min(x_am * g / n_total, 1.0)
                            vals = np.array(
                                [
                                    capacity_two_site(eps1 + a, eps2 + b, phi, w, model, n_total)
                                    - capacity_two_site(eps1 + a, eps2 + b, 0.0, w, model, n_total)
                                    for a, b in zip(d1[:200], d2[:200])
                                ]
                            )
                            gains[g] = vals
                        gain = gains[6]
                        rows.append(
                            {
                                "window": w.name,
                                "entropy_model": model.name,
                                "parameter_set": pset,
                                "class": cls,
                                "site_id": s2.site_id,
                                "kind": "adjacent",
                                "eps_site_kJ_mol": eps2 * EV_TO_KJ_PER_MOL,
                                "eps_c_kJ_mol": None if eps_c is None else eps_c * EV_TO_KJ_PER_MOL,
                                "helps": helps,
                                "site_fraction_g6": min(x_am * 6 / n_total, 1.0),
                                "delta_D_g1_q50": float(np.median(gains[1])),
                                "delta_D_g6_q50": float(np.median(gain)),
                                "delta_D_g6_q95": float(np.quantile(gain, 0.95)),
                                "p_delta_D_below_half_wt": float(np.mean(gain < GAIN_THRESHOLD_WT)),
                            }
                        )
                        gains_by_window.setdefault(w.name, []).append(gain)
                        gains_by_set.setdefault(pset, {}).setdefault(w.name, []).append(gain)
                    else:
                        vals = np.array(
                            [
                                capacity_two_site(eps1 + a, eps2 + b, 1.0, w, model, n_total)
                                for a, b in zip(d1[:200], d2[:200])
                            ]
                        )
                        base = np.array(
                            [
                                capacity_two_site(eps1 + a, eps2 + b, 0.0, w, model, n_total)
                                for a, b in zip(d1[:200], d2[:200])
                            ]
                        )
                        rows.append(
                            {
                                "window": w.name,
                                "entropy_model": model.name,
                                "parameter_set": pset,
                                "class": cls,
                                "site_id": s2.site_id,
                                "kind": "surface",
                                "eps_site_kJ_mol": eps2 * EV_TO_KJ_PER_MOL,
                                "eps_c_kJ_mol": None if eps_c is None else eps_c * EV_TO_KJ_PER_MOL,
                                "helps": helps,
                                "site_fraction_g6": 1.0,
                                "D_surface_q50": float(np.median(vals)),
                                "D_basal_q50": float(np.median(base)),
                                "delta_D_g6_q50": float(np.median(vals - base)),
                                "delta_D_g6_q95": float(np.quantile(vals - base, 0.95)),
                                "p_delta_D_below_half_wt": float(
                                    np.mean(vals - base < GAIN_THRESHOLD_WT)
                                ),
                            }
                        )
    table = pd.DataFrame(rows)
    thr = pd.DataFrame(thresholds)
    return {
        "table": table,
        "thresholds": thr,
        "H3": _h3_summary(table, gains_by_window),
        "H3_by_set": {
            pset: _h3_summary(table[table.parameter_set == pset], g)
            for pset, g in gains_by_set.items()
        },
        "x_amorph": x_am,
        "basal_sites_per_C": n_total,
    }


def _h3_summary(table: pd.DataFrame, gains_by_window: dict[str, list[np.ndarray]]) -> dict:
    """The H3 summary of each window from the gains of the adjacent classes and the rows of the
    table they come from (every set pooled, or one set for the sensitivity analysis)."""
    h3 = {}
    for wname, gains in gains_by_window.items():
        stacked = np.concatenate(gains)
        adj = table[(table.window == wname) & (table.kind == "adjacent")]
        h3[wname] = {
            "p_delta_D_below_half_wt_all_adjacent_classes": float(
                np.mean(stacked < GAIN_THRESHOLD_WT)
            ),
            "max_delta_D_g6_q95": float(adj.delta_D_g6_q95.max()) if len(adj) else None,
            "all_adjacent_sites_between_basal_and_eps_c": bool(adj.helps.all())
            if len(adj)
            else None,
            "surface_classes_D_q50": {
                c: float(table[(table.window == wname) & (table["class"] == c)].D_surface_q50.max())
                for c in SURFACE_CLASSES
                if c in set(table["class"])
            },
        }
    return h3


__all__ = [
    "ADJACENT_CLASSES",
    "GAIN_THRESHOLD_WT",
    "SURFACE_CLASSES",
    "basal_sites_per_C",
    "capacity_two_site",
    "heterogeneity_analysis",
]

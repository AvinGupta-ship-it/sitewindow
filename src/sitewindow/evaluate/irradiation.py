"""Population-resolved capacity versus the Raman coordinate and the mixture-bound test
(manual C7, H6; experiment E7).

For every sampled irradiation population (material, beam energy, fluence) the class densities
x_V, x_DV and x_SW are combined with the per-defect capacities of the monovacancy, the
divacancy (5-8-5 and 5-5-7-7 in equal shares, the rate equations not distinguishing them) and
the Stone-Wales class from E4, under the same posterior draws, and the sub-threshold hydrogen
coverage theta_H adds hydrogen on basal sites of the host; the host's own sites (the basal plane
or the tube series) carry their own capacity. The mixture bound of H6 states that the
population's capacity per defect cannot exceed that of its best single class at the same total
defect density, and the explicit test compares the mixed configuration classes (a vacancy on a
tube, a Stone-Wales defect on a tube) with the corresponding pure classes per site. Both are
evaluated for the dischargeable capacity under the atomic-source windows and for the
deliverable capacity under W1 and W2.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sitewindow.constants import M_C_AMU, M_H_AMU
from sitewindow.evaluate.capacity import ClassDraws
from sitewindow.theory.window import OperatingWindow

MIXTURE_TOLERANCE = 0.20
"""H6 falsification margin: a mixed class exceeding the best pure class by more than 20 % per site."""


def per_defect_delivered_H(
    d: ClassDraws, sites_per_defect: float, x_c: float, delta_mass_per_defect_amu: float = 0.0
) -> np.ndarray:
    """Delivered hydrogen atoms per defect from a class draw at density x_c, inverting the mass
    fraction of DERIVATIONS 5.3 exactly: with the lattice mass m_C + x_c dm and the charged mass
    fraction c, the charged mass is m_charged = (m_C + x_c dm) c / (1 - c), so that
    h = D (m_C + x_c dm) / ((1 - c) 100 m_H)."""
    if x_c <= 0:
        return np.zeros_like(d.D_wt)
    lattice = M_C_AMU + x_c * delta_mass_per_defect_amu
    h = d.D_wt / 100.0 * lattice / (1.0 - d.charged_wt / 100.0) / M_H_AMU
    return np.minimum(h, x_c * sites_per_defect) / x_c


POPULATION_CLASSES = {
    "x_V": ("monovacancy",),
    "x_DV": ("divacancy_585", "divacancy_555777"),
    "x_SW": ("stone_wales",),
}
"""Landscape classes of each defect population; a population none of whose classes the landscape
holds (the reduced class set of the verification tier) contributes no sites and is named in the
``omitted_classes`` column."""


def mixture_capacity_draws(
    pops: pd.DataFrame,
    class_draws: dict[str, dict[str, dict[str, ClassDraws]]],
    landscapes: dict[str, Any],
    windows: list[OperatingWindow],
    x_grid_bound: str = "L_D_min_1nm",
) -> pd.DataFrame:
    """Capacity of every sampled population under every window, with the mixture bound.

    Defect sites replace host sites one for one: with n_C = 1 - x_V - 2 x_DV carbon atoms left
    per original carbon, the host keeps n_C - sum_c x_c g_c sites (never below zero) and the
    total hydrogen is capped at one per remaining carbon, the CH stoichiometry that is the N_max
    of the atomic channel, so that the mass fraction never exceeds 100 m_H / (m_C + m_H). The
    bound is checked over the admissible draws (x_tot at or below the sample's amorphization
    bound); the inadmissible ones are counted and excluded.
    """
    rows = []
    x_am = {"L_D_min_1nm": 1.0 / (np.pi * 38.2), "L_D_min_2nm": 1.0 / (np.pi * 4.0 * 38.2)}[
        x_grid_bound
    ]
    classes = {
        col: [n for n in names if n in landscapes] for col, names in POPULATION_CLASSES.items()
    }
    omitted = sorted(
        n for names in POPULATION_CLASSES.values() for n in names if n not in landscapes
    )
    g_of = {
        col: float(np.mean([landscapes[n].sites_per_defect for n in names])) if names else 0.0
        for col, names in classes.items()
    }
    dm_of = {"x_V": -M_C_AMU, "x_DV": -2.0 * M_C_AMU, "x_SW": 0.0}
    for col in ("x_V", "x_DV"):
        if classes[col]:
            dm_of[col] = landscapes[classes[col][0]].delta_mass_per_defect_amu
    for w in windows:
        per_site = {}
        for col, names in classes.items():
            vals = []
            for nm in names:
                cd = class_draws.get(nm, {}).get(w.name, {}).get(x_grid_bound)
                if cd is None:
                    continue
                vals.append(
                    per_defect_delivered_H(
                        cd,
                        landscapes[nm].sites_per_defect,
                        x_am,
                        landscapes[nm].delta_mass_per_defect_amu,
                    )
                    / landscapes[nm].sites_per_defect
                )
            per_site[col] = np.mean(vals, axis=0) if vals else None
        if any(per_site[col] is None for col, names in classes.items() if names):
            continue
        n_draw = len(next(v for v in per_site.values() if v is not None))
        per_site = {k: np.zeros(n_draw) if v is None else v for k, v in per_site.items()}
        host = class_draws.get("basal", {}).get(w.name, {}).get("whole")
        host_per_site = (
            np.minimum(
                host.D_wt / 100.0 * (M_C_AMU / (1.0 - host.charged_wt / 100.0)) / M_H_AMU, 1.0
            )
            if host is not None
            else np.zeros(n_draw)
        )
        for (mat, E, phi), g in pops.groupby(["material", "E_keV", "fluence_e_nm2"]):
            g = g.sort_values("sample")
            k = min(len(g), n_draw)
            idx = np.arange(k)
            xv, xdv, xsw, th = (g[c].to_numpy()[:k] for c in ("x_V", "x_DV", "x_SW", "theta_H"))
            x_tot = xv + 2.0 * xdv + xsw
            adm = x_tot <= g["L_D_min_nm"].to_numpy()[:k] ** (-2) / (np.pi * 38.2)
            sites = {
                "x_V": xv * g_of["x_V"],
                "x_DV": xdv * g_of["x_DV"],
                "x_SW": xsw * g_of["x_SW"],
            }
            s_def = sites["x_V"] + sites["x_DV"] + sites["x_SW"]
            n_C = 1.0 - xv - 2.0 * xdv
            host_sites = np.clip(n_C - s_def, 0.0, None)
            scale = np.where(
                s_def + host_sites > n_C, n_C / np.maximum(s_def + host_sites, 1e-300), 1.0
            )
            h_mix = scale * (
                sites["x_V"] * per_site["x_V"][idx]
                + sites["x_DV"] * per_site["x_DV"][idx]
                + sites["x_SW"] * per_site["x_SW"][idx]
                + host_sites * host_per_site[idx]
            )
            best_per_site = np.maximum.reduce(
                [per_site["x_V"][idx], per_site["x_DV"][idx], per_site["x_SW"][idx]]
            )
            h_best = scale * (s_def * best_per_site + host_sites * host_per_site[idx])
            dmass_mix = xv * dm_of["x_V"] + xdv * dm_of["x_DV"]
            D_mix = 100.0 * h_mix * M_H_AMU / (M_C_AMU + dmass_mix + h_mix * M_H_AMU)
            D_best = 100.0 * h_best * M_H_AMU / (M_C_AMU + dmass_mix + h_best * M_H_AMU)
            holds = D_mix <= D_best * (1.0 + 1e-9) + 1e-12
            idig = g["ID_IG"].to_numpy()[:k]
            m = adm
            rows.append(
                {
                    "window": w.name,
                    "material": mat,
                    "E_keV": float(E),
                    "fluence_e_nm2": float(phi),
                    "x_total_q50": float(np.median(x_tot)),
                    "ID_IG_q50": float(np.median(idig)),
                    "p_admissible": float(np.mean(adm)),
                    "D_mixture_q50": float(np.median(D_mix[m])) if m.any() else float("nan"),
                    "D_mixture_q95": float(np.quantile(D_mix[m], 0.95))
                    if m.any()
                    else float("nan"),
                    "D_best_single_class_q50": float(np.median(D_best[m]))
                    if m.any()
                    else float("nan"),
                    "p_mixture_bound_holds": float(np.mean(holds[m])) if m.any() else float("nan"),
                    "D_per_defect_site_mixture_q50": float(
                        np.median(
                            np.where(
                                s_def > 0,
                                (h_mix - scale * host_sites * host_per_site[idx])
                                / np.where(s_def > 0, s_def, 1.0),
                                0.0,
                            )[m]
                        )
                    )
                    if m.any()
                    else float("nan"),
                    "theta_H_q50": float(np.median(th)),
                    "omitted_classes": ",".join(omitted),
                    "n_draws": int(k),
                    "n_admissible_draws": int(m.sum()),
                }
            )
    return pd.DataFrame(rows)


def mixed_class_test(
    class_draws: dict[str, dict[str, dict[str, ClassDraws]]],
    landscapes: dict[str, Any],
    windows: list[OperatingWindow],
    bound: str = "L_D_min_1nm",
) -> list[dict[str, Any]]:
    """Per-site comparison of the mixed configuration classes with the pure classes (H6)."""
    pairs = {
        "mixed_vacancy_cnt": ("monovacancy", "cnt_zigzag_d0.78"),
        "mixed_sw_cnt": ("stone_wales", "cnt_zigzag_d0.78"),
    }
    out = []
    x_am = 1.0 / (np.pi * 38.2)
    for mixed, pure in pairs.items():
        for w in windows:
            dm = class_draws.get(mixed, {}).get(w.name, {}).get(bound)
            if dm is None:
                continue
            h_mixed = (
                per_defect_delivered_H(
                    dm,
                    landscapes[mixed].sites_per_defect,
                    x_am,
                    landscapes[mixed].delta_mass_per_defect_amu,
                )
                / landscapes[mixed].sites_per_defect
            )
            best = None
            for p in pure:
                dp = class_draws.get(p, {}).get(w.name, {})
                cd = dp.get(bound) or dp.get("whole")
                if cd is None:
                    continue
                x = 1.0 if landscapes[p].whole_material else x_am
                h = (
                    per_defect_delivered_H(
                        cd,
                        landscapes[p].sites_per_defect,
                        x,
                        landscapes[p].delta_mass_per_defect_amu,
                    )
                    / landscapes[p].sites_per_defect
                )
                best = h if best is None else np.maximum(best, h)
            if best is None:
                continue
            k = min(len(h_mixed), len(best))
            exceeds = h_mixed[:k] > (1.0 + MIXTURE_TOLERANCE) * best[:k]
            out.append(
                {
                    "mixed_class": mixed,
                    "pure_classes": list(pure),
                    "window": w.name,
                    "per_site_delivered_mixed_q50": float(np.median(h_mixed[:k])),
                    "per_site_delivered_best_pure_q50": float(np.median(best[:k])),
                    "p_mixed_exceeds_best_pure_by_20_percent": float(np.mean(exceeds)),
                    "both_zero": bool(np.median(h_mixed[:k]) == 0.0 and np.median(best[:k]) == 0.0),
                    "pure_tube_reference_on_sheet_proxy": any(
                        q.startswith("cnt_") and landscapes[q].on_sheet_proxy for q in pure
                    ),
                    "pending": bool(
                        landscapes[mixed].anchor_status == "awaiting_anchors"
                        or "barrier_prior_no_pathway" in landscapes[mixed].barrier_flags
                    ),
                }
            )
    return out


__all__ = [
    "MIXTURE_TOLERANCE",
    "mixed_class_test",
    "mixture_capacity_draws",
    "per_defect_delivered_H",
]

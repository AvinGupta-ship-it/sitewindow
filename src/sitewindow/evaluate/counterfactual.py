"""Experiment E9: counterfactual and regime analysis with the negative controls (manual C7).

Counterfactuals: the dischargeable capacity of each chemisorption class at the atomic-source
window at 473 K when every release barrier is lowered by delta (0.2, 0.5 and 1.0 eV); the
molecular capacity of the basal plane and of the strongest pore and tube geometries under the
three entropy models and under each standard window. Negative controls: pristine graphene under
W1 must give near-zero deliverable capacity (the basal physisorption well is far weaker than the
window optimum) and a homogeneous landscape at the swing optimum must recover D_max within a
part in a thousand. Regime diagram: for a site energy per hydrogen relative to one half H2 on
the atomic channel and a release barrier, the limiting mechanism of the dischargeable capacity
under W4 at 473 K and of the deliverable capacity under W1 (thermodynamic swing, kinetic
release, kinetic charge, mass limit), labelled on a grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sitewindow.constants import EV_TO_KJ_PER_MOL, K_B_EV, M_C_AMU, M_H_AMU
from sitewindow.evaluate.capacity import atomic_entropy_eV_K, dissociative_occupancy
from sitewindow.evaluate.heterogeneity import basal_sites_per_C, capacity_two_site
from sitewindow.evaluate.sites import (
    ClassLandscape,
    physisorption_sites,
    strongest_physisorption_by_class,
)
from sitewindow.kinetics.saturation import PAIR
from sitewindow.theory.deliverable import (
    SiteTable,
    bound_wt_percent,
    deliverable,
    monolayer_capacity_mol_per_kg,
)
from sitewindow.theory.entropy import DEFAULT_MODEL_SET, ConstantEntropy
from sitewindow.theory.selection import selected_entropy
from sitewindow.theory.window import W1, W2, W3, OperatingWindow

BARRIER_REDUCTIONS_EV = (0.2, 0.5, 1.0)
NEAR_ZERO_WT = 0.5


def barrier_counterfactual(
    landscapes: dict[str, ClassLandscape],
    release_sampler: Any,
    window: OperatingWindow,
    estimates_barriers: dict[str, Any],
    n: int = 2000,
) -> list[dict[str, Any]]:
    """Dischargeable capacity per class under W4 at the window's T_r with the release barrier
    lowered by delta: a first-order step with the class's central barrier (the network's lowest
    recombination barrier, or the midpoint of the prior) and the prefactor prior."""
    rng = np.random.default_rng(3)
    out = []
    lognu = rng.normal(13.0, 1.0 / 1.645, n)
    for name, cl in landscapes.items():
        E0 = _central_barrier(cl, estimates_barriers)
        if E0 is None:
            continue
        x = 1.0 if cl.whole_material else 1.0 / (np.pi * 38.2)
        g = cl.sites_per_defect
        cap = x * g
        for delta in (0.0, *BARRIER_REDUCTIONS_EV):
            E = max(E0 - delta, 0.0)
            k = 10**lognu * np.exp(-E / (K_B_EV * window.T_r))
            f = -np.expm1(-k * window.tau_r)
            D = (
                100.0
                * cap
                * f
                * (f >= window.eta_r)
                * M_H_AMU
                / (M_C_AMU + x * cl.delta_mass_per_defect_amu + cap * M_H_AMU)
            )
            out.append(
                {
                    "class": name,
                    "window": window.name,
                    "barrier_central_eV": E0,
                    "saturation_source": cl.saturation_source,
                    "delta_eV": delta,
                    "barrier_eV": E,
                    "release_q50": float(np.median(f)),
                    "p_release_ge_eta": float(np.mean(f >= window.eta_r)),
                    "D_dischargeable_q50": float(np.median(D)),
                    "D_dischargeable_q95": float(np.quantile(D, 0.95)),
                }
            )
    return out


def _central_barrier(cl: ClassLandscape, barriers: dict[str, Any]) -> float | None:
    """The class's central release barrier under W4: for the sheet and the tubes the saturation
    pathway (graphane pair) since the atomic source saturates the sites, else the lowest
    H2-releasing step of the network, else the midpoint of the prior."""
    base = cl.name.split("_d")[0] if cl.name.startswith("cnt_") else cl.name
    if cl.saturation is not None and cl.saturation.is_own:
        return float(cl.saturation.estimates[PAIR].value_eV)
    if base in ("basal", "cnt_armchair", "cnt_zigzag") and "basal/graphane_pair_recomb" in barriers:
        return float(barriers["basal/graphane_pair_recomb"]["value_eV"])
    if cl.network is not None:
        keys = [s.barrier_key for s in cl.network.steps if s.h2_released > 0]
        vals = []
        for k in keys:
            key = k if cl.diameter_nm is None else f"{k}@d={cl.network.diameter_nm:.2f}nm"
            if key in barriers:
                vals.append(float(barriers[key]["value_eV"]))
        if vals:
            return float(min(vals))
    if cl.barrier_prior is not None:
        return float(sum(cl.barrier_prior) / 2.0)
    return None


def molecular_counterfactuals() -> list[dict[str, Any]]:
    """Basal plane and the strongest pore and tube geometries under the entropy models and windows."""
    sites = physisorption_sites()
    n_total = basal_sites_per_C()
    out = []
    for w in (W1, W2, W3):
        best = strongest_physisorption_by_class(sites, w.T_r)
        for model in DEFAULT_MODEL_SET:
            for cls in ("basal", "pore_slit", "cnt_interior", "cnt_interstitial", "cnt_groove"):
                for pset, s in best.get(cls, {}).items():
                    eps = 0.5 * (s.eps_at(w.T_c) + s.eps_at(w.T_r))
                    D = capacity_two_site(eps, eps, 0.0, w, model, n_total)
                    out.append(
                        {
                            "window": w.name,
                            "entropy_model": model.name,
                            "class": cls,
                            "site_id": s.site_id,
                            "parameter_set": pset,
                            "eps_kJ_mol": eps * EV_TO_KJ_PER_MOL,
                            "D_wt_percent": D,
                            "D_max_wt_percent": bound_wt_percent(w, "molecular", model)[
                                "D_max_wt_percent"
                            ],
                        }
                    )
    return out


def negative_controls() -> dict[str, Any]:
    sites = physisorption_sites()
    n_total = basal_sites_per_C()
    best = strongest_physisorption_by_class(sites, W1.T_r)
    model = selected_entropy()
    pristine = {
        pset: capacity_two_site(
            0.5 * (s.eps_at(W1.T_c) + s.eps_at(W1.T_r)), 0.0, 0.0, W1, model, n_total
        )
        for pset, s in best["basal"].items()
    }
    pristine_minus_8R = {
        pset: capacity_two_site(
            0.5 * (s.eps_at(W1.T_c) + s.eps_at(W1.T_r)), 0.0, 0.0, W1, ConstantEntropy(), n_total
        )
        for pset, s in best["basal"].items()
    }
    b = bound_wt_percent(W1, "molecular", model)
    n_sites = monolayer_capacity_mol_per_kg() / 1000.0 * M_C_AMU
    t = SiteTable(
        np.array([b["eps_D_eV"]]),
        np.array([np.nan]),
        np.array([1e13]),
        np.array([1]),
        np.array([n_sites]),
        np.array([1.0]),
        np.array([0.0]),
        np.array([0]),
    )
    d_star = float(deliverable(t, W1, model).D_wt_percent)
    return {
        "pristine_graphene_W1_wt_percent": pristine,
        "pristine_graphene_W1_wt_percent_constant_minus_8R": pristine_minus_8R,
        "entropy_model": model.name,
        "pristine_graphene_near_zero": bool(max(pristine.values()) < NEAR_ZERO_WT),
        "homogeneous_optimum_W1_wt_percent": d_star,
        "D_max_W1_wt_percent": b["D_max_wt_percent"],
        "homogeneous_optimum_recovers_bound": bool(
            abs(d_star - b["D_max_wt_percent"]) < 1e-3 * b["D_max_wt_percent"]
        ),
        "near_zero_threshold_wt_percent": NEAR_ZERO_WT,
    }


def regime_diagram(
    T_r: float = 473.15, tau: float = 1.0e3, eta: float = 0.9, n_eps: int = 41, n_E: int = 41
) -> pd.DataFrame:
    """Limiting mechanism over (site energy per H relative to 1/2 H2, release barrier) for a
    homogeneous atomic-channel landscape of one site per carbon: under W4 at T_r (dischargeable)
    and under W1 (deliverable with H2-gas charging)."""
    eps_grid = np.linspace(-2.0, 0.6, n_eps)
    E_grid = np.linspace(0.5, 3.0, n_E)
    rows = []
    ds_c = atomic_entropy_eV_K(W1.T_c, W1.P_c)
    ds_r = atomic_entropy_eV_K(W1.T_r, W1.P_r)
    cap = 100.0 * M_H_AMU / (M_C_AMU + M_H_AMU)
    for eps in eps_grid:
        th_c = float(dissociative_occupancy(np.array([eps]), W1.T_c, W1.P_c, ds_c)[0])
        th_r = float(dissociative_occupancy(np.array([eps]), W1.T_r, W1.P_r, ds_r)[0])
        sw = th_c - th_r
        for E in E_grid:
            k = 1e13 * np.exp(-E / (K_B_EV * T_r))
            f = -np.expm1(-k * tau)
            k1 = 1e13 * np.exp(-E / (K_B_EV * W1.T_r))
            f1 = -np.expm1(-k1 * W1.tau_r)
            D_w4 = cap * f * (f >= eta)
            D_w1 = 100.0 * sw * (f1 >= eta) * M_H_AMU / (M_C_AMU + th_c * M_H_AMU)
            mech_w4 = (
                "kinetic_release"
                if f < eta
                else ("mass_limited" if D_w4 > 0.9 * cap else "thermodynamic")
            )
            if sw < 0.01:
                mech_w1 = "thermodynamic"
            elif f1 < eta:
                mech_w1 = "kinetic_release"
            else:
                mech_w1 = (
                    "kinetic_charge"  # the H2 dissociation step the landscape does not contain
                )
            rows.append(
                {
                    "eps_half_H2_eV": float(eps),
                    "E_release_eV": float(E),
                    "release_W4_473K": float(f),
                    "D_dischargeable_W4_wt": float(D_w4),
                    "mechanism_W4": mech_w4,
                    "swing_W1": float(sw),
                    "D_deliverable_W1_upper_wt": float(D_w1),
                    "mechanism_W1": mech_w1,
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "BARRIER_REDUCTIONS_EV",
    "NEAR_ZERO_WT",
    "barrier_counterfactual",
    "molecular_counterfactuals",
    "negative_controls",
    "regime_diagram",
]

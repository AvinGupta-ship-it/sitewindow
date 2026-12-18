"""Physisorption potential sets in the evaluation (manual C2, physisorption potentials; C7).

The registered treatment carries the three pair-potential sets (the Steele-Buch and
Steele-Darkrim-Levesque combinations and the Steele-Buch set with its well depth scaled to the
coronene benchmark B3) through the landscape and reports the spread between them as the
physisorption model-form uncertainty: H3 pools the gains of the adjacent classes over the three
sets, the molecular capacities of the basal plane and of the pore and tube geometries under W1 to
W3 are reported for every set, B4 judges the B3-calibrated set (B3 is the registered anchor of
that set and B4 its leave-one-out check), and the monolayer areal density of the molecular
channel is the C1 selection, fitted with the B3-calibrated set. The Tier-1 physisorption
calculations are registered as cross-checks of the potential tier (optB88-vdW "for physisorption
cross-checks"); they calibrate no parameter (``tier1_cross_check``).

``potential_set_sensitivity`` reports the results of the molecular channel under each set alone
beside the registered treatment: the H3 statement from the gains of that set only, the
capacities of the basal plane and of the pore and tube geometries under W1 to W3, the
pristine-sheet control, the B4 site energies, and the molecular bound per area under the areal
density that the set's own cryogenic fit gives, with the window efficiency, which no potential
enters. It is a sensitivity analysis and changes no registered result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from sitewindow import paths
from sitewindow.evaluate.heterogeneity import heterogeneity_analysis
from sitewindow.evaluate.hypotheses import h3_statement
from sitewindow.evaluate.sites import PHYSISORPTION_SETS
from sitewindow.theory.deliverable import bound_wt_percent
from sitewindow.theory.selection import selected_areal_density, selected_entropy
from sitewindow.theory.window import OperatingWindow

CALIBRATED_SET = "LJ:steele_buch_b3"
"""The B3-calibrated set (``physisorption.calibrated_potential``)."""

REGISTERED_TREATMENT: dict[str, str] = {
    "H3": "gains of the adjacent classes pooled over the three sets",
    "B4": "the B3-calibrated set (pass flag); the literature sets reported beside it",
    "W1_W3_capacities": "every set reported; the range over the sets is the model-form spread",
    "corpus_comparisons": "every set; the areal density of the molecular channel from the "
    "B3-calibrated fit (C1 selection)",
    "tier1_physisorption_anchors": "cross-checks of the potential tier and C2 acceptance (iii); "
    "no parameter is calibrated on them",
}

SURFACE_CLASSES: tuple[str, ...] = (
    "basal",
    "pore_slit",
    "cnt_interior",
    "cnt_interstitial",
    "cnt_groove",
)

PER_AREA_SSA_M2_G = 1000.0
"""Specific surface area at which the molecular bound is stated per area (the per-1000 m^2 g^-1
bound of the evaluation report)."""

MONOLAYER_DENSITY_RANGE_NM2 = (6.36, 9.4)
"""Densities of a completed H2 monolayer on graphite (molecules per nm^2) that bound the
sensitivity of the per-area bound to the areal density (manual, C1): the commensurate
sqrt3 x sqrt3 R30 layer, one molecule per three hexagons, and the densest single layer, the
second-layer promotion density 0.094 A^-2 of the calorimetric phase diagram (Wiechert 1991, as
compared in Gordillo and Boronat 2013)."""
AREAL_DENSITY_GRID_NM2 = (7.0, 8.0, 9.0)


def tier1_cross_check(
    anchor_root: Path | str | None = None,
) -> dict[str, Any]:
    """The Tier-1 physisorption anchors against the classical minimum of every pair-potential set
    on the identical structure: the difference (set minus Tier 1, kJ/mol), the standard
    uncertainty of the anchor and whether the set lies within it."""
    from sitewindow.constants import EV_TO_KJ_PER_MOL

    root = Path(anchor_root) if anchor_root is not None else paths.processed() / "tier1" / "anchors"
    records = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]
    phys = [r for r in records if r.get("kind") == "physisorption" and r.get("converged")]
    out: dict[str, Any] = {"anchors": [], "by_set": {}}
    sets = sorted({s for r in phys for s in (r.get("potential_tier") or {})})
    for r in phys:
        t1 = float(r["binding_kJ_mol"]["E_bind_H2_counterpoise"])
        sigma = float(r.get("sigma_eV", 0.0)) * EV_TO_KJ_PER_MOL
        if not sigma:
            sigma = _anchor_sigma_kJ(r)
        row: dict[str, Any] = {
            "site_class": r["site_class"],
            "site_id": r["site_id"],
            "tier1_kJ_mol": t1,
            "sigma_kJ_mol": sigma,
            "sets": {},
        }
        for s in sets:
            e = float(r["potential_tier"][s]["E_site_min_kJ_mol"])
            row["sets"][f"LJ:{s}"] = {
                "E_kJ_mol": e,
                "difference_kJ_mol": e - t1,
                "within_sigma": bool(abs(e - t1) <= sigma),
            }
        out["anchors"].append(row)
    for s in sets:
        key = f"LJ:{s}"
        diffs = [a["sets"][key]["difference_kJ_mol"] for a in out["anchors"]]
        within = [a["sets"][key]["within_sigma"] for a in out["anchors"]]
        out["by_set"][key] = {
            "n_anchors": len(diffs),
            "n_within_sigma": int(sum(within)),
            "mean_difference_kJ_mol": float(sum(diffs) / len(diffs)) if diffs else None,
            "differences_kJ_mol": diffs,
        }
    return out


def _anchor_sigma_kJ(record: dict[str, Any]) -> float:
    """Standard uncertainty of a physisorption anchor (manual C2, Tier-1 physisorption anchors):
    the numerical component of 0.005 eV and half the counterpoise correction, in quadrature."""
    from sitewindow.constants import EV_TO_KJ_PER_MOL

    bsse = float(record["binding_eV"]["basis_superposition_eV"])
    return float((0.005**2 + (0.5 * bsse) ** 2) ** 0.5 * EV_TO_KJ_PER_MOL)


def _capacities(cf: pd.DataFrame, pset: str, model: str) -> dict[str, dict[str, float]]:
    rows = cf[(cf["parameter_set"] == pset) & (cf["entropy_model"] == model)]
    return {
        str(w): {
            str(r["class"]): float(r["D_wt_percent"])
            for _, r in g.iterrows()
            if r["class"] in SURFACE_CLASSES
        }
        for w, g in rows.groupby("window")
    }


def _capacity_range(cf: pd.DataFrame, pset: str) -> dict[str, dict[str, list[float]]]:
    rows = cf[cf["parameter_set"] == pset]
    return {
        str(w): {
            str(c): [float(gg["D_wt_percent"].min()), float(gg["D_wt_percent"].max())]
            for c, gg in g.groupby("class")
        }
        for w, g in rows.groupby("window")
    }


def per_area_bound(
    windows: list[OperatingWindow], areal_density_by_set: dict[str, float]
) -> dict[str, Any]:
    """The molecular bound per 1000 m^2 g^-1 under the selected areal density and under the
    density each set's cryogenic fit gives; the window efficiency and the optimum site energy,
    which no potential enters, beside it."""
    model = selected_entropy()
    out: dict[str, Any] = {}
    lo, hi = MONOLAYER_DENSITY_RANGE_NM2
    selected = selected_areal_density()
    grid = sorted({lo, selected, *AREAL_DENSITY_GRID_NM2, hi})
    for w in windows:
        if w.charging_mode != "H2_gas":
            continue
        sel = bound_wt_percent(w, "molecular", model, ssa_m2_g=PER_AREA_SSA_M2_G)
        by_density = {
            f"{n:.3f}": bound_wt_percent(
                w, "molecular", model, areal_density_nm2=n, ssa_m2_g=PER_AREA_SSA_M2_G
            )["D_max_wt_percent"]
            for n in grid
        }
        out[w.name] = {
            "eta": sel["eta"],
            "eps_star_eV": sel["eps_star_eV"],
            "D_max_selected_density_wt": sel["D_max_wt_percent"],
            "D_max_by_set_density_wt": {
                s: bound_wt_percent(
                    w,
                    "molecular",
                    model,
                    areal_density_nm2=float(n),
                    ssa_m2_g=PER_AREA_SSA_M2_G,
                )["D_max_wt_percent"]
                for s, n in areal_density_by_set.items()
            },
            "areal_density_sensitivity": {
                "label": "sensitivity analysis: the registered areal density is unchanged",
                "selected_density_nm2": selected,
                "range_nm2": [lo, hi],
                "D_max_by_density_wt": by_density,
                "ratio_at_upper_end": by_density[f"{hi:.3f}"] / sel["D_max_wt_percent"],
            },
        }
    return out


def _b4_by_set() -> dict[str, Any] | None:
    """The B4 site energies and verdicts of every set (``validation.runners.run_B4_computed``)."""
    try:
        from sitewindow.validation.runners import _registry, run_B4_computed

        b4 = run_B4_computed(_registry())
    except Exception:  # pragma: no cover - registry or structures unavailable
        return None
    return {"predicted_kJ_mol": b4["predicted"], "within_interval": b4["checks"]}


def potential_set_sensitivity(
    windows: list[OperatingWindow],
    cf_molecular: pd.DataFrame,
    controls: dict[str, Any],
    n_samples: int,
    seed: int,
    molecular_scale: dict[str, Any] | None = None,
    sets: tuple[str, ...] = PHYSISORPTION_SETS,
    het: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The results of the molecular channel under each potential set alone (module docstring).
    With ``het``, the E5 analysis of the registered treatment, H3 under each set is read from its
    draws split by set (``H3_by_set``); without it, E5 is run for each set alone."""
    model = selected_entropy().name
    scale = molecular_scale
    if scale is None:
        p = paths.processed() / "full" / "molecular_scale.json"
        scale = json.loads(p.read_text()) if p.exists() else {}
    densities = ((scale or {}).get("selection") or {}).get("areal_density_by_set_nm2") or {}
    by_set: dict[str, Any] = {}
    for pset in sets:
        if het is not None and pset in (het.get("H3_by_set") or {}):
            h3 = h3_statement({"H3": het["H3_by_set"][pset]})
        else:
            h3 = h3_statement(
                heterogeneity_analysis(windows, n_samples=n_samples, seed=seed, sets=(pset,))
            )
        by_set[pset] = {
            "H3": {
                "status": h3["status"],
                "P_delta_D_below_half_wt": h3["P_delta_D_below_half_wt"],
                "max_delta_D_g6_q95_wt": h3["max_delta_D_g6_q95_wt"],
                "all_adjacent_sites_between_basal_and_eps_c": h3[
                    "all_adjacent_sites_between_basal_and_eps_c"
                ],
            },
            "capacities_selected_model_wt": _capacities(cf_molecular, pset, model),
            "capacities_range_over_entropy_models_wt": _capacity_range(cf_molecular, pset),
            "pristine_control_W1_wt": (controls.get("pristine_graphene_W1_wt_percent") or {}).get(
                pset
            ),
            "areal_density_own_fit_nm2": densities.get(pset),
        }
    return {
        "registered_treatment": REGISTERED_TREATMENT,
        "calibrated_set": CALIBRATED_SET,
        "entropy_model": model,
        "label": "sensitivity analysis: each potential set alone; the registered results pool "
        "or report the three sets",
        "tier1_cross_check": tier1_cross_check(),
        "B4": _b4_by_set(),
        "by_set": by_set,
        "per_area_bound": per_area_bound(windows, densities),
    }


__all__ = [
    "CALIBRATED_SET",
    "REGISTERED_TREATMENT",
    "per_area_bound",
    "potential_set_sensitivity",
    "tier1_cross_check",
]

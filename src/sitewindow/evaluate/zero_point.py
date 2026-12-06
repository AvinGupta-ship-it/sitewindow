"""Bound on the zero-point correction of the chemisorption binding energies (manual C2, zero-point
corrections; C7, decisions that use binding energies).

The registered correction (C2 Assumptions) is class-level and comes from the C-H stretch of the
Tier-1 anchors: per hydrogen against one half H2 it is (1/2) h c nu_CH - (1/4) h c nu_HH. Until the
anchor stretches are computed the binding energies carry no correction, and every decision that
uses them either depends on the pending correction or is shown not to by the bound below.

The bound places the C-H stretch between 2000 and 3300 cm^-1 (3300 cm^-1 is the stretch of the
stiffest C-H bond, the sp C-H of alkynes; 2000 cm^-1 lies below the weakened bond of a hydrogen
chemisorbed on a basal carbon) and the H2 stretch between 4300 and 4410 cm^-1 (the PBE and the
experimental harmonic values), which gives -0.013 to +0.071 eV per H, widened to
``ZERO_POINT_BINDING_BOUND_EV``. The H1 statement is evaluated over a grid across the bound with
every class shifted by the same amount; H1 is decided class by class, each class's capacity
depends on its own sites only, and the grid also samples the interior of the bound, so a class
whose status is the same at every grid point does not depend on the pending correction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from sitewindow.evaluate.sites import ClassLandscape

HC_EV_CM = 1.239841984e-4
NU_CH_RANGE_CM1 = (2000.0, 3300.0)
NU_HH_RANGE_CM1 = (4300.0, 4410.0)
ZERO_POINT_BINDING_BOUND_EV = (-0.02, 0.08)
ZERO_POINT_BINDING_GRID_EV: tuple[float, ...] = (-0.02, 0.0, 0.02, 0.04, 0.06, 0.08)
H1_WINDOWS = ("W1", "W2")
H1_X_LABELS = ("x1", "L_D_min_1nm")


def stretch_correction_range_eV(
    nu_ch: tuple[float, float] = NU_CH_RANGE_CM1, nu_hh: tuple[float, float] = NU_HH_RANGE_CM1
) -> tuple[float, float]:
    """Range of (1/2) h c nu_CH - (1/4) h c nu_HH per hydrogen over the stretch ranges."""
    lo = 0.5 * HC_EV_CM * nu_ch[0] - 0.25 * HC_EV_CM * nu_hh[1]
    hi = 0.5 * HC_EV_CM * nu_ch[1] - 0.25 * HC_EV_CM * nu_hh[0]
    return float(lo), float(hi)


def shifted_landscapes(
    landscapes: dict[str, ClassLandscape], delta_eV: float
) -> dict[str, ClassLandscape]:
    """Every class with its site energies moved by ``delta_eV`` per H (weaker binding for a
    positive shift), the class-level zero-point correction of the binding energies."""
    return {
        k: replace(
            cl,
            sites=[replace(s, eps_mean_eV=s.eps_mean_eV + delta_eV) for s in cl.sites],
            zero_point_binding_eV=cl.zero_point_binding_eV + delta_eV,
        )
        for k, cl in landscapes.items()
    }


def zero_point_binding_bound(
    landscapes: dict[str, ClassLandscape],
    windows: Sequence[Any],
    settings: Any,
    sampler: Any,
    grid: Sequence[float] = ZERO_POINT_BINDING_GRID_EV,
) -> dict[str, Any]:
    """H1 class by class at every shift of ``grid`` (module docstring), from the same posterior
    draws as the decision (the capacity draws are seeded per run and the release fractions come
    from the decision's sampler); ``unchanged`` holds the classes whose status is the same at
    every shift."""
    from sitewindow.evaluate.capacity import evaluate_classes
    from sitewindow.evaluate.hypotheses import h1_statement

    pending = sorted(k for k, v in landscapes.items() if v.zero_point_status == "pending")
    lo, hi = stretch_correction_range_eV()
    out: dict[str, Any] = {
        "status": "pending" if pending else "applied",
        "classes_pending": pending,
        "bound_eV": list(ZERO_POINT_BINDING_BOUND_EV),
        "stretch_correction_range_eV": [lo, hi],
        "nu_CH_range_cm1": list(NU_CH_RANGE_CM1),
        "nu_HH_range_cm1": list(NU_HH_RANGE_CM1),
        "grid_eV": [float(x) for x in grid],
        "windows": list(H1_WINDOWS),
    }
    if not pending:
        return out
    wins = [w for w in windows if w.name in H1_WINDOWS]
    per_class: dict[str, dict[str, Any]] = {}
    for delta in grid:
        shifted = shifted_landscapes(landscapes, float(delta))
        table, _ = evaluate_classes(shifted, wins, settings, sampler, x_labels=H1_X_LABELS)
        h1 = h1_statement(table, shifted)
        for name, entry in h1["per_class"].items():
            row = per_class.setdefault(name, {"status": {}, "p_below": {}, "D_upper_q95_wt": {}})
            key = f"{float(delta):+.2f}"
            row["status"][key] = entry["status"]
            row["p_below"][key] = {w: entry["windows"][w]["p_below"] for w in entry["windows"]}
            row["D_upper_q95_wt"][key] = max(
                float(entry["windows"][w]["D_upper_q95"]) for w in entry["windows"]
            )
    for row in per_class.values():
        row["unchanged"] = len(set(row["status"].values())) == 1
        row["max_D_upper_q95_wt"] = float(np.max(list(row["D_upper_q95_wt"].values())))
    out["per_class"] = per_class
    out["unchanged"] = sorted(k for k, v in per_class.items() if v["unchanged"])
    out["changed"] = sorted(k for k, v in per_class.items() if not v["unchanged"])
    return out


__all__ = [
    "H1_WINDOWS",
    "H1_X_LABELS",
    "NU_CH_RANGE_CM1",
    "NU_HH_RANGE_CM1",
    "ZERO_POINT_BINDING_BOUND_EV",
    "ZERO_POINT_BINDING_GRID_EV",
    "shifted_landscapes",
    "stretch_correction_range_eV",
    "zero_point_binding_bound",
]

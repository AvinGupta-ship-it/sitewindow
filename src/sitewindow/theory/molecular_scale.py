"""Absolute scale of the molecular channel (manual C1, revision after the negative control):
per-area isotherms of the basal surface for every entropy model of the model set and every
pair-potential parameter set, compared with corpus isotherms normalized by their BET area, and
the selection of the entropy model and of the monolayer areal density from that comparison.

Prediction. For a basal site energy eps(T) (the Feynman-Hibbs-corrected pair-potential value at
the tabulated temperature nearest to T) the absolute loading per area is n_s theta(eps, T, P)
with the Langmuir occupancy of DERIVATIONS 2.1 under the entropy model, and the Gibbs excess that
an isotherm measures is the absolute loading minus the bulk gas held in the adsorbed layer,
rho_gas(T, P) d with d = 0.30 nm (the equilibrium height of H2 over graphite in the pair
potential) and rho_gas from the reference equation of state.

Comparison. Materials with a BET area in the material registry and hydrogen isotherms in the
corpus; the measured excess per area is the loading divided by the area. The areal density n_s
is fitted to the cryogenic points (T <= 100 K, P >= 1 bar) of each (model, parameter set) in
log space; the room-temperature points (T >= 280 K) and the intermediate points are then
predictions whose misfit judges the entropy model, since the areal density cannot change the
ratio of the uptakes at two temperatures. A series whose loading differs from the other series
of the same sample and temperature by more than a factor of ten at overlapping pressures is
excluded with the reason logged (a unit inconsistency of the database record). A material
without an area (AX-21_33) serves as a shape reference: the ratio of its uptake at room
temperature to its uptake at 77 K at the same pressure, which the area cancels.

Selection. The entropy model with the smallest root-mean-square log misfit of the points it did
not fit (room temperature and intermediate), averaged over the parameter sets; the areal density
is the value fitted under that model with the parameter set that reproduces the cryogenic
isotherms best (the smallest cryogenic misfit), the fitted values of the other sets being carried
as its range. The commensurate sqrt(3) x sqrt(3) R30 monolayer of H2 on graphite, one molecule
per three hexagons of 0.05240 nm^2, has 6.36 molecules per nm^2 and the dense incommensurate
layer about 9 to 10; a fitted density above the dense layer says the site energy of that set is
too weak for the measured 77 K excess, not that the monolayer is denser. The selection is written
to ``data/registry/molecular_channel.yaml`` for the window theory and the evaluation; nothing is
adjusted to the negative control, which is rerun afterwards and reported as it comes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar

from sitewindow import paths
from sitewindow.constants import EV_TO_KJ_PER_MOL, N_A
from sitewindow.experimental.eos import h2_density_mol_m3
from sitewindow.theory.entropy import DEFAULT_MODEL_SET, EntropyModel
from sitewindow.theory.window import occupancy

LAYER_THICKNESS_NM = 0.30
CRYO_T_MAX_K = 100.0
ROOM_T_MIN_K = 280.0
MIN_FIT_PRESSURE_BAR = 1.0
UNIT_INCONSISTENCY_FACTOR = 10.0
SHAPE_REFERENCE = "Carbon AX-21_33"
SHAPE_PRESSURE_BAR = 20.0
COMMENSURATE_MONOLAYER_NM2 = 1.0 / (3.0 * 0.05240)
"""The sqrt(3) x sqrt(3) R30 monolayer: one H2 per three graphite hexagons, 6.36 nm^-2."""
DENSE_MONOLAYER_NM2 = 9.5
"""The dense incommensurate H2 layer on graphite, about 9 to 10 nm^-2 (upper bound of a monolayer)."""
CORPUS = paths.processed() / "isodb_carbon_h2.parquet"
PHYSISORPTION = paths.results() / f"physisorption_{paths.result_tier()}.parquet"
METADATA = Path("data/registry/material_metadata.yaml")
SELECTION = Path("data/registry/molecular_channel.yaml")


@dataclass
class Series:
    material: str
    doi: str
    T_K: float
    P_bar: np.ndarray
    loading_mol_kg: np.ndarray
    excess_nm2: np.ndarray
    units: str
    record: str


@dataclass
class Material:
    name: str
    doi: str
    bet_area_m2_g: float
    area_source: str
    series: list[Series] = field(default_factory=list)


def basal_site_energies(path: Path | str = PHYSISORPTION) -> dict[str, dict[float | None, float]]:
    """eps (eV per H2) of the basal physisorption site per parameter set and tabulated temperature
    (None is the classical value)."""
    p = pd.read_parquet(path)
    b = p[(p["site_class"] == "basal") & (p["quantity"] == "E_bind_H2")]
    out: dict[str, dict[float | None, float]] = {}
    for _, r in b.iterrows():
        pset = str(r["engine"])
        T = None if pd.isna(r["temperature_K"]) else float(r["temperature_K"])
        out.setdefault(pset, {})[T] = float(r["value_eV"])
    return out


def eps_at(table: dict[float | None, float], T: float) -> float:
    temps = [t for t in table if t is not None]
    if not temps:
        return table[None]
    return table[min(temps, key=lambda t: abs(t - T))]


def excess_per_nm2(loading_mol_kg: np.ndarray, bet_area_m2_g: float) -> np.ndarray:
    return np.asarray(loading_mol_kg, dtype=float) / (bet_area_m2_g * 1000.0) * N_A * 1.0e-18


def gas_in_layer_nm2(
    T: float, P_bar: np.ndarray, layer_nm: float = LAYER_THICKNESS_NM
) -> np.ndarray:
    rho = h2_density_mol_m3(T, np.asarray(P_bar, dtype=float))
    return rho * layer_nm * 1.0e-9 * N_A * 1.0e-18


def per_area_isotherm(
    eps_eV: float,
    T: float,
    P_bar: np.ndarray,
    entropy: EntropyModel,
    areal_density_nm2: float,
    layer_nm: float = LAYER_THICKNESS_NM,
) -> tuple[np.ndarray, np.ndarray]:
    """Absolute and excess loading per nm^2 of a homogeneous basal surface."""
    P = np.asarray(P_bar, dtype=float)
    theta = np.array([float(occupancy(eps_eV, T, float(p), entropy, use_fugacity=True)) for p in P])
    absolute = areal_density_nm2 * theta
    return absolute, absolute - gas_in_layer_nm2(T, P, layer_nm)


def reference_materials(
    corpus: Path | str = CORPUS, metadata: Path | str = METADATA
) -> tuple[list[Material], list[dict[str, Any]]]:
    """Materials with a registered BET area and corpus isotherms, with the series exclusions."""
    meta = yaml.safe_load(Path(metadata).read_text())["materials"]
    corpus_t = pd.read_parquet(corpus)
    materials: list[Material] = []
    exclusions: list[dict[str, Any]] = []
    for m in meta:
        if not m.get("bet_area_m2_g"):
            continue
        rows = corpus_t[
            (corpus_t["adsorbent_hashkey"] == m["adsorbent_hashkey"])
            & (corpus_t["doi"].str.lower() == str(m["doi"]).lower())
        ]
        if rows.empty:
            continue
        mat = Material(
            str(m["adsorbent_name"]),
            str(m["doi"]),
            float(m["bet_area_m2_g"]),
            str(m.get("value_source", "primary")),
        )
        series = []
        for _, r in rows.iterrows():
            P = np.asarray(r["pressure_bar"], dtype=float)
            L = np.asarray(r["loading_mol_kg"], dtype=float)
            ok = (P > 0) & np.isfinite(L) & (L > 0)
            if ok.sum() < 3:
                continue
            series.append(
                Series(
                    mat.name,
                    mat.doi,
                    float(r["temperature_K"]),
                    P[ok],
                    L[ok],
                    excess_per_nm2(L[ok], mat.bet_area_m2_g),
                    str(r["adsorption_units"]),
                    str(r["isodb_filename"]),
                )
            )
        # Unit consistency within (material, temperature): where series of one sample and one
        # temperature disagree by more than UNIT_INCONSISTENCY_FACTOR at overlapping pressures, the
        # series recorded in volumetric units (cm3(STP)/g) are dropped and the mass-based series
        # (wt%, mmol/g, mg/g) kept, the database record's unit being the likely error.
        kept: list[Series] = []
        for s in series:
            others = [
                o
                for o in series
                if o is not s and abs(o.T_K - s.T_K) < 0.5 and "cm3" not in o.units
            ]
            if others and "cm3" in s.units:
                lo, hi = (
                    max(s.P_bar.min(), *(o.P_bar.min() for o in others)),
                    min(s.P_bar.max(), *(o.P_bar.max() for o in others)),
                )
                if hi > lo:
                    pg = np.linspace(lo, hi, 5)
                    mine = np.interp(pg, s.P_bar, s.loading_mol_kg)
                    ref = np.median(
                        [np.interp(pg, o.P_bar, o.loading_mol_kg) for o in others], axis=0
                    )
                    ratio = float(np.exp(np.mean(np.log(mine / ref))))
                    if ratio > UNIT_INCONSISTENCY_FACTOR or ratio < 1.0 / UNIT_INCONSISTENCY_FACTOR:
                        exclusions.append(
                            {
                                "material": s.material,
                                "doi": s.doi,
                                "T_K": s.T_K,
                                "record": s.record,
                                "units": s.units,
                                "ratio_to_mass_based_series": ratio,
                                "reason": "loading inconsistent with the mass-based series of the same sample and temperature by more than a factor of ten; the volumetric unit of the database record is taken to be the error",
                            }
                        )
                        continue
            if s.T_K < 50.0:
                continue
            kept.append(s)
        # The same sample's volumetric series at temperatures without a mass-based partner share
        # the record's unit and are dropped with the same reason when any partner temperature did.
        bad_units = {e["units"] for e in exclusions if e["material"] == mat.name}
        if bad_units:
            dropped = [s for s in kept if s.units in bad_units]
            for s in dropped:
                exclusions.append(
                    {
                        "material": s.material,
                        "doi": s.doi,
                        "T_K": s.T_K,
                        "record": s.record,
                        "units": s.units,
                        "ratio_to_mass_based_series": None,
                        "reason": "same database unit as a series shown inconsistent at another temperature of this sample",
                    }
                )
            kept = [s for s in kept if s.units not in bad_units]
        mat.series = kept
        if mat.series:
            materials.append(mat)
    return materials, exclusions


def shape_reference_series(
    corpus: Path | str = CORPUS, name: str = SHAPE_REFERENCE
) -> list[Series]:
    t = pd.read_parquet(corpus)
    out = []
    for _, r in t[t["adsorbent_name"] == name].iterrows():
        P = np.asarray(r["pressure_bar"], dtype=float)
        L = np.asarray(r["loading_mol_kg"], dtype=float)
        ok = (P > 0) & np.isfinite(L) & (L > 0)
        out.append(
            Series(
                name,
                str(r["doi"]),
                float(r["temperature_K"]),
                P[ok],
                L[ok],
                np.full(ok.sum(), np.nan),
                str(r["adsorption_units"]),
                str(r["isodb_filename"]),
            )
        )
    return out


def _fit_areal_density(
    eps_table: dict[float | None, float], model: EntropyModel, materials: list[Material]
) -> tuple[float, int]:
    pts = [
        (s.T_K, p, e)
        for m in materials
        for s in m.series
        if s.T_K <= CRYO_T_MAX_K
        for p, e in zip(s.P_bar, s.excess_nm2)
        if p >= MIN_FIT_PRESSURE_BAR and e > 0
    ]
    if not pts:
        return float("nan"), 0
    by_T: dict[float, list[tuple[float, float]]] = {}
    for T, p, e in pts:
        by_T.setdefault(T, []).append((p, e))
    cache = {T: (np.array([p for p, _ in v]), np.array([e for _, e in v])) for T, v in by_T.items()}
    theta = {
        T: np.array(
            [
                float(occupancy(eps_at(eps_table, T), T, float(p), model, use_fugacity=True))
                for p in P
            ]
        )
        for T, (P, _) in cache.items()
    }
    gas = {T: gas_in_layer_nm2(T, P) for T, (P, _) in cache.items()}

    def loss(log_ns: float) -> float:
        ns = 10.0**log_ns
        tot = 0.0
        for T, (_P, e) in cache.items():
            pred = ns * theta[T] - gas[T]
            good = pred > 0
            if good.sum() == 0:
                return 1.0e6
            tot += float(np.sum((np.log10(pred[good]) - np.log10(e[good])) ** 2)) + 10.0 * float(
                (~good).sum()
            )
        return tot

    res = minimize_scalar(loss, bounds=(np.log10(0.3), np.log10(30.0)), method="bounded")
    return float(10.0**res.x), len(pts)


def compare_models(
    models: tuple[EntropyModel, ...] = DEFAULT_MODEL_SET,
    materials: list[Material] | None = None,
    site_energies: dict[str, dict[float | None, float]] | None = None,
    shape: list[Series] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Per-point predictions and the per-(model, set) summary of the comparison."""
    if materials is None:
        materials, _ = reference_materials()
    site_energies = site_energies or basal_site_energies()
    shape = shape_reference_series() if shape is None else shape
    rows, summary = [], []
    for model in models:
        for pset, table in site_energies.items():
            ns, n_fit = _fit_areal_density(table, model, materials)
            res: dict[str, list[float]] = {"cryogenic": [], "intermediate": [], "room": []}
            for m in materials:
                for s in m.series:
                    eps = eps_at(table, s.T_K)
                    absolute, excess = per_area_isotherm(eps, s.T_K, s.P_bar, model, ns)
                    regime = (
                        "cryogenic"
                        if s.T_K <= CRYO_T_MAX_K
                        else ("room" if s.T_K >= ROOM_T_MIN_K else "intermediate")
                    )
                    for p, e_meas, a_pred, e_pred in zip(s.P_bar, s.excess_nm2, absolute, excess):
                        r = (
                            float(np.log10(e_pred / e_meas))
                            if (e_pred > 0 and e_meas > 0)
                            else float("nan")
                        )
                        rows.append(
                            {
                                "entropy_model": model.name,
                                "parameter_set": pset,
                                "material": m.name,
                                "area_source": m.area_source,
                                "T_K": s.T_K,
                                "P_bar": p,
                                "regime": regime,
                                "measured_excess_nm2": e_meas,
                                "predicted_absolute_nm2": a_pred,
                                "predicted_excess_nm2": e_pred,
                                "log10_ratio": r,
                                "fitted": regime == "cryogenic" and p >= MIN_FIT_PRESSURE_BAR,
                            }
                        )
                        if np.isfinite(r) and p >= MIN_FIT_PRESSURE_BAR:
                            res[regime].append(r)
            # shape reference: ratio of absolute uptakes at SHAPE_PRESSURE_BAR between room and 77 K
            shape_meas, shape_pred = [], None
            cold = [
                s for s in shape if abs(s.T_K - 77.0) < 0.5 and s.P_bar.max() >= SHAPE_PRESSURE_BAR
            ]
            warm = [
                s
                for s in shape
                if s.T_K >= ROOM_T_MIN_K and s.P_bar.max() >= SHAPE_PRESSURE_BAR * 0.95
            ]
            for w in warm:
                for c in cold:
                    shape_meas.append(
                        float(
                            np.interp(SHAPE_PRESSURE_BAR, w.P_bar, w.loading_mol_kg)
                            / np.interp(SHAPE_PRESSURE_BAR, c.P_bar, c.loading_mol_kg)
                        )
                    )
            if cold and warm:
                th_w = float(
                    occupancy(
                        eps_at(table, warm[0].T_K),
                        warm[0].T_K,
                        SHAPE_PRESSURE_BAR,
                        model,
                        use_fugacity=True,
                    )
                )
                th_c = float(
                    occupancy(
                        eps_at(table, 77.0), 77.0, SHAPE_PRESSURE_BAR, model, use_fugacity=True
                    )
                )
                shape_pred = th_w / th_c if th_c > 0 else float("nan")
            rms = {
                k: (float(np.sqrt(np.mean(np.square(v)))) if v else float("nan"))
                for k, v in res.items()
            }
            bias = {k: (float(np.mean(v)) if v else float("nan")) for k, v in res.items()}
            summary.append(
                {
                    "entropy_model": model.name,
                    "parameter_set": pset,
                    "eps_77K_kJ_mol": eps_at(table, 77.0) * EV_TO_KJ_PER_MOL,
                    "eps_298K_kJ_mol": eps_at(table, 298.15) * EV_TO_KJ_PER_MOL,
                    "areal_density_nm2": ns,
                    "n_fit_points": n_fit,
                    "rms_log10_cryogenic": rms["cryogenic"],
                    "rms_log10_room": rms["room"],
                    "rms_log10_intermediate": rms["intermediate"],
                    "bias_log10_room": bias["room"],
                    "bias_log10_intermediate": bias["intermediate"],
                    "n_room": len(res["room"]),
                    "n_intermediate": len(res["intermediate"]),
                    "shape_ratio_room_over_77K_measured": shape_meas,
                    "shape_ratio_room_over_77K_predicted": shape_pred,
                    "shape_log10_misfit": float(np.log10(shape_pred / np.median(shape_meas)))
                    if (shape_pred and shape_meas and np.isfinite(shape_pred))
                    else float("nan"),
                }
            )
    points = pd.DataFrame(rows)
    summ = pd.DataFrame(summary)
    selection = select_model(summ)
    return points, summ, selection


def select_model(summary: pd.DataFrame) -> dict[str, Any]:
    """The entropy model with the smallest out-of-fit misfit (room temperature and intermediate
    points, equally weighted where both exist) averaged over the parameter sets; the areal
    density is the median fitted value of that model."""
    scores = {}
    for model, g in summary.groupby("entropy_model"):
        parts = [g["rms_log10_room"].mean()]
        if g["n_intermediate"].sum() > 0:
            parts.append(g["rms_log10_intermediate"].mean())
        scores[model] = float(np.nanmean(parts))
    best = min(scores, key=lambda k: scores[k])
    g = summary[summary["entropy_model"] == best]
    best_set = g.sort_values("rms_log10_cryogenic").iloc[0]
    ns = float(best_set["areal_density_nm2"])
    return {
        "entropy_model": best,
        "out_of_fit_rms_log10_by_model": scores,
        "areal_density_nm2": ns,
        "areal_density_set": str(best_set["parameter_set"]),
        "areal_density_set_cryogenic_rms_log10": float(best_set["rms_log10_cryogenic"]),
        "areal_density_by_set_nm2": {
            str(r["parameter_set"]): float(r["areal_density_nm2"]) for _, r in g.iterrows()
        },
        "areal_density_range_nm2": [
            float(g["areal_density_nm2"].min()),
            float(g["areal_density_nm2"].max()),
        ],
        "commensurate_monolayer_nm2": COMMENSURATE_MONOLAYER_NM2,
        "dense_monolayer_nm2": DENSE_MONOLAYER_NM2,
        "sets_exceeding_dense_monolayer": [
            str(r["parameter_set"])
            for _, r in g.iterrows()
            if r["areal_density_nm2"] > DENSE_MONOLAYER_NM2
        ],
        "room_bias_log10_by_set": {
            str(r["parameter_set"]): float(r["bias_log10_room"]) for _, r in g.iterrows()
        },
        "shape_log10_misfit_by_model": {
            m: float(gg["shape_log10_misfit"].mean()) for m, gg in summary.groupby("entropy_model")
        },
    }


def run_molecular_scale(
    out_dir: Path | str = paths.results(), selection_path: Path | str = SELECTION
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    materials, exclusions = reference_materials()
    points, summary, selection = compare_models(materials=materials)
    report = {
        "layer_thickness_nm": LAYER_THICKNESS_NM,
        "fit": {
            "cryogenic_T_max_K": CRYO_T_MAX_K,
            "min_pressure_bar": MIN_FIT_PRESSURE_BAR,
            "room_T_min_K": ROOM_T_MIN_K,
        },
        "materials": [
            {
                "name": m.name,
                "doi": m.doi,
                "bet_area_m2_g": m.bet_area_m2_g,
                "area_source": m.area_source,
                "series": [
                    {
                        "T_K": s.T_K,
                        "n": int(len(s.P_bar)),
                        "units": s.units,
                        "P_max_bar": float(s.P_bar.max()),
                        "excess_max_nm2": float(s.excess_nm2.max()),
                    }
                    for s in m.series
                ],
            }
            for m in materials
        ],
        "excluded_series": exclusions,
        "shape_reference": SHAPE_REFERENCE,
        "summary": summary.to_dict(orient="records"),
        "selection": selection,
    }
    points.to_parquet(out_dir / "molecular_scale_points.parquet", index=False)
    (out_dir / "molecular_scale.json").write_text(json.dumps(report, indent=1, default=float))
    sel = {
        "entropy_model": selection["entropy_model"],
        "areal_density_nm2": round(selection["areal_density_nm2"], 3),
        "areal_density_set": selection["areal_density_set"],
        "areal_density_range_nm2": [round(x, 3) for x in selection["areal_density_range_nm2"]],
        "commensurate_monolayer_nm2": round(COMMENSURATE_MONOLAYER_NM2, 3),
        "layer_thickness_nm": LAYER_THICKNESS_NM,
        "evidence": "data/processed/full/molecular_scale.json (manual C1, Execution and decisions)",
        "materials": [m.name for m in materials],
    }
    Path(selection_path).write_text(
        "# Selection of the molecular-channel entropy model and monolayer areal density from the per-area\n# isotherm comparison (sitewindow theory molecular-scale; manual C1). Read by the window theory and C7.\n"
        + yaml.safe_dump(sel, sort_keys=False)
    )
    return report


__all__ = [
    "LAYER_THICKNESS_NM",
    "Material",
    "Series",
    "basal_site_energies",
    "compare_models",
    "per_area_isotherm",
    "reference_materials",
    "run_molecular_scale",
    "select_model",
    "shape_reference_series",
]

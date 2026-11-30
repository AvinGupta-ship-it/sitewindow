"""Defect-class populations under electron irradiation (manual C5; experiment E7).

For graphene and for nanotubes of the diameters in the registry, at the beam energies of E7
and over a logarithmic fluence grid, the rate equations of DERIVATIONS 7.1 are integrated with
the knock-on cross sections of the adopted smearing formulation (``thermal.py``): the vacancy
production cross section at the graphene threshold (or the circumference-averaged tube
threshold), the beam-induced conversion of a vacancy into a divacancy at the threshold of the
undercoordinated atom beside it (correlated sputtering, 14.7 eV), the Stone-Wales channel
with its bounded cross section, the thermally activated vacancy coalescence and interstitial
loss, and the phenomenological sub-threshold hydrogenation branch under its wide priors. The
parameters are sampled from the registry intervals (``data/registry/irradiation_parameters.yaml``)
and the trajectories summarized by quantiles; the admissible population set is the part of
each trajectory with x_tot at or below the amorphization bound, carried as the interval of
minimum inter-defect distances [1, 2] nm; the Raman coordinates I_D/I_G and I_D/I_D' follow from
DERIVATIONS 8 per population.

Outputs (``data/processed/full``): ``populations.parquet`` (quantiles per material, energy and
fluence), ``populations_draws.parquet`` (the sampled class densities on a coarse fluence grid,
for the capacity evaluation of C7), ``populations_report.json`` (cross sections per energy,
admissible fluence intervals, class shares and Raman coordinates at the bound, the
sub-threshold branch, and the B9 formulation comparison).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sitewindow import __version__, paths
from sitewindow.defects.raman import RamanParameters, population_raman
from sitewindow.defects.rates import RateParameters, amorphization_x_max, integrate_population
from sitewindow.defects.thermal import (
    ADOPTED_FORMULATION,
    TubeThreshold,
    compare_formulations,
    smeared_cross_section_barn,
    tube_cross_section_barn,
)

log = logging.getLogger(__name__)

REGISTRY = Path("data/registry/irradiation_parameters.yaml")
E7_ENERGIES_KEV: tuple[float, ...] = (5.0, 20.0, 30.0, 60.0, 80.0, 100.0, 200.0, 300.0)
FLUENCE_GRID = np.logspace(5.0, 13.0, 33)
COARSE_FLUENCE_INDEX = np.arange(0, 33, 4)
QUANTILES = (0.05, 0.5, 0.95)


def load_irradiation_parameters(path: Path | str = REGISTRY) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


@dataclass(frozen=True)
class Material:
    name: str
    diameter_nm: float | None = None

    @property
    def is_tube(self) -> bool:
        return self.diameter_nm is not None


def standard_materials(reg: dict[str, Any]) -> list[Material]:
    mats = [Material("graphene")]
    for d in reg["nanotube_threshold"]["diameters_nm"]:
        mats.append(Material(f"swcnt_d{float(d):.1f}nm", float(d)))
    return mats


def sample_parameters(
    reg: dict[str, Any], rng: np.random.Generator, n: int
) -> list[dict[str, float]]:
    """One parameter set per sample from the registry intervals (uniform; log-uniform for the
    cross sections and the adsorbate coverage; normal for the thresholds and migration barrier)."""
    thr, tube, rate, am, sub, ram = (
        reg["displacement_threshold"],
        reg["nanotube_threshold"],
        reg["rate_equations"],
        reg["amorphization"],
        reg["sub_threshold_hydrogenation"],
        reg["raman"],
    )

    def logu(lo_hi: list[float]) -> np.ndarray:
        return 10 ** rng.uniform(np.log10(lo_hi[0]), np.log10(lo_hi[1]), n)

    def u(lo_hi: list[float]) -> np.ndarray:
        return rng.uniform(lo_hi[0], lo_hi[1], n)

    E_d = np.clip(
        rng.normal(thr["graphene_eV"], thr["graphene_sd_eV"], n),
        thr["graphene_eV"] - 3.0,
        thr["graphene_eV"] + 3.0,
    )
    cols = {
        "E_d_eV": E_d,
        "E_d_undercoordinated_eV": np.full(n, float(thr["undercoordinated_eV"])),
        "A_eV_nm": u(tube["A_eV_nm"]),
        "E_parallel_eV": u(tube["E_parallel_eV"]),
        "E_mig_eV": np.clip(
            rng.normal(rate["vacancy_migration_eV"], rate["vacancy_migration_sd_eV"], n), 0.5, 2.5
        ),
        "sigma_SW_barn": logu(rate["stone_wales_cross_section_barn"]),
        "L_D_min_nm": u(am["L_D_min_nm"]),
        "C_A_prefactor": np.clip(rng.normal(160.0, float(ram["C_A_prefactor_sd"]), n), 40.0, 300.0),
        "sigma_H_barn": logu(sub["sigma_H_eff_barn"]),
        "sigma_ESD_barn": logu(sub["sigma_ESD_barn"]),
        "n_ads": logu(sub["n_ads"]),
    }
    return [{k: float(v[i]) for k, v in cols.items()} for i in range(n)]


def cross_sections_barn(
    E_keV: float, material: Material, p: dict[str, float], formulation: str, T_K: float
) -> tuple[float, float]:
    """(vacancy production, vacancy-to-divacancy conversion) cross sections of a sample."""
    if material.is_tube:
        thr = TubeThreshold(p["E_d_eV"], p["A_eV_nm"], p["E_parallel_eV"])
        s_v = tube_cross_section_barn(E_keV, float(material.diameter_nm), thr, formulation, T_K)
    else:
        s_v = smeared_cross_section_barn(E_keV, p["E_d_eV"], formulation, T_K=T_K)
    s_dv = smeared_cross_section_barn(E_keV, p["E_d_undercoordinated_eV"], formulation, T_K=T_K)
    return s_v, s_dv


def trajectory(
    E_keV: float,
    material: Material,
    p: dict[str, float],
    reg: dict[str, Any],
    fluence_grid: np.ndarray = FLUENCE_GRID,
    formulation: str = ADOPTED_FORMULATION,
    T_K: float = 300.0,
) -> dict[str, np.ndarray]:
    """Class densities along the fluence grid for one parameter sample."""
    rate = reg["rate_equations"]
    s_v, s_dv = cross_sections_barn(E_keV, material, p, formulation, T_K)
    params = RateParameters(
        E_mig_V=p["E_mig_eV"],
        nu_mig_V=float(rate["prefactor_s"]),
        E_loss_I=float(rate["interstitial_loss_eV"]),
        E_rec_VI=float(rate.get("adatom_migration_eV", 0.4)),
        E_anneal_SW=float(rate["stone_wales_anneal_eV"]),
        dv_coalescence_capture_sites=float(rate["divacancy_capture_sites"]),
    )
    phi = float(rate["dose_rate_e_nm2_s"])
    t_eval = np.concatenate([[0.0], np.asarray(fluence_grid, dtype=float) / phi])
    out = integrate_population(
        phi,
        float(t_eval[-1]),
        T_K,
        s_v,
        s_dv,
        p["sigma_SW_barn"],
        params,
        t_eval=t_eval,
        sigma_H_barn=p["sigma_H_barn"],
        sigma_ESD_barn=p["sigma_ESD_barn"],
        n_ads=p["n_ads"],
        theta_sat=float(reg["sub_threshold_hydrogenation"]["theta_sat"]),
    )
    res = {k: np.asarray(v)[1:] for k, v in out.items()}
    res["sigma_V_barn"] = np.full(len(fluence_grid), s_v)
    res["sigma_DV_barn"] = np.full(len(fluence_grid), s_dv)
    res["x_amorph"] = np.full(
        len(fluence_grid),
        amorphization_x_max(
            p["L_D_min_nm"], float(reg["amorphization"]["areal_carbon_density_nm2"])
        ),
    )
    ram = population_raman(
        res["x_V"],
        res["x_DV"],
        res["x_SW"],
        res["theta_H"],
        params=RamanParameters(C_A_prefactor=p["C_A_prefactor"]),
        stone_wales_class=str(reg["raman"]["stone_wales_ID_IDprime_class"]),
    )
    res.update({"L_D_nm": ram["L_D_nm"], "ID_IG": ram["ID_IG"], "ID_IDprime": ram["ID_IDprime"]})
    return res


def _fluence_at(x: np.ndarray, grid: np.ndarray, level: float) -> float:
    """First fluence at which ``x`` reaches ``level`` (log-linear interpolation), inf if never."""
    above = np.flatnonzero(x >= level)
    if len(above) == 0:
        return float("inf")
    k = int(above[0])
    if k == 0:
        return float(grid[0])
    x0, x1 = x[k - 1], x[k]
    f = (level - x0) / (x1 - x0) if x1 > x0 else 1.0
    return float(10 ** (np.log10(grid[k - 1]) + f * (np.log10(grid[k]) - np.log10(grid[k - 1]))))


def run_populations(
    out_dir: Path | str = paths.results(),
    n_samples: int = 300,
    energies_keV: tuple[float, ...] = E7_ENERGIES_KEV,
    seed: int = 0,
    registry: Path | str = REGISTRY,
    formulation: str | None = None,
    T_K: float = 300.0,
) -> dict[str, Any]:
    """Experiment E7: populations for every material and energy with posterior sampling."""
    t_start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = load_irradiation_parameters(registry)
    formulation = formulation or str(
        reg["thermal_smearing"].get("adopted_formulation", ADOPTED_FORMULATION)
    )
    rng = np.random.default_rng(seed)
    samples = sample_parameters(reg, rng, n_samples)
    materials = standard_materials(reg)
    grid = FLUENCE_GRID
    rows, draw_rows, report_entries = [], [], {}
    keys = ("x_V", "x_DV", "x_SW", "theta_H", "x_total", "L_D_nm", "ID_IG", "ID_IDprime")
    x_am_1 = amorphization_x_max(1.0)
    x_am_2 = amorphization_x_max(2.0)
    for mat in materials:
        for E in energies_keV:
            traj = [trajectory(float(E), mat, p, reg, grid, formulation, T_K) for p in samples]
            stack = {k: np.vstack([t[k] for t in traj]) for k in keys}
            s_v = np.array([t["sigma_V_barn"][0] for t in traj])
            s_dv = np.array([t["sigma_DV_barn"][0] for t in traj])
            cons = max(float(np.max(np.abs(t["conservation_residual"]))) for t in traj)
            for j, phi in enumerate(grid):
                row = {
                    "material": mat.name,
                    "diameter_nm": mat.diameter_nm,
                    "E_keV": float(E),
                    "fluence_e_nm2": float(phi),
                }
                for k in keys:
                    col = stack[k][:, j]
                    finite = col[np.isfinite(col)]
                    for q in QUANTILES:
                        row[f"{k}_q{int(q * 100):02d}"] = (
                            float(np.quantile(finite, q)) if len(finite) else float("nan")
                        )
                x_tot = stack["x_total"][:, j]
                row["p_admissible"] = float(
                    np.mean(x_tot <= np.array([t["x_amorph"][0] for t in traj]))
                )
                row["p_admissible_L1nm"] = float(np.mean(x_tot <= x_am_1))
                row["p_admissible_L2nm"] = float(np.mean(x_tot <= x_am_2))
                rows.append(row)
            for i in COARSE_FLUENCE_INDEX:
                for s_idx in range(n_samples):
                    draw_rows.append(
                        {
                            "sample": s_idx,
                            "material": mat.name,
                            "E_keV": float(E),
                            "fluence_e_nm2": float(grid[i]),
                            "x_V": float(stack["x_V"][s_idx, i]),
                            "x_DV": float(stack["x_DV"][s_idx, i]),
                            "x_SW": float(stack["x_SW"][s_idx, i]),
                            "theta_H": float(stack["theta_H"][s_idx, i]),
                            "ID_IG": float(stack["ID_IG"][s_idx, i]),
                            "L_D_min_nm": samples[s_idx]["L_D_min_nm"],
                        }
                    )
            # Admissible fluence interval and composition at the bound.
            phi_1 = np.array([_fluence_at(t["x_total"], grid, x_am_1) for t in traj])
            phi_2 = np.array([_fluence_at(t["x_total"], grid, x_am_2) for t in traj])
            comp = {}
            for name, bound in (("L_D_min_1nm", x_am_1), ("L_D_min_2nm", x_am_2)):
                shares = []
                for t in traj:
                    k = int(np.argmin(np.abs(t["x_total"] - bound)))
                    tot = t["x_V"][k] + t["x_DV"][k] + t["x_SW"][k]
                    shares.append(
                        [
                            t["x_V"][k] / tot if tot > 0 else np.nan,
                            t["x_DV"][k] / tot if tot > 0 else np.nan,
                            t["x_SW"][k] / tot if tot > 0 else np.nan,
                            t["ID_IG"][k],
                            t["ID_IDprime"][k],
                            t["theta_H"][k],
                            t["x_total"][k],
                        ]
                    )
                sh = np.array(shares, dtype=float)
                comp[name] = {
                    "x_amorph": bound,
                    "share_V_q50": _nanq(sh[:, 0], 0.5),
                    "share_DV_q50": _nanq(sh[:, 1], 0.5),
                    "share_SW_q50": _nanq(sh[:, 2], 0.5),
                    "ID_IG_q50": _nanq(sh[:, 3], 0.5),
                    "ID_IDprime_q50": _nanq(sh[:, 4], 0.5),
                    "theta_H_q50": _nanq(sh[:, 5], 0.5),
                    "reached_fraction": float(np.mean(sh[:, 6] >= 0.999 * bound)),
                }
            report_entries[f"{mat.name}@{E:g}keV"] = {
                "material": mat.name,
                "diameter_nm": mat.diameter_nm,
                "E_keV": float(E),
                "sigma_V_barn": {
                    "q05": float(np.quantile(s_v, 0.05)),
                    "q50": float(np.quantile(s_v, 0.5)),
                    "q95": float(np.quantile(s_v, 0.95)),
                },
                "sigma_DV_barn": {"q50": float(np.quantile(s_dv, 0.5))},
                "fluence_to_bound_e_nm2": {
                    "L_D_min_1nm": {
                        "q05": _q(phi_1, 0.05),
                        "q50": _q(phi_1, 0.5),
                        "q95": _q(phi_1, 0.95),
                        "p_reached": float(np.mean(np.isfinite(phi_1))),
                    },
                    "L_D_min_2nm": {
                        "q05": _q(phi_2, 0.05),
                        "q50": _q(phi_2, 0.5),
                        "q95": _q(phi_2, 0.95),
                        "p_reached": float(np.mean(np.isfinite(phi_2))),
                    },
                },
                "composition_at_bound": comp,
                "theta_H_at_max_fluence": {
                    "q05": float(np.quantile(stack["theta_H"][:, -1], 0.05)),
                    "q50": float(np.quantile(stack["theta_H"][:, -1], 0.5)),
                    "q95": float(np.quantile(stack["theta_H"][:, -1], 0.95)),
                },
                "max_conservation_residual": cons,
            }
            log.info(
                "%s %g keV: sigma_V %.3e barn, fluence to the 1 nm bound %.2e e/nm2 (median), theta_H at 1e13 e/nm2 %.3f (median)",
                mat.name,
                E,
                float(np.median(s_v)),
                float(np.median(phi_1)) if np.isfinite(phi_1).any() else float("inf"),
                float(np.median(stack["theta_H"][:, -1])),
            )
    table = pd.DataFrame(rows)
    draws = pd.DataFrame(draw_rows)
    table.to_parquet(out_dir / "populations.parquet", index=False)
    draws.to_parquet(out_dir / "populations_draws.parquet", index=False)
    comparison = compare_formulations(T_K=T_K)
    (out_dir / "knockon_formulations.json").write_text(
        json.dumps(comparison, indent=1, default=float)
    )
    report = {
        "package_version": __version__,
        "settings": {
            "n_samples": n_samples,
            "energies_keV": list(energies_keV),
            "seed": seed,
            "formulation": formulation,
            "T_K": T_K,
            "fluence_grid": [float(x) for x in grid],
            "dose_rate_e_nm2_s": reg["rate_equations"]["dose_rate_e_nm2_s"],
        },
        "materials": [asdict(m) for m in materials],
        "amorphization_x_max": {"L_D_min_1nm": x_am_1, "L_D_min_2nm": x_am_2},
        "entries": report_entries,
        "knockon_formulations": {
            "adopted": comparison["adopted_formulation"],
            "registered": comparison["registered_formulation"],
            "reproducing_80keV_tail": comparison["formulations_reproducing_80keV_tail"],
        },
        "sub_threshold_branch": "phenomenological: effective cross sections and adsorbate coverage drawn from the registry's wide log-uniform priors; reported separately from the knock-on populations",
        "wall_s": time.perf_counter() - t_start,
    }
    (out_dir / "populations_report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


def _q(x: np.ndarray, q: float) -> float:
    f = x[np.isfinite(x)]
    return float(np.quantile(f, q)) if len(f) else float("inf")


def _nanq(x: np.ndarray, q: float) -> float:
    f = x[np.isfinite(x)]
    return float(np.quantile(f, q)) if len(f) else float("nan")


__all__ = [
    "E7_ENERGIES_KEV",
    "FLUENCE_GRID",
    "Material",
    "REGISTRY",
    "cross_sections_barn",
    "load_irradiation_parameters",
    "run_populations",
    "sample_parameters",
    "standard_materials",
    "trajectory",
]

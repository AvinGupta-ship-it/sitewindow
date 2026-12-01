"""Global sensitivity of the capacity (manual C7, Section 8.1): Sobol first- and total-order
indices by Saltelli sampling with bootstrap confidence intervals, for two reference problems.

Problem A, the molecular channel: the deliverable capacity of a homogeneous physisorption
landscape under an isothermal pressure swing, with the site energy, the entropy of adsorption,
the release temperature and pressure and the monolayer areal density as inputs over the ranges
of the model set and the window family. Problem B, the atomic channel: the dischargeable
capacity of the basal dimer network at the atomic-source window, with the para and ortho
recombination barriers, the para-to-meta hop barrier, the prefactor, the release temperature
and the ortho share of the initial dimers as inputs over the ranges of the barrier uncertainty
and the window family. The index stability is reported over sample sizes 2^10 to 2^14 (the
bootstrap intervals of the three largest indices narrower than 0.1 at the largest size is
acceptance criterion G2).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sitewindow.constants import M_C_AMU, M_H2_AMU, M_H_AMU, R_GAS
from sitewindow.kinetics.pathways import basal_network
from sitewindow.kinetics.tpd_forward import integrate_isothermal, resolve_step_barriers
from sitewindow.theory.deliverable import monolayer_capacity_mol_per_kg
from sitewindow.theory.window import effective_pressure

PROBLEM_A = {
    "num_vars": 5,
    "names": ["eps_kJ_mol", "delta_S_over_R", "T_r_K", "P_r_bar", "areal_density_nm2"],
    "bounds": [[-14.0, -3.0], [-12.0, -4.0], [233.15, 358.15], [2.0, 10.0], [6.0, 14.0]],
}
PROBLEM_B = {
    "num_vars": 6,
    "names": [
        "E_para_eV",
        "E_ortho_eV",
        "E_para_to_meta_eV",
        "log10_nu",
        "T_r_K",
        "ortho_fraction",
    ],
    "bounds": [[1.0, 1.8], [1.3, 2.3], [1.1, 1.8], [12.0, 14.0], [358.15, 573.15], [0.0, 1.0]],
}


def model_a(X: np.ndarray, P_c: float = 100.0) -> np.ndarray:
    eps, dS, T, P_r, dens = X.T
    n_sites = (
        monolayer_capacity_mol_per_kg(1.0) / 1000.0 * M_C_AMU
    )  # sites per C per nm^-2 of areal density
    out = np.empty(len(X))
    for i in range(len(X)):
        K = math.exp(-(eps[i] * 1000.0 - T[i] * dS[i] * R_GAS) / (R_GAS * T[i]))
        fc = effective_pressure(T[i], P_c, True)
        th_c = K * fc / (1.0 + K * fc)
        th_r = K * P_r[i] / (1.0 + K * P_r[i])
        N = n_sites * dens[i]
        out[i] = 100.0 * N * (th_c - th_r) * M_H2_AMU / (M_C_AMU + N * th_c * M_H2_AMU)
    return out


def model_b(X: np.ndarray, tau: float = 1.0e3) -> np.ndarray:
    out = np.empty(len(X))
    for i, (Ep, Eo, Epm, lognu, T, fo) in enumerate(X):
        net = basal_network(float(fo))
        bar = {
            "basal/para_recomb": Ep,
            "basal/ortho_recomb": Eo,
            "basal/meta_recomb": 2.4,
            "basal/para_to_meta_hop": Epm,
            "basal/meta_to_ortho_hop": 0.8,
            "basal/monomer_hop": 0.95,
            "basal/monomer_atom_desorption": 1.08,
        }
        react = {"basal/para_to_meta_hop": 0.6, "basal/meta_to_ortho_hop": -0.64}
        steps = resolve_step_barriers(net, bar, react)
        pre = {s.name: 10**lognu for s in net.steps}
        f = integrate_isothermal(net, steps, pre, float(T), tau, rtol=1e-6)
        out[i] = 100.0 * f * M_H_AMU / (M_C_AMU + M_H_AMU)
    return out


def sobol_study(
    problem: dict[str, Any],
    model,
    powers: tuple[int, ...] = (10, 12, 14),
    seed: int = 0,
    n_boot: int = 100,
) -> dict[str, Any]:
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import sobol as sobol_sample

    results = {}
    for p in powers:
        N = 2**p
        X = sobol_sample.sample(problem, N, calc_second_order=False, seed=seed)
        Y = model(X)
        Si = sobol_analyze.analyze(
            problem,
            Y,
            calc_second_order=False,
            num_resamples=n_boot,
            conf_level=0.95,
            seed=seed + 1,  # SALib takes a zero seed for no seed
            print_to_console=False,
        )
        results[str(N)] = {
            "n_evaluations": int(len(Y)),
            "S1": dict(zip(problem["names"], [float(v) for v in Si["S1"]])),
            "S1_conf": dict(zip(problem["names"], [float(v) for v in Si["S1_conf"]])),
            "ST": dict(zip(problem["names"], [float(v) for v in Si["ST"]])),
            "ST_conf": dict(zip(problem["names"], [float(v) for v in Si["ST_conf"]])),
            "output_mean_wt": float(np.mean(Y)),
            "output_sd_wt": float(np.std(Y)),
        }
    largest = results[str(2 ** powers[-1])]
    top = sorted(largest["ST"].items(), key=lambda kv: -kv[1])[:3]
    return {
        "problem": problem,
        "results_by_N": results,
        "top_three_total_order": [
            {"name": k, "ST": v, "ci_width": 2.0 * largest["ST_conf"][k]} for k, v in top
        ],
        "G2_top_three_ci_width_below_0.1": bool(
            all(2.0 * largest["ST_conf"][k] < 0.1 for k, _ in top)
        ),
        "stability": {
            k: {str(2**p): results[str(2**p)]["ST"][k] for p in powers} for k in problem["names"]
        },
    }


def run_sobol(seed: int = 0, powers: tuple[int, ...] = (10, 12, 14)) -> dict[str, Any]:
    return {
        "A_molecular_isothermal_swing": sobol_study(PROBLEM_A, model_a, powers, seed),
        "B_atomic_basal_dimers_W4": sobol_study(
            PROBLEM_B, model_b, tuple(p for p in powers if p <= 12) or powers, seed
        ),
    }


__all__ = ["PROBLEM_A", "PROBLEM_B", "model_a", "model_b", "run_sobol", "sobol_study"]

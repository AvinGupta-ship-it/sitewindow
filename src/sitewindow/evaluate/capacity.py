"""Experiment E4: class-resolved deliverable and dischargeable capacity versus defect density
with posterior propagation (manual C7; DERIVATIONS 3, 5).

For every chemisorption class, window and defect density x_c on the grid from zero to the
amorphization bound (whole-material classes at x = 1), the capacity is evaluated over joint
posterior samples of the site energies (the calibrated landscape), the release kinetics (the C4
networks under the barrier uncertainty model, or the barrier prior of a class without a
computed pathway) and, where the window charges from H2 gas, the dissociative Langmuir swing
with the atomic entropy baseline (the adsorbed hydrogen loses one half of the H2 gas entropy
per atom, DERIVATIONS 3.1). Under the H2-gas windows the atomic channel needs the dissociative
charging of H2, whose barrier the landscape does not contain: the manual labels it non-cyclable
on the basal plane (C1), so the capacity is reported twice, with the charging taken as
admissible (the upper bound that the hypothesis tests use) and as inadmissible (zero). Under
the atomic-source windows (W4) the charged state is saturated and the dischargeable capacity is
the released fraction within the window time, kinetically admissible when it reaches the
threshold. Each evaluation records the deficit decomposition and the limiting mechanism, and
the bound of DERIVATIONS 5.4 is checked against every computed value.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sitewindow.constants import K_B_EV, M_C_AMU, M_H_AMU, N_A
from sitewindow.defects.rates import amorphization_x_max
from sitewindow.evaluate.sites import ClassLandscape
from sitewindow.kinetics import coverage as cov
from sitewindow.kinetics import saturation as sat
from sitewindow.kinetics.pathways import cluster_edge_network, graphane_network
from sitewindow.kinetics.workflow import (
    PriorSettings,
    RunSettings,
    build_estimates,
    class_shared_draws,
    propagate_network,
    shared_offsets,
    usable_network,
)
from sitewindow.theory.entropy import gas_rotational_entropy_h2, gas_translational_entropy
from sitewindow.theory.window import OperatingWindow, effective_pressure

WINDOWS_FILE = Path("configs/windows.yaml")
EV_J = 1.602176634e-19


def load_windows(path: Path | str = WINDOWS_FILE) -> list[OperatingWindow]:
    doc = yaml.safe_load(Path(path).read_text())
    out = []
    for w in doc["windows"]:
        out.append(
            OperatingWindow(
                str(w["name"]),
                T_c=float(w["T_c"]),
                P_c=float(w["P_c"]),
                T_r=float(w["T_r"]),
                P_r=float(w["P_r"]),
                tau_c=float(w.get("tau_c", 300.0)),
                tau_r=float(w.get("tau_r", 1.0e3)),
                eta_c=float(w.get("eta_c", 0.9)),
                eta_r=float(w.get("eta_r", 0.9)),
                charging_mode=str(w.get("charging_mode", "H2_gas")),  # type: ignore[arg-type]
            )
        )
    return out


def atomic_entropy_eV_K(T: float, P_bar: float) -> float:
    """Per-H entropy change of dissociative adsorption (eV K^-1): minus one half of the H2 gas
    entropy (translational plus rotational), the adsorbed atom's entropy taken as zero."""
    s_gas = gas_translational_entropy(T, P_bar) + gas_rotational_entropy_h2(T)  # J mol^-1 K^-1
    return float(-0.5 * s_gas / N_A / EV_J)


def dissociative_occupancy(
    eps_eV: np.ndarray, T: float, P_bar: float, delta_s_eV_K: float
) -> np.ndarray:
    """theta = sqrt(KP)/(1 + sqrt(KP)) with K from the per-H free energy (DERIVATIONS 3.1), vectorized."""
    f = effective_pressure(T, P_bar, True)
    dg = eps_eV - T * delta_s_eV_K
    log_sqrt_kp = -dg / (K_B_EV * T) + 0.5 * math.log(f)
    return 1.0 / (1.0 + np.exp(-np.clip(log_sqrt_kp, -700, 700)))


@dataclass
class EvalSettings:
    n_samples: int = 10000
    seed: int = 0
    x_grid_points: int = 9
    L_D_min_nm: tuple[float, float] = (1.0, 2.0)
    threshold_wt_percent: float = 1.0
    tier_systematic_eV: dict[str, float] = field(
        default_factory=lambda: {"T1": 0.10, "T2": 0.20, "T3": 0.20}
    )

    @property
    def x_amorph(self) -> dict[str, float]:
        return {f"L_D_min_{L:.0f}nm": amorphization_x_max(L) for L in self.L_D_min_nm}


class ReleaseSampler:
    """Posterior draws of the released fraction of a class within the window time at T_r,
    from the C4 networks (shared tier offsets across classes) or from the barrier prior."""

    def __init__(
        self,
        landscapes: dict[str, ClassLandscape],
        settings: EvalSettings,
        prior: PriorSettings | None = None,
    ):
        self.settings = settings
        self.prior = prior or PriorSettings()
        self.rng = np.random.default_rng(settings.seed + 7)
        n = settings.n_samples
        self.tier_offsets = {
            t: self.rng.normal(0.0, sd, n) for t, sd in self.prior.tier_systematics.items()
        }
        nets = [cl.network for cl in landscapes.values() if cl.network is not None]
        self._graphane = graphane_network()
        self._cluster_edge = cluster_edge_network()
        nets = [*nets, self._graphane, self._cluster_edge]
        self.estimates, _ = build_estimates(nets) if nets else ({}, [])
        # the class offset common to the barriers of a class calibrated by a pooled offset
        self.tier_offsets.update(class_shared_draws(self.estimates.values(), settings.seed, n))
        self._cache: dict[tuple[str, float, float, float], np.ndarray] = {}
        self._prior_barrier = self.rng.uniform(0.0, 1.0, n)
        self._prior_lognu = self.rng.normal(0.0, 1.0, n)
        self._x_nuc = cov.nucleation_density_draws(self.rng, n)
        self._bracket_u = self.rng.uniform(0.0, 1.0, n)
        self.coverage_regime_classes = ("basal", "cnt_armchair", "cnt_zigzag")

    def _generator(self, *parts: object) -> np.random.Generator:
        """A generator whose stream depends on the seed and the named quantity only, so that a
        class keeps its barrier draws at every temperature and a rerun reproduces them."""
        return np.random.default_rng(
            [self.settings.seed, zlib.crc32("|".join(map(str, parts)).encode())]
        )

    def _network_release(self, net, T_r: float, tau: float, seed_key: str) -> np.ndarray | None:
        usable, _ = usable_network(net, self.estimates)
        if not usable.steps:
            return None
        run = RunSettings(
            n_samples=self.settings.n_samples, seed=self.settings.seed, tau_r_s=tau, T_r_K=T_r
        )
        d = propagate_network(
            usable,
            self.estimates,
            self.tier_offsets,
            self._generator("network", seed_key),
            self.prior,
            run,
            want_ramp=False,
            want_t90=False,
        )
        return np.clip(d.release_fraction, 0.0, 1.0)

    def saturation_release(self, T_r: float, tau: float) -> tuple[np.ndarray, np.ndarray, str]:
        """Release of the hydrogen inside graphane-like domains and at their edges at (T_r, tau);
        the edge channel is the computed cluster-edge network when its barriers exist and the
        bracket between the lowest dimer recombination barrier and the graphane pair otherwise."""
        key = ("__saturation__", float(T_r), float(tau), 0.0)
        if key in self._cache:
            return self._cache[key]  # type: ignore[return-value]
        n = self.settings.n_samples
        f_g = self._network_release(self._graphane, T_r, tau, "graphane")
        if f_g is None:
            f_g = np.zeros(n)
        f_e = self._network_release(self._cluster_edge, T_r, tau, "cluster_edge")
        source = "computed"
        if f_e is None:
            source = "bracket"
            dimers = [
                k
                for k in ("basal/para_recomb", "basal/ortho_recomb", "basal/meta_recomb")
                if k in self.estimates
            ]
            e_g = self.estimates.get("basal/graphane_pair_recomb")
            lo = min(self.estimates[k].value_eV for k in dimers) if dimers else 1.3
            hi = e_g.value_eV if e_g is not None else 2.6
            E = (
                min(lo, hi)
                + abs(hi - lo) * self._bracket_u
                + (shared_offsets(e_g, self.tier_offsets, n) if e_g is not None else 0.0)
            )
            f_e = cov.first_order_release(
                E, 13.0 + self.prior.nu_log10_sd * self._prior_lognu, T_r, tau
            )
        out = (np.asarray(f_g), np.asarray(f_e), source)
        self._cache[key] = out  # type: ignore[assignment]
        return out

    def tube_saturation_release(
        self, ts: sat.TubeSaturation, T_r: float, tau: float, extra_sd_eV: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Release of the interior and of the edges of hydrogenated domains on a tube through the
        tube's own pathways (the chair pair; the cluster-edge pairs in parallel), with the tier
        offset shared with every other barrier of that tier. ``extra_sd_eV`` adds a further offset
        shared by the tube's pathways (the sensitivity to the size of the tier systematic).
        A tube class calibrated by the pooled offset adds its class offset, common to the class."""
        n = self.settings.n_samples
        rng = self._generator("tube_saturation", ts.name)
        for k, v in class_shared_draws(ts.estimates.values(), self.settings.seed, n).items():
            self.tier_offsets.setdefault(k, v)
        shared = rng.normal(0.0, 1.0, n) * extra_sd_eV
        released: dict[str, np.ndarray] = {}
        for key, e in sorted(ts.estimates.items()):
            offset = shared_offsets(e, self.tier_offsets, n)
            E = e.value_eV + offset + shared + rng.normal(0.0, e.sigma_independent_eV, n)
            lognu = 13.0 + self.prior.nu_log10_sd * rng.normal(0.0, 1.0, n)
            released[key] = cov.first_order_release(E, lognu, T_r, tau)
        kept = np.ones(n)
        for key in sat.CLUSTER:
            if key in released:
                kept *= 1.0 - released[key]
        return released[sat.PAIR], 1.0 - kept

    def combine_saturated(self, f_g: np.ndarray, f_e: np.ndarray) -> np.ndarray:
        """Release at full coverage from the interior and edge channels of the domains."""
        f = cov.combine_release(1.0, np.zeros_like(f_g), f_e, f_g, self._x_nuc)
        return np.clip(f, 0.0, 1.0)

    def release_fraction(
        self, cl: ClassLandscape, T_r: float, tau: float, theta: float = 0.0
    ) -> np.ndarray:
        """Release fraction of the class at coverage ``theta`` (hydrogen per carbon): the class's
        own network for the dilute regime and, for the sheet and the tubes, the saturation
        pathways (graphane pair and cluster edge) weighted by the coverage model."""
        key = (cl.name, float(T_r), float(tau), float(theta))
        if key in self._cache:
            return self._cache[key]
        base = cl.name.split("_d")[0] if cl.name.startswith("cnt_") else cl.name
        if theta > 0.0 and base in self.coverage_regime_classes and cl.network is not None:
            f_dil = self.release_fraction(cl, T_r, tau, 0.0)
            if cl.saturation is not None and cl.saturation.is_own:
                f_g, f_e = self.tube_saturation_release(cl.saturation, T_r, tau)
            else:
                f_g, f_e, _ = self.saturation_release(T_r, tau)
            f = np.clip(cov.combine_release(theta, f_dil, f_e, f_g, self._x_nuc), 0.0, 1.0)
            self._cache[key] = f
            return f
        n = self.settings.n_samples
        if cl.network is not None:
            usable, _ = usable_network(cl.network, self.estimates)
            if usable.steps:
                run = RunSettings(n_samples=n, seed=self.settings.seed, tau_r_s=tau, T_r_K=T_r)
                d = propagate_network(
                    usable,
                    self.estimates,
                    self.tier_offsets,
                    self._generator("class", cl.name),
                    self.prior,
                    run,
                    want_ramp=False,
                    want_t90=False,
                )
                f = np.clip(d.release_fraction, 0.0, 1.0)
                self._cache[key] = f
                return f
        lo, hi = cl.barrier_prior or (1.3, 2.6)
        E = lo + (hi - lo) * self._prior_barrier
        nu = 10 ** (13.0 + self.prior.nu_log10_sd * self._prior_lognu)
        k = nu * np.exp(-E / (K_B_EV * T_r))
        f = -np.expm1(-k * tau)
        self._cache[key] = f
        return f


@dataclass
class ClassDraws:
    D_wt: np.ndarray
    D_upper_wt: np.ndarray
    D_dischargeable_wt: np.ndarray
    release_fraction: np.ndarray
    swing_mean: np.ndarray
    charged_wt: np.ndarray
    deficits: dict[str, float]
    limiting_mechanism: str


def class_capacity(
    cl: ClassLandscape,
    window: OperatingWindow,
    x_c: float,
    eps_draws: np.ndarray,
    release: np.ndarray,
    bound_atomic_wt: float,
) -> ClassDraws:
    """Capacity draws of one class at defect density x_c (DERIVATIONS 5.1-5.3), with the
    atomic channel only (the physisorption of adjacent sites enters through E5)."""
    g = np.array([s.multiplicity for s in cl.sites], dtype=float)
    sites_per_C = x_c * g  # (n_sites,)
    # One hydrogen per carbon is the N_max of the atomic channel: where a class enumerates more
    # sites per carbon than that (a tube's exterior and interior sites are alternatives for the
    # same carbon), the sites share the budget in proportion to their multiplicities.
    total = float(sites_per_C.sum())
    if total > 1.0:
        sites_per_C = sites_per_C / total
    dmass = x_c * cl.delta_mass_per_defect_amu
    n = eps_draws.shape[0]
    adm_r = release >= window.eta_r
    if window.charging_mode == "atomic_H_source":
        th_c = np.ones_like(eps_draws)
        delivered = np.where(adm_r[:, None], release[:, None] * th_c, 0.0)
        delivered_upper = release[:, None] * th_c
        swing = np.ones(n)
    else:
        ds_c = atomic_entropy_eV_K(window.T_c, window.P_c)
        ds_r = atomic_entropy_eV_K(window.T_r, window.P_r)
        th_c = dissociative_occupancy(eps_draws, window.T_c, window.P_c, ds_c)
        th_r = dissociative_occupancy(eps_draws, window.T_r, window.P_r, ds_r)
        swing_sites = th_c - th_r
        delivered = np.where(adm_r[:, None], swing_sites, 0.0)
        delivered_upper = swing_sites
        swing = (swing_sites * sites_per_C[None, :]).sum(axis=1) / max(
            float(sites_per_C.sum()), 1e-300
        )
    h_charged = (sites_per_C[None, :] * th_c).sum(axis=1)
    m_charged = h_charged * M_H_AMU
    denom = M_C_AMU + dmass + m_charged
    h_del = (sites_per_C[None, :] * delivered).sum(axis=1)
    h_del_up = (sites_per_C[None, :] * delivered_upper).sum(axis=1)
    D = 100.0 * h_del * M_H_AMU / denom
    D_up = 100.0 * h_del_up * M_H_AMU / denom
    if window.charging_mode == "atomic_H_source":
        D_dis = D
    else:
        # Dischargeable capacity of the same class under the atomic source at this T_r.
        D_dis = (
            100.0
            * (sites_per_C.sum() * release * (release >= window.eta_r))
            * M_H_AMU
            / (M_C_AMU + dmass + sites_per_C.sum() * M_H_AMU)
        )
    charged_wt = 100.0 * m_charged / denom
    # Deficits (central values): the ideal takes every site at full swing and admissible.
    cap = float(sites_per_C.sum() * M_H_AMU)
    ideal = 100.0 * cap / (M_C_AMU + cap)
    thermo = float(np.median(D_up))
    kinetic = float(np.median(D))
    occ_def = max(ideal - thermo, 0.0)
    adm_def = max(thermo - kinetic, 0.0)
    mass_def = max(kinetic * (dmass / (M_C_AMU + dmass)) if dmass > 0 else 0.0, 0.0)
    if (
        window.charging_mode != "atomic_H_source"
        and cl.name.startswith(("basal", "cnt_"))
        and occ_def >= max(adm_def, mass_def)
    ):
        mech = "kinetic_charge" if thermo > 0.1 else "thermodynamic"
    elif adm_def >= max(occ_def, mass_def):
        mech = "kinetic_release"
    elif mass_def >= max(occ_def, adm_def):
        mech = "mass_limited"
    else:
        mech = "thermodynamic"
    if np.any(D > bound_atomic_wt * (1 + 1e-9) + 1e-9):
        raise AssertionError(
            f"bound violated for {cl.name} at {window.name}: {D.max():.3f} > {bound_atomic_wt:.3f} wt%"
        )
    return ClassDraws(
        D,
        D_up,
        D_dis,
        release,
        swing,
        charged_wt,
        {
            "occupancy": occ_def,
            "admissibility": adm_def,
            "mass": mass_def,
            "ideal_wt_percent": ideal,
        },
        mech,
    )


def _q(x: np.ndarray) -> dict[str, float]:
    return {
        "q05": float(np.quantile(x, 0.05)),
        "q50": float(np.quantile(x, 0.5)),
        "q95": float(np.quantile(x, 0.95)),
        "mean": float(np.mean(x)),
    }


def evaluate_classes(
    landscapes: dict[str, ClassLandscape],
    windows: list[OperatingWindow],
    settings: EvalSettings,
    sampler: ReleaseSampler,
    x_labels: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, dict[str, ClassDraws]]]]:
    """Table of capacities per class, window and defect density, and the draws at the bounds
    (keyed by class, window and bound name) for the hypothesis statements; ``x_labels`` keeps only
    the named defect densities (the posterior draws are the same whichever are kept)."""
    rng = np.random.default_rng(settings.seed)
    n = settings.n_samples
    bound_atomic = 100.0 * M_H_AMU / (M_C_AMU + M_H_AMU)
    rows = []
    at_bounds: dict[str, dict[str, dict[str, ClassDraws]]] = {}
    x_am = settings.x_amorph
    for name, cl in landscapes.items():
        eps = np.column_stack([rng.normal(s.eps_mean_eV, s.eps_sd_eV, n) for s in cl.sites])
        grid = (
            {"x1": 1.0}
            if cl.whole_material
            else {
                **{
                    f"x{k}": float(v)
                    for k, v in enumerate(
                        np.linspace(0.0, max(x_am.values()), settings.x_grid_points)
                    )
                },
                **x_am,
            }
        )
        if x_labels is not None:
            grid = {k: v for k, v in grid.items() if k in x_labels}
        for w in windows:
            rel = sampler.release_fraction(
                cl, w.T_r, w.tau_r, theta=1.0 if w.charging_mode == "atomic_H_source" else 0.0
            )
            for gname, x_c in grid.items():
                d = class_capacity(cl, w, x_c, eps, rel, bound_atomic)
                thr = settings.threshold_wt_percent
                rows.append(
                    {
                        "class": name,
                        "site_class": name.split("_d")[0] if name.startswith("cnt_") else name,
                        "diameter_nm": cl.diameter_nm,
                        "window": w.name,
                        "charging_mode": w.charging_mode,
                        "T_r_K": w.T_r,
                        "x_c": x_c,
                        "x_label": gname,
                        "whole_material": cl.whole_material,
                        **{f"D_{k}": v for k, v in _q(d.D_wt).items()},
                        **{f"D_upper_{k}": v for k, v in _q(d.D_upper_wt).items()},
                        **{f"D_dischargeable_{k}": v for k, v in _q(d.D_dischargeable_wt).items()},
                        **{f"release_{k}": v for k, v in _q(d.release_fraction).items()},
                        "p_release_ge_eta": float(np.mean(d.release_fraction >= w.eta_r)),
                        "p_release_gt_half": float(np.mean(d.release_fraction > 0.5)),
                        "p_D_below_threshold": float(np.mean(d.D_wt < thr)),
                        "p_D_upper_below_threshold": float(np.mean(d.D_upper_wt < thr)),
                        "p_D_upper_above_threshold": float(np.mean(d.D_upper_wt > thr)),
                        "swing_mean_q50": float(np.median(d.swing_mean)),
                        "charged_wt_q50": float(np.median(d.charged_wt)),
                        "deficit_occupancy": d.deficits["occupancy"],
                        "deficit_admissibility": d.deficits["admissibility"],
                        "deficit_mass": d.deficits["mass"],
                        "ideal_wt_percent": d.deficits["ideal_wt_percent"],
                        "limiting_mechanism": d.limiting_mechanism,
                        "barrier_flags": ";".join(cl.barrier_flags),
                        "saturation_source": cl.saturation_source,
                        "pending_tier1": cl.pending_tier1,
                        "anchor_status": cl.anchor_status,
                        "bound_atomic_wt_percent": bound_atomic,
                    }
                )
                if gname in x_am or cl.whole_material:
                    at_bounds.setdefault(name, {}).setdefault(w.name, {})[
                        gname if not cl.whole_material else "whole"
                    ] = d
    return pd.DataFrame(rows), at_bounds


__all__ = [
    "ClassDraws",
    "EvalSettings",
    "ReleaseSampler",
    "atomic_entropy_eV_K",
    "class_capacity",
    "dissociative_occupancy",
    "evaluate_classes",
    "load_windows",
]

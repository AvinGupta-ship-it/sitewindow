"""The C4 workflow: barrier estimates from the computed tables, pathway networks, posterior
propagation of barriers and prefactors through the forward model, release fractions and T90
per site class, the admissibility classification, and the inputs of benchmarks B5, B6 and B12.

Propagation (DERIVATIONS 4.8). Each posterior sample draws one systematic offset per tier,
shared by every barrier of that tier (``TIER_SYSTEMATIC_EV``), an independent numerical
deviation per barrier (``sigma_independent_eV``), one prefactor per step from the log-normal
prior centred on 1e13 s^-1 whose 90 % interval is 1e12 to 1e14 s^-1 (manual H2; 1e12 s^-1 for
physisorbed molecules), and, for deuterium, the prefactor scaled by (m_H/m_D)^1/2 and every
barrier raised by the zero-point shift of the C-H stretch lost at the transition state,
delta = (1/2) h c nu_CH (1 - 1/sqrt 2) (1 - r) with nu_CH = 2900 cm^-1 and r, the fraction of the
stretch retained at the saddle, uniform on [0, 1/2]: a shift of 0.040 +/- 0.015 eV (the class-level
zero-point corrections of the Tier-1 anchors replace this baseline when computed). The reaction
energies of the transformation pathways are taken at their computed values.

Outputs (``data/processed/full``): ``kinetics_report.json`` (settings, barrier estimates with
their flags, per-network release statistics and admissibility status, the basal TPD peaks and
spectra, the Tier-1 dependence), ``kinetics_draws.parquet`` (every posterior draw of T90, the
release fraction at the window condition, the complete-release temperature of the ramp and the
TPD peak temperatures, per network and isotope), ``kinetics_release.parquet`` (the per-network
summary table) and ``kinetics_tpd.parquet`` (posterior bands of the basal spectra).
"""

from __future__ import annotations

import json
import logging
import math
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sitewindow import __version__, paths
from sitewindow.kinetics import coverage as cov
from sitewindow.kinetics import saturation as sat
from sitewindow.kinetics.admissibility import classify_release
from sitewindow.kinetics.barrier_sources import (
    BARRIER_ROOTS,
    TIER_SYSTEMATIC_EV,
    BarrierEstimate,
    BarrierRequest,
    _rank,
    estimate_barriers,
    load_barrier_records,
    tier1_barrier_queue,
    tier_discrepancy,
)
from sitewindow.kinetics.pathways import (
    MONOMER_DESORPTION_KEY,
    Network,
    basal_network,
    cluster_edge_network,
    graphane_network,
    physisorption_network,
    tube_network,
    vacancy_network,
)
from sitewindow.kinetics.tpd_forward import (
    RampResult,
    complete_release_temperature,
    find_peaks,
    integrate_isothermal,
    integrate_ramp,
    release_temperature,
    resolve_step_barriers,
)

log = logging.getLogger(__name__)

LANDSCAPE_CALIBRATED = paths.results() / "landscape_calibrated.parquet"
PHYSISORPTION_TABLE = paths.results() / f"physisorption_{paths.result_tier()}.parquet"
PHYSISORPTION_PREFACTOR = 1.0e12
ZPE_SHIFT_D_MEAN_EV = 0.040
ZPE_SHIFT_D_SD_EV = 0.015
MASS_RATIO_D_H = 2.014 / 1.008


@dataclass(frozen=True)
class PriorSettings:
    nu_median_s: float = 1.0e13
    nu_log10_sd: float = 1.0 / 1.645
    """Standard deviation of log10(nu): the 90 % interval spans one decade on each side."""
    zpe_shift_D_mean_eV: float = ZPE_SHIFT_D_MEAN_EV
    zpe_shift_D_sd_eV: float = ZPE_SHIFT_D_SD_EV
    mass_ratio_D_H: float = MASS_RATIO_D_H
    tier_systematic_eV: tuple[tuple[str, float], ...] = tuple(TIER_SYSTEMATIC_EV.items())

    @property
    def tier_systematics(self) -> dict[str, float]:
        return dict(self.tier_systematic_eV)


@dataclass(frozen=True)
class RunSettings:
    n_samples: int = 1000
    seed: int = 0
    beta_K_s: float = 1.0
    ortho_fraction: float = 0.5
    tau_r_s: float = 1.0e3
    T_r_K: float = 473.0
    eta_r: float = 0.9
    ramp_T0_K: float = 300.0
    ramp_T1_K: float = 1200.0
    ramp_points: int = 451
    tube_diameters_nm: tuple[float, ...] = (0.68, 1.36)
    graphane_T_K: float = 723.0
    graphane_tau_s: float = 8.64e4
    complete_release_fraction: float = 0.99
    beta_sensitivity_K_s: tuple[float, ...] = (0.1, 10.0)


# --------------------------------------------------------------------------- estimates


def _landscape_binding(path: Path, site_class: str, site_id: str) -> tuple[float, float] | None:
    """Calibrated (Tier-1 scale) H-atom binding energy of a landscape site: (mean, sd)."""
    if not path.exists():
        return None
    t = pd.read_parquet(path)
    sel = t[
        (t["site_class"] == site_class)
        & (t["site_id"] == site_id)
        & (t["quantity"] == "E_bind_H_atom")
        & (t["n_H"] == 1)
        & (t["tier"] == "T2")
    ]
    if sel.empty or sel["calibrated_mean_T1_eV"].isna().all():
        return None
    row = sel.sort_values("n_atoms", ascending=False).iloc[0]
    return float(row["calibrated_mean_T1_eV"]), float(row["calibrated_sd_T1_eV"])


def physisorption_sites(path: Path = PHYSISORPTION_TABLE) -> list[tuple[str, str, float, float]]:
    """(site class, site id, energy, sigma) of the deepest physisorption site of each class."""
    if not path.exists():
        return []
    t = pd.read_parquet(path)
    t = t[(t["quantity"] == "E_bind_H2") & np.isfinite(t["value_eV"])]
    out = []
    for cls, g in t.groupby("site_class"):
        row = g.sort_values("value_eV").iloc[0]
        if row["value_eV"] >= 0:
            continue
        out.append((str(cls), str(row["site_id"]), float(row["value_eV"]), float(row["sigma_eV"])))
    return out


def build_estimates(
    networks: Sequence[Network],
    roots: Sequence[str | Path] = BARRIER_ROOTS,
    landscape: Path = LANDSCAPE_CALIBRATED,
    physisorption: Sequence[tuple[str, str, float, float]] = (),
    tier1_queue: set[str] | None = None,
) -> tuple[dict[str, BarrierEstimate], list[Any]]:
    """Barrier estimates for every key the networks use: computed pathways from the barrier
    tables, the composite monomer desorption barrier, and the physisorption well depths."""
    records = load_barrier_records(roots)
    discrepancy = tier_discrepancy(records)
    requests: list[BarrierRequest] = []
    for net in networks:
        for key in net.barrier_keys:
            if key == MONOMER_DESORPTION_KEY or key.startswith("physisorption/"):
                continue
            cls, name = key.split("/", 1)
            requests.append(BarrierRequest(cls, name, net.diameter_nm))
    if any(MONOMER_DESORPTION_KEY in net.barrier_keys for net in networks):
        requests.append(BarrierRequest("basal", "monomer_stick"))
    uniq = {r.key: r for r in requests}
    est = estimate_barriers(records, uniq.values(), tier1_queue, discrepancy=discrepancy)
    out: dict[str, BarrierEstimate] = {}
    for req in uniq.values():
        if req.key in est:
            plain = f"{req.site_class}/{req.name}"
            e = est[req.key]
            # Networks address tube barriers by diameter through their own key.
            out[req.key if req.diameter_nm is not None else plain] = e
    stick = out.get("basal/monomer_stick")
    bind = _landscape_binding(landscape, "basal", "top")
    if stick is not None and bind is not None:
        mean, sd = bind
        out[MONOMER_DESORPTION_KEY] = BarrierEstimate(
            key=MONOMER_DESORPTION_KEY,
            value_eV=float(-mean + stick.value_eV),
            sigma_independent_eV=float(math.hypot(sd, stick.sigma_independent_eV)),
            tier=stick.tier,
            engine=f"landscape(T1 scale)+{stick.engine}",
            method="composite",
            saddle_located=stick.saddle_located,
            calibrated=True,
            offset_applied_eV=0.0,
            reaction_energy_eV=None,
            reverse_barrier_eV=None,
            source=f"calibrated basal monomer binding {mean:.3f} +/- {sd:.3f} eV plus {stick.source}",
            flags=("composite_binding_plus_sticking", *stick.flags),
        )
    for cls, site_id, eps, sigma in physisorption:
        key = f"physisorption/{cls}/{site_id}"
        out[key] = BarrierEstimate(
            key=key,
            value_eV=float(-eps),
            sigma_independent_eV=float(sigma),
            tier="potential",
            engine="pair potential",
            method="site energy",
            saddle_located=True,
            calibrated=False,
            offset_applied_eV=0.0,
            reaction_energy_eV=None,
            reverse_barrier_eV=None,
            source=str(PHYSISORPTION_TABLE),
            flags=("physisorption_well_depth",),
        )
    return out, records


def standard_networks(
    settings: RunSettings, physisorption: Sequence[tuple[str, str, float, float]] = ()
) -> list[Network]:
    nets = [basal_network(settings.ortho_fraction)]
    nets += [tube_network(d) for d in settings.tube_diameters_nm]
    nets += [vacancy_network(), graphane_network(), cluster_edge_network()]
    nets += [physisorption_network(cls, site_id) for cls, site_id, _, _ in physisorption]
    return nets


# --------------------------------------------------------------------------- propagation


def _network_key(net: Network, key: str) -> str:
    """The estimate key a network step addresses (tube pathways carry the diameter)."""
    if (
        net.diameter_nm is not None
        and not key.startswith("physisorption/")
        and key != MONOMER_DESORPTION_KEY
    ):
        return f"{key}@d={net.diameter_nm:.2f}nm"
    return key


def usable_network(
    net: Network, estimates: Mapping[str, BarrierEstimate]
) -> tuple[Network, list[str]]:
    """The network without the steps whose barrier has no estimate (or whose reverse needs a
    missing reaction energy), and the names of the omitted steps."""
    omitted = []
    for s in net.steps:
        e = estimates.get(_network_key(net, s.barrier_key))
        if e is None or (s.reverse_of is not None and e.reaction_energy_eV is None):
            omitted.append(s.name)
    return (net.without_steps(set(omitted)) if omitted else net), omitted


@dataclass
class NetworkDraws:
    network: str
    isotope: str
    T90_K: np.ndarray
    release_fraction: np.ndarray
    T99_ramp_K: np.ndarray
    n_peaks: np.ndarray
    peak1_K: np.ndarray
    peak2_K: np.ndarray
    spectra: np.ndarray | None
    T_grid: np.ndarray | None


def propagate_network(
    net: Network,
    estimates: Mapping[str, BarrierEstimate],
    tier_offsets: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    prior: PriorSettings,
    settings: RunSettings,
    isotope: str = "H",
    want_ramp: bool = True,
    keep_spectra: bool = False,
    hold: tuple[float, float] | None = None,
    prefactor_draws: Mapping[str, np.ndarray] | None = None,
    want_t90: bool = True,
) -> NetworkDraws:
    """Posterior draws of the release statistics of one network (module docstring).
    ``prefactor_draws`` (by step name) replaces the network's own prefactor draws, so that one
    elementary process on several substrates can share its prefactor (sensitivity study);
    ``want_t90=False`` skips the release-temperature root finding when only the release fraction
    at the hold condition is needed (the capacity evaluation of C7)."""
    n = settings.n_samples
    keys = {s.barrier_key: _network_key(net, s.barrier_key) for s in net.steps}
    values: dict[str, np.ndarray] = {}
    reaction: dict[str, float | None] = {}
    for key, ekey in keys.items():
        e = estimates[ekey]
        off = tier_offsets.get(e.tier)
        values[key] = (
            e.value_eV
            + (off if off is not None else 0.0)
            + rng.normal(0.0, e.sigma_independent_eV, n)
        )
        reaction[key] = e.reaction_energy_eV
    nu_median = (
        PHYSISORPTION_PREFACTOR if net.name.startswith("physisorption") else prior.nu_median_s
    )
    nus = {
        s.name: (
            np.asarray(prefactor_draws[s.name], dtype=float)
            if prefactor_draws is not None and s.name in prefactor_draws
            else 10 ** (math.log10(nu_median) + prior.nu_log10_sd * rng.normal(0.0, 1.0, n))
        )
        for s in net.steps
    }
    zpe = np.zeros(n)
    if isotope == "D":
        zpe = np.clip(rng.normal(prior.zpe_shift_D_mean_eV, prior.zpe_shift_D_sd_eV, n), 0.0, None)
        nus = {k: v / math.sqrt(prior.mass_ratio_D_H) for k, v in nus.items()}
    T90 = np.full(n, np.nan)
    frac = np.full(n, np.nan)
    T99 = np.full(n, np.nan)
    n_peaks = np.zeros(n, dtype=int)
    p1 = np.full(n, np.nan)
    p2 = np.full(n, np.nan)
    spectra = np.zeros((n, settings.ramp_points)) if keep_spectra else None
    T_grid = None
    hold_T, hold_tau = (settings.T_r_K, settings.tau_r_s) if hold is None else hold
    for k in range(n):
        bar = {key: float(values[key][k] + zpe[k]) for key in keys}
        steps = resolve_step_barriers(net, bar, reaction)
        pre = {name: float(arr[k]) for name, arr in nus.items()}
        if want_t90:
            T90[k] = release_temperature(net, steps, pre, settings.tau_r_s)
        frac[k] = integrate_isothermal(net, steps, pre, hold_T, hold_tau)
        if want_ramp:
            ramp = integrate_ramp(
                net,
                steps,
                pre,
                settings.beta_K_s,
                settings.ramp_T0_K,
                settings.ramp_T1_K,
                settings.ramp_points,
            )
            T99[k] = complete_release_temperature(ramp, settings.complete_release_fraction)
            peaks = find_peaks(ramp.T, ramp.rate_h2_per_K)
            n_peaks[k] = len(peaks)
            if peaks:
                p1[k] = peaks[0].T_K
            if len(peaks) > 1:
                p2[k] = peaks[1].T_K
            if spectra is not None:
                spectra[k] = ramp.rate_h2_per_K
                T_grid = ramp.T
    return NetworkDraws(net.name, isotope, T90, frac, T99, n_peaks, p1, p2, spectra, T_grid)


def _q(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    finite = x[np.isfinite(x)]
    if len(finite) == 0:
        return {"q05": float("nan"), "q50": float("nan"), "q95": float("nan"), "p_undefined": 1.0}
    return {
        "q05": float(np.quantile(finite, 0.05)),
        "q50": float(np.quantile(finite, 0.50)),
        "q95": float(np.quantile(finite, 0.95)),
        "p_undefined": float(1.0 - len(finite) / len(x)),
    }


def median_ramp(
    net: Network,
    estimates: Mapping[str, BarrierEstimate],
    settings: RunSettings,
    prior: PriorSettings,
    beta: float | None = None,
    isotope: str = "H",
) -> RampResult:
    """The ramp at the central barriers and prefactors (sensitivity and model-form variants)."""
    bar = {s.barrier_key: estimates[_network_key(net, s.barrier_key)].value_eV for s in net.steps}
    if isotope == "D":
        bar = {k: v + prior.zpe_shift_D_mean_eV for k, v in bar.items()}
    reaction = {
        s.barrier_key: estimates[_network_key(net, s.barrier_key)].reaction_energy_eV
        for s in net.steps
    }
    steps = resolve_step_barriers(net, bar, reaction)
    nu = PHYSISORPTION_PREFACTOR if net.name.startswith("physisorption") else prior.nu_median_s
    if isotope == "D":
        nu /= math.sqrt(prior.mass_ratio_D_H)
    pre = {s.name: nu for s in net.steps}
    return integrate_ramp(
        net,
        steps,
        pre,
        beta or settings.beta_K_s,
        settings.ramp_T0_K,
        settings.ramp_T1_K,
        settings.ramp_points,
    )


# --------------------------------------------------------------------------- the run


def saturated_regime(
    networks: Sequence[Network],
    estimates: Mapping[str, BarrierEstimate],
    tier_offsets: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    prior: PriorSettings,
    settings: RunSettings,
    results: dict[str, Any],
) -> dict[str, Any] | None:
    """Release of the saturated basal plane (coverage one hydrogen per carbon, the W4 charging
    state) through the graphane pair and the cluster-edge pathways of ``kinetics.coverage``:
    release fraction at the window condition, T90, admissibility and the edge fraction, with the
    dilute dimer regime referenced for comparison. The cluster-edge barrier is the computed
    pathway when its record exists and otherwise the bracket between the lowest dimer
    recombination barrier and the graphane pair barrier (flagged)."""
    by_name = {n.name: n for n in networks}
    gra, basal = by_name.get("graphane"), by_name.get("basal")
    if gra is None or basal is None or "basal" not in results or "graphane" not in results:
        return None
    usable_g, _ = usable_network(gra, estimates)
    if not usable_g.steps:
        return None
    n = settings.n_samples
    key_g = _network_key(gra, "basal/graphane_pair_recomb")
    e_g = estimates[key_g]
    off_g = tier_offsets.get(e_g.tier, np.zeros(n))
    E_g = (
        e_g.value_eV
        + e_g.offset_applied_eV * 0.0
        + off_g
        + rng.normal(0.0, e_g.sigma_independent_eV, n)
    )
    lognu_g = rng.normal(np.log10(prior.nu_median_s), prior.nu_log10_sd, n)
    f_g = cov.first_order_release(E_g, lognu_g, settings.T_r_K, settings.tau_r_s)
    edge = by_name.get("cluster_edge")
    usable_e, _ = usable_network(edge, estimates) if edge is not None else (None, [])
    dimer_keys = [
        k
        for k in ("basal/para_recomb", "basal/ortho_recomb", "basal/meta_recomb")
        if k in estimates
    ]
    E_dimer_min = min(estimates[k].value_eV for k in dimer_keys) if dimer_keys else float("nan")
    if edge is not None and usable_e is not None and usable_e.steps:
        keys_e = [_network_key(edge, st.barrier_key) for st in usable_e.steps]
        draws_e = []
        for k in keys_e:
            e = estimates[k]
            draws_e.append(
                e.value_eV
                + tier_offsets.get(e.tier, np.zeros(n))
                + rng.normal(0.0, e.sigma_independent_eV, n)
            )
        E_e = np.min(np.column_stack(draws_e), axis=1)
        edge_source: dict[str, Any] = {
            "kind": "computed",
            "pathways": keys_e,
            "tiers": sorted({estimates[k].tier for k in keys_e}),
        }
        flags_e = sorted({f for k in keys_e for f in estimates[k].flags})
    else:
        E_e = cov.bracket_barrier_draws(E_dimer_min, e_g.value_eV, rng, n) + off_g
        edge_source = {
            "kind": "bracket",
            "lower_eV": E_dimer_min,
            "upper_eV": e_g.value_eV,
            "pathways_queued": ["basal/cluster_para_recomb", "basal/cluster_ortho_recomb"],
        }
        flags_e = ["cluster_edge_barrier_bracket"]
    lognu_e = rng.normal(np.log10(prior.nu_median_s), prior.nu_log10_sd, n)
    f_e = cov.first_order_release(E_e, lognu_e, settings.T_r_K, settings.tau_r_s)
    x_nuc = cov.nucleation_density_draws(rng, n)
    f_edge = cov.edge_fraction(cov.domain_size(1.0, x_nuc))
    f_sat = cov.combine_release(1.0, np.zeros(n), f_e, f_g, x_nuc)
    T90 = cov.saturated_release_temperature(f_edge, E_e, lognu_e, E_g, lognu_g, settings.tau_r_s)
    status, p_ok = classify_release(f_sat, settings.eta_r)
    dilute = results["basal"]["isotopes"].get("H", {})
    draws = pd.DataFrame(
        {
            "sample": np.arange(n),
            "network": "basal_saturated",
            "isotope": "H",
            "T90_K": T90,
            "release_fraction": f_sat,
            "T99_ramp_K": np.nan,
            "n_peaks": 0,
            "peak1_K": np.nan,
            "peak2_K": np.nan,
        }
    )
    return {
        "basal": {
            "coverage_model": "kinetics.coverage: w_iso = (1 - theta)^4; domains of theta / x_nuc atoms with edge fraction 3.1 / sqrt(N); x_nuc log-uniform over the registered prior for the pristine sheet",
            "nucleation_density_prior_per_C": list(cov.NUCLEATION_DENSITY_PRIOR),
            "dilute": {
                "network": "basal",
                "release_fraction_at_window": dilute.get("release_fraction_at_window"),
                "T90_K": dilute.get("T90_K"),
                "admissibility": dilute.get("admissibility"),
            },
            "saturated": {
                "theta": 1.0,
                "edge_fraction": _q(f_edge),
                "graphane_release_at_window": _q(f_g),
                "cluster_edge_release_at_window": _q(f_e),
                "cluster_edge_barrier_eV": _q(E_e),
                "cluster_edge_barrier_source": edge_source,
                "release_fraction_at_window": _q(f_sat),
                "p_release_ge_eta": p_ok,
                "p_release_above_half": float(np.mean(f_sat > 0.5)),
                "T90_K": _q(T90),
                "admissibility": status,
                "flags": sorted(set(flags_e) | set(e_g.flags)),
            },
            "window": {
                "T_r_K": settings.T_r_K,
                "tau_r_s": settings.tau_r_s,
                "eta_r": settings.eta_r,
            },
        },
        "draws": draws,
    }


def _tube_release(
    name: str,
    estimates: Mapping[str, BarrierEstimate],
    tier_offsets: Mapping[str, np.ndarray],
    prior: PriorSettings,
    settings: RunSettings,
) -> dict[str, Any]:
    """Saturated release of one tube through a complete set of its own pathways: the
    chair-hydrogenated pair for the interior of the domains and the cluster-edge pairs in parallel
    for their edges, at the window condition."""
    n = settings.n_samples
    rng = np.random.default_rng([settings.seed, zlib.crc32(name.encode())])
    x_nuc = cov.nucleation_density_draws(rng, n)
    f_edge = cov.edge_fraction(cov.domain_size(1.0, x_nuc))
    energies: dict[str, np.ndarray] = {}
    lognu: dict[str, np.ndarray] = {}
    for key, e in sorted(estimates.items()):
        energies[key] = (
            e.value_eV
            + tier_offsets.get(e.tier, np.zeros(n))
            + rng.normal(0.0, e.sigma_independent_eV, n)
        )
        lognu[key] = rng.normal(np.log10(prior.nu_median_s), prior.nu_log10_sd, n)
    f_g = cov.first_order_release(
        energies[sat.PAIR], lognu[sat.PAIR], settings.T_r_K, settings.tau_r_s
    )
    edges = [k for k in sat.CLUSTER if k in energies]
    kept = np.ones(n)
    for k in edges:
        kept *= 1.0 - cov.first_order_release(
            energies[k], lognu[k], settings.T_r_K, settings.tau_r_s
        )
    f_e = 1.0 - kept
    f_sat = cov.combine_release(1.0, np.zeros(n), f_e, f_g, x_nuc)
    E_edge = np.min(np.column_stack([energies[k] for k in edges]), axis=1)
    T90 = cov.saturated_release_temperature(
        f_edge,
        E_edge,
        lognu[edges[0]],
        energies[sat.PAIR],
        lognu[sat.PAIR],
        settings.tau_r_s,
    )
    status, p_ok = classify_release(f_sat, settings.eta_r)
    return {
        "theta": 1.0,
        "edge_fraction": _q(f_edge),
        "graphane_release_at_window": _q(f_g),
        "cluster_edge_release_at_window": _q(f_e),
        "release_fraction_at_window": _q(f_sat),
        "p_release_ge_eta": p_ok,
        "p_release_above_half": float(np.mean(f_sat > 0.5)),
        "T90_K": _q(T90),
        "admissibility": status,
    }


def tube_saturated_regimes(
    tubes: Mapping[str, sat.TubeSaturation],
    tier_offsets: Mapping[str, np.ndarray],
    prior: PriorSettings,
    settings: RunSettings,
) -> dict[str, Any]:
    """Release of each saturated tube through its own pathways at the window condition. A tube on
    the sheet proxy is listed with its status and no number, because the proxy carries no
    information about curvature; a tube complete at Tier 3 only has that set's release under
    ``reported`` (manual C4 tube evidence rule: reported, not used in any decision)."""
    out: dict[str, Any] = {}
    for name, ts in tubes.items():
        entry: dict[str, Any] = {"saturation": ts.as_dict()}
        if ts.is_own:
            entry["saturated"] = _tube_release(name, ts.estimates, tier_offsets, prior, settings)
        elif ts.reported_tier is not None:
            entry["reported"] = {
                "tier": ts.reported_tier,
                "used_in_decisions": False,
                **_tube_release(name, ts.reported_estimates, tier_offsets, prior, settings),
            }
        out[name] = entry
    return out


LIMIT_TOLERANCE_EV = 0.2
"""Registered barrier uncertainty of the uncalibrated tiers (manual H2), the tolerance of the
large-diameter limit check."""


def _point_release(estimates: Mapping[str, BarrierEstimate], settings: RunSettings) -> float:
    """Saturated release at the computed barriers, the median prefactor and the median domain
    edge fraction: a deterministic like-for-like comparison of two pathway sets."""
    x_nuc = float(np.sqrt(np.prod(cov.NUCLEATION_DENSITY_PRIOR)))
    nu = np.full(1, 13.0)
    f_g = cov.first_order_release(
        np.full(1, estimates[sat.PAIR].value_eV), nu, settings.T_r_K, settings.tau_r_s
    )
    kept = np.ones(1)
    for k in sat.CLUSTER:
        if k in estimates:
            kept *= 1.0 - cov.first_order_release(
                np.full(1, estimates[k].value_eV), nu, settings.T_r_K, settings.tau_r_s
            )
    f = cov.combine_release(1.0, np.zeros(1), 1.0 - kept, f_g, np.full(1, x_nuc))
    return float(np.clip(f, 0.0, 1.0)[0])


def _diameter(record: Any) -> float:
    """Diameter (nm) of the tube a barrier record was computed on; -1 for a substrate that is no
    tube (never one of the records the limit check selects)."""
    d = sat._tube_of(record.substrate)
    return -1.0 if d is None else d


def large_diameter_limit(
    records: Sequence[Any],
    tubes: Mapping[str, sat.TubeSaturation],
    settings: RunSettings,
) -> dict[str, Any]:
    """Large-diameter limit check (diagnostic added after registration, manual C4): at each tier,
    the saturation pathways and the saturated release of the widest tube computed at that tier
    against the flat sheet's at the same tier. A tube of 2.4 to 2.5 nm should approach the sheet;
    the limit is reported as approached when every pathway both computed with a located saddle
    on a path reaching the product lies within the registered barrier uncertainty (0.2 eV) of the
    sheet's, and as not approached otherwise."""
    out: dict[str, Any] = {
        "label": "diagnostic added after registration",
        "tolerance_eV": LIMIT_TOLERANCE_EV,
        "window": {"T_r_K": settings.T_r_K, "tau_r_s": settings.tau_r_s},
        "tiers": {},
    }
    ranked = sorted(records, key=_rank)
    for tier in ("T1", "T2", "T3"):
        sheet: dict[str, Any] = {}
        for r in ranked:
            if r.tier == tier and r.site_class == "basal" and r.name in sat.PATHWAYS:
                sheet.setdefault(r.name, r)
        tube_recs = [
            r
            for r in ranked
            if r.tier == tier
            and r.site_class in sat.TUBE_CLASSES
            and r.name in sat.PATHWAYS
            and sat._tube_of(r.substrate) is not None
        ]
        if not tube_recs:
            out["tiers"][tier] = {
                "status": "not assessable: no tube saturation pathway at this tier"
            }
            continue
        entries = []
        for chirality in sat.TUBE_CLASSES:
            widest_d = max(
                (ts.diameter_nm for ts in tubes.values() if ts.site_class == chirality),
                default=None,
            )
            if widest_d is None:
                continue
            mine = [
                r
                for r in tube_recs
                if r.site_class == chirality and abs(_diameter(r) - widest_d) < 0.02
            ]
            if mine:
                entries.append(_limit_entry(mine, sheet, records, tubes, tier, settings))
            else:
                entries.append(
                    {
                        "tube": f"{chirality}_d{widest_d:.2f}",
                        "diameter_nm": widest_d,
                        "status": "not assessable: the widest tube has no pathway at this tier",
                    }
                )
        statuses = [e["status"] for e in entries]
        if "not approached" in statuses:
            status = "not approached"
        elif "approached" in statuses:
            status = "approached"
        else:
            status = statuses[0]
        out["tiers"][tier] = {"status": status, "widest_tubes": entries}
    return out


def _limit_entry(
    tube_recs: Sequence[Any],
    sheet: Mapping[str, Any],
    records: Sequence[Any],
    tubes: Mapping[str, sat.TubeSaturation],
    tier: str,
    settings: RunSettings,
) -> dict[str, Any]:
    """One widest tube against the sheet at one tier (``large_diameter_limit``)."""
    widest_d = max(_diameter(r) for r in tube_recs)
    widest = [r for r in tube_recs if abs(_diameter(r) - widest_d) < 0.02]
    tube: dict[str, Any] = {}
    for r in widest:
        tube.setdefault(r.name, r)
    cls = widest[0].site_class
    rows = {}
    comparable = []
    for name in sat.PATHWAYS:
        t, sh = tube.get(name), sheet.get(name)
        row: dict[str, Any] = {
            "tube_eV": None if t is None else t.value_eV,
            "sheet_eV": None if sh is None else sh.value_eV,
            "tube_saddle_located": None if t is None else t.saddle_located,
            "sheet_saddle_located": None if sh is None else sh.saddle_located,
            "tube_product_reached": None if t is None else t.product_reached,
            "sheet_product_reached": None if sh is None else sh.product_reached,
        }
        if t is not None and sh is not None:
            row["difference_eV"] = t.value_eV - sh.value_eV
            ok = (
                t.saddle_located
                and sh.saddle_located
                and t.product_reached is not False
                and sh.product_reached is not False
            )
            row["comparable"] = bool(ok)
            if ok:
                comparable.append(abs(row["difference_eV"]))
        rows[name] = row
    name_t = f"{cls}_d{widest_d:.2f}"
    ts = tubes.get(name_t)
    tube_est = None
    if ts is not None:
        if ts.is_own and ts.tier == tier:
            tube_est = ts.estimates
        elif ts.reported_tier == tier:
            tube_est = ts.reported_estimates
    sheet_req = [BarrierRequest("basal", n) for n in sorted(sheet)]
    sheet_est = {
        k.split("/", 1)[1]: e
        for k, e in estimate_barriers(
            [r for r in records if r.tier == tier and r.site_class == "basal"], sheet_req
        ).items()
    }
    sheet_complete = (
        sat.PAIR in sheet_est
        and sheet[sat.PAIR].product_reached is not False
        and any(c in sheet_est and sheet[c].product_reached is not False for c in sat.CLUSTER)
    )
    if sheet_complete:
        sheet_est = {k: e for k, e in sheet_est.items() if sheet[k].product_reached is not False}
    entry: dict[str, Any] = {
        "tube": name_t,
        "diameter_nm": widest_d,
        "pathways": rows,
        "sheet_release_at_point_values": _point_release(sheet_est, settings)
        if sheet_complete
        else None,
        "tube_release_at_point_values": _point_release(tube_est, settings) if tube_est else None,
    }
    if not comparable:
        entry["status"] = (
            "not assessable: no pathway with a located saddle reaching the product at both"
        )
    elif max(comparable) <= LIMIT_TOLERANCE_EV:
        entry["status"] = "approached"
    else:
        entry["status"] = "not approached"
    if (
        entry["sheet_release_at_point_values"] is not None
        and entry["tube_release_at_point_values"] is not None
    ):
        entry["release_difference"] = (
            entry["tube_release_at_point_values"] - entry["sheet_release_at_point_values"]
        )
    return entry


def run_kinetics(
    out_dir: Path | str = paths.results(),
    settings: RunSettings | None = None,
    prior: PriorSettings | None = None,
    roots: Sequence[str | Path] = BARRIER_ROOTS,
) -> dict[str, Any]:
    """Execute the forward model over the standard networks and write the outputs."""
    t_start = time.perf_counter()
    settings = settings or RunSettings()
    prior = prior or PriorSettings()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    physi = physisorption_sites()
    networks = standard_networks(settings, physi)
    queue = tier1_barrier_queue()
    estimates, records = build_estimates(networks, roots, physisorption=physi, tier1_queue=queue)
    rng = np.random.default_rng(settings.seed)
    n = settings.n_samples
    tier_offsets = {tier: rng.normal(0.0, sd, n) for tier, sd in prior.tier_systematics.items()}
    tier1_present = any(r.tier == "T1" for r in records)
    results: dict[str, Any] = {}
    omitted: dict[str, list[str]] = {}
    draw_rows: list[pd.DataFrame] = []
    tpd: dict[str, Any] = {}
    tpd_rows: list[pd.DataFrame] = []
    for net in networks:
        usable, missing = usable_network(net, estimates)
        if missing:
            omitted[net.name] = missing
        if not usable.steps:
            results[net.name] = {
                "label": net.label,
                "site_class": net.site_class,
                "diameter_nm": net.diameter_nm,
                "status": "not_computable",
                "reason": "no barrier record for any step",
                "omitted_steps": missing,
                "steps": [],
            }
            continue
        is_basal = net.name == "basal"
        isotopes = ("H", "D") if is_basal else ("H",)
        ramp = not net.name.startswith("physisorption")  # desorbed below the ramp start
        hold = (settings.graphane_T_K, settings.graphane_tau_s) if net.name == "graphane" else None
        entry: dict[str, Any] = {
            "label": net.label,
            "site_class": net.site_class,
            "diameter_nm": net.diameter_nm,
            "steps": [s.name for s in usable.steps],
            "omitted_steps": missing,
            "barrier_keys": {s.name: _network_key(net, s.barrier_key) for s in usable.steps},
            "pending_tier1": any(
                estimates[_network_key(net, s.barrier_key)].tier1_pending for s in usable.steps
            ),
            "flags": sorted(
                {f for s in usable.steps for f in estimates[_network_key(net, s.barrier_key)].flags}
            ),
            "initial": usable.initial,
            "notes": usable.notes,
            "isotopes": {},
        }
        for iso in isotopes:
            d = propagate_network(
                usable,
                estimates,
                tier_offsets,
                rng,
                prior,
                settings,
                isotope=iso,
                want_ramp=ramp,
                keep_spectra=is_basal,
                hold=hold,
            )
            status, p_ok = classify_release(d.release_fraction, settings.eta_r)
            iso_entry: dict[str, Any] = {
                "T90_K": _q(d.T90_K),
                "release_fraction_at_window": _q(d.release_fraction),
                "p_release_ge_eta": p_ok,
                "admissibility": status,
                "T99_ramp_K": _q(d.T99_ramp_K),
                "p_T99_below_900K": float(
                    np.mean(np.where(np.isfinite(d.T99_ramp_K), d.T99_ramp_K, np.inf) < 900.0)
                ),
                "n_peaks": {
                    str(k): float(np.mean(d.n_peaks == k)) for k in sorted(set(d.n_peaks.tolist()))
                },
                "p_two_or_more_peaks": float(np.mean(d.n_peaks >= 2)),
                "peak1_K": _q(d.peak1_K),
                "peak2_K": _q(d.peak2_K),
            }
            if hold is not None:
                iso_entry["hold"] = {"T_K": hold[0], "tau_s": hold[1]}
            entry["isotopes"][iso] = iso_entry
            draw_rows.append(
                pd.DataFrame(
                    {
                        "sample": np.arange(n),
                        "network": net.name,
                        "isotope": iso,
                        "T90_K": d.T90_K,
                        "release_fraction": d.release_fraction,
                        "T99_ramp_K": d.T99_ramp_K,
                        "n_peaks": d.n_peaks,
                        "peak1_K": d.peak1_K,
                        "peak2_K": d.peak2_K,
                    }
                )
            )
            if d.spectra is not None and d.T_grid is not None:
                qs = np.quantile(d.spectra, [0.05, 0.5, 0.95], axis=0)
                tpd[iso] = {
                    "T_K": d.T_grid.tolist(),
                    "rate_q05": qs[0].tolist(),
                    "rate_q50": qs[1].tolist(),
                    "rate_q95": qs[2].tolist(),
                }
                tpd_rows.append(
                    pd.DataFrame(
                        {
                            "isotope": iso,
                            "T_K": d.T_grid,
                            "rate_q05": qs[0],
                            "rate_q50": qs[1],
                            "rate_q95": qs[2],
                        }
                    )
                )
        if is_basal:
            # Model-form variant: no transformation between dimers (direct recombination only).
            direct = usable.without_steps(
                {
                    "meta_to_ortho",
                    "ortho_to_meta",
                    "para_to_meta",
                    "meta_to_para",
                    "monomer_pairing",
                }
            )
            variant = {}
            for iso in isotopes:
                r = median_ramp(direct, estimates, settings, prior, isotope=iso)
                variant[iso] = [p.T_K for p in find_peaks(r.T, r.rate_h2_per_K)]
            full_peaks = {
                iso: [
                    p.T_K
                    for p in find_peaks(
                        *(lambda r: (r.T, r.rate_h2_per_K))(
                            median_ramp(usable, estimates, settings, prior, isotope=iso)
                        )
                    )
                ]
                for iso in isotopes
            }
            entry["model_form"] = {
                "central_peaks_with_transformation_K": full_peaks,
                "central_peaks_direct_recombination_only_K": variant,
            }
            entry["ramp_rate_sensitivity"] = {
                str(b): [
                    p.T_K
                    for p in find_peaks(
                        *(lambda r: (r.T, r.rate_h2_per_K))(
                            median_ramp(usable, estimates, settings, prior, beta=b)
                        )
                    )
                ]
                for b in (*settings.beta_sensitivity_K_s, settings.beta_K_s)
            }
        if net.diameter_nm is not None:
            entry["T99_ramp_rate_sensitivity_K"] = {
                str(b): complete_release_temperature(
                    median_ramp(usable, estimates, settings, prior, beta=b),
                    settings.complete_release_fraction,
                )
                for b in (*settings.beta_sensitivity_K_s, settings.beta_K_s)
            }
        results[net.name] = entry
    # Sensitivity: the diameter ordering of the tube release temperatures when the exterior
    # recombination shares one prefactor draw across diameters (the registered propagation
    # draws prefactors independently per network and step).
    sensitivity: dict[str, Any] = {}
    tubes = [
        net
        for net in networks
        if net.diameter_nm is not None and net.name in results and results[net.name].get("isotopes")
    ]
    if len(tubes) >= 2:
        shared = {
            s.name: 10
            ** (math.log10(prior.nu_median_s) + prior.nu_log10_sd * rng.normal(0.0, 1.0, n))
            for s in tubes[0].steps
        }
        t90s = {}
        for net in sorted(tubes, key=lambda t: t.diameter_nm or 0.0):
            usable, _ = usable_network(net, estimates)
            d = propagate_network(
                usable,
                estimates,
                tier_offsets,
                rng,
                prior,
                settings,
                isotope="H",
                want_ramp=False,
                prefactor_draws=shared,
            )
            t90s[net.name] = d.T90_K
        names = list(t90s)
        both = np.isfinite(t90s[names[0]]) & np.isfinite(t90s[names[-1]])
        sensitivity["tube_ordering_shared_prefactor"] = {
            "networks": [names[0], names[-1]],
            "p_ordering": float(np.mean(t90s[names[0]][both] < t90s[names[-1]][both]))
            if both.any()
            else None,
            "T90_q50_K": {k: float(np.nanmedian(v)) for k, v in t90s.items()},
            "note": "one prefactor draw per elementary step shared across diameters; the registered propagation draws prefactors per network",
        }
    coverage_regimes = saturated_regime(
        networks, estimates, tier_offsets, rng, prior, settings, results
    )
    if coverage_regimes is not None:
        draw_rows.append(coverage_regimes.pop("draws"))
    tubes_sat = sat.tube_saturation(roots, queue)
    tube_regimes = tube_saturated_regimes(tubes_sat, tier_offsets, prior, settings)
    limit_check = large_diameter_limit(records, tubes_sat, settings)
    draws = pd.concat(draw_rows, ignore_index=True) if draw_rows else pd.DataFrame()
    release_rows = []
    for name, r in results.items():
        for iso, e in (r.get("isotopes") or {}).items():
            release_rows.append(
                {
                    "network": name,
                    "label": r["label"],
                    "site_class": r["site_class"],
                    "diameter_nm": r["diameter_nm"],
                    "isotope": iso,
                    "T90_q05_K": e["T90_K"]["q05"],
                    "T90_q50_K": e["T90_K"]["q50"],
                    "T90_q95_K": e["T90_K"]["q95"],
                    "release_q05": e["release_fraction_at_window"]["q05"],
                    "release_q50": e["release_fraction_at_window"]["q50"],
                    "release_q95": e["release_fraction_at_window"]["q95"],
                    "p_release_ge_eta": e["p_release_ge_eta"],
                    "admissibility": e["admissibility"],
                    "T99_q50_K": e["T99_ramp_K"]["q50"],
                    "p_T99_below_900K": e["p_T99_below_900K"],
                    "pending_tier1": r["pending_tier1"],
                    "flags": ";".join(r["flags"]),
                }
            )
    release = pd.DataFrame(release_rows)
    report = {
        "package_version": __version__,
        "settings": {**asdict(settings), "prior": asdict(prior), "roots": [str(r) for r in roots]},
        "tier1": {
            "records_present": tier1_present,
            "queue": sorted(queue),
            "pending_pathways": sorted({e.key for e in estimates.values() if e.tier1_pending}),
        },
        "barriers": {k: e.as_dict() for k, e in estimates.items()},
        "n_barrier_records": len(records),
        "omitted_steps": omitted,
        "networks": results,
        "coverage_regimes": coverage_regimes,
        "tube_saturation": tube_regimes,
        "paired_tier_spread_T2_T3": sat.paired_tier_spread(records),
        "tier_discrepancy": tier_discrepancy(records),
        "large_diameter_limit": limit_check,
        "sensitivity": sensitivity,
        "tpd_basal": tpd,
        "wall_s": time.perf_counter() - t_start,
    }
    (out_dir / "kinetics_report.json").write_text(
        json.dumps(report, indent=1, default=_json_default)
    )
    if not draws.empty:
        draws.to_parquet(out_dir / "kinetics_draws.parquet", index=False)
    if not release.empty:
        release.to_parquet(out_dir / "kinetics_release.parquet", index=False)
    if tpd_rows:
        pd.concat(tpd_rows, ignore_index=True).to_parquet(
            out_dir / "kinetics_tpd.parquet", index=False
        )
    return report


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


__all__ = [
    "LANDSCAPE_CALIBRATED",
    "NetworkDraws",
    "PHYSISORPTION_TABLE",
    "PriorSettings",
    "RunSettings",
    "build_estimates",
    "median_ramp",
    "physisorption_sites",
    "propagate_network",
    "run_kinetics",
    "standard_networks",
    "usable_network",
]

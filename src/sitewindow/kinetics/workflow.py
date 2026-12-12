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

Class offsets (manual C3 and C4, calibration footing of the barriers). Every Tier-2 and Tier-3
barrier enters on the Tier-1 scale: shifted by the offset of its class where the class is paired
with Tier 1 at that tier, and by the pooled offset of the tier otherwise
(``barrier_sources.barrier_calibration``). The between-class standard deviation of a pooled class
offset is common to every barrier of that class and tier, so it is drawn once per sample for the
class (``class_shared_draws``, from a stream of its own per class and tier, which leaves every
other draw unchanged) and cancels in orderings within the class.

Sensitivity of the discrepancy model (manual C4). The registered propagation draws the measured
inter-tier discrepancy independently for every barrier. The sensitivity study replaces it by one
draw shared by every barrier of one tier and pathway type and a residual of each barrier
(``barrier_sources.discrepancy_components``), with the same total uncertainty per barrier, and
reports B6 and the saturated tube releases under it beside the registered values; decisions stay on
the registered model.
"""

from __future__ import annotations

import json
import logging
import math
import time
import zlib
from collections.abc import Iterable, Mapping, Sequence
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
    CHANNEL_LIMIT_A,
    DISCREPANCY_REFERENCE_TIER3_FALLBACK,
    PAIRING_LOCATED,
    PAIRING_REGISTERED,
    TIER3_VALIDATION_FEWEST_PASSING_PAIRS,
    TIER3_VALIDATION_LEVEL,
    TIER3_VALIDATION_MAX_COVERAGE,
    TIER3_VALIDATION_MIN_COVERAGE,
    TIER3_VALIDATION_MIN_PAIRS,
    TIER_SYSTEMATIC_EV,
    VALIDATED_TIERS,
    VERIFICATION_CONFIGURATION_FLAG,
    BarrierEstimate,
    BarrierRequest,
    _rank,
    barrier_calibration,
    channel_limit,
    channel_radius_verdicts,
    class_offsets,
    detachment_test,
    discrepancy_components,
    estimate_barriers,
    load_barrier_records,
    path_maxima_set_aside,
    pathway_type,
    tier1_barrier_queue,
    tier1_saddles_pending,
    tier1_settled_without_value,
    tier3_validation,
    tier3_withheld,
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
    zpe_H_mean_eV: float = 0.0
    """Pooled zero-point correction of the H barriers (zero until the Tier-1 corrections at the
    verified saddles exist; manual C4, zero-point rule)."""
    zpe_H_sd_eV: float = 0.0
    zpe_class_eV: tuple[tuple[str, float, float, float, float], ...] = ()
    """Per site class: (class, H correction mean, sd, D-H shift mean, sd) over the class's
    bond-breaking pathways with a verified Tier-1 saddle; other classes take the pooled values."""
    zpe_correlated: bool = False
    """Whether the H correction and the D-H shift of a class are one quantity scaled (the anchor
    stretch estimate, in which both follow the retained fraction of the stretch, so that the D
    correction is the H correction over sqrt(2)) rather than independent means."""
    mass_ratio_D_H: float = MASS_RATIO_D_H
    tier_systematic_eV: tuple[tuple[str, float], ...] = tuple(TIER_SYSTEMATIC_EV.items())

    @property
    def tier_systematics(self) -> dict[str, float]:
        return dict(self.tier_systematic_eV)

    def zero_point(self, barrier_key: str, isotope: str) -> tuple[float, float]:
        """Mean and standard deviation of the zero-point correction of one barrier for one
        isotope: the class-level H correction, plus the D-H shift for deuterium. Physisorption
        barriers break no C-H bond and take the D-H shift only, as before the H corrections."""
        cls = barrier_key.split("/")[0]
        if cls == "physisorption":
            h_m, h_s = 0.0, 0.0
            s_m, s_s = self.zpe_shift_D_mean_eV, self.zpe_shift_D_sd_eV
        else:
            h_m, h_s, s_m, s_s = next(
                ((hm, hs, sm, ss) for c, hm, hs, sm, ss in self.zpe_class_eV if c == cls),
                (
                    self.zpe_H_mean_eV,
                    self.zpe_H_sd_eV,
                    self.zpe_shift_D_mean_eV,
                    self.zpe_shift_D_sd_eV,
                ),
            )
        if isotope == "D":
            sd = abs(h_s - s_s) if self.zpe_correlated else math.hypot(h_s, s_s)
            return h_m + s_m, sd
        return h_m, h_s

    @property
    def has_h_zero_point(self) -> bool:
        return self.zpe_H_mean_eV != 0.0 or bool(self.zpe_class_eV)


TIER1_ZPE = paths.processed() / "tier1" / "zpe_corrections.json"
TIER1_ZPE_ANCHORS = paths.processed() / "tier1" / "zpe_anchors.json"
ZPE_BASELINE_STRETCH_CM1 = 2900.0
"""C-H stretch of the DERIVATIONS 4.8 baseline, at which the D-H shift is 0.040 +- 0.015 eV."""
_ONE_MINUS_INV_SQRT2 = 1.0 - 1.0 / math.sqrt(2.0)


def stretch_zero_point(stretch_cm1: float) -> tuple[float, float, float, float]:
    """(H correction mean, sd, D-H shift mean, sd) of a barrier from a C-H stretch in the stretch
    form of DERIVATIONS 4.8: the stretch that becomes the reaction coordinate keeps a fraction
    r ~ U(0, 1/2) of its zero-point energy at the transition state, c_H = -(1/2) h c nu (1 - r)
    and delta = (1/2) h c nu (1 - 1/sqrt(2)) (1 - r), carried as the 4.8 baseline scaled by
    nu / 2900 cm^-1 (fully correlated: ``PriorSettings.zpe_correlated``)."""
    scale = float(stretch_cm1) / ZPE_BASELINE_STRETCH_CM1
    s_m, s_s = ZPE_SHIFT_D_MEAN_EV * scale, ZPE_SHIFT_D_SD_EV * scale
    return -s_m / _ONE_MINUS_INV_SQRT2, s_s / _ONE_MINUS_INV_SQRT2, s_m, s_s


def anchor_stretch_zero_point(
    path: Path | str = TIER1_ZPE_ANCHORS,
) -> tuple[PriorSettings, dict[str, Any]] | None:
    """The zero-point prior from the C-H stretch of the Tier-1 anchors (level iii of the rule of
    manual C4, zero-point correction of a pathway without a verified saddle): per class the mean
    stretch of its anchor hydrogens in ``stretch_zero_point``, and the mean over every anchor
    hydrogen for a class without an anchor. None when no anchor stretch exists."""
    path = Path(path)
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    by_class: dict[str, list[float]] = {}
    for a in (doc.get("anchors") or {}).values():
        for h in a.get("hydrogens") or []:
            nu = _finite(h.get("stretch_cm1"))
            if nu is not None and nu > 0.0:
                by_class.setdefault(str(a.get("site_class")), []).append(nu)
    every = [v for vs in by_class.values() for v in vs]
    if not every:
        return None
    pooled = stretch_zero_point(float(np.mean(every)))
    classes = [(cls, *stretch_zero_point(float(np.mean(v)))) for cls, v in sorted(by_class.items())]
    info = {
        "source": str(path),
        "status": "applied",
        "level": "anchor_stretch",
        "applied": "H and D barriers: class-level corrections from the C-H stretch of the Tier-1 "
        "anchors (no bond-breaking pathway has a verified Tier-1 saddle)",
        "mean_eV": pooled[2],
        "sd_eV": pooled[3],
        "H_mean_eV": pooled[0],
        "H_sd_eV": pooled[1],
        "stretch_pooled_cm1": float(np.mean(every)),
        "n_hydrogens": len(every),
        "n_anchors": len(doc.get("anchors") or {}),
        "classes": {
            c[0]: {
                "stretch_cm1": float(np.mean(by_class[c[0]])),
                "n_hydrogens": len(by_class[c[0]]),
                "H_mean_eV": c[1],
                "H_sd_eV": c[2],
                "D_minus_H_mean_eV": c[3],
                "D_minus_H_sd_eV": c[4],
            }
            for c in classes
        },
    }
    prior = PriorSettings(
        zpe_shift_D_mean_eV=pooled[2],
        zpe_shift_D_sd_eV=pooled[3],
        zpe_H_mean_eV=pooled[0],
        zpe_H_sd_eV=pooled[1],
        zpe_class_eV=tuple(classes),
        zpe_correlated=True,
    )
    return prior, info


def _finite(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def zero_point_prior(
    path: Path | str = TIER1_ZPE, anchors: Path | str = TIER1_ZPE_ANCHORS
) -> tuple[PriorSettings, dict[str, Any]]:
    """The prior with the zero-point corrections of the barriers (manual C2 and C4: zero-point
    corrections to barriers, class-level, for both isotopes; manual C4, zero-point correction of
    a pathway without a verified saddle). Every barrier of a class, with or without a verified
    saddle of its own, takes the correction of its class: (i) for every class with a
    bond-breaking pathway at a verified Tier-1 saddle, the means of the H correction and the D-H
    shift over those pathways; (ii) for the other classes, the pooled values over every such
    pathway; (iii) where no bond-breaking pathway of any class has a verified saddle, the
    registered estimate from the C-H stretch of the Tier-1 anchors (``anchor_stretch_zero_point``).
    The standard deviation of (i) and (ii) is that of the pathways, or the 0.015 eV of
    DERIVATIONS 4.8 when a class or the pool has a single pathway. Until one of them exists the H
    barriers carry none and the D barriers the 0.040 +- 0.015 eV baseline shift of DERIVATIONS
    4.8; ``status`` records that the correction is pending. Corrections computed at scan maxima,
    which are not stationary points, and the sticking pathways, whose initial state is the free
    atom, are not used."""
    path = Path(path)
    pending = {
        "source": "baseline",
        "status": "pending",
        "mean_eV": ZPE_SHIFT_D_MEAN_EV,
        "applied": "D barriers: the DERIVATIONS 4.8 baseline shift; H barriers: none",
        "note": "the class-level H and D corrections at the Tier-1 verified saddles are pending",
    }
    if not path.exists():
        return anchor_stretch_zero_point(anchors) or (PriorSettings(), pending)
    doc = json.loads(path.read_text())
    rows = [
        (
            str(r.get("site_class") or key.split("/")[0]),
            float(r["H"]["zpe_barrier_correction_eV"]),
            float(r["delta_barrier_D_minus_H_eV"]),
            key,
        )
        for key, r in (doc.get("pathways") or {}).items()
        if doc.get("source") == "saddle_search"
        and r.get("saddle_located")
        and not str(r.get("name") or key.split("/")[-1]).endswith("_stick")
    ]
    if not rows:
        return anchor_stretch_zero_point(anchors) or (
            PriorSettings(),
            {**pending, "source": str(path)},
        )

    def stats(values: list[float]) -> tuple[float, float]:
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else ZPE_SHIFT_D_SD_EV
        return float(np.mean(values)), sd

    h_m, h_s = stats([r[1] for r in rows])
    s_m, s_s = stats([r[2] for r in rows])
    classes = []
    for cls in sorted({r[0] for r in rows}):
        ch_m, ch_s = stats([r[1] for r in rows if r[0] == cls])
        cs_m, cs_s = stats([r[2] for r in rows if r[0] == cls])
        classes.append((cls, ch_m, ch_s, cs_m, cs_s))
    info = {
        "source": str(path),
        "status": "applied",
        "level": "verified_saddles",
        "applied": "H and D barriers: class-level corrections at the Tier-1 verified saddles",
        "mean_eV": s_m,
        "sd_eV": s_s,
        "H_mean_eV": h_m,
        "H_sd_eV": h_s,
        "n_pathways": len(rows),
        "pathways": sorted(r[3] for r in rows),
        "classes": {
            c[0]: {
                "H_mean_eV": c[1],
                "H_sd_eV": c[2],
                "D_minus_H_mean_eV": c[3],
                "D_minus_H_sd_eV": c[4],
            }
            for c in classes
        },
    }
    prior = PriorSettings(
        zpe_shift_D_mean_eV=s_m,
        zpe_shift_D_sd_eV=s_s,
        zpe_H_mean_eV=h_m,
        zpe_H_sd_eV=h_s,
        zpe_class_eV=tuple(classes),
    )
    return prior, info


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
    channel_limit_A: float = CHANNEL_LIMIT_A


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


def barrier_requests(networks: Sequence[Network]) -> dict[str, BarrierRequest]:
    """The computed pathways the networks address, by estimate key."""
    requests: list[BarrierRequest] = []
    for net in networks:
        for key in net.barrier_keys:
            if key == MONOMER_DESORPTION_KEY or key.startswith("physisorption/"):
                continue
            cls, name = key.split("/", 1)
            requests.append(BarrierRequest(cls, name, net.diameter_nm))
    if any(MONOMER_DESORPTION_KEY in net.barrier_keys for net in networks):
        requests.append(BarrierRequest("basal", "monomer_stick"))
    return {r.key: r for r in requests}


def build_estimates(
    networks: Sequence[Network],
    roots: Sequence[str | Path] = BARRIER_ROOTS,
    landscape: Path = LANDSCAPE_CALIBRATED,
    physisorption: Sequence[tuple[str, str, float, float]] = (),
    tier1_queue: set[str] | None = None,
    pairing: str = PAIRING_REGISTERED,
) -> tuple[dict[str, BarrierEstimate], list[Any]]:
    """Barrier estimates for every key the networks use: computed pathways from the barrier
    tables, the composite monomer desorption barrier, and the physisorption well depths. The
    class offsets and the measured discrepancy follow the pairing rule ``pairing``."""
    records = load_barrier_records(roots)
    discrepancy = tier_discrepancy(records, rule=pairing)
    uniq = barrier_requests(networks)
    est = estimate_barriers(
        records, uniq.values(), tier1_queue, discrepancy=discrepancy, rule=pairing
    )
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


class TypeSharedDiscrepancy:
    """Discrepancy model of the sensitivity study (module docstring): an estimate that propagates
    the measured inter-tier discrepancy takes the draw shared by its tier and pathway type and
    its own residual in place of its independent discrepancy term; every other estimate is
    propagated as registered. The shared draws are made once per tier and type, on first use."""

    def __init__(
        self, components: Mapping[str, Mapping[str, Any]], rng: np.random.Generator, n: int
    ) -> None:
        self.components = components
        self._rng = rng
        self._n = n
        self.draws: dict[tuple[str, str], np.ndarray] = {}

    def split(self, e: BarrierEstimate) -> tuple[np.ndarray | float, float]:
        """The shared component (draws) and the independent standard deviation of ``e``."""
        comp = self.components.get(e.tier)
        if comp is None or e.sigma_discrepancy_eV <= 0.0:
            return 0.0, e.sigma_independent_eV
        key = (e.tier, pathway_type(e.key))
        if key not in self.draws:
            self.draws[key] = self._rng.normal(0.0, float(comp["type_sd_eV"]), self._n)
        base = math.sqrt(max(e.sigma_independent_eV**2 - e.sigma_discrepancy_eV**2, 0.0))
        return self.draws[key], float(math.hypot(base, float(comp["residual_sd_eV"])))


def _barrier_draws(
    e: BarrierEstimate,
    tier_offsets: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    n: int,
    discrepancy_model: TypeSharedDiscrepancy | None = None,
) -> np.ndarray:
    """Posterior draws of one barrier: the estimate, its tier's shared offset (and its class's,
    ``shared_offsets``) and its independent deviation (under ``discrepancy_model``, the
    type-shared discrepancy and the residual)."""
    off = shared_offsets(e, tier_offsets, n)
    shared, sigma = (
        (0.0, e.sigma_independent_eV) if discrepancy_model is None else discrepancy_model.split(e)
    )
    return np.asarray(e.value_eV + off + shared + rng.normal(0.0, sigma, n), dtype=float)


CLASS_OFFSET_STREAM = "class_offset"


def class_shared_draws(
    estimates: Iterable[BarrierEstimate], seed: int, n: int
) -> dict[str, np.ndarray]:
    """One draw per sample of the class offset common to the barriers of each class calibrated
    by a pooled offset (module docstring), keyed by ``BarrierEstimate.class_shared_key``; each
    from a stream of its own, so that adding a class leaves every other draw unchanged."""
    out: dict[str, np.ndarray] = {}
    for e in estimates:
        if e.sigma_class_shared_eV > 0.0 and e.class_shared_key not in out:
            rng = np.random.default_rng(
                [seed, zlib.crc32(f"{CLASS_OFFSET_STREAM}:{e.class_shared_key}".encode())]
            )
            out[e.class_shared_key] = rng.normal(0.0, e.sigma_class_shared_eV, n)
    return out


def shared_offsets(
    e: BarrierEstimate, tier_offsets: Mapping[str, np.ndarray], n: int
) -> np.ndarray:
    """The draws shared with other barriers: the systematic offset of the estimate's tier and,
    for a class calibrated by a pooled offset, the class offset common to that class and tier."""
    off = tier_offsets.get(e.tier)
    total = np.zeros(n) if off is None else np.asarray(off, dtype=float)
    if e.sigma_class_shared_eV > 0.0:
        c = tier_offsets.get(e.class_shared_key)
        if c is None:
            raise KeyError(f"no class-shared draws for {e.class_shared_key} ({e.key})")
        total = total + c
    return total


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
    discrepancy_model: TypeSharedDiscrepancy | None = None,
) -> NetworkDraws:
    """Posterior draws of the release statistics of one network (module docstring).
    ``prefactor_draws`` (by step name) replaces the network's own prefactor draws, so that one
    elementary process on several substrates can share its prefactor (sensitivity study);
    ``discrepancy_model`` replaces the independent inter-tier discrepancy by the type-shared model
    (sensitivity study); ``want_t90=False`` skips the release-temperature root finding when only
    the release fraction at the hold condition is needed (the capacity evaluation of C7)."""
    n = settings.n_samples
    keys = {s.barrier_key: _network_key(net, s.barrier_key) for s in net.steps}
    values: dict[str, np.ndarray] = {}
    reaction: dict[str, float | None] = {}
    for key, ekey in keys.items():
        e = estimates[ekey]
        values[key] = _barrier_draws(e, tier_offsets, rng, n, discrepancy_model)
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
    # Zero-point corrections (manual C4): before the Tier-1 H corrections exist the D barriers
    # share one draw of the D-H shift and the H barriers carry none (the earlier propagation,
    # draw for draw); with them, each class's correction is one draw shared by its barriers.
    zpe = {key: np.zeros(n) for key in keys}
    if prior.has_h_zero_point:
        z_unit = rng.normal(0.0, 1.0, n)
        for key, ekey in keys.items():
            m, sd = prior.zero_point(ekey, isotope)
            zpe[key] = m + sd * z_unit
    elif isotope == "D":
        shift = np.clip(
            rng.normal(prior.zpe_shift_D_mean_eV, prior.zpe_shift_D_sd_eV, n), 0.0, None
        )
        zpe = {key: shift for key in keys}
    if isotope == "D":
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
        bar = {key: float(values[key][k] + zpe[key][k]) for key in keys}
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
    if prior.has_h_zero_point or isotope == "D":
        bar = {
            s.barrier_key: bar[s.barrier_key]
            + prior.zero_point(_network_key(net, s.barrier_key), isotope)[0]
            for s in net.steps
        }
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
    off_g = shared_offsets(e_g, tier_offsets, n)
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
                + shared_offsets(e, tier_offsets, n)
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


def _tube_release_draws(
    name: str,
    estimates: Mapping[str, BarrierEstimate],
    tier_offsets: Mapping[str, np.ndarray],
    prior: PriorSettings,
    settings: RunSettings,
    discrepancy_model: TypeSharedDiscrepancy | None = None,
) -> dict[str, np.ndarray]:
    """Posterior draws of the saturated release of one tube through a complete set of its own
    pathways: the chair-hydrogenated pair for the interior of the domains and the cluster-edge
    pairs in parallel for their edges, at the window condition. The draws of one tube come from
    its own stream, so that the registered and the sensitivity model are compared draw by draw."""
    n = settings.n_samples
    rng = np.random.default_rng([settings.seed, zlib.crc32(name.encode())])
    x_nuc = cov.nucleation_density_draws(rng, n)
    f_edge = cov.edge_fraction(cov.domain_size(1.0, x_nuc))
    energies: dict[str, np.ndarray] = {}
    lognu: dict[str, np.ndarray] = {}
    for key, e in sorted(estimates.items()):
        energies[key] = _barrier_draws(e, tier_offsets, rng, n, discrepancy_model)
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
    return {
        "edge_fraction": f_edge,
        "graphane": f_g,
        "cluster_edge": f_e,
        "release": f_sat,
        "T90": T90,
    }


def _tube_release(
    name: str,
    estimates: Mapping[str, BarrierEstimate],
    tier_offsets: Mapping[str, np.ndarray],
    prior: PriorSettings,
    settings: RunSettings,
) -> dict[str, Any]:
    """Saturated release of one tube through a complete set of its own pathways (summary of
    ``_tube_release_draws``)."""
    d = _tube_release_draws(name, estimates, tier_offsets, prior, settings)
    status, p_ok = classify_release(d["release"], settings.eta_r)
    return {
        "theta": 1.0,
        "edge_fraction": _q(d["edge_fraction"]),
        "graphane_release_at_window": _q(d["graphane"]),
        "cluster_edge_release_at_window": _q(d["cluster_edge"]),
        "release_fraction_at_window": _q(d["release"]),
        "p_release_ge_eta": p_ok,
        "p_release_above_half": float(np.mean(d["release"] > 0.5)),
        "T90_K": _q(d["T90"]),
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


SADDLE_DIAGNOSTIC_ROOT = paths.processed() / "saddles"
"""The saddle searches (the Tier-1 saddles of the anchor pathways and the Tier-2 searches beside
them). Under the barrier-value rule of manual C2 a verified saddle is the barrier wherever one
exists, so this directory is one of the barrier roots (``BARRIER_ROOTS``) and enters the
estimates; the name is kept for the located-only class offset, which reads the same records."""


def located_class_offsets(
    records: Sequence[Any], estimates: Mapping[str, BarrierEstimate]
) -> dict[str, Any]:
    """Diagnostic of the Tier-1 class offset (manual C4): for each class, the mean and spread of
    the Tier-1 minus Tier-2 differences over the pathways whose saddles both tiers located,
    beside the offset the estimates apply (every pair, path maxima included). The calibration
    model has one offset per class for every pathway type, so sticking and recombination pairs
    are listed but not separated."""
    best: dict[tuple[str, str, float | None], dict[str, Any]] = {}
    for r in sorted(records, key=_rank):
        if r.tier not in ("T1", "T2") or r.product_reached is False:
            continue
        d = None if r.diameter_nm is None else round(float(r.diameter_nm), 2)
        best.setdefault((r.site_class, r.name, d), {}).setdefault(r.tier, r)
    applied: dict[str, float] = {}
    for e in estimates.values():
        if e.offset_applied_eV:
            applied.setdefault(e.key.split("/")[0], float(e.offset_applied_eV))
    out: dict[str, Any] = {}
    for (cls, name, d), tiers in sorted(best.items(), key=lambda kv: str(kv[0])):
        if "T1" not in tiers or "T2" not in tiers:
            continue
        t1, t2 = tiers["T1"], tiers["T2"]
        entry = out.setdefault(cls, {"pairs": [], "offset_applied_eV": applied.get(cls)})
        entry["pairs"].append(
            {
                "pathway": name if d is None else f"{name}@d={d:.2f}nm",
                "T1_eV": t1.value_eV,
                "T1_method": t1.method,
                "T1_located": t1.saddle_located,
                "T2_eV": t2.value_eV,
                "T2_method": t2.method,
                "T2_located": t2.saddle_located,
                "difference_eV": t1.value_eV - t2.value_eV,
            }
        )
    for entry in out.values():
        for label, pairs in (
            ("all_pairs", entry["pairs"]),
            ("located_only", [p for p in entry["pairs"] if p["T1_located"] and p["T2_located"]]),
        ):
            arr = np.asarray([p["difference_eV"] for p in pairs], dtype=float)
            entry[label] = {
                "n_pairs": len(arr),
                "mean_eV": float(arr.mean()) if len(arr) else None,
                "sd_eV": float(arr.std(ddof=1)) if len(arr) > 1 else None,
            }
    return out


DISCREPANCY_SENSITIVITY_STREAM = "discrepancy_shared_by_pathway_type"
COMPLETE_RELEASE_REFERENCE_K = 900.0


def _p_before(a: np.ndarray, b: np.ndarray) -> float | None:
    """Posterior probability that ``a`` is below ``b`` over the draws where both are defined."""
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(a[both] < b[both])) if both.any() else None


def _release_summary(d: Mapping[str, np.ndarray], settings: RunSettings) -> dict[str, Any]:
    status, p_ok = classify_release(d["release"], settings.eta_r)
    return {
        "release_fraction_at_window": _q(d["release"]),
        "p_release_ge_eta": p_ok,
        "T90_K": _q(d["T90"]),
        "admissibility": status,
    }


def discrepancy_type_sensitivity(
    networks: Sequence[Network],
    estimates: Mapping[str, BarrierEstimate],
    tier_offsets: Mapping[str, np.ndarray],
    prior: PriorSettings,
    settings: RunSettings,
    results: Mapping[str, Any],
    draws: pd.DataFrame,
    tubes: Mapping[str, sat.TubeSaturation],
    discrepancy: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    """B6 and the saturated tube releases under the type-shared discrepancy model (module
    docstring) beside the registered values. The model draws from a stream of its own, so the
    registered results are unchanged; a tube's saturated release uses its own stream under both
    models, so the two are compared draw by draw."""
    comps = discrepancy_components(discrepancy)
    if not comps:
        return None
    n = settings.n_samples
    rng = np.random.default_rng(
        [settings.seed, zlib.crc32(DISCREPANCY_SENSITIVITY_STREAM.encode())]
    )
    model = TypeSharedDiscrepancy(comps, rng, n)
    out: dict[str, Any] = {
        "model": (
            "one discrepancy draw per tier and pathway type shared by its barriers and a residual "
            "per barrier, with the total uncertainty of every barrier of the registered model"
        ),
        "components": comps,
        "used_in_decisions": False,
    }
    nets = sorted(
        (
            net
            for net in networks
            if net.diameter_nm is not None and (results.get(net.name) or {}).get("isotopes")
        ),
        key=lambda t: t.diameter_nm or 0.0,
    )
    if len(nets) >= 2:
        small, large = nets[0], nets[-1]
        in_range = {t.name for t in nets if 1.0 <= (t.diameter_nm or 0.0) <= 2.0} or {large.name}
        shared_nu = {
            s.name: 10
            ** (math.log10(prior.nu_median_s) + prior.nu_log10_sd * rng.normal(0.0, 1.0, n))
            for s in small.steps
        }
        t90: dict[str, np.ndarray] = {}
        t90_nu: dict[str, np.ndarray] = {}
        t99: dict[str, np.ndarray] = {}
        for net in nets:
            usable, _ = usable_network(net, estimates)
            d = propagate_network(
                usable,
                estimates,
                tier_offsets,
                rng,
                prior,
                settings,
                isotope="H",
                want_ramp=net.name in in_range,
                discrepancy_model=model,
            )
            t90[net.name] = d.T90_K
            if net.name in in_range:
                t99[net.name] = d.T99_ramp_K
            t90_nu[net.name] = propagate_network(
                usable,
                estimates,
                tier_offsets,
                rng,
                prior,
                settings,
                isotope="H",
                want_ramp=False,
                prefactor_draws=shared_nu,
                discrepancy_model=model,
            ).T90_K

        def registered(name: str) -> np.ndarray:
            if draws.empty:
                return np.full(n, np.nan)
            sel = draws[(draws["network"] == name) & (draws["isotope"] == "H")]
            return np.asarray(sel.sort_values("sample")["T90_K"], dtype=float)

        below = COMPLETE_RELEASE_REFERENCE_K
        out["B6"] = {
            "networks": [small.name, large.name],
            "p_ordering": {
                "registered": _p_before(registered(small.name), registered(large.name)),
                "shared_by_type": _p_before(t90[small.name], t90[large.name]),
                "shared_by_type_and_prefactor": _p_before(t90_nu[small.name], t90_nu[large.name]),
            },
            "T90_q50_K": {
                k: {
                    "registered": results[k]["isotopes"]["H"]["T90_K"]["q50"],
                    "shared_by_type": float(np.nanmedian(v)),
                }
                for k, v in t90.items()
            },
            "p_complete_release_below_900K": {
                k: {
                    "registered": results[k]["isotopes"]["H"]["p_T99_below_900K"],
                    "shared_by_type": float(np.mean(np.where(np.isfinite(v), v, np.inf) < below)),
                }
                for k, v in t99.items()
            },
            "note": (
                "the type component is common to one pathway on every diameter and cancels in "
                "the ordering; the release of each network alone is unchanged up to sampling"
            ),
        }
    rows: dict[str, Any] = {}
    own: dict[str, list[tuple[float, str, dict[str, np.ndarray], dict[str, np.ndarray]]]] = {}
    for name, ts in sorted(tubes.items(), key=lambda kv: kv[1].diameter_nm):
        if ts.is_own:
            est, kind, tier = ts.estimates, "saturated", ts.tier
        elif ts.reported_tier is not None:
            est, kind, tier = ts.reported_estimates, "reported", ts.reported_tier
        else:
            continue
        reg = _tube_release_draws(name, est, tier_offsets, prior, settings)
        alt = _tube_release_draws(name, est, tier_offsets, prior, settings, model)
        rows[name] = {
            "set": kind,
            "tier": tier,
            "diameter_nm": ts.diameter_nm,
            "registered": _release_summary(reg, settings),
            "shared_by_type": _release_summary(alt, settings),
        }
        if ts.is_own:
            own.setdefault(ts.site_class, []).append((ts.diameter_nm, name, reg, alt))
    ordering = {}
    for cls, lst in sorted(own.items()):
        if len(lst) < 2:
            continue
        (_, a, ra, aa), (_, b, rb, ab) = lst[0], lst[-1]
        ordering[cls] = {
            "networks": [a, b],
            "p_T90_narrower_below_wider": {
                "registered": _p_before(ra["T90"], rb["T90"]),
                "shared_by_type": _p_before(aa["T90"], ab["T90"]),
            },
        }
    out["tube_saturation"] = {"tubes": rows, "diameter_ordering": ordering}
    return out


LIMIT_TOLERANCE_EV = 0.05
"""Registered tolerance of the graphene limit of the curvature series (manual C2 acceptance (v),
E2 acceptance, ACCEPTANCE_CRITERIA B4): within 0.05 eV of the flat sheet at d = 2.5 nm."""
LIMIT_LABEL = (
    "registered criterion: graphene limit of the curvature series within 0.05 eV at d = 2.5 nm "
    "(C2 acceptance (v), E2 acceptance, Section 18 physical consistency)"
)
EARLIER_LIMIT_TOLERANCE_EV = 0.2
"""The tolerance under which the check was first reported, mislabelled as a diagnostic added
after registration; kept on record beside the registered decision."""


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
    """Graphene limit of the curvature series for the barriers (the registered criterion of manual
    C2 acceptance (v) and E2, ``LIMIT_TOLERANCE_EV``): at each tier, the saturation pathways and
    the saturated release of the widest tube of each chirality, (18,18) at 2.44 nm and (32,0) at
    2.51 nm, against the flat sheet's at the same tier. The criterion is met when every pathway
    computed at both with a located saddle on a path reaching the product lies within 0.05 eV of
    the sheet's, not met otherwise, and not assessable without such a pathway; the outcome under
    the 0.2 eV tolerance of the first report is kept beside it."""
    out: dict[str, Any] = {
        "label": LIMIT_LABEL,
        "tolerance_eV": LIMIT_TOLERANCE_EV,
        "earlier_tolerance_eV": EARLIER_LIMIT_TOLERANCE_EV,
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
        if "not met" in statuses:
            status = "not met"
        elif "met" in statuses:
            status = "met"
        else:
            status = statuses[0]
        earlier = [e.get("status_at_earlier_tolerance") for e in entries]
        out["tiers"][tier] = {
            "status": status,
            "status_at_earlier_tolerance": (
                "not approached"
                if "not approached" in earlier
                else ("approached" if "approached" in earlier else None)
            ),
            "widest_tubes": entries,
        }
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
            [r for r in records if r.tier == tier and r.site_class == "basal"],
            sheet_req,
            # a comparison within one tier that enters no estimate
            admit_unvalidated_tier3=True,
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
    else:
        entry["status"] = "met" if max(comparable) <= LIMIT_TOLERANCE_EV else "not met"
        entry["status_at_earlier_tolerance"] = (
            "approached" if max(comparable) <= EARLIER_LIMIT_TOLERANCE_EV else "not approached"
        )
    if (
        entry["sheet_release_at_point_values"] is not None
        and entry["tube_release_at_point_values"] is not None
    ):
        entry["release_difference"] = (
            entry["tube_release_at_point_values"] - entry["sheet_release_at_point_values"]
        )
    return entry


def pairing_sensitivity(
    networks: Sequence[Network], roots: Sequence[str | Path], used: str
) -> dict[str, Any]:
    """The class offsets and the measured inter-tier discrepancy under each pairing rule, and
    under the located rule with the saddle verdicts not applied (manual C4, pairing rule): the
    rule ``used`` is the one the estimates carry, the others are a sensitivity analysis."""
    requests = list(barrier_requests(networks).values())
    out: dict[str, Any] = {"used": used}
    for label, rule, verdicts in (
        (PAIRING_REGISTERED, PAIRING_REGISTERED, True),
        (PAIRING_LOCATED, PAIRING_LOCATED, True),
        (f"{PAIRING_LOCATED}_verdicts_not_applied", PAIRING_LOCATED, False),
    ):
        records = load_barrier_records(roots, verdicts_applied=verdicts)
        out[label] = {
            "rule": rule,
            "saddle_verdicts_applied": verdicts,
            "class_offsets": class_offsets(records, requests, rule),
            "tier_discrepancy": tier_discrepancy(records, rule=rule),
        }
    return out


def _estimate_differs(a: BarrierEstimate, b: BarrierEstimate) -> bool:
    return (
        abs(a.value_eV - b.value_eV) > 1e-12
        or abs(a.sigma_independent_eV - b.sigma_independent_eV) > 1e-12
    )


def discrepancy_reference_sensitivity(
    networks: Sequence[Network],
    records: Sequence[Any],
    estimates: Mapping[str, BarrierEstimate],
    queue: set[str] | None,
    pairing: str,
    roots: Sequence[str | Path] = BARRIER_ROOTS,
    tubes: Mapping[str, sat.TubeSaturation] | None = None,
    calibration: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The Tier-2 discrepancy measured against Tier 3 when Tier-1 pairs are fewer than the
    minimum (the post-registration fallback, manual C4) beside the registered measurement against
    Tier 1, and the barrier estimates of the networks and of the tube saturation sets (``tubes``)
    the fallback would change. With no estimate changed, every result of the run is the same
    under both treatments."""
    fallback = tier_discrepancy(
        records, rule=pairing, reference=DISCREPANCY_REFERENCE_TIER3_FALLBACK
    )
    alt = estimate_barriers(
        records, barrier_requests(networks).values(), queue, discrepancy=fallback, rule=pairing
    )
    changed = []
    if tubes:
        alt_tubes = sat.tube_saturation(
            roots, queue, calibration=calibration, reference=DISCREPANCY_REFERENCE_TIER3_FALLBACK
        )
        for name, ts in tubes.items():
            other = alt_tubes.get(name)
            for attr in ("estimates", "reported_estimates"):
                mine = getattr(ts, attr, None) or {}
                theirs = (getattr(other, attr, None) or {}) if other is not None else {}
                for k, e in mine.items():
                    a = theirs.get(k)
                    if a is not None and _estimate_differs(e, a):
                        changed.append(
                            {
                                "key": f"{name}:{attr}:{k}",
                                "registered": [e.value_eV, e.sigma_independent_eV],
                                "fallback": [a.value_eV, a.sigma_independent_eV],
                            }
                        )
    for key, e in alt.items():
        plain = key
        ref = estimates.get(key)
        if ref is None:
            for k, v in estimates.items():
                if v.key == key:
                    ref, plain = v, k
                    break
        if ref is None:
            continue
        if _estimate_differs(ref, e):
            changed.append(
                {
                    "key": plain,
                    "registered": [ref.value_eV, ref.sigma_independent_eV],
                    "fallback": [e.value_eV, e.sigma_independent_eV],
                }
            )
    return {
        "registered_reference": "Tier 2 against Tier 1 (manual C3 and C4)",
        "fallback_reference": "Tier 2 against Tier 1, else Tier 3 when Tier-1 pairs are fewer than the minimum",
        "fallback_discrepancy": fallback,
        "estimates_changed": changed,
        "results_identical": not changed,
        "used_in_decisions": False,
    }


def run_kinetics(
    out_dir: Path | str = paths.results(),
    settings: RunSettings | None = None,
    prior: PriorSettings | None = None,
    roots: Sequence[str | Path] = BARRIER_ROOTS,
    pairing: str = PAIRING_REGISTERED,
) -> dict[str, Any]:
    """Execute the forward model over the standard networks and write the outputs; ``pairing``
    is the pairing rule of the class offsets and the measured discrepancy (manual C4), and
    ``settings.channel_limit_A`` the channel radius of the validity test of path maxima."""
    settings = settings or RunSettings()
    with channel_limit(settings.channel_limit_A):
        return _run_kinetics(out_dir, settings, prior, roots, pairing)


def _run_kinetics(
    out_dir: Path | str,
    settings: RunSettings,
    prior: PriorSettings | None,
    roots: Sequence[str | Path],
    pairing: str,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    zpe_info: dict[str, Any] = {"source": "given"}
    if prior is None:
        prior, zpe_info = zero_point_prior()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    physi = physisorption_sites()
    networks = standard_networks(settings, physi)
    queue = tier1_barrier_queue()
    estimates, records = build_estimates(
        networks, roots, physisorption=physi, tier1_queue=queue, pairing=pairing
    )
    rng = np.random.default_rng(settings.seed)
    n = settings.n_samples
    tier_offsets = {tier: rng.normal(0.0, sd, n) for tier, sd in prior.tier_systematics.items()}
    tier_offsets.update(class_shared_draws(estimates.values(), settings.seed, n))
    calibration = barrier_calibration(records, barrier_requests(networks).values(), pairing)
    validation = tier3_validation(records, barrier_requests(networks).values(), pairing)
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
    tubes_sat = sat.tube_saturation(roots, queue, calibration=calibration)
    for ts in tubes_sat.values():
        for est in (ts.estimates, ts.reported_estimates):
            for k, v in class_shared_draws((est or {}).values(), settings.seed, n).items():
                tier_offsets.setdefault(k, v)
    tube_regimes = tube_saturated_regimes(tubes_sat, tier_offsets, prior, settings)
    limit_check = large_diameter_limit(records, tubes_sat, settings)
    draws = pd.concat(draw_rows, ignore_index=True) if draw_rows else pd.DataFrame()
    discrepancy = tier_discrepancy(records, rule=pairing)
    offsets_located = located_class_offsets(records, estimates)
    shared_discrepancy = discrepancy_type_sensitivity(
        networks,
        estimates,
        tier_offsets,
        prior,
        settings,
        results,
        draws,
        tubes_sat,
        discrepancy,
    )
    if shared_discrepancy is not None:
        sensitivity[DISCREPANCY_SENSITIVITY_STREAM] = shared_discrepancy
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
    aside = path_maxima_set_aside(roots)
    report = {
        "package_version": __version__,
        "settings": {**asdict(settings), "prior": asdict(prior), "roots": [str(r) for r in roots]},
        "zero_point_shift": zpe_info,
        "provisional_inputs": provisional_inputs(zpe_info, estimates, tubes_sat, queue, aside),
        "tier1": {
            "records_present": tier1_present,
            "queue": sorted(queue),
            "pending_pathways": sorted({e.key for e in estimates.values() if e.tier1_pending}),
        },
        "barriers": {k: e.as_dict() for k, e in estimates.items()},
        "n_barrier_records": len(records),
        "path_maxima_set_aside": aside,
        "omitted_steps": omitted,
        "networks": results,
        "coverage_regimes": coverage_regimes,
        "tube_saturation": tube_regimes,
        "paired_tier_spread_T2_T3": sat.paired_tier_spread(records),
        "tier_discrepancy": discrepancy,
        "barrier_calibration": calibration,
        "tier3_admission": {
            "tiers": list(VALIDATED_TIERS),
            "min_pairs": TIER3_VALIDATION_MIN_PAIRS,
            "level": TIER3_VALIDATION_LEVEL,
            "min_coverage": TIER3_VALIDATION_MIN_COVERAGE,
            "max_coverage": TIER3_VALIDATION_MAX_COVERAGE,
            "fewest_passing_pairs": TIER3_VALIDATION_FEWEST_PASSING_PAIRS,
            "classes": validation,
            "withheld": tier3_withheld(records, barrier_requests(networks).values(), validation),
            "entering": sorted(k for k, e in estimates.items() if e.tier in VALIDATED_TIERS),
        },
        "pairing_rule": pairing,
        "pairing_sensitivity": pairing_sensitivity(networks, roots, pairing),
        "discrepancy_reference_sensitivity": discrepancy_reference_sensitivity(
            networks, records, estimates, queue, pairing, roots, tubes_sat, calibration
        ),
        "channel_radius": settings.channel_limit_A,
        "channel_radius_verdicts": channel_radius_verdicts(roots),
        "detachment_test": detachment_test(roots),
        "class_offset_located_only": offsets_located,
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


def provisional_inputs(
    zpe_info: Mapping[str, Any],
    estimates: Mapping[str, BarrierEstimate],
    tubes_sat: Mapping[str, Any],
    tier1_queue: Iterable[str] | None = None,
    set_aside: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """The inputs whose pending state marks the kinetics statements provisional (manual C4):
    the zero-point corrections of the barriers, the designated Tier-1 pathways whose registered
    value awaits its saddle search (``tier1_saddles_pending``: no Tier-1 record, or a Tier-1 path
    maximum on which the search has not run; manual C2, barrier value of the registered
    decisions), the tubes whose saturated regime rests on the sheet proxy, and the barriers whose
    value comes from a run in the verification-tier configuration or whose class offset rests on a
    pair with such a member (manual Section 16: such a value cannot settle a full-tier decision),
    the tube saturation pathways included. A designated pathway whose Tier-1 search found no
    verified saddle and whose Tier-1 path maxima fail the validity test (``set_aside``, from
    ``path_maxima_set_aside``) is settled at Tier 1 without a value there. Without a
    queue the pathways flagged ``tier1_pending`` (no Tier-1 record) are listed."""
    proxy = sorted(k for k, v in tubes_sat.items() if not getattr(v, "is_own", True))
    if tier1_queue is None:
        pending = sorted({e.key for e in estimates.values() if e.tier1_pending})
    else:
        pending = tier1_saddles_pending(
            estimates, tier1_queue, tier1_settled_without_value(set_aside)
        )
    verify_cfg = {e.key for e in estimates.values() if VERIFICATION_CONFIGURATION_FLAG in e.flags}
    for name, ts in tubes_sat.items():
        if getattr(ts, "is_own", False):
            for key, e in (getattr(ts, "estimates", None) or {}).items():
                if VERIFICATION_CONFIGURATION_FLAG in getattr(e, "flags", ()):
                    verify_cfg.add(f"{name}:{key}")
    out = {
        "zero_point_barriers": zpe_info.get("status", "pending"),
        "tier1_verified_saddles_pending": pending,
        "tubes_on_sheet_proxy": proxy,
        "barriers_from_verification_configuration": sorted(verify_cfg),
    }
    out["provisional"] = bool(
        out["zero_point_barriers"] != "applied" or pending or proxy or verify_cfg
    )
    return out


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
    "TypeSharedDiscrepancy",
    "build_estimates",
    "discrepancy_reference_sensitivity",
    "discrepancy_type_sensitivity",
    "class_shared_draws",
    "located_class_offsets",
    "shared_offsets",
    "median_ramp",
    "physisorption_sites",
    "propagate_network",
    "run_kinetics",
    "standard_networks",
    "usable_network",
]

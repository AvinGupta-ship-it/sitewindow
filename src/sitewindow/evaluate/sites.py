"""Discrete landscapes for the capacity evaluation (manual C7): the chemisorption classes of the
calibrated landscape with their release kinetics, and the physisorption classes with their
pair-potential site energies.

Chemisorption (atomic channel). For every class the monomer binding energy of each site
(``E_bind_H_atom``, one hydrogen) on the Tier-1 scale of the C3 calibration gives the site
energy per hydrogen relative to one half H2 through the Tier-1 offset
``HALF_H2_OFFSET_EV`` (the difference of the two references in the Tier-1 anchor records,
2.260 eV with PBE-D3(BJ)), plus the class-level zero-point correction of the binding energy
from the C-H stretch of the Tier-1 anchors (manual C2, registered; the pooled correction for a
class without an anchor, none while the stretches are pending, which marks the class's
statements preliminary); the posterior of the calibrated mean (its standard deviation
includes the between-class variance of the transfer) is propagated by sampling. Sites carry the
multiplicity and the lattice mass change of the catalogue, so that a class at defect density
x_c holds x_c g_s sites per carbon; sheet classes run from zero to the amorphization bound,
and the whole-material classes (the basal plane, the tube series by diameter) hold one site per
carbon. Release kinetics come from the forward model of C4: the network of the class
(``kinetics.pathways``) with the barrier estimates of ``kinetics.barrier_sources``, so that a
class whose pathway has a Tier-2 value carries the tier systematic and the saddle flag, and a
class without any computed pathway draws its release barrier from the range of the located
recombination barriers of the sheet and tube pathways (flag ``barrier_prior_no_pathway``) and
is reported as undetermined on the kinetic side.

Physisorption (molecular channel). The strongest H2 site of each physisorption geometry for
each pair-potential parameter set (the two literature sets and the B3-calibrated set, the model
set of the manual) at the Feynman-Hibbs temperatures 77, 233 and 298 K; the site energy at a
window temperature is interpolated between them. Site densities: one site per carbon face for
the basal plane (the monolayer density of the bound), the pore and tube geometries as
whole-surface alternatives, and the defect- and group-adjacent sites at the class's defect
density times the adjacent multiplicity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sitewindow import paths
from sitewindow.constants import EV_TO_KJ_PER_MOL
from sitewindow.kinetics.pathways import (
    Network,
    basal_network,
    tube_network,
    vacancy_network,
)
from sitewindow.kinetics.saturation import TubeSaturation, tube_saturation
from sitewindow.landscape.classes import catalogue

HALF_H2_OFFSET_EV = 2.2602
LANDSCAPE_CALIBRATED = paths.results() / "landscape_calibrated.parquet"
PHYSISORPTION_TABLE = paths.results() / f"physisorption_{paths.result_tier()}.parquet"
KINETICS_REPORT = paths.results() / "kinetics_report.json"
TIER1_ANCHOR_ZPE = paths.processed() / "tier1" / "zpe_anchors.json"
CHEMISORPTION_CLASSES: tuple[str, ...] = (
    "basal",
    "monovacancy",
    "divacancy_585",
    "divacancy_555777",
    "stone_wales",
    "edge_zigzag",
    "edge_armchair",
    "cnt_armchair",
    "cnt_zigzag",
    "epoxide",
    "hydroxyl",
    "carbonyl_pair",
    "carboxyl",
    "mixed_vacancy_cnt",
    "mixed_sw_cnt",
)
WHOLE_MATERIAL_CLASSES: tuple[str, ...] = ("basal", "cnt_armchair", "cnt_zigzag")
CURVED_OR_VACANCY_CLASSES: tuple[str, ...] = (
    "cnt_armchair",
    "cnt_zigzag",
    "monovacancy",
    "divacancy_585",
    "divacancy_555777",
    "mixed_vacancy_cnt",
    "mixed_sw_cnt",
)
PHYSISORPTION_SETS: tuple[str, ...] = (
    "LJ:steele_buch",
    "LJ:steele_darkrim_levesque",
    "LJ:steele_buch_b3",
)
BARRIER_PRIOR_RANGE_EV = (1.3, 2.6)
"""Range of the located recombination barriers of the sheet dimers and tube exteriors at Tier 2,
the uniform prior of a class without a computed pathway."""


@dataclass(frozen=True)
class SiteEnergy:
    site_id: str
    eps_mean_eV: float
    eps_sd_eV: float
    multiplicity: int
    calibration_status: str
    supercell: str = ""


@dataclass
class ClassLandscape:
    name: str
    label: str
    sites: list[SiteEnergy]
    delta_mass_per_defect_amu: float
    whole_material: bool
    diameter_nm: float | None = None
    network: Network | None = None
    barrier_flags: tuple[str, ...] = ()
    pending_tier1: bool = False
    anchor_status: str = ""
    barrier_prior: tuple[float, float] | None = None
    saturation: TubeSaturation | None = None
    """Tubes: whether the saturated regime uses the tube's own pathways or the sheet proxy."""
    zero_point_binding_eV: float = 0.0
    """Class-level zero-point correction added to the site energies (per H against 1/2 H2)."""
    zero_point_status: str = ""
    """``applied`` or ``pending`` for the binding energies."""
    barrier_zero_point_status: str = ""
    """``applied`` or ``pending`` for the release barriers (the kinetics report)."""

    @property
    def on_sheet_proxy(self) -> bool:
        """A tube whose saturated regime is the sheet's, not its own."""
        return self.saturation is not None and not self.saturation.is_own

    @property
    def saturation_source(self) -> str:
        return "not_applicable" if self.saturation is None else self.saturation.source

    @property
    def sites_per_defect(self) -> float:
        return float(sum(s.multiplicity for s in self.sites))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "whole_material": self.whole_material,
            "diameter_nm": self.diameter_nm,
            "delta_mass_per_defect_amu": self.delta_mass_per_defect_amu,
            "sites": [s.__dict__ for s in self.sites],
            "network": None if self.network is None else self.network.name,
            "barrier_flags": list(self.barrier_flags),
            "pending_tier1": self.pending_tier1,
            "anchor_status": self.anchor_status,
            "barrier_prior_eV": self.barrier_prior,
            "saturation_source": self.saturation_source,
            "saturation_tier": None if self.saturation is None else self.saturation.tier,
            "saturation_detail": None if self.saturation is None else self.saturation.detail,
            "zero_point_binding_eV": self.zero_point_binding_eV,
            "zero_point_status": self.zero_point_status,
            "barrier_zero_point_status": self.barrier_zero_point_status,
        }


def _tube_diameter(supercell: str, curvature: float) -> float | None:
    return (
        None
        if curvature is None or not np.isfinite(curvature) or curvature <= 0
        else float(1.0 / curvature)
    )


def anchor_zero_point(path: Path | str = TIER1_ANCHOR_ZPE) -> dict[str, Any]:
    """The class-level zero-point corrections of the binding energies per H against one half H2
    from the C-H stretch of the Tier-1 anchors (manual C2, registered): the class means and the
    pooled mean, with ``status`` ``applied``, or ``pending`` (no correction) before the
    stretches are computed."""
    path = Path(path)
    doc = json.loads(path.read_text()) if path.exists() else {}
    pooled = (doc.get("pooled") or {}).get("mean_eV")
    if pooled is None:
        return {"status": "pending", "classes": {}, "pooled_eV": None, "source": None}
    return {
        "status": "applied",
        "classes": {c: float(v["mean_eV"]) for c, v in (doc.get("classes") or {}).items()},
        "pooled_eV": float(pooled),
        "source": str(path),
    }


def barrier_zero_point_status(kinetics_report: dict[str, Any]) -> str:
    """``applied`` when the kinetics carried the Tier-1 class-level corrections of the barriers,
    else ``pending`` (H barriers uncorrected, D barriers on the DERIVATIONS 4.8 baseline)."""
    z = kinetics_report.get("zero_point_shift") or {}
    return "applied" if z.get("status") == "applied" else "pending"


def chemisorption_landscapes(
    calibrated: Path | str = LANDSCAPE_CALIBRATED,
    kinetics_report: Path | str = KINETICS_REPORT,
    tubes: dict[str, TubeSaturation] | None = None,
    zero_point: dict[str, Any] | None = None,
) -> dict[str, ClassLandscape]:
    """One landscape per sheet class, and one per tube diameter for the two tube classes."""
    zero_point = anchor_zero_point() if zero_point is None else zero_point
    t = pd.read_parquet(calibrated)
    t = t[(t["quantity"] == "E_bind_H_atom") & (t["n_H"] == 1) & (t["tier"] == "T2")]
    cat = catalogue()
    kin = json.loads(Path(kinetics_report).read_text()) if Path(kinetics_report).exists() else {}
    barriers = kin.get("barriers", {})
    nets = kin.get("networks", {})
    tubes = tube_saturation() if tubes is None else tubes
    out: dict[str, ClassLandscape] = {}
    for cls in CHEMISORPTION_CLASSES:
        rows = t[t["site_class"] == cls]
        if rows.empty:
            continue
        d = cat[cls]
        mult = {s.site_id: s.multiplicity for s in d.site_class("full").sites}
        groups = (
            [(None, rows)]
            if cls not in ("cnt_armchair", "cnt_zigzag")
            else list(rows.groupby("supercell"))
        )
        zp = float(zero_point["classes"].get(cls, zero_point["pooled_eV"] or 0.0))
        for sup, g in groups:
            sites = []
            for _, r in g.iterrows():
                eps = float(r["calibrated_mean_T1_eV"]) + HALF_H2_OFFSET_EV + zp
                sites.append(
                    SiteEnergy(
                        str(r["site_id"]),
                        eps,
                        float(r["calibrated_sd_T1_eV"]),
                        int(mult.get(str(r["site_id"]), 1)),
                        str(r["calibration_status"]),
                        str(r["supercell"]),
                    )
                )
            diameter = (
                _tube_diameter(str(sup), float(g["curvature_inv_nm"].iloc[0]))
                if sup is not None
                else None
            )
            name = cls if diameter is None else f"{cls}_d{diameter:.2f}"
            label = cls if diameter is None else f"{cls} d = {diameter:.2f} nm"
            whole = cls in WHOLE_MATERIAL_CLASSES
            network, flags, pending, prior = _release_network(cls, diameter, barriers, nets)
            saturation = tubes.get(name) if diameter is not None else None
            if saturation is not None:
                extra = set(saturation.flags)
                if not saturation.is_own and "basal/cluster_para_recomb" not in barriers:
                    extra.add("cluster_edge_barrier_bracket")
                flags = tuple(sorted(set(flags) | extra))
            out[name] = ClassLandscape(
                name=name,
                label=label,
                sites=sites,
                delta_mass_per_defect_amu=float(d.delta_mass_per_defect_amu),
                whole_material=whole,
                diameter_nm=diameter,
                network=network,
                barrier_flags=flags,
                pending_tier1=pending,
                anchor_status=str(g["calibration_status"].iloc[0]),
                barrier_prior=prior,
                saturation=saturation,
                zero_point_binding_eV=zp,
                zero_point_status=str(zero_point["status"]),
                barrier_zero_point_status=barrier_zero_point_status(kin),
            )
    return out


def _release_network(
    cls: str, diameter: float | None, barriers: dict[str, Any], nets: dict[str, Any]
) -> tuple[Network | None, tuple[str, ...], bool, tuple[float, float] | None]:
    """The C4 network whose barriers describe the class's release, or a barrier prior."""
    if cls == "basal":
        net = basal_network()
        keys = [k for k in barriers if k.startswith("basal/") and "graphane" not in k]
        flags = sorted(
            {f for k in keys for f in barriers[k]["flags"]}
            | {"saturation_pathways_graphane_pair_and_cluster_edge"}
            | (
                {"cluster_edge_barrier_bracket"}
                if "basal/cluster_para_recomb" not in barriers
                else set()
            )
        )
        return net, tuple(flags), any(barriers[k].get("tier1_pending") for k in keys), None
    if cls in ("cnt_armchair", "cnt_zigzag") and diameter is not None:
        # The computed exterior recombination barriers (0.68 and 1.36 nm) stand for the nearest
        # computed diameter; other diameters are flagged as interpolated by class.
        computed = {
            float(k.split("@d=")[1].replace("nm", "")): k
            for k in barriers
            if k.startswith("cnt_armchair/ortho_exterior_recomb@d=")
        }
        if computed:
            nearest = min(computed, key=lambda d0: abs(d0 - diameter))
            key = computed[nearest]
            flags = list(barriers[key]["flags"]) + (
                [f"barrier_of_d{nearest:.2f}nm_tube"] if abs(nearest - diameter) > 0.05 else []
            )
            if cls == "cnt_zigzag":
                flags.append("armchair_exterior_barrier_applied_to_zigzag")
            flags.append("saturation_pathways_graphane_pair_and_cluster_edge")
            return (
                tube_network(nearest),
                tuple(sorted(set(flags))),
                bool(barriers[key].get("tier1_pending")),
                None,
            )
        return None, ("barrier_prior_no_pathway",), False, BARRIER_PRIOR_RANGE_EV
    if cls in ("monovacancy", "mixed_vacancy_cnt"):
        key = "monovacancy/dangling_pair_recomb"
        if key in barriers:
            flags = list(barriers[key]["flags"]) + (
                ["sheet_vacancy_barrier_applied_to_tube_vacancy"]
                if cls == "mixed_vacancy_cnt"
                else []
            )
            return vacancy_network(), tuple(flags), bool(barriers[key].get("tier1_pending")), None
    return None, ("barrier_prior_no_pathway",), False, BARRIER_PRIOR_RANGE_EV


@dataclass(frozen=True)
class PhysisorptionSite:
    site_class: str
    site_id: str
    parameter_set: str
    eps_eV_by_T: dict[float, float]
    sigma_eV: float

    def eps_at(self, T: float) -> float:
        Ts = sorted(self.eps_eV_by_T)
        vals = [self.eps_eV_by_T[t] for t in Ts]
        return float(np.interp(T, Ts, vals))


def physisorption_sites(path: Path | str = PHYSISORPTION_TABLE) -> list[PhysisorptionSite]:
    t = pd.read_parquet(path)
    t = t[(t["quantity"] == "E_bind_H2") & t["temperature_K"].notna()]
    out = []
    for (cls, sid, eng), g in t.groupby(["site_class", "site_id", "engine"]):
        by_T = {float(r["temperature_K"]): float(r["value_eV"]) for _, r in g.iterrows()}
        out.append(
            PhysisorptionSite(str(cls), str(sid), str(eng), by_T, float(g["sigma_eV"].iloc[0]))
        )
    return out


def strongest_physisorption_by_class(
    sites: list[PhysisorptionSite], T: float = 298.15
) -> dict[str, dict[str, PhysisorptionSite]]:
    """For each class and parameter set, the site with the deepest well at temperature T."""
    out: dict[str, dict[str, PhysisorptionSite]] = {}
    for s in sites:
        cur = out.setdefault(s.site_class, {}).get(s.parameter_set)
        if cur is None or s.eps_at(T) < cur.eps_at(T):
            out[s.site_class][s.parameter_set] = s
    return out


def eps_kJ(eps_eV: float) -> float:
    return eps_eV * EV_TO_KJ_PER_MOL


__all__ = [
    "BARRIER_PRIOR_RANGE_EV",
    "CHEMISORPTION_CLASSES",
    "CURVED_OR_VACANCY_CLASSES",
    "ClassLandscape",
    "HALF_H2_OFFSET_EV",
    "TIER1_ANCHOR_ZPE",
    "anchor_zero_point",
    "barrier_zero_point_status",
    "PHYSISORPTION_SETS",
    "PhysisorptionSite",
    "SiteEnergy",
    "WHOLE_MATERIAL_CLASSES",
    "chemisorption_landscapes",
    "eps_kJ",
    "physisorption_sites",
    "strongest_physisorption_by_class",
]

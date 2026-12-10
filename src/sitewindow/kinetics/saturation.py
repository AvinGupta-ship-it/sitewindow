"""Saturated-regime pathways of the tube classes (manual C4, coverage-dependent pathways).

A tube class releases at saturation through its own chair-hydrogenated pair and its own
cluster-edge pairs once those three pathways have been computed on that tube; until then it
carries the sheet's saturation pathways as a proxy, which is not evidence about curvature. This
module decides, tube by tube, which of the two holds, from the barrier tables and the exclusion
lists present:

- ``own``: Tier 1 or Tier 2 holds a record of the pair pathway and of at least one cluster-edge
  pathway, and the third pathway has a record or a logged exclusion at that tier. All pathways of
  a tube come from that one tier (the most preferred tier that is complete), so that the release
  of a tube never mixes the energies of two tiers.
- ``sheet_proxy``: no deciding tier is complete on the tube.

Tube evidence rule (manual C4, revision after the (18,18) Tier-3 release was seen): Tier 3 and
Tier 2 differ by about 1 eV root mean square over the pathways both computed, so a Tier-3 tube
set does not replace the proxy. A tube complete at Tier 3 only stays on the proxy; its Tier-3 set
is kept as ``reported_estimates`` and its release is reported beside the decision, never used in
it, so it is computed without the per-class validation that admits Tier-3 values into the
estimates (``barrier_sources``, admission of Tier-3 values). Every barrier is calibrated onto the
Tier-1 scale as the other barriers are: a tube class
without a Tier-1 pair takes the pooled offset of its tier (``barrier_sources``, classes without a
Tier-1 pair), from the calibration of every record, which the caller passes.

Every figure, table and statement about a tube at or near saturation reads this status.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from sitewindow.kinetics.barrier_sources import (
    BARRIER_ROOTS,
    TIER_PREFERENCE,
    BarrierEstimate,
    BarrierRecord,
    BarrierRequest,
    barrier_calibration,
    estimate_barriers,
    load_barrier_records,
    path_maxima_set_aside,
    tier_discrepancy,
)

log = logging.getLogger(__name__)

PAIR = "graphane_pair_recomb"
CLUSTER = ("cluster_para_recomb", "cluster_ortho_recomb")
PATHWAYS = (PAIR, *CLUSTER)
OWN = "own"
SHEET_PROXY = "sheet_proxy"
PROXY_FLAG = "sheet_saturation_pathways_applied_to_tube"
REPORTED_FLAG = "tier3_tube_pathways_reported_not_deciding"
TUBE_CLASSES = ("cnt_armchair", "cnt_zigzag")
DECIDING_TIERS = ("T1", "T2")


@dataclass(frozen=True)
class TubeSaturation:
    """The saturated-regime pathways one tube class uses."""

    site_class: str
    diameter_nm: float
    source: str
    tier: str | None = None
    estimates: dict[str, BarrierEstimate] = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)
    detail: str = ""
    reported_tier: str | None = None
    """Tier of a complete set that the evidence rule does not let decide (Tier 3)."""
    reported_estimates: dict[str, BarrierEstimate] = field(default_factory=dict)
    reported_excluded: dict[str, str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.site_class}_d{self.diameter_nm:.2f}"

    @property
    def is_own(self) -> bool:
        return self.source == OWN

    @property
    def flags(self) -> tuple[str, ...]:
        if not self.is_own:
            return (PROXY_FLAG, REPORTED_FLAG) if self.reported_tier else (PROXY_FLAG,)
        out = {f"own_saturation_pathways_{(self.tier or '').lower()}", "disc_domain_on_tube"}
        for e in self.estimates.values():
            out.update(e.flags)
        if self.excluded:
            out.add("saturation_channel_excluded")
        return tuple(sorted(out))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "site_class": self.site_class,
            "diameter_nm": self.diameter_nm,
            "source": self.source,
            "tier": self.tier,
            "detail": self.detail,
            "barriers": {k: e.as_dict() for k, e in self.estimates.items()},
            "excluded": dict(self.excluded),
            "flags": list(self.flags),
            "reported_tier": self.reported_tier,
            "reported_barriers": {k: e.as_dict() for k, e in self.reported_estimates.items()},
            "reported_excluded": dict(self.reported_excluded),
        }


def tube_classes() -> list[tuple[str, float]]:
    """Every tube of the full-tier catalogue as (site class, diameter in nm)."""
    from sitewindow.atomistic.structures.builders import chirality_for_diameter, tube_diameter_nm
    from sitewindow.landscape.classes import catalogue

    cat = catalogue()
    out = []
    for cls, chirality in zip(TUBE_CLASSES, ("armchair", "zigzag")):
        for d in cat[cls].recipe("full")["diameters_nm"]:
            out.append((cls, float(tube_diameter_nm(*chirality_for_diameter(float(d), chirality)))))
    return out


def load_exclusions(roots: Sequence[str | Path] = BARRIER_ROOTS) -> dict[tuple[str, str], str]:
    """(tier, pathway key) -> reason of every logged barrier exclusion, the tier read from the
    manifest beside the exclusion list."""
    out: dict[tuple[str, str], str] = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for p in sorted(root.rglob("barriers_*_excluded.csv")):
            stem = p.name.replace("barriers_", "").replace("_excluded.csv", "")
            manifest = p.with_name(f"barriers_manifest_{stem}.json")
            try:
                tier = json.loads(manifest.read_text())["calculator"]["tier"]
                frame = pd.read_csv(p, comment="#")
            except (OSError, KeyError, ValueError):
                continue
            if "key" not in frame:
                continue
            for _, r in frame.iterrows():
                out[(str(tier), str(r["key"]))] = str(r.get("reason", ""))
    return out


def _tube_of(substrate: str) -> float | None:
    """Diameter (nm) of a substrate named ``swcnt_<n>_<m>_x<length>``, or None."""
    from sitewindow.atomistic.structures.builders import tube_diameter_nm

    parts = substrate.split("_")
    if len(parts) < 3 or parts[0] != "swcnt":
        return None
    try:
        return float(tube_diameter_nm(int(parts[1]), int(parts[2])))
    except ValueError:
        return None


def resolve(
    site_class: str,
    diameter_nm: float,
    records: Sequence[BarrierRecord],
    exclusions: dict[tuple[str, str], str],
    tier1_queue: set[str] | None = None,
    discrepancy: dict[str, dict[str, Any]] | None = None,
    deciding_tiers: Sequence[str] = DECIDING_TIERS,
    calibration: Mapping[str, Mapping[str, Any]] | None = None,
) -> TubeSaturation:
    """The saturation pathways of one tube (module docstring)."""
    mine = [
        r
        for r in records
        if r.site_class == site_class
        and r.name in PATHWAYS
        and (d := _tube_of(r.substrate)) is not None
        and abs(d - diameter_nm) < 0.02
    ]
    skipped: dict[str, dict[str, str]] = {}
    for (tier, key), reason in exclusions.items():
        parts = key.split("/")
        if len(parts) != 3 or parts[0] != site_class or parts[2] not in PATHWAYS:
            continue
        d = _tube_of(parts[1])
        if d is not None and abs(d - diameter_nm) < 0.02:
            skipped.setdefault(tier, {})[parts[2]] = reason
    partial = []
    for r in mine:
        if r.product_reached is False:
            skipped.setdefault(r.tier, {}).setdefault(
                r.name, "the path does not end in the product of the pathway"
            )
    mine = [r for r in mine if r.product_reached is not False]
    reported: tuple[str, dict[str, BarrierEstimate], dict[str, str]] | None = None
    for tier in TIER_PREFERENCE:
        have = {r.name for r in mine if r.tier == tier}
        lost = {k: v for k, v in skipped.get(tier, {}).items() if k not in have}
        if not have and not lost:
            continue
        if PAIR in have and any(c in have for c in CLUSTER) and have | set(lost) >= set(PATHWAYS):
            est = estimate_barriers(
                [r for r in mine if r.tier == tier],
                [BarrierRequest(site_class, n) for n in sorted(have)],
                tier1_queue,
                discrepancy=discrepancy,
                calibration=calibration,
                # a set that does not decide is reported only (module docstring)
                admit_unvalidated_tier3=tier not in deciding_tiers,
            )
            named = {k.split("/", 1)[1]: e for k, e in est.items()}
            if tier in deciding_tiers:
                return TubeSaturation(
                    site_class,
                    diameter_nm,
                    OWN,
                    tier,
                    named,
                    lost,
                    f"every pathway at {tier}" + (f"; excluded: {sorted(lost)}" if lost else ""),
                )
            if reported is None:
                reported = (tier, named, lost)
            partial.append(
                f"{tier}: complete (reported; a {tier} tube set does not replace the proxy)"
                + (f", excluded {sorted(lost)}" if lost else "")
            )
            continue
        done = sorted(have)
        partial.append(f"{tier}: computed {done or 'none'}, excluded {sorted(lost) or 'none'}")
    return TubeSaturation(
        site_class,
        diameter_nm,
        SHEET_PROXY,
        detail="; ".join(partial) or "no pathway computed",
        reported_tier=None if reported is None else reported[0],
        reported_estimates={} if reported is None else reported[1],
        reported_excluded={} if reported is None else reported[2],
    )


def tube_saturation(
    roots: Sequence[str | Path] = BARRIER_ROOTS,
    tier1_queue: set[str] | None = None,
    calibration: Mapping[str, Mapping[str, Any]] | None = None,
    reference: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, TubeSaturation]:
    """Saturation pathways of every catalogue tube, by class name; ``calibration``
    (``barrier_sources.barrier_calibration``) calibrates their barriers, by default from every
    pathway computed at Tier 1 and at the calibrated tier under the registered pairing rule;
    ``reference`` replaces the registered reference tiers of the measured discrepancy
    (sensitivity analysis, manual C4)."""
    records = load_barrier_records(roots)
    exclusions = load_exclusions(roots)
    # a path maximum set aside by the validity test is an excluded pathway of its tier
    for a in path_maxima_set_aside(roots):
        exclusions.setdefault((str(a["tier"]), str(a["pathway"])), str(a["reason"]))
    discrepancy = (
        tier_discrepancy(records)
        if reference is None
        else tier_discrepancy(records, reference=reference)
    )
    if calibration is None:
        requests = {
            BarrierRequest(r.site_class, r.name, r.diameter_nm).key: BarrierRequest(
                r.site_class, r.name, r.diameter_nm
            )
            for r in records
            if r.tier == "T1"
        }
        calibration = barrier_calibration(records, requests.values())
    out = {}
    for cls, d in tube_classes():
        ts = resolve(cls, d, records, exclusions, tier1_queue, discrepancy, calibration=calibration)
        out[ts.name] = ts
    return out


def paired_tier_spread(
    records: Sequence[BarrierRecord], a: str = "T2", b: str = "T3"
) -> dict[str, Any]:
    """Differences of the barriers two tiers give for the same pathway in the same substrate, over
    the pairs whose saddle both tiers located: the empirical size of the tier systematic, reported
    beside the registered one (manual C4) as a sensitivity."""
    best: dict[tuple[str, str], BarrierRecord] = {}
    for r in records:
        if r.saddle_located and r.tier in (a, b):
            best.setdefault((r.pathway, r.tier), r)
    diffs = {
        path: best[(path, a)].value_eV - best[(path, b)].value_eV
        for (path, tier) in best
        if tier == a and (path, b) in best
    }
    n = len(diffs)
    rms = math.sqrt(sum(v * v for v in diffs.values()) / n) if n else float("nan")
    return {"tiers": [a, b], "n_pairs": n, "rms_eV": rms, "differences_eV": diffs}


__all__ = [
    "CLUSTER",
    "DECIDING_TIERS",
    "REPORTED_FLAG",
    "OWN",
    "PAIR",
    "PATHWAYS",
    "PROXY_FLAG",
    "SHEET_PROXY",
    "TUBE_CLASSES",
    "TubeSaturation",
    "load_exclusions",
    "paired_tier_spread",
    "resolve",
    "tube_classes",
    "tube_saturation",
]

"""Saturated-regime pathways of the tube classes (manual C4, coverage-dependent pathways).

A tube class releases at saturation through its own chair-hydrogenated pair and its own
cluster-edge pairs once those three pathways have been computed on that tube; until then it
carries the sheet's saturation pathways as a proxy, which is not evidence about curvature. This
module decides, tube by tube, which of the two holds, from the barrier tables and the exclusion
lists present:

- ``own``: one tier holds a record of the pair pathway and of at least one cluster-edge pathway,
  and the third pathway has a record or a logged exclusion at that tier. All pathways of a tube
  come from that one tier (the most preferred tier that is complete), so that the release of a
  tube never mixes the energies of two tiers.
- ``sheet_proxy``: no tier is complete on the tube.

Every figure, table and statement about a tube at or near saturation reads this status.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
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
    estimate_barriers,
    load_barrier_records,
)

log = logging.getLogger(__name__)

PAIR = "graphane_pair_recomb"
CLUSTER = ("cluster_para_recomb", "cluster_ortho_recomb")
PATHWAYS = (PAIR, *CLUSTER)
OWN = "own"
SHEET_PROXY = "sheet_proxy"
PROXY_FLAG = "sheet_saturation_pathways_applied_to_tube"
TUBE_CLASSES = ("cnt_armchair", "cnt_zigzag")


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

    @property
    def name(self) -> str:
        return f"{self.site_class}_d{self.diameter_nm:.2f}"

    @property
    def is_own(self) -> bool:
        return self.source == OWN

    @property
    def flags(self) -> tuple[str, ...]:
        if not self.is_own:
            return (PROXY_FLAG,)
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
            )
            return TubeSaturation(
                site_class,
                diameter_nm,
                OWN,
                tier,
                {k.split("/", 1)[1]: e for k, e in est.items()},
                lost,
                f"every pathway at {tier}" + (f"; excluded: {sorted(lost)}" if lost else ""),
            )
        done = sorted(have)
        partial.append(f"{tier}: computed {done or 'none'}, excluded {sorted(lost) or 'none'}")
    return TubeSaturation(
        site_class, diameter_nm, SHEET_PROXY, detail="; ".join(partial) or "no pathway computed"
    )


def tube_saturation(
    roots: Sequence[str | Path] = BARRIER_ROOTS, tier1_queue: set[str] | None = None
) -> dict[str, TubeSaturation]:
    """Saturation pathways of every catalogue tube, by class name."""
    records = load_barrier_records(roots)
    exclusions = load_exclusions(roots)
    out = {}
    for cls, d in tube_classes():
        ts = resolve(cls, d, records, exclusions, tier1_queue)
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

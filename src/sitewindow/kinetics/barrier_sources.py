"""Barrier records for the forward desorption model (manual C4): which computed barrier enters
each pathway, its tier and saddle status, its uncertainty model and the Tier-1 calibration hook.

Every barrier table written by the barrier workflow (``barriers_<tier>.parquet`` under the
processed data directories, with the profile file beside it) is read; each record is a pathway
at a tier with its primary method, the saddle status (``converged``: a located saddle, otherwise
the maximum of a path that stopped early or ended in the wrong product), the numerical sigma
and, from the profile, the reaction energy of the pathway (final minus initial state), which
gives the reverse barrier of a transformation step by detailed balance.

Barrier value (manual C2, barrier value of the registered decisions). The barrier of a pathway
at a tier is the energy of its verified first-order saddle wherever the saddle search finds one;
the path maximum enters, flagged, only where the search ran and found none (the registered
fallback, "NEB non-convergence -> constrained-relaxation barrier with flagged method"), and a
path maximum on which the search has not yet run is a provisional value (``tier1_saddles_pending``
for the designated Tier-1 pathways). The saddle searches write to ``processed/saddles``, which is
one of the barrier roots, so a verified saddle enters the estimates as soon as its table lands.

Selection (``estimate_barriers``). A pathway is requested by site class and name, and by
diameter for tube pathways. Tiers are preferred in the order T1 (the plane-wave refinement of
the Tier-1 saddle or scan where present, else the Tier-1 value itself), T2, T3: Tier 2 is the
calibration input of the landscape and Tier 3 is used only after validation (manual C2). A
located saddle is preferred to a path maximum within a tier, the verified saddle of the saddle
search first. A refined record carries the product status of the path whose structures it
refines. A path known to end in another product than the
pathway's own (``product_reached`` false in the profile) is the maximum of a different reaction: it
ranks behind every record of the pathway that reaches the product, whatever the tier, and is
flagged ``product_not_reached`` where nothing else exists. When a class holds Tier-1 records for some of its
pathways, the Tier-2 values of its other pathways are shifted by the mean Tier-1 minus Tier-2
difference over the paired pathways of that class (the class-offset calibration of C3 applied
to barriers), with the residual spread of the pairs carried as an extra uncertainty; a pathway
with its own Tier-1 record takes that value. Until the Tier-1 barrier scans land every barrier
is an uncalibrated Tier-2 (or Tier-3) value and is flagged so, and the pathways queued as
Tier-1 barrier anchors are flagged ``tier1_pending``.

Uncertainty model. Each barrier estimate carries an independent numerical sigma (the table's
value, 0.05 eV; inflated to ``UNLOCATED_SIGMA_EV`` when the saddle was not located, since a
path maximum bounds the barrier in neither direction) and shares with every other barrier of
its tier a systematic offset of standard deviation ``TIER_SYSTEMATIC_EV`` (0.2 eV for the
uncalibrated tiers, the barrier uncertainty the manual states for H2; 0.1 eV for Tier 1). The
shared offset cancels in orderings and differences between pathways of one tier and enters
absolute release temperatures in full.

Pairing rule (manual C4). The pairs of two tiers are the pathways computed at both tiers, each
with its best-ranked record of each tier, path maxima included (``PAIRING_REGISTERED``): the rule
recorded with the class offset before any Tier-1 barrier existed, which governs the class offset
and the measured discrepancy alike. The narrower rule that admits a pair only when both tiers
located its saddle on a path to the pathway's product (``PAIRING_LOCATED``) was introduced with
the discrepancy after the Tier-3 release of the (18,18) tube was seen, and the withdrawal of the
located status of a pathway whose saddle search found no verified saddle
(``apply_saddle_verdicts``) after that; both are reported as a sensitivity analysis and change
no registered decision.

Measured inter-tier discrepancy (decision recorded in manual C4, added after the Tier-3 release
of the (18,18) tube was seen). Beyond the registered tier systematic, every estimate of tier T2
or T3 carries an independent term for the disagreement measured between its tier and the next
higher tier (``tier_discrepancy``): the root mean square of the paired differences under the
pairing rule (Tier 3 against Tier 2; Tier 2 against Tier 1, and against Tier 3 while fewer than
``DISCREPANCY_MIN_PAIRS`` Tier-1 pairs exist, that being the only measured disagreement
involving Tier 2). The term's standard deviation is the part of the
measured root mean square that the registered systematic does not already carry,
sqrt(max(rms^2 - systematic^2, 0)), so that a barrier's total tier uncertainty equals the measured
disagreement whenever that exceeds the registered value. A Tier-2 estimate shifted by its class's
Tier-1 offset already carries the residual spread of its pairs and takes no further term; Tier-1
estimates carry their registered systematic only.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sitewindow import paths

log = logging.getLogger(__name__)

BARRIER_ROOTS: tuple[str, ...] = tuple(
    str(paths.processed() / d) for d in ("tier1", "verify", "full", "saddles")
)
"""The processed directories whose barrier tables enter the estimates: the Tier-1 scans, the
verify and full tiers, and the saddle searches (manual C2, barrier value of the registered
decisions). ``processed/superseded`` is not among them."""
TIER_PREFERENCE: tuple[str, ...] = ("T1", "T2", "T3")
TIER_SYSTEMATIC_EV: dict[str, float] = {"T1": 0.10, "T2": 0.20, "T3": 0.20}
UNLOCATED_SIGMA_EV = 0.30
REFINED_METHOD = "constrained_scan_refined"
METHOD_PREFERENCE: tuple[str, ...] = (
    "saddle_search_refined",
    "saddle_search",
    REFINED_METHOD,
)
"""Methods ranked ahead of the others at equal tier and saddle status: the verified saddle of the
saddle search (refined at Tier 1 by plane-wave single points), then the refined Tier-1 scan."""
SADDLE_SEARCH = "saddle_search"
"""The verified saddle search of the barrier workflow (manual C2, saddle verification)."""
DISCREPANCY_MIN_PAIRS = 3
PAIRING_REGISTERED = "computed_at_both_tiers"
PAIRING_LOCATED = "located_at_both_tiers"
PAIRING_RULES: tuple[str, ...] = (PAIRING_REGISTERED, PAIRING_LOCATED)
DISCREPANCY_REFERENCE: dict[str, tuple[str, ...]] = {"T3": ("T2",), "T2": ("T1", "T3")}
TIER1_QUEUE_REGISTRY = Path("data/registry/tier1_anchors.yaml")


@dataclass(frozen=True)
class BarrierRecord:
    """One table row with the profile information of its method."""

    pathway: str
    site_class: str
    name: str
    substrate: str
    method: str
    tier: str
    engine: str
    value_eV: float
    sigma_eV: float
    saddle_located: bool
    quantity: str
    reaction_energy_eV: float | None
    reverse_barrier_eV: float | None
    diameter_nm: float | None
    created: str
    source_file: str
    product_reached: bool | None = None
    """Whether the path ends in the pathway's own product; None when the profile does not say."""
    saddle_search: bool | None = None
    """Verdict of the saddle search on this pathway and tier, in any table: True when it located a
    verified saddle, False when it ran and found none, None when no search has run."""

    @property
    def key(self) -> str:
        return f"{self.site_class}/{self.name}"


@dataclass(frozen=True)
class BarrierRequest:
    site_class: str
    name: str
    diameter_nm: float | None = None

    @property
    def key(self) -> str:
        if self.diameter_nm is None:
            return f"{self.site_class}/{self.name}"
        return f"{self.site_class}/{self.name}@d={self.diameter_nm:.2f}nm"


@dataclass
class BarrierEstimate:
    """The barrier of one requested pathway as the forward model uses it."""

    key: str
    value_eV: float
    sigma_independent_eV: float
    tier: str
    engine: str
    method: str
    saddle_located: bool
    calibrated: bool
    offset_applied_eV: float
    reaction_energy_eV: float | None
    reverse_barrier_eV: float | None
    source: str
    flags: tuple[str, ...]
    alternatives: dict[str, float] = field(default_factory=dict)
    sigma_discrepancy_eV: float = 0.0
    """Part of ``sigma_independent_eV`` that propagates the measured inter-tier discrepancy."""
    saddle_search: bool | None = None
    """Verdict of the saddle search at the estimate's tier (``BarrierRecord.saddle_search``)."""

    @property
    def tier1_pending(self) -> bool:
        return "tier1_pending" in self.flags

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["flags"] = list(self.flags)
        d["tier1_pending"] = self.tier1_pending
        return d


def _profiles_beside(table: Path) -> dict[str, dict[str, Any]]:
    """Pathway key -> profile for the profile file beside a barrier table, if any."""
    name = table.name.replace("barriers_", "barrier_profiles_").replace(".parquet", ".json")
    p = table.with_name(name)
    if not p.exists():
        return {}
    try:
        profiles = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return {prof.get("pathway", ""): prof for prof in profiles}


def _diameter(row: pd.Series) -> float | None:
    c = row.get("curvature_inv_nm")
    if c is None or not np.isfinite(c) or c <= 0:
        return None
    return float(1.0 / c)


def apply_saddle_verdicts(
    records: Sequence[BarrierRecord], verdicts: Mapping[tuple[str, str], bool]
) -> list[BarrierRecord]:
    """Withdraw the located status of every record of a pathway and tier whose saddle search ran
    and located no verified first-order saddle (``verdicts[(pathway, tier)]`` False), whichever
    table the record comes from, as the barrier workflow does within one run (manual C2, saddle
    verification); a search that located one in any table keeps the others as they are. Every
    record carries the verdict of its pathway and tier (``saddle_search``)."""
    out = []
    for r in records:
        v = verdicts.get((r.pathway, r.tier))
        located = r.saddle_located and v is not False
        out.append(replace(r, saddle_located=located, saddle_search=v))
    return out


def _with_search_verdicts(
    records: Sequence[BarrierRecord], verdicts: Mapping[tuple[str, str], bool]
) -> list[BarrierRecord]:
    """The verdicts attached without withdrawing any located status."""
    return [replace(r, saddle_search=verdicts.get((r.pathway, r.tier))) for r in records]


def load_barrier_records(
    roots: Sequence[str | Path] = BARRIER_ROOTS, verdicts_applied: bool = True
) -> list[BarrierRecord]:
    """Every barrier record under ``roots`` (recursively), de-duplicated by pathway, method,
    engine and settings (the latest record kept), with the verdicts of the saddle searches
    applied (``apply_saddle_verdicts``) unless ``verdicts_applied`` is False."""
    found: dict[tuple[str, str, str, str], BarrierRecord] = {}
    verdicts: dict[tuple[str, str], bool] = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for table in sorted(root.rglob("barriers_*.parquet")):
            try:
                frame = pd.read_parquet(table)
            except Exception as exc:  # pragma: no cover - unreadable table
                log.warning("barrier table %s not read: %s", table, exc)
                continue
            profiles = _profiles_beside(table)
            for _, row in frame.iterrows():
                ident = str(row.get("identifier", ""))
                if "@" not in ident:
                    continue
                pathway, method = ident.rsplit("@", 1)
                parts = pathway.split("/")
                if len(parts) != 3:
                    continue
                cls, substrate, name = parts
                prof = profiles.get(pathway, {})
                mres = (prof.get("methods") or {}).get(method, {})
                product = mres.get("product_reached")
                if product is None and mres.get("structures_from"):
                    product = ((prof.get("methods") or {}).get(mres["structures_from"]) or {}).get(
                        "product_reached"
                    )
                search = (prof.get("methods") or {}).get(SADDLE_SEARCH)
                if search is not None and method != f"{SADDLE_SEARCH}_refined":
                    k_v = (pathway, str(row["tier"]))
                    verdicts[k_v] = verdicts.get(k_v, False) or bool(search.get("saddle_located"))
                rec = BarrierRecord(
                    pathway=pathway,
                    site_class=cls,
                    name=name,
                    substrate=substrate,
                    method=method,
                    tier=str(row["tier"]),
                    engine=str(row["engine"]),
                    value_eV=float(row["value_eV"]),
                    sigma_eV=float(row.get("sigma_eV", 0.05)),
                    saddle_located=bool(row.get("converged", False)),
                    quantity=str(row["quantity"]),
                    reaction_energy_eV=_opt(mres.get("reaction_energy_eV")),
                    reverse_barrier_eV=_opt(mres.get("reverse_barrier_eV")),
                    diameter_nm=_diameter(row),
                    created=str(row.get("created", "")),
                    source_file=str(table),
                    product_reached=product,
                )
                k = (pathway, method, rec.engine, str(row.get("settings_hash", "")))
                if k not in found or rec.created >= found[k].created:
                    found[k] = rec
    records = list(found.values())
    if verdicts_applied:
        return apply_saddle_verdicts(records, verdicts)
    return _with_search_verdicts(records, verdicts)


def _opt(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def tier1_barrier_queue(registry: Path | str = TIER1_QUEUE_REGISTRY) -> set[str]:
    """Names of the pathways queued as Tier-1 barrier anchors."""
    p = Path(registry)
    if not p.exists():
        return set()
    import yaml

    reg = yaml.safe_load(p.read_text()) or {}
    section = reg.get("barrier_anchors") or {}
    return {str(x) for x in section.get("pathways", [])}


def _matches(rec: BarrierRecord, req: BarrierRequest) -> bool:
    if rec.site_class != req.site_class or rec.name != req.name:
        return False
    if req.diameter_nm is None or rec.diameter_nm is None:
        return req.diameter_nm is None
    return abs(rec.diameter_nm - req.diameter_nm) < 0.05


def _rank(rec: BarrierRecord) -> tuple[int, int, int, int]:
    product_rank = 1 if rec.product_reached is False else 0
    tier_rank = TIER_PREFERENCE.index(rec.tier) if rec.tier in TIER_PREFERENCE else 9
    method_rank = (
        METHOD_PREFERENCE.index(rec.method)
        if rec.method in METHOD_PREFERENCE
        else len(METHOD_PREFERENCE)
    )
    return (product_rank, tier_rank, 0 if rec.saddle_located else 1, method_rank)


def pairable(rec: BarrierRecord, rule: str = PAIRING_REGISTERED) -> bool:
    """Whether a record may enter a pair under the pairing rule (module docstring)."""
    if rule == PAIRING_REGISTERED:
        return True
    if rule == PAIRING_LOCATED:
        return rec.saddle_located and rec.product_reached is not False
    raise ValueError(f"unknown pairing rule {rule!r}; expected one of {PAIRING_RULES}")


def paired_differences(
    records: Sequence[BarrierRecord], a: str, b: str, rule: str = PAIRING_REGISTERED
) -> dict[str, float]:
    """Tier ``a`` minus tier ``b`` barrier of every pathway paired under ``rule`` (the best-ranked
    record of each tier): the same substrate where both tiers computed it, otherwise the same
    class, pathway and tube diameter in different cells."""
    best: dict[tuple[str, str], BarrierRecord] = {}
    for r in sorted(records, key=_rank):
        if r.tier in (a, b) and pairable(r, rule):
            best.setdefault((r.pathway, r.tier), r)
    diffs: dict[str, float] = {}
    paired: set[tuple[str, str]] = set()
    for (path, tier), r in best.items():
        if tier == a and (path, b) in best:
            diffs[path] = r.value_eV - best[(path, b)].value_eV
            paired.add((r.site_class, r.name))

    def label(r: BarrierRecord) -> tuple[str, str, float | None]:
        d = None if r.diameter_nm is None else round(r.diameter_nm, 2)
        return (r.site_class, r.name, d)

    by_label: dict[tuple[tuple[str, str, float | None], str], BarrierRecord] = {}
    for (_path, tier), r in best.items():
        by_label.setdefault((label(r), tier), r)
    for (lab, tier), r in sorted(by_label.items(), key=lambda kv: str(kv[0])):
        if tier != a or (lab[0], lab[1]) in paired or (lab, b) not in by_label:
            continue
        o = by_label[(lab, b)]
        diffs[f"{r.pathway} - {o.substrate}"] = r.value_eV - o.value_eV
    return diffs


def tier_discrepancy(
    records: Sequence[BarrierRecord],
    tier_systematic: dict[str, float] | None = None,
    min_pairs: int = DISCREPANCY_MIN_PAIRS,
    rule: str = PAIRING_REGISTERED,
) -> dict[str, dict[str, Any]]:
    """Measured inter-tier discrepancy of Tier 2 and Tier 3 under the pairing rule and the
    independent standard deviation it adds to their estimates (module docstring)."""
    reg = tier_systematics(tier_systematic)
    out: dict[str, dict[str, Any]] = {}
    for tier, references in DISCREPANCY_REFERENCE.items():
        for ref in references:
            diffs = paired_differences(records, tier, ref, rule)
            if len(diffs) >= min_pairs:
                arr = np.asarray(list(diffs.values()), dtype=float)
                rms = float(np.sqrt(np.mean(arr**2)))
                out[tier] = {
                    "against": ref,
                    "n_pairs": len(diffs),
                    "rms_eV": rms,
                    "mean_eV": float(arr.mean()),
                    "registered_systematic_eV": float(reg.get(tier, 0.0)),
                    "extra_sd_eV": float(np.sqrt(max(rms**2 - reg.get(tier, 0.0) ** 2, 0.0))),
                    "differences_eV": diffs,
                    "pairs_against_higher_tier": len(
                        paired_differences(records, tier, references[0], rule)
                    ),
                    "pairing_rule": rule,
                }
                break
    return out


def pathway_type(label: str) -> str:
    """The elementary pathway of a barrier key or paired-difference label, independent of site
    class, substrate and tube diameter: the name after the last '/' and before any '@'."""
    return label.split(" - ")[0].split("@")[0].rsplit("/", 1)[-1]


def discrepancy_components(
    discrepancy: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Split the propagated inter-tier discrepancy of each tier into a component shared by every
    barrier of one pathway type (the same elementary pathway on any substrate) and a residual of
    each barrier (sensitivity model of manual C4). The residual variance is the pooled within-type
    variance of the paired differences over the pathway types paired on at least two substrates;
    the type variance is the remainder of the propagated variance, so that the total uncertainty
    of every barrier is that of the registered model and only the correlation between barriers of
    one type changes. Without a type paired twice the residual is not estimable and the fully
    shared limit (zero residual) is taken, the bound of greatest cancellation within a type."""
    out: dict[str, dict[str, Any]] = {}
    for tier, d in discrepancy.items():
        extra = float(d.get("extra_sd_eV", 0.0))
        groups: dict[str, list[float]] = {}
        for label, v in (d.get("differences_eV") or {}).items():
            groups.setdefault(pathway_type(label), []).append(float(v))
        ss, df = 0.0, 0
        for vals in groups.values():
            if len(vals) >= 2:
                a = np.asarray(vals, dtype=float)
                ss += float(((a - a.mean()) ** 2).sum())
                df += len(vals) - 1
        within = float(np.sqrt(ss / df)) if df else None
        residual = min(within, extra) if within is not None else 0.0
        out[tier] = {
            "against": d.get("against"),
            "n_pairs": int(d.get("n_pairs", sum(len(v) for v in groups.values()))),
            "extra_sd_eV": extra,
            "within_type_sd_eV": within,
            "df_within": df,
            "residual_estimable": within is not None,
            "residual_sd_eV": float(residual),
            "type_sd_eV": float(np.sqrt(max(extra**2 - residual**2, 0.0))),
            "types": {
                k: {"n_pairs": len(v), "mean_eV": float(np.mean(v))}
                for k, v in sorted(groups.items())
            },
        }
    return out


def class_offsets(
    records: Sequence[BarrierRecord],
    requests: Iterable[BarrierRequest],
    rule: str = PAIRING_REGISTERED,
) -> dict[str, dict[str, Any]]:
    """Per class, the mean Tier-1 minus Tier-2 difference over the requested pathways paired
    under ``rule`` (best-ranked record of each tier), its spread (0.1 eV for a single pair) and
    the differences (the class-offset calibration of C3 applied to barriers)."""
    by_cls: dict[str, dict[str, float]] = {}
    for req in {r.key: r for r in requests}.values():
        cands = [r for r in records if _matches(r, req)]
        t1 = sorted((r for r in cands if r.tier == "T1" and pairable(r, rule)), key=_rank)
        t2 = sorted((r for r in cands if r.tier == "T2" and pairable(r, rule)), key=_rank)
        if t1 and t2:
            by_cls.setdefault(req.site_class, {})[req.key] = t1[0].value_eV - t2[0].value_eV
    out: dict[str, dict[str, Any]] = {}
    for cls, d in sorted(by_cls.items()):
        arr = np.asarray(list(d.values()), dtype=float)
        out[cls] = {
            "mean_eV": float(arr.mean()),
            "spread_eV": float(arr.std(ddof=1)) if len(arr) > 1 else 0.1,
            "n_pairs": len(arr),
            "differences_eV": d,
            "pairing_rule": rule,
        }
    return out


def estimate_barriers(
    records: Sequence[BarrierRecord],
    requests: Iterable[BarrierRequest],
    tier1_queue: set[str] | None = None,
    tier_systematic: dict[str, float] | None = None,
    discrepancy: dict[str, dict[str, Any]] | None = None,
    rule: str = PAIRING_REGISTERED,
) -> dict[str, BarrierEstimate]:
    """The barrier estimate of every request that has a record (see the module docstring).
    ``discrepancy`` (from ``tier_discrepancy`` over every record) adds the measured inter-tier
    discrepancy of the estimate's tier; ``rule`` selects the Tier-1 / Tier-2 pairs of the class
    offset."""
    tier1_queue = set(tier1_queue or ())
    requests = list(requests)
    chosen: dict[str, tuple[BarrierRequest, BarrierRecord, list[BarrierRecord]]] = {}
    for req in requests:
        cands = [r for r in records if _matches(r, req)]
        if not cands:
            continue
        best = sorted(cands, key=_rank)[0]
        chosen[req.key] = (req, best, cands)
    # Class offsets from the Tier-1 / Tier-2 pairs of the chosen set.
    offsets = {
        cls: (v["mean_eV"], v["spread_eV"], v["n_pairs"])
        for cls, v in class_offsets(records, [c[0] for c in chosen.values()], rule).items()
    }
    out: dict[str, BarrierEstimate] = {}
    for key, (req, best, cands) in chosen.items():
        flags: list[str] = []
        value = best.value_eV
        sigma = best.sigma_eV if best.saddle_located else max(best.sigma_eV, UNLOCATED_SIGMA_EV)
        offset = 0.0
        calibrated = best.tier == "T1"
        if not best.saddle_located:
            flags.append("path_maximum_not_a_saddle")
        if best.product_reached is False:
            flags.append("product_not_reached")
        if best.tier == "T1":
            flags.append("tier1_anchor")
        elif best.tier == "T2" and req.site_class in offsets:
            mean, spread, n = offsets[req.site_class]
            value = best.value_eV + mean
            offset = mean
            sigma = float(np.hypot(sigma, spread))
            calibrated = True
            flags.append(f"class_offset_from_{n}_tier1_pair(s)")
        else:
            flags.append(f"{best.tier.lower()}_uncalibrated")
        extra = 0.0
        disc = (discrepancy or {}).get(best.tier)
        if disc and offset == 0.0 and disc.get("extra_sd_eV", 0.0) > 0.0:
            extra = float(disc["extra_sd_eV"])
            sigma = float(np.hypot(sigma, extra))
            flags.append(
                f"{best.tier.lower()}_discrepancy_against_{disc['against'].lower()}_propagated"
            )
        if req.name in tier1_queue and best.tier != "T1":
            flags.append("tier1_pending")
        alternatives: dict[str, float] = {}
        for r in sorted(cands, key=_rank):
            label = f"{r.tier}:{r.method}:{r.engine}"
            alternatives.setdefault(label, r.value_eV)
        out[key] = BarrierEstimate(
            key=key,
            value_eV=float(value),
            sigma_independent_eV=float(sigma),
            tier=best.tier,
            engine=best.engine,
            method=best.method,
            saddle_located=best.saddle_located,
            calibrated=calibrated,
            offset_applied_eV=float(offset),
            reaction_energy_eV=best.reaction_energy_eV,
            reverse_barrier_eV=best.reverse_barrier_eV,
            source=f"{best.pathway}@{best.method} ({best.source_file})",
            flags=tuple(flags),
            alternatives=alternatives,
            sigma_discrepancy_eV=extra,
            saddle_search=best.saddle_search,
        )
    return out


def tier1_saddles_pending(
    estimates: Mapping[str, BarrierEstimate], tier1_queue: Iterable[str]
) -> list[str]:
    """The estimates of the designated Tier-1 pathways (``tier1_queue``) whose registered value is
    not yet settled (manual C2, barrier value of the registered decisions): those without a
    Tier-1 record, and those whose Tier-1 value is a path maximum on which the Tier-1 saddle search
    has not run. A verified saddle settles a pathway, and so does a search that found none, the
    flagged path maximum then being the registered fallback."""
    queue = set(tier1_queue)
    out = []
    for key, e in estimates.items():
        name = key.split("/", 1)[1].split("@", 1)[0] if "/" in key else key
        if name not in queue:
            continue
        if e.tier != "T1" or (not e.saddle_located and e.saddle_search is None):
            out.append(key)
    return sorted(out)


def tier_systematics(tier_systematic: dict[str, float] | None = None) -> dict[str, float]:
    return dict(tier_systematic or TIER_SYSTEMATIC_EV)


__all__ = [
    "BARRIER_ROOTS",
    "PAIRING_LOCATED",
    "PAIRING_REGISTERED",
    "PAIRING_RULES",
    "BarrierEstimate",
    "BarrierRecord",
    "BarrierRequest",
    "TIER_SYSTEMATIC_EV",
    "UNLOCATED_SIGMA_EV",
    "apply_saddle_verdicts",
    "class_offsets",
    "discrepancy_components",
    "estimate_barriers",
    "load_barrier_records",
    "pairable",
    "paired_differences",
    "pathway_type",
    "tier_discrepancy",
    "tier1_barrier_queue",
    "tier1_saddles_pending",
    "tier_systematics",
]

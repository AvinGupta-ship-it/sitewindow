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

Validity of path maxima (manual C4, validity of path maxima). A record that enters as a flagged
path maximum (no located saddle, or the located status withdrawn by the saddle search) is the
barrier of its pathway only if its path reaches the pathway's own product and, for a
recombination pathway, its maximum lies inside the recombination channel, each hydrogen of the
pair within ``CHANNEL_LIMIT_A`` of a carbon or of the other hydrogen (the test the saddle search
applies to its starts, ``saddles.channel_check``). A record that fails is set aside with its
reason (``path_maximum_failure``, ``set_aside_path_maxima``): it is kept on record and listed in
the kinetics report, and no estimate, pair, offset or discrepancy reads it, so its pathway has no
value at that tier and enters from the next tier down through that tier's calibration, from Tier 3
only for a class whose Tier-3 values passed the per-class validation (below).

Path maximum at the product state (manual C4, path maximum of a scan that rises to its product).
The constrained scan records the maximum over its converged points and, separately, the energy of
the product state relaxed at the end of the path. For a recombination path that reaches its
product and has no point above that product state (an endothermic release rising all the way to
H2 above the pair), the maximum along the path is the product state itself, as the band of the
same pathway reports it, and the reverse reaction is barrierless; such a record enters with the
reaction energy as its path maximum (``product_state_maximum``), flagged
``path_maximum_at_product_state``, and the table keeps both values.

Selection (``estimate_barriers``). A pathway is requested by site class and name, and by
diameter for tube pathways. Tiers are preferred in the order T1 (the plane-wave refinement of
the Tier-1 saddle or scan where present, else the Tier-1 value itself), T2, T3: Tier 2 is the
calibration input of the landscape and Tier 3 is used only after validation (manual C2). A
located saddle is preferred to a path maximum within a tier, the verified saddle of the saddle
search first. Of records equal in all of these, the one from the full-tier configuration is taken
before one from the verification tier (``CONFIGURATION_PREFERENCE``). A refined record carries the
product status of the path whose structures it refines. A path known to end in another product than the
pathway's own (``product_reached`` false in the profile) is the maximum of a different reaction: as
a path maximum it is set aside by the validity test below, and a located saddle on such a path
ranks behind every record of the pathway that reaches the product, whatever the tier, and is
flagged ``product_not_reached`` where nothing else exists. When a class holds Tier-1 records for some of its
pathways, the Tier-2 values of its other pathways are shifted by the mean Tier-1 minus Tier-2
difference over the paired pathways of that class (the class-offset calibration of C3 applied
to barriers), with the residual spread of the pairs carried as an extra uncertainty; a pathway
with its own Tier-1 record takes that value. Tier-3 values are calibrated in the same way by the
Tier-1 minus Tier-3 pairs. Until the Tier-1 barrier scans land every barrier
is an uncalibrated Tier-2 (or Tier-3) value and is flagged so, and the pathways queued as
Tier-1 barrier anchors are flagged ``tier1_pending``.

Classes without a Tier-1 pair (manual C3 and C4, calibration footing of the barriers). The
registered calibration assigns a calibrated predictive distribution to every non-anchor Tier-2
and Tier-3 configuration with its parameters partially pooled across classes, so that a class
without an anchor receives the pooled transfer with the between-class uncertainty
(``landscape.calibration``, status ``awaiting_anchors``). A barrier of a class with no pair at its
tier is therefore shifted by the pooled offset of that tier, the mean Tier-1 minus tier-t
difference over every pair of every class (``pooled_offset``); it carries the pooled
within-class spread of the pairs independently, and the between-class standard deviation of the
class offset as a term common to every barrier of its class and tier
(``sigma_class_shared_eV``), estimated by the method of moments over the class means once two
classes are paired and equal to the prior scale of the class offset (``CLASS_OFFSET_PRIOR_SD_EV``,
the binding-energy calibration's ``PRIOR_OFFSET_SD_EV``) while one class is paired. Tube and sheet
barriers thus enter every comparison on the Tier-1 scale.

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
of the (18,18) tube was seen). Beyond the registered tier systematic, an estimate of tier T2 or
T3 that no calibration applies to carries an independent term for the disagreement measured
between its tier and a reference tier (``tier_discrepancy``): the root mean square of the paired
differences under the pairing rule. The term's standard deviation is the part of the measured
root mean square that the registered systematic does not already carry,
sqrt(max(rms^2 - systematic^2, 0)), so that a barrier's total tier uncertainty equals the measured
disagreement whenever that exceeds the registered value. A calibrated estimate (a class or pooled
offset) carries the transfer uncertainty of its calibration instead and takes no further term;
Tier-1 estimates carry their registered systematic only. Reference tiers
(``DISCREPANCY_REFERENCE``): Tier 3 against Tier 2, and Tier 2 against Tier 1 only, the registered
multi-fidelity calibration of C3 mapping each tier onto Tier 1 from Tier-1 anchors (with fewer
than three anchors the offset alone, and without any the prior-widened value, so that a Tier-2
estimate with no Tier-1 pair at all carries the prior scale of the class offset,
``CLASS_OFFSET_PRIOR_SD_EV``). The first version measured Tier 2 against Tier 3 while fewer than
``DISCREPANCY_MIN_PAIRS`` Tier-1 pairs existed (9985fdf, not in the registered text); it is
reported as a sensitivity analysis (``DISCREPANCY_REFERENCE_TIER3_FALLBACK``,
``discrepancy_reference_sensitivity``), with the estimates it would change.

Channel radius (manual C4, validity of path maxima). The radius of the recombination channel is
``CHANNEL_LIMIT_A``; ``channel_limit`` sets another radius for the record loads inside its block,
for the sensitivity analysis of the validity test (the radii and the verdicts they change are
reported by ``channel_radius_verdicts``). ``detachment_test`` compares the sheet ortho and para
path maxima with the energy of removing one hydrogen atom from the dimer, the test of the channel
verdict that uses no distance.

Admission of Tier-3 values (manual C2, Tier 3; C3; C4, admission of Tier-3 barriers). Tier-3
results are used only after per-class validation against Tier 1, and the results of a class that
has not passed are excluded (``tier3_validation``). A class passes when it holds at least
``TIER3_VALIDATION_MIN_PAIRS`` pathways paired with Tier 1 under the pairing rule and the
leave-one-out predictive intervals of its calibrated Tier-3 barriers, at level
``TIER3_VALIDATION_LEVEL``, cover a fraction of its held-out Tier-1 barriers within the band
``TIER3_VALIDATION_MIN_COVERAGE`` to ``TIER3_VALIDATION_MAX_COVERAGE`` (the coverage criterion
of C3 applied to the class: coverage below the band is overconfidence and coverage above it
intervals too wide to be calibrated, and either fails). With k of n pairs covered the coverage
k/n first falls inside the band at n = ``TIER3_VALIDATION_FEWEST_PASSING_PAIRS`` (6 of 7); a
class with fewer pairs reports its coverage and cannot pass. A Tier-3 record of a class without a passed validation is withheld
from the selection (``estimate_barriers``): its pathway takes its Tier-1 or Tier-2 value, and
without one it has no estimate and its class takes the barrier prior. The withheld records are
listed with the selection they would have changed (``tier3_withheld``). Quantities that compare
Tier 3 with Tier 3 or with another tier and enter no estimate (the Tier-3 discrepancy, the
paired spread, the per-tier graphene limit, the Tier-3 tube sets reported beside the decision)
still read them.

Scan construction (manual C2). A recombination scan holds the hydrogen-hydrogen distance of the
designated pair (``PAIR_SCAN_CONSTRUCTION``); the first construction held the distance of one
hydrogen to its carbon and left the partner free. Records of the two constructions are distinct
computations. A record of the first construction is superseded (``superseded_by``) by a record of
the pair construction of the same pathway, method, engine and settings, and is then set aside
with that reason; without a successor it is tested like every other record.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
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
SCAN_METHODS: tuple[str, ...] = ("constrained_scan", REFINED_METHOD)
PAIR_SCAN_CONSTRUCTION = "H-H distance of the designated pair"
"""The coordinate a recombination scan of the pair construction records in its profile
(``barriers.PAIR_COORDINATE_LABEL``, manual C2)."""
FIRST_SCAN_CONSTRUCTION = "C-H distance"
"""Methods whose record is a scan of one construction (manual C2, scan construction)."""
"""The verified saddle search of the barrier workflow (manual C2, saddle verification)."""
DISCREPANCY_MIN_PAIRS = 3
CONFIGURATION_TIERS = ("verify", "full")
"""Configuration tiers of the barrier runs (``configs/tiers``; manual Section 16)."""
CONFIGURATION_PREFERENCE: tuple[str, ...] = ("full", "verify")
"""Order of the configuration tiers as the last key of the selection (``_rank``, manual C4,
configuration tier in the selection): of two records equal in product status, tier, saddle status
and method, the one from the full-tier configuration is taken, since a verification-tier value
cannot settle a full-tier decision (manual Section 16); a record whose table names no
configuration tier ranks after both."""
VERIFICATION_CONFIGURATION_FLAG = "verification_tier_configuration"
"""Flag of a barrier whose value comes from a run in the verification-tier configuration (9 x 9
sheets and the reduced class set of ``configs/tiers/verify.yaml``), or whose class offset rests on
a pair with such a member: such a value cannot settle a full-tier decision (manual Section 16), so
every statement resting on it is provisional until the pathway, and the pairs that calibrate it,
are computed in the full-tier configuration."""
CALIBRATED_TIERS: tuple[str, ...] = ("T2", "T3")
"""Tiers calibrated onto the Tier-1 scale by class offsets (manual C3: every tier t in {2, 3})."""
CLASS_OFFSET_PRIOR_SD_EV = 0.5
"""Between-class standard deviation of the class offset while fewer than two classes are paired:
the prior scale of a class offset before any anchor of its class is seen, the value of the
binding-energy calibration (``landscape.calibration.PRIOR_OFFSET_SD_EV``)."""
SINGLE_PAIR_SPREAD_EV = 0.1
"""Spread carried by a class offset resting on a single pair (the earlier convention)."""
PAIRING_REGISTERED = "computed_at_both_tiers"
CHANNEL_LIMIT_A = 2.5
"""Largest distance of a hydrogen of the recombining pair from its nearest carbon or from the
other hydrogen inside the recombination channel (``saddles.channel_check``)."""
RECOMBINATION_KIND = "recomb"
PAIRING_LOCATED = "located_at_both_tiers"
PAIRING_RULES: tuple[str, ...] = (PAIRING_REGISTERED, PAIRING_LOCATED)
DISCREPANCY_REFERENCE: dict[str, tuple[str, ...]] = {"T3": ("T2",), "T2": ("T1",)}
"""Reference tier of the measured discrepancy of each tier (module docstring): Tier 2 against
Tier 1 only, as the registered calibration of C3 maps each tier onto Tier 1."""
DISCREPANCY_REFERENCE_TIER3_FALLBACK: dict[str, tuple[str, ...]] = {
    "T3": ("T2",),
    "T2": ("T1", "T3"),
}
"""The first version (9985fdf): Tier 2 against Tier 3 while fewer than ``DISCREPANCY_MIN_PAIRS``
Tier-1 pairs exist; reported as a sensitivity analysis."""
CHANNEL_RADII_SENSITIVITY_A: tuple[float, ...] = (2.0, 2.5, 3.0)
"""Channel radii of the sensitivity analysis of the validity test (manual C4)."""
CHANNEL_SENSITIVITY_RADIUS_A = 3.0
"""The channel radius of the kinetics sensitivity run: the smallest radius of
``CHANNEL_RADII_SENSITIVITY_A`` at which the Tier-1 ortho scan passes (manual C4)."""
CHANNEL_SENSITIVITY_DIR = (
    paths.results() / "sensitivity" / f"channel_{CHANNEL_SENSITIVITY_RADIUS_A:.1f}A"
)
"""Kinetics outputs at ``CHANNEL_SENSITIVITY_RADIUS_A``, written by ``sitewindow kinetics run
--channel-radius 3.0``."""
TIER1_QUEUE_REGISTRY = Path("data/registry/tier1_anchors.yaml")
VALIDATED_TIERS: tuple[str, ...] = ("T3",)
"""Tiers whose values enter only for classes with a passed per-class validation against Tier 1
(manual C2: MACE results are used only after per-class validation in C3)."""
TIER3_VALIDATION_MIN_PAIRS = DISCREPANCY_MIN_PAIRS
"""Fewest Tier-1/Tier-3 pairs of a class for its validation: the class-level minimum of C3 (a
class transfer with fewer than three anchors is not identifiable) and of the measured
discrepancy; with fewer, no pair is held out against a spread estimated from the others."""
TIER3_VALIDATION_LEVEL = 0.90
"""Level of the leave-one-out predictive intervals (C3 acceptance (ii))."""
TIER3_VALIDATION_MIN_COVERAGE = 0.85
"""Lowest coverage of the held-out Tier-1 barriers that passes (the lower edge of the C3 band)."""
TIER3_VALIDATION_MAX_COVERAGE = 0.95
"""Highest coverage of the held-out Tier-1 barriers that passes (the upper edge of the C3 band;
coverage above it is a calibration failure, as in C3 acceptance (ii))."""


def _in_coverage_band(covered: int, n: int) -> bool:
    """Whether ``covered`` of ``n`` held-out pairs lies in the C3 band, compared exactly."""
    k = Fraction(covered, n)
    return (
        Fraction(str(TIER3_VALIDATION_MIN_COVERAGE))
        <= k
        <= Fraction(str(TIER3_VALIDATION_MAX_COVERAGE))
    )


def fewest_passing_pairs() -> int:
    """Fewest Tier-1/Tier-3 pairs at which some count of covered pairs lies in the C3 band."""
    n = TIER3_VALIDATION_MIN_PAIRS
    while not any(_in_coverage_band(k, n) for k in range(n + 1)):
        n += 1
    return n


TIER3_VALIDATION_FEWEST_PASSING_PAIRS = fewest_passing_pairs()
"""Fewest pairs with which a class can pass: 7, at 6 of 7 covered (0.857); no count of 3 to 6
pairs lies in the band (5 of 6 is 0.833, 6 of 6 is 1)."""


_channel_limit_A = CHANNEL_LIMIT_A


@contextmanager
def channel_limit(limit_A: float) -> Iterator[None]:
    """Judge the recombination channel with radius ``limit_A`` in the record loads of the block
    (sensitivity analysis of the validity test; module docstring)."""
    global _channel_limit_A
    previous = _channel_limit_A
    _channel_limit_A = float(limit_A)
    try:
        yield
    finally:
        _channel_limit_A = previous


def active_channel_limit() -> float:
    """The channel radius the record loads use."""
    return _channel_limit_A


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
    kind: str | None = None
    """Kind of the pathway in its profile (``recomb``, ``stick``, ``migration``)."""
    channel_violation: str | None = None
    """Why the structure at the record's maximum is not inside the recombination channel, or is
    not recorded; None for a maximum inside the channel and for a pathway that is not a
    recombination."""
    superseded_by: str | None = None
    """The scan construction whose record of the same pathway, method, engine and settings
    supersedes this record of the first construction (module docstring), or None."""
    maximum_at_product: bool = False
    """True when the record's value is the energy of the product state of a scan whose path rises
    to its product with no point above it (``product_state_maximum``)."""

    @property
    def key(self) -> str:
        return f"{self.site_class}/{self.name}"

    @property
    def configuration_tier(self) -> str:
        """Configuration tier of the run that wrote the record, from the name of its table
        (``barriers_verify.parquet`` or ``barriers_full.parquet``, manual Section 16); empty when
        the table name does not say."""
        stem = Path(self.source_file).stem
        tier = stem.split("_", 1)[1] if stem.startswith("barriers_") else ""
        return tier if tier in CONFIGURATION_TIERS else ""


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
    sigma_class_shared_eV: float = 0.0
    """Standard deviation of the class offset common to every barrier of the estimate's class and
    tier (a class calibrated by the pooled offset); drawn once per class, tier and sample."""
    configuration_tier: str = ""
    """Configuration tier of the record the value comes from (``BarrierRecord.configuration_tier``);
    a value from the verification tier is flagged ``VERIFICATION_CONFIGURATION_FLAG``."""

    @property
    def site_class(self) -> str:
        return self.key.split("/", 1)[0]

    @property
    def class_shared_key(self) -> str:
        """Key of the class-shared draw of this estimate (``sigma_class_shared_eV``)."""
        return f"class:{self.site_class}:{self.tier}"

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


def _channel_violation(prof: Mapping[str, Any], method: str) -> str | None:
    """Why the structure at the maximum of ``method`` in a recombination profile leaves the
    recombination channel, or is not recorded; None when it lies inside the channel or the
    pathway is not a recombination. A refined record is judged on the structure of the path it
    refines, which is its own maximum when both maxima sit at the same coordinate."""
    if prof.get("kind") != RECOMBINATION_KIND:
        return None
    hydrogens = [int(h) for h in prof.get("hydrogen_indices") or []]
    methods = prof.get("methods") or {}
    mres = methods.get(method) or {}
    structure = mres.get("transition_structure")
    if not structure and mres.get("structures_from"):
        src = methods.get(mres["structures_from"]) or {}
        same = mres.get("transition_coordinate_A") is None or (
            src.get("transition_coordinate_A") is not None
            and abs(float(src["transition_coordinate_A"]) - float(mres["transition_coordinate_A"]))
            < 1e-6
        )
        structure = src.get("transition_structure") if same else None
    if not structure or len(hydrogens) != 2:
        return "the structure at the maximum is not recorded"
    import io

    from ase import Atoms
    from ase.io import read

    atoms = read(io.StringIO(structure), format="extxyz")
    if not isinstance(atoms, Atoms):
        return "the structure at the maximum is not recorded"
    return channel_violation(atoms, hydrogens, _channel_limit_A)


def channel_violation(
    structure: Any, hydrogens: Sequence[int], limit_A: float = CHANNEL_LIMIT_A
) -> str | None:
    """Why a structure of a recombining pair lies outside the recombination channel (a hydrogen
    of the pair farther than ``limit_A`` from every carbon and from the other hydrogen), or None;
    the test ``saddles.channel_check`` applies to the starts of the saddle search."""
    carbons = [k for k in range(len(structure)) if structure.numbers[k] == 6]
    h1, h2 = (int(h) for h in hydrogens)
    hh = float(structure.get_distance(h1, h2, mic=True))
    far = []
    for h in (h1, h2):
        dc = float(np.min(structure.get_distances(h, carbons, mic=True)))
        if min(dc, hh) > limit_A:
            far.append(f"H{h} {dc:.2f} A from the nearest carbon")
    if not far:
        return None
    return f"the maximum leaves the recombination channel ({', '.join(far)}, H-H {hh:.2f} A)"


def product_state_maximum(rec: BarrierRecord) -> BarrierRecord:
    """The record with the product state's energy as its path maximum where a recombination scan
    that reaches its product has no point above that state (module docstring), else unchanged."""
    if (
        rec.method in SCAN_METHODS
        and rec.kind == RECOMBINATION_KIND
        and not rec.saddle_located
        and rec.product_reached
        and rec.reaction_energy_eV is not None
        and rec.reaction_energy_eV > rec.value_eV
    ):
        return replace(rec, value_eV=float(rec.reaction_energy_eV), maximum_at_product=True)
    return rec


def path_maximum_failure(rec: BarrierRecord) -> str | None:
    """Why a record entering as a flagged path maximum is not a barrier of its pathway (module
    docstring, validity of path maxima), or None when it passes or is a located saddle."""
    if rec.superseded_by:
        return "superseded by the pair-distance scan of the same pathway (manual C2)"
    if rec.saddle_located:
        return None
    if rec.product_reached is not True:
        return (
            "the path does not reach the pathway's product"
            if rec.product_reached is False
            else "the path's product is not recorded"
        )
    if rec.kind == RECOMBINATION_KIND and rec.channel_violation:
        return rec.channel_violation
    return None


def set_aside_path_maxima(
    records: Sequence[BarrierRecord],
) -> tuple[list[BarrierRecord], list[dict[str, Any]]]:
    """The records that pass the validity test of path maxima, and those set aside with their
    reasons."""
    kept: list[BarrierRecord] = []
    aside: list[dict[str, Any]] = []
    for r in records:
        why = path_maximum_failure(r)
        if why is None:
            kept.append(r)
            continue
        aside.append(
            {
                "pathway": r.pathway,
                "tier": r.tier,
                "method": r.method,
                "engine": r.engine,
                "value_eV": r.value_eV,
                "configuration_tier": r.configuration_tier,
                "diameter_nm": r.diameter_nm,
                "product_reached": r.product_reached,
                "saddle_search": r.saddle_search,
                "reason": why,
                "source_file": r.source_file,
            }
        )
    aside.sort(key=lambda d: (d["tier"], d["pathway"], d["method"]))
    return kept, aside


def path_maxima_set_aside(
    roots: Sequence[str | Path] = BARRIER_ROOTS, verdicts_applied: bool = True
) -> list[dict[str, Any]]:
    """The path-maximum records under ``roots`` that fail the validity test, with their reasons
    (kept on record; reported by the kinetics)."""
    return set_aside_path_maxima(
        load_barrier_records(roots, verdicts_applied, path_maxima_tested=False)
    )[1]


def load_barrier_records(
    roots: Sequence[str | Path] = BARRIER_ROOTS,
    verdicts_applied: bool = True,
    path_maxima_tested: bool = True,
) -> list[BarrierRecord]:
    """Every barrier record under ``roots`` (recursively), de-duplicated by pathway, method,
    engine and settings (the latest record kept), with the verdicts of the saddle searches
    applied (``apply_saddle_verdicts``) unless ``verdicts_applied`` is False, and the path
    maxima that fail the validity test set aside (``set_aside_path_maxima``) unless
    ``path_maxima_tested`` is False."""
    found: dict[tuple[str, str, str, str, str], BarrierRecord] = {}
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
                    kind=prof.get("kind"),
                    channel_violation=_channel_violation(prof, method) if prof else None,
                )
                # records of the two scan constructions (manual C2) are distinct computations
                construction = (
                    str(prof.get("coordinate") or FIRST_SCAN_CONSTRUCTION)
                    if method in SCAN_METHODS
                    else ""
                )
                k = (pathway, method, rec.engine, str(row.get("settings_hash", "")), construction)
                if k not in found or rec.created >= found[k].created:
                    found[k] = rec
    successors = {k[:4] for k in found if k[4] == PAIR_SCAN_CONSTRUCTION}
    records = [
        replace(r, superseded_by=PAIR_SCAN_CONSTRUCTION)
        if k[4] not in ("", PAIR_SCAN_CONSTRUCTION)
        and k[:4] in successors
        and r.kind == RECOMBINATION_KIND
        else r
        for k, r in found.items()
    ]
    if verdicts_applied:
        records = apply_saddle_verdicts(records, verdicts)
    else:
        records = _with_search_verdicts(records, verdicts)
    records = [product_state_maximum(r) for r in records]
    if path_maxima_tested:
        records = set_aside_path_maxima(records)[0]
    return records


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


def _rank(rec: BarrierRecord) -> tuple[int, int, int, int, int]:
    """Selection key of a record (module docstring, selection): product status, tier, saddle
    status, method, and last the configuration tier of its run (``CONFIGURATION_PREFERENCE``), so
    that no choice between records of the two configurations is left to the order in which the
    tables are read."""
    product_rank = 1 if rec.product_reached is False else 0
    tier_rank = TIER_PREFERENCE.index(rec.tier) if rec.tier in TIER_PREFERENCE else 9
    method_rank = (
        METHOD_PREFERENCE.index(rec.method)
        if rec.method in METHOD_PREFERENCE
        else len(METHOD_PREFERENCE)
    )
    config_rank = (
        CONFIGURATION_PREFERENCE.index(rec.configuration_tier)
        if rec.configuration_tier in CONFIGURATION_PREFERENCE
        else len(CONFIGURATION_PREFERENCE)
    )
    return (product_rank, tier_rank, 0 if rec.saddle_located else 1, method_rank, config_rank)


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
    reference: Mapping[str, tuple[str, ...]] = DISCREPANCY_REFERENCE,
) -> dict[str, dict[str, Any]]:
    """Measured inter-tier discrepancy of Tier 2 and Tier 3 under the pairing rule and the
    independent standard deviation it adds to the estimates no calibration applies to (module
    docstring). Each tier is measured against the first of its ``reference`` tiers with at least
    ``min_pairs`` pairs. Against Tier 1, the registered calibration of C3 uses whatever Tier-1
    pairs exist (``below_min_pairs`` with fewer than ``min_pairs``) and, with none, the prior
    scale of the class offset (``basis`` ``prior``)."""
    reg = tier_systematics(tier_systematic)
    out: dict[str, dict[str, Any]] = {}
    for tier, references in reference.items():
        for k, ref in enumerate(references):
            diffs = paired_differences(records, tier, ref, rule)
            last = k == len(references) - 1
            if len(diffs) < min_pairs and not (ref == "T1" and last):
                continue
            entry: dict[str, Any] = {
                "against": ref,
                "n_pairs": len(diffs),
                "registered_systematic_eV": float(reg.get(tier, 0.0)),
                "differences_eV": diffs,
                "pairs_against_higher_tier": len(
                    paired_differences(records, tier, references[0], rule)
                ),
                "pairing_rule": rule,
                "below_min_pairs": len(diffs) < min_pairs,
            }
            if diffs:
                arr = np.asarray(list(diffs.values()), dtype=float)
                rms = float(np.sqrt(np.mean(arr**2)))
                entry.update(
                    {
                        "rms_eV": rms,
                        "mean_eV": float(arr.mean()),
                        "extra_sd_eV": float(np.sqrt(max(rms**2 - reg.get(tier, 0.0) ** 2, 0.0))),
                        "basis": "measured",
                    }
                )
            else:
                entry.update(
                    {
                        "rms_eV": None,
                        "mean_eV": None,
                        "extra_sd_eV": CLASS_OFFSET_PRIOR_SD_EV,
                        "basis": "prior",
                    }
                )
            out[tier] = entry
            break
    return out


def channel_radius_verdicts(
    roots: Sequence[str | Path] = BARRIER_ROOTS,
    radii: Sequence[float] = CHANNEL_RADII_SENSITIVITY_A,
) -> dict[str, Any]:
    """The verdict of the validity test on every path-maximum record at each channel radius of
    ``radii`` (manual C4, sensitivity analysis), and the records whose verdict differs from the
    verdict at ``CHANNEL_LIMIT_A``."""
    verdicts: dict[tuple[str, str, str, str], dict[str, str]] = {}
    labels: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for radius in radii:
        with channel_limit(radius):
            records = load_barrier_records(roots, path_maxima_tested=False)
        for r in records:
            if r.saddle_located:
                continue
            key = (r.tier, r.pathway, r.method, r.source_file)
            why = path_maximum_failure(r)
            verdicts.setdefault(key, {})[f"{radius:g}"] = (
                "pass" if why is None else "channel" if r.product_reached else "product"
            )
            labels.setdefault(
                key,
                {
                    "tier": r.tier,
                    "pathway": r.pathway,
                    "method": r.method,
                    "value_eV": r.value_eV,
                    "source_file": r.source_file,
                },
            )
    ref = f"{CHANNEL_LIMIT_A:g}"
    rows = [{**labels[k], "verdicts": v} for k, v in sorted(verdicts.items())]
    changed = {
        f"{radius:g}": [
            {k: row[k] for k in ("tier", "pathway", "method", "value_eV")}
            for row in rows
            if row["verdicts"].get(f"{radius:g}") != row["verdicts"].get(ref)
        ]
        for radius in radii
        if f"{radius:g}" != ref
    }
    return {
        "radii_A": [float(x) for x in radii],
        "registered_radius_A": CHANNEL_LIMIT_A,
        "n_records": len(rows),
        "n_pass": {
            f"{x:g}": sum(r["verdicts"].get(f"{x:g}") == "pass" for r in rows) for x in radii
        },
        "changed_against_registered": changed,
        "records": rows,
    }


def detachment_test(roots: Sequence[str | Path] = BARRIER_ROOTS) -> list[dict[str, Any]]:
    """The path maximum of each sheet ortho and para recombination scan against the energy of
    removing one hydrogen atom from its dimer, E(monomer) + E(H) - E(dimer), at the same tier
    and engine (manual C4, validity of path maxima: the test of the channel verdict that uses no
    distance). The monomer energy is that of the initial state of the basal sticking pathway; the
    two cells differ at the verification tier, where the monomer binding of the sticking cell is
    used (``same_cell``). A maximum above the detachment energy is reached by a state in which a
    free hydrogen atom is accessible, so it belongs to atomic desorption, not to recombination."""
    profiles: list[dict[str, Any]] = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for table in sorted(root.rglob("barriers_*.parquet")):
            try:
                frame = pd.read_parquet(table)
            except Exception:  # pragma: no cover - unreadable table
                continue
            tiers = {
                str(i).rsplit("@", 1)[0]: str(t)
                for i, t in zip(frame["identifier"], frame["tier"], strict=False)
            }
            for key, prof in _profiles_beside(table).items():
                if key.startswith("basal/") and key in tiers:
                    profiles.append({**prof, "_tier": tiers[key], "_file": str(table)})
    out: list[dict[str, Any]] = []
    for prof in profiles:
        name = prof["pathway"].rsplit("/", 1)[-1]
        if name not in ("ortho_recomb", "para_recomb"):
            continue
        monos = [
            m
            for m in profiles
            if m["pathway"].endswith("/monomer_stick")
            and m["_tier"] == prof["_tier"]
            and abs(float(m["E_H_eV"]) - float(prof["E_H_eV"])) < 1e-9
        ]
        if not monos:
            continue
        mono = sorted(monos, key=lambda m: m["E_substrate_eV"] != prof["E_substrate_eV"])[0]
        for method, label in (("constrained_scan", None), (REFINED_METHOD, "refined")):
            r = (prof.get("methods") or {}).get(method) or {}
            mr = (mono.get("methods") or {}).get(method) or {}
            if r.get("barrier_from_initial_eV") is None or r.get("saddle_located"):
                continue
            if label is None:
                e = (prof["E_substrate_eV"], prof["E_H_eV"], prof["E_initial_eV"])
                em = (mono["E_substrate_eV"], mono["E_H_eV"], mono["E_initial_eV"])
            else:
                if not mr or mr.get("E_initial_eV") is None:
                    continue
                e = (r["E_substrate_eV"], r["E_H_eV"], r["E_initial_eV"])
                em = (mr["E_substrate_eV"], mr["E_H_eV"], mr["E_initial_eV"])
            dimer_binding = e[0] + 2.0 * e[1] - e[2]
            monomer_binding = em[0] + em[1] - em[2]
            e_det = dimer_binding - monomer_binding
            e_max = float(r["barrier_from_initial_eV"])
            out.append(
                {
                    "tier": prof["_tier"],
                    "pathway": prof["pathway"],
                    "method": method,
                    "path_maximum_eV": e_max,
                    "detachment_energy_eV": float(e_det),
                    "maximum_minus_detachment_eV": float(e_max - e_det),
                    "monomer_binding_eV": float(monomer_binding),
                    "monomer_pathway": mono["pathway"],
                    "same_cell": bool(mono["E_substrate_eV"] == prof["E_substrate_eV"]),
                    "belongs_to": "atomic desorption" if e_max >= e_det else "recombination",
                    "source_file": prof["_file"],
                }
            )
    # a profile written into two tables (the scan table and the saddle table) is one record
    unique: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for d in out:
        unique.setdefault((d["tier"], d["pathway"], d["method"], round(d["path_maximum_eV"], 6)), d)
    return sorted(unique.values(), key=lambda d: (d["tier"], d["pathway"], d["method"]))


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
    tier: str = "T2",
) -> dict[str, dict[str, Any]]:
    """Per class, the mean Tier-1 minus ``tier`` difference over the requested pathways paired
    under ``rule`` (best-ranked record of each tier), its spread (0.1 eV for a single pair) and
    the differences (the class-offset calibration of C3 applied to barriers), with the
    pathways whose ``tier`` member comes from a run in the verification-tier configuration
    (``verification_configuration_pairs``)."""
    by_cls: dict[str, dict[str, float]] = {}
    verify_pairs: dict[str, list[str]] = {}
    for req in {r.key: r for r in requests}.values():
        cands = [r for r in records if _matches(r, req)]
        t1 = sorted((r for r in cands if r.tier == "T1" and pairable(r, rule)), key=_rank)
        tt = sorted((r for r in cands if r.tier == tier and pairable(r, rule)), key=_rank)
        if t1 and tt:
            by_cls.setdefault(req.site_class, {})[req.key] = t1[0].value_eV - tt[0].value_eV
            if "verify" in (t1[0].configuration_tier, tt[0].configuration_tier):
                verify_pairs.setdefault(req.site_class, []).append(req.key)
    out: dict[str, dict[str, Any]] = {}
    for cls, d in sorted(by_cls.items()):
        arr = np.asarray(list(d.values()), dtype=float)
        out[cls] = {
            "mean_eV": float(arr.mean()),
            "spread_eV": float(arr.std(ddof=1)) if len(arr) > 1 else SINGLE_PAIR_SPREAD_EV,
            "n_pairs": len(arr),
            "differences_eV": d,
            "pairing_rule": rule,
            "tier": tier,
            "verification_configuration_pairs": sorted(verify_pairs.get(cls, [])),
        }
    return out


def pooled_offset(offsets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    """The calibration of a class without a pair at a tier from the class offsets of that tier
    (module docstring, classes without a Tier-1 pair): the mean over every pair of every class,
    the pooled within-class spread of the pairs (``SINGLE_PAIR_SPREAD_EV`` when no class has two),
    and the between-class standard deviation of the class offset, by the method of moments over
    the class means once two classes are paired (floored as in the binding-energy calibration)
    and ``CLASS_OFFSET_PRIOR_SD_EV`` while one class is."""
    if not offsets:
        return None
    diffs = [float(v) for o in offsets.values() for v in o["differences_eV"].values()]
    ss, df = 0.0, 0
    for o in offsets.values():
        a = np.asarray(list(o["differences_eV"].values()), dtype=float)
        ss += float(((a - a.mean()) ** 2).sum())
        df += len(a) - 1
    within = float(np.sqrt(ss / df)) if df else SINGLE_PAIR_SPREAD_EV
    if len(offsets) >= 2:
        means = np.asarray([o["mean_eV"] for o in offsets.values()], dtype=float)
        counts = np.asarray([o["n_pairs"] for o in offsets.values()], dtype=float)
        tau2 = max(float(np.var(means, ddof=1)) - float(np.mean(within**2 / counts)), 1e-6)
        between, source = float(np.sqrt(tau2)), "method of moments over the class means"
    else:
        between, source = CLASS_OFFSET_PRIOR_SD_EV, "prior scale of the class offset (one class)"
    return {
        "mean_eV": float(np.mean(diffs)),
        "within_class_sd_eV": within,
        "between_class_sd_eV": between,
        "between_class_sd_source": source,
        "n_pairs": len(diffs),
        "classes": sorted(offsets),
        "verification_configuration_pairs": sorted(
            k for o in offsets.values() for k in o.get("verification_configuration_pairs", [])
        ),
    }


def barrier_calibration(
    records: Sequence[BarrierRecord],
    requests: Iterable[BarrierRequest],
    rule: str = PAIRING_REGISTERED,
) -> dict[str, dict[str, Any]]:
    """Per calibrated tier, the class offsets of the classes paired with Tier 1 and the pooled
    offset of the classes that are not (module docstring)."""
    requests = list(requests)
    out: dict[str, dict[str, Any]] = {}
    for tier in CALIBRATED_TIERS:
        offs = class_offsets(records, requests, rule, tier)
        out[tier] = {"classes": offs, "pooled": pooled_offset(offs)}
    return out


def tier3_validation(
    records: Sequence[BarrierRecord],
    requests: Iterable[BarrierRequest],
    rule: str = PAIRING_REGISTERED,
) -> dict[str, dict[str, Any]]:
    """Per class with a Tier-3 record of a requested pathway, the per-class validation of its
    Tier-3 barriers against Tier 1 (module docstring, admission of Tier-3 values). Each pair of
    the class (Tier-1 minus Tier-3 difference of a requested pathway under ``rule``) is held out
    in turn and predicted by the mean of the others, with the predictive interval of a new
    observation from a normal sample, mean +- t(n-2) s sqrt(1 + 1/(n-1)); the class passes when
    it holds at least ``TIER3_VALIDATION_MIN_PAIRS`` pairs and the intervals cover a fraction of
    the held-out differences within ``TIER3_VALIDATION_MIN_COVERAGE`` to
    ``TIER3_VALIDATION_MAX_COVERAGE`` (which needs ``TIER3_VALIDATION_FEWEST_PASSING_PAIRS``)."""
    from scipy import stats

    requests = list(requests)
    offsets = class_offsets(records, requests, rule, "T3")
    wanted = {(q.site_class, q.name) for q in requests}
    classes = {r.site_class for r in records if r.tier == "T3" and (r.site_class, r.name) in wanted}
    out: dict[str, dict[str, Any]] = {}
    for cls in sorted(classes | set(offsets)):
        diffs = dict((offsets.get(cls) or {}).get("differences_eV") or {})
        n = len(diffs)
        entry: dict[str, Any] = {
            "n_pairs": n,
            "differences_eV": diffs,
            "pairing_rule": rule,
            "min_pairs": TIER3_VALIDATION_MIN_PAIRS,
            "level": TIER3_VALIDATION_LEVEL,
            "min_coverage": TIER3_VALIDATION_MIN_COVERAGE,
            "max_coverage": TIER3_VALIDATION_MAX_COVERAGE,
            "fewest_passing_pairs": TIER3_VALIDATION_FEWEST_PASSING_PAIRS,
            "held_out": [],
            "coverage": None,
        }
        if n < TIER3_VALIDATION_MIN_PAIRS:
            entry["passed"] = False
            entry["reason"] = (
                f"{n} Tier-1/Tier-3 pair(s), fewer than the {TIER3_VALIDATION_MIN_PAIRS} a "
                "per-class validation needs"
            )
            out[cls] = entry
            continue
        keys = list(diffs)
        vals = np.asarray([diffs[k] for k in keys], dtype=float)
        tq = float(stats.t.ppf(0.5 + TIER3_VALIDATION_LEVEL / 2.0, n - 2))
        covered = 0
        for i, k in enumerate(keys):
            rest = np.delete(vals, i)
            mean, sd = float(rest.mean()), float(rest.std(ddof=1))
            half = tq * sd * float(np.sqrt(1.0 + 1.0 / len(rest)))
            inside = bool(abs(vals[i] - mean) <= half)
            covered += inside
            entry["held_out"].append(
                {
                    "pathway": k,
                    "difference_eV": float(vals[i]),
                    "predicted_eV": mean,
                    "half_width_eV": half,
                    "covered": inside,
                }
            )
        coverage = covered / n
        entry["coverage"] = coverage
        entry["passed"] = _in_coverage_band(covered, n)
        band = (
            f"the band {TIER3_VALIDATION_MIN_COVERAGE:.2f} to {TIER3_VALIDATION_MAX_COVERAGE:.2f}"
        )
        if entry["passed"]:
            verdict = f"inside {band}"
        elif coverage > TIER3_VALIDATION_MAX_COVERAGE:
            verdict = f"above {band}: intervals too wide to be calibrated"
        else:
            verdict = f"below {band}: intervals overconfident"
        if n < TIER3_VALIDATION_FEWEST_PASSING_PAIRS:
            verdict += (
                f"; no count of {n} pairs lies in the band, which needs "
                f"{TIER3_VALIDATION_FEWEST_PASSING_PAIRS}"
            )
        entry["reason"] = (
            f"leave-one-out coverage {covered}/{n} at the {TIER3_VALIDATION_LEVEL:.0%} level, "
            f"{verdict}"
        )
        out[cls] = entry
    return out


def _admitted(rec: BarrierRecord, validation: Mapping[str, Mapping[str, Any]] | None) -> bool:
    """Whether a record may enter the selection under the per-class validation (``None``: every
    record, for quantities that enter no estimate)."""
    if validation is None or rec.tier not in VALIDATED_TIERS:
        return True
    return bool((validation.get(rec.site_class) or {}).get("passed", False))


def tier3_withheld(
    records: Sequence[BarrierRecord],
    requests: Iterable[BarrierRequest],
    validation: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Per requested pathway with a Tier-3 record withheld by the per-class validation, the
    records withheld, the record the selection would take without the validation and the one it
    takes (None: no estimate, the class takes the barrier prior)."""
    out: list[dict[str, Any]] = []
    for req in {q.key: q for q in requests}.values():
        cands = [r for r in records if _matches(r, req)]
        held = [r for r in cands if not _admitted(r, validation)]
        if not held:
            continue
        ungated = sorted(cands, key=_rank)[0]
        admitted = sorted((r for r in cands if _admitted(r, validation)), key=_rank)
        gated = admitted[0] if admitted else None
        out.append(
            {
                "pathway": req.key,
                "site_class": req.site_class,
                "withheld": [
                    {
                        "record": f"{r.pathway}@{r.method}",
                        "engine": r.engine,
                        "value_eV": r.value_eV,
                        "saddle_located": r.saddle_located,
                        "source_file": r.source_file,
                    }
                    for r in sorted(held, key=_rank)
                ],
                "without_validation": f"{ungated.tier} {ungated.pathway}@{ungated.method}",
                "with_validation": None
                if gated is None
                else f"{gated.tier} {gated.pathway}@{gated.method}",
                "selection_changed": gated is not ungated,
            }
        )
    return out


def estimate_barriers(
    records: Sequence[BarrierRecord],
    requests: Iterable[BarrierRequest],
    tier1_queue: set[str] | None = None,
    tier_systematic: dict[str, float] | None = None,
    discrepancy: dict[str, dict[str, Any]] | None = None,
    rule: str = PAIRING_REGISTERED,
    calibration: Mapping[str, Mapping[str, Any]] | None = None,
    validation: Mapping[str, Mapping[str, Any]] | None = None,
    admit_unvalidated_tier3: bool = False,
) -> dict[str, BarrierEstimate]:
    """The barrier estimate of every request that has an admitted record (see the module
    docstring). ``discrepancy`` (from ``tier_discrepancy`` over every record) adds the measured
    inter-tier discrepancy of the estimate's tier where no calibration applies; ``rule`` selects
    the pairs of the class offsets; ``calibration`` (``barrier_calibration``) is computed from
    ``records`` and the requests that have a record when not given; ``validation``
    (``tier3_validation``) decides the admission of Tier-3 records and is computed from
    ``records`` and ``requests`` when not given. ``admit_unvalidated_tier3`` admits every record,
    for a quantity reported beside the decisions that enters no estimate (a Tier-3 tube set, the
    per-tier graphene limit)."""
    tier1_queue = set(tier1_queue or ())
    requests = list(requests)
    if admit_unvalidated_tier3:
        validation = None
    elif validation is None:
        validation = tier3_validation(records, requests, rule)
    chosen: dict[str, tuple[BarrierRequest, BarrierRecord, list[BarrierRecord]]] = {}
    for req in requests:
        cands = [r for r in records if _matches(r, req)]
        admitted = [r for r in cands if _admitted(r, validation)]
        if not admitted:
            continue
        best = sorted(admitted, key=_rank)[0]
        chosen[req.key] = (req, best, cands)
    # Class offsets of each calibrated tier from its pairs with Tier 1 over the chosen set, and
    # the pooled offset of the classes without a pair.
    if calibration is None:
        calibration = barrier_calibration(records, [c[0] for c in chosen.values()], rule)
    out: dict[str, BarrierEstimate] = {}
    for key, (req, best, cands) in chosen.items():
        flags: list[str] = []
        value = best.value_eV
        sigma = best.sigma_eV if best.saddle_located else max(best.sigma_eV, UNLOCATED_SIGMA_EV)
        offset = 0.0
        calibrated = best.tier == "T1"
        if not best.saddle_located:
            flags.append("path_maximum_not_a_saddle")
        if best.maximum_at_product:
            flags.append("path_maximum_at_product_state")
        if best.product_reached is False:
            flags.append("product_not_reached")
        cal = calibration.get(best.tier) or {}
        own = (cal.get("classes") or {}).get(req.site_class)
        pooled = cal.get("pooled")
        class_shared = 0.0
        if best.tier == "T1":
            flags.append("tier1_anchor")
        elif own is not None:
            value = best.value_eV + own["mean_eV"]
            offset = own["mean_eV"]
            sigma = float(np.hypot(sigma, own["spread_eV"]))
            calibrated = True
            flags.append(f"class_offset_from_{own['n_pairs']}_tier1_pair(s)")
        elif pooled is not None:
            value = best.value_eV + pooled["mean_eV"]
            offset = pooled["mean_eV"]
            sigma = float(np.hypot(sigma, pooled["within_class_sd_eV"]))
            class_shared = float(pooled["between_class_sd_eV"])
            calibrated = True
            flags.append(f"class_offset_pooled_from_{pooled['n_pairs']}_tier1_pair(s)")
        else:
            flags.append(f"{best.tier.lower()}_uncalibrated")
        extra = 0.0
        disc = (discrepancy or {}).get(best.tier)
        if disc and not calibrated and disc.get("extra_sd_eV", 0.0) > 0.0:
            extra = float(disc["extra_sd_eV"])
            sigma = float(np.hypot(sigma, extra))
            flags.append(
                f"{best.tier.lower()}_discrepancy_against_{disc['against'].lower()}_propagated"
            )
        if req.name in tier1_queue and best.tier != "T1":
            flags.append("tier1_pending")
        # a value from, or calibrated by pairs from, the verification-tier configuration
        applied = None if best.tier == "T1" else own if own is not None else pooled
        if best.configuration_tier == "verify" or (
            applied is not None and applied.get("verification_configuration_pairs")
        ):
            flags.append(VERIFICATION_CONFIGURATION_FLAG)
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
            sigma_class_shared_eV=class_shared,
            configuration_tier=best.configuration_tier,
        )
    return out


def tier1_settled_without_value(set_aside: Iterable[Mapping[str, Any]]) -> set[str]:
    """Keys (class/name) of the pathways whose Tier-1 saddle search ran without a verified saddle
    and whose Tier-1 path maxima were set aside by the validity test: settled at Tier 1 with no
    value there, so that they enter from the next tier through its calibration."""
    out = set()
    for a in set_aside:
        if a.get("tier") == "T1" and a.get("saddle_search") is False:
            parts = str(a["pathway"]).split("/")
            out.add(f"{parts[0]}/{parts[-1]}")
    return out


def tier1_saddles_pending(
    estimates: Mapping[str, BarrierEstimate],
    tier1_queue: Iterable[str],
    settled_without_value: Iterable[str] = (),
) -> list[str]:
    """The estimates of the designated Tier-1 pathways (``tier1_queue``) whose registered value is
    not yet settled (manual C2, barrier value of the registered decisions): those without a
    Tier-1 record, and those whose Tier-1 value is a path maximum on which the Tier-1 saddle search
    has not run. A verified saddle settles a pathway, and so does a search that found none, the
    flagged path maximum then being the registered fallback, or, where that path maximum fails the
    validity test (``settled_without_value``, from ``tier1_settled_without_value``), the value of
    the next tier through its calibration."""
    queue = set(tier1_queue)
    settled = set(settled_without_value)
    out = []
    for key, e in estimates.items():
        name = key.split("/", 1)[1].split("@", 1)[0] if "/" in key else key
        if name not in queue:
            continue
        if e.tier != "T1" and f"{key.split('/', 1)[0]}/{name}" in settled:
            continue
        if e.tier != "T1" or (not e.saddle_located and e.saddle_search is None):
            out.append(key)
    return sorted(out)


def tier_systematics(tier_systematic: dict[str, float] | None = None) -> dict[str, float]:
    return dict(tier_systematic or TIER_SYSTEMATIC_EV)


__all__ = [
    "BARRIER_ROOTS",
    "BarrierEstimate",
    "BarrierRecord",
    "BarrierRequest",
    "CALIBRATED_TIERS",
    "CHANNEL_LIMIT_A",
    "CHANNEL_RADII_SENSITIVITY_A",
    "CHANNEL_SENSITIVITY_DIR",
    "CHANNEL_SENSITIVITY_RADIUS_A",
    "DISCREPANCY_REFERENCE",
    "DISCREPANCY_REFERENCE_TIER3_FALLBACK",
    "CLASS_OFFSET_PRIOR_SD_EV",
    "CONFIGURATION_PREFERENCE",
    "CONFIGURATION_TIERS",
    "FIRST_SCAN_CONSTRUCTION",
    "PAIRING_LOCATED",
    "PAIRING_REGISTERED",
    "PAIRING_RULES",
    "PAIR_SCAN_CONSTRUCTION",
    "TIER3_VALIDATION_FEWEST_PASSING_PAIRS",
    "TIER3_VALIDATION_LEVEL",
    "TIER3_VALIDATION_MAX_COVERAGE",
    "TIER3_VALIDATION_MIN_COVERAGE",
    "TIER3_VALIDATION_MIN_PAIRS",
    "TIER_SYSTEMATIC_EV",
    "UNLOCATED_SIGMA_EV",
    "VALIDATED_TIERS",
    "VERIFICATION_CONFIGURATION_FLAG",
    "apply_saddle_verdicts",
    "barrier_calibration",
    "active_channel_limit",
    "channel_limit",
    "channel_radius_verdicts",
    "channel_violation",
    "class_offsets",
    "detachment_test",
    "discrepancy_components",
    "estimate_barriers",
    "fewest_passing_pairs",
    "load_barrier_records",
    "pairable",
    "paired_differences",
    "path_maxima_set_aside",
    "path_maximum_failure",
    "pathway_type",
    "pooled_offset",
    "set_aside_path_maxima",
    "tier1_barrier_queue",
    "tier1_saddles_pending",
    "tier1_settled_without_value",
    "tier3_validation",
    "tier3_withheld",
    "tier_discrepancy",
    "tier_systematics",
]

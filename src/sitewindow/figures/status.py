"""Preliminary status of the results, assembled from the registries and the result files: the
pending Tier-1 anchors and barrier scans, the cluster-edge barrier source, the barrier priors, the
hypothesis flags and the benchmark decisions that depend on pending inputs. Captions and the
manuscript macros state the status from these flags."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from sitewindow import paths

ROOT = paths.results()


def _load(p: Path) -> dict[str, Any]:
    return paths.without_label(json.loads(p.read_text())) if p.exists() else {}


def preliminary_flags() -> dict[str, str]:
    """Flag key -> statement, from the registries and the result files present."""
    flags: dict[str, str] = {}
    kin = _load(ROOT / "kinetics_report.json")
    ev = _load(ROOT / "evaluation" / "evaluation_report.json")
    hyp = _load(ROOT / "evaluation" / "hypotheses.json")
    cal = _load(ROOT / "calibration_report.json")
    reg = (
        yaml.safe_load(Path("data/registry/tier1_anchors.yaml").read_text())
        if Path("data/registry/tier1_anchors.yaml").exists()
        else {}
    )
    n_reg = len(reg.get("anchors", []))
    n_done = cal.get("anchors", {}).get("n_anchor_configurations")
    if n_done is not None and n_reg:
        # the physisorption anchors check the potential tier and do not enter the calibration
        n_reg_p = len(reg.get("physisorption_anchors", []))
        man = _load(paths.processed() / "tier1" / "anchors_manifest_tier1.json")
        n_done_p = man.get("n_physisorption_anchors", 0)
        physi = f" and {n_done_p} of {n_reg_p} physisorption" if n_reg_p else ""
        flags["anchors"] = (
            f"Tier-1 anchors: {n_done} of {n_reg} chemisorption{physi} computed; "
            "the calibration is rerun as they land"
        )
    awaiting = [
        c["site_class"]
        for c in cal.get("class_status", [])
        if c.get("status") == "awaiting_anchors"
    ]
    if awaiting:
        flags["anchors_awaiting"] = "classes awaiting their first Tier-1 anchor: " + ", ".join(
            awaiting
        )
    t1 = kin.get("tier1", {})
    if t1 and not t1.get("records_present", False):
        flags["tier1_barriers"] = (
            "Tier-1 barrier scans pending ("
            + ", ".join(sorted(t1.get("queue", [])))
            + "); the barriers of those pathways are uncalibrated Tier-2 values"
        )
    cov = kin.get("coverage_regimes", {}).get("basal", {}).get("saturated", {})
    src = cov.get("cluster_edge_barrier_source", {})
    if src.get("kind") == "bracket":
        flags["cluster_edge"] = (
            "cluster-edge barrier bracketed between the para dimer and the graphane pair; its pathways are computing"
        )
    elif src.get("kind") == "computed":
        tiers = ", ".join(src.get("tiers", []))
        flags["cluster_edge"] = (
            f"cluster-edge barriers of the sheet at {tiers}; every other tier is pending"
        )
    pend = ev.get("pending_inputs", {})
    if pend.get("classes_without_computed_release_pathway"):
        flags["barrier_prior"] = (
            "classes releasing through the uniform barrier prior for want of a computed pathway: "
            + ", ".join(pend["classes_without_computed_release_pathway"])
        )
    for h, v in (ev.get("hypotheses") or {}).items():
        if v.get("preliminary"):
            flags[f"hypothesis_{h}"] = f"{h} preliminary ({'; '.join(v.get('depends_on') or [])})"
    val = _load(paths.results("verify") / "validation_report.json")
    for b in val.get("benchmarks", []):
        if b.get("provisional"):
            flags[f"benchmark_{b['id']}"] = f"benchmark {b['id']} provisional: " + "; ".join(
                b.get("provisional_reasons") or []
            )
        elif "pending" in str(b.get("summary", "")).lower():
            flags[f"benchmark_{b['id']}"] = (
                f"benchmark {b['id']} decided on Tier-2 barriers and rerun when the Tier-1 scans land"
            )
    pending_saddles = (kin.get("provisional_inputs") or {}).get("tier1_verified_saddles_pending")
    if pending_saddles:
        flags["tier1_saddles"] = (
            "Tier-1 verified saddles pending ("
            + ", ".join(pending_saddles)
            + "); the barriers of those pathways are path maxima or uncalibrated lower-tier values"
        )
    verify_cfg = (kin.get("provisional_inputs") or {}).get(
        "barriers_from_verification_configuration"
    )
    if verify_cfg:
        flags["verification_configuration"] = (
            f"{len(verify_cfg)} barriers come from runs in the verification-tier configuration "
            "(9 x 9 sheets); a verification-tier value cannot settle a full-tier decision, and the "
            "full-tier barrier runs are pending"
        )
    zpb = ev.get("zero_point_binding_bound") or {}
    if zpb.get("status") == "pending":
        lo, hi = zpb.get("bound_eV", [None, None])
        flags["zero_point_binding"] = (
            "zero-point correction of the binding energies pending (class-level C-H stretch "
            f"correction of the Tier-1 anchors, bounded by {lo:+.2f} to {hi:+.2f} eV per H); the "
            "binding energies carry none until it is computed"
        )
    zp = (kin.get("provisional_inputs") or {}).get("zero_point_barriers")
    if kin and zp != "applied":
        flags["zero_point"] = (
            "zero-point corrections pending: the H barriers are electronic and the D barriers carry "
            "the 0.040 eV baseline shift until the Tier-1 corrections at the verified saddles are applied"
        )
    if (
        hyp.get("H4", {})
        .get("flat_sheet_release_473K", {})
        .get("regime", "")
        .startswith("saturated")
    ):
        flags["coverage_model"] = (
            "the saturation pathways rest on the coverage model whose edge fraction and nucleation prior are unanchored assumptions"
        )
    if ev.get("classes"):
        from sitewindow.figures.data import Results
        from sitewindow.figures.statements import own_flag, proxy_flag

        R = Results()
        for key, text in (("tube_proxy", proxy_flag(R)), ("tube_own", own_flag(R))):
            if text:
                flags[key] = text
    return flags


FLAG_FAMILIES: dict[str, tuple[str, ...]] = {
    # a result that depends on the Tier-1 barriers depends on their verified saddles and on the
    # zero-point corrections at those saddles as well (manual C2, barrier value of the decisions),
    # and on the configuration tier of the lower-tier barriers it uses (manual Section 16)
    "tier1_barriers": (
        "tier1_barriers",
        "tier1_saddles",
        "zero_point",
        "verification_configuration",
    ),
}


def expand_flag_keys(keys: list[str] | tuple[str, ...]) -> list[str]:
    """The flag keys with every family key replaced by its members, in order, without repeats."""
    out: list[str] = []
    for k in keys:
        for m in FLAG_FAMILIES.get(k, (k,)):
            if m not in out:
                out.append(m)
    return out


def flags_for(keys: list[str]) -> list[str]:
    f = preliminary_flags()
    return [f[k] for k in expand_flag_keys(keys) if k in f]


__all__ = ["FLAG_FAMILIES", "expand_flag_keys", "flags_for", "preliminary_flags"]

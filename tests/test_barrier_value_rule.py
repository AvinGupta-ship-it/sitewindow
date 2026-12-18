"""The barrier value of the registered decisions (manual C2): a verified saddle wherever the
search finds one, the flagged path maximum only where it ran and found none; the registered
registry of the tube exterior ortho pathway; the zero-point convention of the benchmarks and the
bound on the pending zero-point correction of the binding energies (manual C7, C8)."""

import json

import numpy as np
import pandas as pd
import pytest

from sitewindow.atomistic.workflows.barriers import registered_ortho
from sitewindow.evaluate import zero_point as zp
from sitewindow.evaluate.hypotheses import ZERO_POINT_BINDING_PENDING, h1_statement
from sitewindow.evaluate.sites import ClassLandscape, SiteEnergy
from sitewindow.kinetics import barrier_sources as bs
from sitewindow.kinetics.workflow import provisional_inputs
from sitewindow.landscape.classes import TUBE_REGISTRY_DEG, catalogue, pair_axis_angle_deg
from sitewindow.validation import runners
from sitewindow.validation.report import render_markdown


def _ortho(length):
    for cfg in catalogue()["cnt_armchair"].configurations("verify", {"length": length}):
        if cfg.name == "ortho_exterior" and cfg.substrate_name.startswith("swcnt_5_5"):
            return cfg
    raise AssertionError("no (5,5) ortho configuration")


def test_tube_ortho_pathway_takes_the_registered_angle():
    short, long_ = _ortho(3), _ortho(6)
    target = TUBE_REGISTRY_DEG["armchair"]["ortho"]
    a = [int(p[0]) for p in short.placements]
    assert pair_axis_angle_deg(short.substrate, *a) == pytest.approx(90.0, abs=1.0)
    fixed = registered_ortho(short, "armchair")
    b = [int(p[0]) for p in fixed.placements]
    assert b[0] == a[0] and pair_axis_angle_deg(fixed.substrate, *b) == pytest.approx(
        target, abs=10
    )
    assert fixed.substrate.get_distance(*b, mic=True) < 1.6
    # a configuration already at the registry is kept as it is
    assert registered_ortho(long_, "armchair") is long_


def _table(tmp_path, rows, profiles, tier="T1"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"identifier": f"{k}@{m}", "tier": tier, "engine": "gpaw:PBE", "value_eV": v,
             "sigma_eV": 0.05, "converged": c, "quantity": "E_barrier_recomb",
             "created": "2026-12-05", "settings_hash": "s"}
            for k, m, v, c in rows
        ]
    ).to_parquet(tmp_path / "barriers_full.parquet")  # fmt: skip
    (tmp_path / "barrier_profiles_full.json").write_text(json.dumps(profiles))


def test_refined_record_inherits_the_product_of_its_scan(tmp_path):
    key = "cnt_armchair/swcnt_5_5_x3/ortho_exterior_recomb"
    _table(
        tmp_path,
        [(key, "constrained_scan", 3.2, False), (key, "constrained_scan_refined", 3.1, False)],
        [
            {
                "pathway": key,
                "methods": {
                    "constrained_scan": {"product_reached": False},
                    "constrained_scan_refined": {"structures_from": "constrained_scan"},
                },
            }
        ],
    )
    recs = bs.load_barrier_records([tmp_path], path_maxima_tested=False)
    assert {r.method: r.product_reached for r in recs} == {
        "constrained_scan": False,
        "constrained_scan_refined": False,
    }


def test_saddle_tables_are_barrier_roots_and_settle_the_pending_pathways(tmp_path):
    assert any(r.endswith("saddles") for r in bs.BARRIER_ROOTS)
    ortho, para = "basal/graphene_5x5/ortho_recomb", "basal/graphene_5x5/para_recomb"
    scan = [(ortho, "constrained_scan_refined", 2.5, False), (para, "constrained_scan_refined", 1.6, False)]  # fmt: skip
    _table(tmp_path / "tier1", scan, [])
    req = [bs.BarrierRequest("basal", "ortho_recomb"), bs.BarrierRequest("basal", "para_recomb"),
           bs.BarrierRequest("basal", "graphane_pair_recomb")]  # fmt: skip
    queue = {"ortho_recomb", "para_recomb", "graphane_pair_recomb"}
    # the validity test of path maxima is not at issue here (no profiles): it is off
    recs = bs.load_barrier_records([tmp_path / "tier1"], path_maxima_tested=False)
    est = bs.estimate_barriers(recs, req, queue)
    # path maxima on which no search has run, and a pathway without a Tier-1 record: pending
    assert bs.tier1_saddles_pending(est, queue) == ["basal/ortho_recomb", "basal/para_recomb"]
    # the ortho search lands a verified saddle and the para search finds none
    _table(
        tmp_path / "saddles" / "tier1",
        # the workflow writes the primary method only: the saddle where one was verified, the
        # scan where the search found none (its verdict stays in the profile)
        [*scan, (ortho, "saddle_search_refined", 2.1, True)],
        [
            {"pathway": ortho, "methods": {"saddle_search": {"saddle_located": True}}},
            {"pathway": para, "methods": {"saddle_search": {"saddle_located": False}}},
        ],
    )
    recs = bs.load_barrier_records(
        [tmp_path / "tier1", tmp_path / "saddles"], path_maxima_tested=False
    )
    est = bs.estimate_barriers(recs, req, queue)
    assert est["basal/ortho_recomb"].value_eV == pytest.approx(2.1)
    assert est["basal/ortho_recomb"].method == "saddle_search_refined"
    para_e = est["basal/para_recomb"]
    assert para_e.method == "constrained_scan_refined" and para_e.saddle_search is False
    assert "path_maximum_not_a_saddle" in para_e.flags
    assert bs.tier1_saddles_pending(est, queue) == []
    prov = provisional_inputs({"status": "pending"}, est, {}, queue)
    assert prov["tier1_verified_saddles_pending"] == [] and prov["provisional"]


def test_zero_point_convention_follows_the_reference():
    conv = runners.ZERO_POINT_CONVENTION
    assert set(conv) == {"B1", "B2", "B5", "B6", "B12"}
    assert conv["B1"].startswith("electronic") and conv["B2"].startswith("electronic")
    assert all(conv[b].startswith("zero-point included") for b in ("B5", "B6", "B12"))
    md = render_markdown(
        {
            "benchmarks": [{"id": "B2", "passed": False, "summary": "s"}],
            "zero_point_convention": conv,
        }
    )
    assert "Zero-point convention" in md and "- B2: electronic" in md
    reasons = runners.provisional_reasons(
        {"provisional_inputs": {"tier1_verified_saddles_pending": ["basal/ortho_recomb"]}}
    )
    assert "Tier-1 verified saddles pending (basal/ortho_recomb)" in reasons


def test_stretch_correction_lies_inside_the_bound():
    lo, hi = zp.stretch_correction_range_eV()
    assert zp.ZERO_POINT_BINDING_BOUND_EV[0] <= lo < 0.0 < hi <= zp.ZERO_POINT_BINDING_BOUND_EV[1]
    grid = zp.ZERO_POINT_BINDING_GRID_EV
    assert min(grid) == zp.ZERO_POINT_BINDING_BOUND_EV[0]
    assert max(grid) == zp.ZERO_POINT_BINDING_BOUND_EV[1]


def _landscape(name, eps, status="pending"):
    return ClassLandscape(
        name=name,
        label=name,
        sites=[SiteEnergy("top", eps, 0.1, 1, "calibrated")],
        delta_mass_per_defect_amu=1.0,
        whole_material=True,
        zero_point_status=status,
    )


def _h1_table(name, p_below):
    return pd.DataFrame(
        [
            {"class": name, "x_label": "x1", "window": w, "p_D_upper_below_threshold": p_below,
             "p_D_upper_above_threshold": 1 - p_below, "D_upper_q50": 0.0, "D_upper_q95": 0.0,
             "D_q50": 0.0}
            for w in ("W1", "W2")
        ]
    )  # fmt: skip


def test_h1_depends_on_the_pending_correction_unless_the_bound_shows_otherwise():
    land = {"basal": _landscape("basal", 1.4)}
    shifted = zp.shifted_landscapes(land, 0.08)["basal"]
    assert shifted.sites[0].eps_mean_eV == pytest.approx(1.48)
    assert shifted.zero_point_binding_eV == pytest.approx(0.08)
    flagged = h1_statement(_h1_table("basal", 1.0), land)
    assert flagged["per_class"]["basal"]["depends_on"] == [ZERO_POINT_BINDING_PENDING]
    bound = {"unchanged": ["basal"], "bound_eV": [-0.02, 0.08]}
    shown = h1_statement(_h1_table("basal", 1.0), land, zero_point_bound=bound)
    entry = shown["per_class"]["basal"]
    assert not entry["preliminary"] and "unchanged over the bound" in entry["zero_point_binding"]
    applied = h1_statement(_h1_table("basal", 1.0), {"basal": _landscape("basal", 1.4, "applied")})
    assert applied["per_class"]["basal"]["depends_on"] == []
    assert np.isfinite(zp.stretch_correction_range_eV()[1])


def test_anchor_stretch_corrections_precede_the_remaining_anchors(tmp_path, monkeypatch):
    import yaml

    from sitewindow.atomistic.workflows import tier1

    reg = {
        "protocol": {"ecut_eV": 500},
        "anchors": [
            {"round": 1, "site_class": "basal", "configuration": c, "recipe": {"supercell": 3}}
            for c in ("monomer", "ortho")
        ],
    }
    path = tmp_path / "anchors.yaml"
    path.write_text(yaml.safe_dump(reg))
    out = tmp_path / "out"
    done = out / "anchors"
    done.mkdir(parents=True)
    first = next(iter(tier1.resolve_anchors(tier1.load_anchor_registry(path))))[1]
    (done / f"{tier1.anchor_tag(first)}.json").write_text("{}")
    calls: list[str] = []
    monkeypatch.setattr(tier1, "_anchor_zero_point_logged", lambda *a, **k: calls.append("zpe"))

    def fake_anchor(cfg, *a, **k):
        calls.append(f"anchor:{cfg.key}")
        raise RuntimeError("stop")

    monkeypatch.setattr(tier1, "anchor_configuration", fake_anchor)
    monkeypatch.setattr(tier1, "collect_anchor_table", lambda out_dir: {})
    tier1.run_anchor_set(
        tier1.Tier1Settings(), tmp_path / "cache", out, path, engine=object(), zero_point=True
    )
    assert calls[0] == "zpe" and calls[1].startswith("anchor:")


def test_barrier_results_carry_the_pending_saddles_and_zero_point_flags():
    from sitewindow.figures.macros import BINDING_MACRO_PREFIXES
    from sitewindow.figures.status import expand_flag_keys

    assert expand_flag_keys(("tier1_barriers", "cluster_edge", "zero_point")) == [
        "tier1_barriers",
        "tier1_saddles",
        "zero_point",
        "verification_configuration",
        "cluster_edge",
    ]
    assert expand_flag_keys(("anchors",)) == ["anchors"]
    for name in ("WfourBasalDhi", "BestWoneD", "CovOptBasalThetaFourSevenThree", "WoneUpperMax"):
        assert name.startswith(BINDING_MACRO_PREFIXES)
    assert not "PeakOneH".startswith(BINDING_MACRO_PREFIXES)


def test_h6_depends_on_the_pending_barrier_inputs():
    from sitewindow.evaluate.hypotheses import ZERO_POINT_BARRIER_PENDING, h6_statement

    mix = pd.DataFrame(
        [
            {"window": "W4_473", "material": "graphene", "E_keV": 100.0, "ID_IG_q50": 1.0,
             "p_admissible": 1.0, "D_mixture_q50": 0.0, "D_mixture_q95": 0.0,
             "D_best_single_class_q50": 0.0, "p_mixture_bound_holds": 1.0}
        ]
    )  # fmt: skip
    kin = {
        "zero_point_shift": {"status": "pending"},
        "provisional_inputs": {"tier1_verified_saddles_pending": ["basal/ortho_recomb"]},
    }
    deps = h6_statement(mix, [], kinetics_report=kin)["depends_on"]
    assert ZERO_POINT_BARRIER_PENDING in deps and "Tier-1 verified saddles pending" in deps
    applied = {"zero_point_shift": {"status": "applied"}, "provisional_inputs": {}}
    assert h6_statement(mix, [], kinetics_report=applied)["depends_on"] == []


def test_saddle_search_budget_is_the_recorded_one():
    """The budget of manual C2 (saddle-search budget): three starts in a fixed order, at most 150
    optimization steps and 100 relaxation steps per endpoint, at the tier's force tolerance."""
    import inspect

    from sitewindow.atomistic.workflows import barriers as bw
    from sitewindow.atomistic.workflows import saddles as sd

    spec = bw.BarrierSpec()
    assert (spec.saddle_attempts, spec.saddle_steps, spec.saddle_relax_steps) == (3, 150, 100)
    assert bw.SEED_ORDER == (bw.SADDLE, bw.CI_NEB, bw.CONSTRAINED_SCAN)
    assert bw.SEED_ALIASES == {"ortho_exterior_recomb": ("ortho_recomb",)}
    assert inspect.signature(sd.prfo_search).parameters["max_steps"].default == 150
    assert (sd.TRUST_START_A, sd.TRUST_MIN_A, sd.TRUST_MAX_A) == (0.10, 0.01, 0.20)
    assert (sd.RELAX_CHUNK, sd.IRC_STEP_A, sd.DELTA_A) == (25, 0.10, 0.01)
    assert sd.IMAGINARY_THRESHOLD_CM1 == 50.0
    src = inspect.getsource(bw.build_barriers)
    # the climbing image first, the seeds of the listed profiles next, the scan maximum last
    i_band = src.index('("climbing image of the band", neb_top)')
    i_seed = src.index("*saddle_seeds(pw, init, hydrogens, spec.saddle_seed_profiles")
    i_scan = src.index('("maximum of the constrained scan", scan_top)')
    assert i_band < i_seed < i_scan
    assert "candidates[: spec.saddle_attempts]" in src


def _rec(cls, name, tier, value, d=None, located=True):
    return bs.BarrierRecord(
        pathway=f"{cls}/{'swcnt' if d else 'sheet'}/{name}", site_class=cls, name=name,
        substrate="swcnt" if d else "sheet", method="saddle_search", tier=tier,
        engine="e", value_eV=value, sigma_eV=0.05, saddle_located=located,
        quantity="E_barrier_recomb", reaction_energy_eV=None, reverse_barrier_eV=None,
        diameter_nm=d, created="2026-12-06", source_file="t",
    )  # fmt: skip


def test_class_without_a_tier1_pair_takes_the_pooled_offset():
    """Manual C3 and C4 (calibration footing of the barriers): a class without a pair at its tier
    is shifted by the pooled offset of that tier, with the pooled within-class spread and the
    between-class standard deviation common to the class."""
    from sitewindow.kinetics.workflow import class_shared_draws, shared_offsets

    recs = [
        _rec("basal", "ortho_recomb", "T1", 2.5), _rec("basal", "ortho_recomb", "T2", 2.0),
        _rec("basal", "para_recomb", "T1", 1.6), _rec("basal", "para_recomb", "T2", 1.3),
        _rec("basal", "meta_recomb", "T2", 2.4),
        _rec("cnt_armchair", "ortho_exterior_recomb", "T2", 2.4, d=0.68),
        _rec("cnt_armchair", "ortho_exterior_recomb", "T2", 2.6, d=1.36),
        _rec("basal", "cluster_para_recomb", "T3", 2.8),
        _rec("basal", "ortho_recomb", "T3", 1.1),
    ]  # fmt: skip
    reqs = [
        bs.BarrierRequest("basal", "ortho_recomb"), bs.BarrierRequest("basal", "para_recomb"),
        bs.BarrierRequest("basal", "meta_recomb"),
        bs.BarrierRequest("cnt_armchair", "ortho_exterior_recomb", 0.68),
        bs.BarrierRequest("cnt_armchair", "ortho_exterior_recomb", 1.36),
        bs.BarrierRequest("basal", "cluster_para_recomb"),
    ]  # fmt: skip
    est = bs.estimate_barriers(recs, reqs)
    own = est["basal/meta_recomb"]
    assert own.value_eV == pytest.approx(2.4 + 0.4) and own.sigma_class_shared_eV == 0.0
    tube = est["cnt_armchair/ortho_exterior_recomb@d=0.68nm"]
    assert tube.value_eV == pytest.approx(2.4 + 0.4) and tube.calibrated
    assert tube.offset_applied_eV == pytest.approx(0.4)
    assert tube.sigma_class_shared_eV == pytest.approx(bs.CLASS_OFFSET_PRIOR_SD_EV)
    spread = float(np.std([0.5, 0.3], ddof=1))
    assert tube.sigma_independent_eV == pytest.approx(np.hypot(0.05, spread))
    assert tube.sigma_discrepancy_eV == 0.0
    assert any(f.startswith("class_offset_pooled_from_2") for f in tube.flags)
    # a Tier-3 barrier enters only for a class with a passed per-class validation (one pair
    # here), and then takes that class's Tier-3 offset
    assert "basal/cluster_para_recomb" not in est
    passed = {"basal": {"passed": True}}
    t3 = bs.estimate_barriers(recs, reqs, validation=passed)["basal/cluster_para_recomb"]
    assert t3.tier == "T3" and t3.value_eV == pytest.approx(2.8 + 1.4)
    # the class term is one draw per class, tier and sample, common to both tubes
    draws = class_shared_draws(est.values(), seed=3, n=200)
    assert set(draws) == {"class:cnt_armchair:T2"}
    other = est["cnt_armchair/ortho_exterior_recomb@d=1.36nm"]
    offsets = {"T2": np.zeros(200), **draws}
    assert np.array_equal(shared_offsets(tube, offsets, 200), shared_offsets(other, offsets, 200))
    with pytest.raises(KeyError):
        shared_offsets(tube, {"T2": np.zeros(200)}, 200)
    # with two paired classes the between-class spread comes from their means
    recs2 = [*recs, _rec("monovacancy", "dangling_pair_recomb", "T1", 3.0),
             _rec("monovacancy", "dangling_pair_recomb", "T2", 1.5)]  # fmt: skip
    cal = bs.barrier_calibration(
        recs2, [*reqs, bs.BarrierRequest("monovacancy", "dangling_pair_recomb")]
    )
    pooled = cal["T2"]["pooled"]
    assert pooled["classes"] == ["basal", "monovacancy"] and pooled["n_pairs"] == 3
    assert pooled["mean_eV"] == pytest.approx(np.mean([0.5, 0.3, 1.5]))
    assert "moments" in pooled["between_class_sd_source"]
    # without any pair the barrier stays uncalibrated and carries the measured discrepancy
    alone = bs.estimate_barriers(
        [recs[5]], [reqs[3]], discrepancy={"T2": {"against": "T1", "extra_sd_eV": 0.5}}
    )["cnt_armchair/ortho_exterior_recomb@d=0.68nm"]
    assert not alone.calibrated and alone.sigma_discrepancy_eV == 0.5


def test_anchor_stretch_corrections_alone(tmp_path, monkeypatch):
    """The stretch corrections of the completed anchors run on their own, before any further
    anchor (manual C4, queue order of the zero-point corrections)."""
    import yaml

    from sitewindow.atomistic.workflows import tier1

    reg = {
        "protocol": {"ecut_eV": 500},
        "anchors": [
            {"round": 1, "site_class": "basal", "configuration": c, "recipe": {"supercell": 3}}
            for c in ("monomer", "ortho")
        ],
    }
    path = tmp_path / "anchors.yaml"
    path.write_text(yaml.safe_dump(reg))
    calls: list[str] = []
    monkeypatch.setattr(tier1, "_anchor_zero_point_logged", lambda *a, **k: calls.append("zpe"))
    monkeypatch.setattr(
        tier1, "anchor_configuration", lambda cfg, *a, **k: calls.append(f"anchor:{cfg.key}")
    )
    res = tier1.run_anchor_set(
        tier1.Tier1Settings(), tmp_path / "c", tmp_path / "o", path, engine=object(),
        zero_point_only=True,
    )  # fmt: skip
    assert calls == ["zpe"] and [p["status"] for p in res["plan"]] == ["pending", "pending"]


def test_full_tier_record_breaks_a_tie_with_a_verification_tier_record():
    """Manual C4 (configuration tier in the selection): of two records equal in product status,
    tier, saddle status and method, the full-tier one is taken whatever the order in which the
    tables are read, in the estimate and in the pairs of the class offsets; a better record from
    the verification tier on any earlier key is still taken."""
    from dataclasses import replace

    def at(rec, config, substrate):
        return replace(
            rec,
            pathway=f"{rec.site_class}/{substrate}/{rec.name}",
            substrate=substrate,
            source_file=f"data/{config}/barriers_{config}.parquet",
        )

    hop = _rec("basal", "monomer_hop", "T2", 0.951)
    verify, full = at(hop, "verify", "graphene_9x9"), at(hop, "full", "graphene_12x12")
    unnamed = replace(hop, value_eV=0.9)
    assert bs._rank(full) < bs._rank(verify) < bs._rank(unnamed)
    assert bs.CONFIGURATION_PREFERENCE == ("full", "verify")
    req = [bs.BarrierRequest("basal", "monomer_hop")]
    for order in ([verify, full], [full, verify], [unnamed, verify, full]):
        e = bs.estimate_barriers(order, req)["basal/monomer_hop"]
        assert e.configuration_tier == "full" and e.value_eV == pytest.approx(0.951)
        assert bs.VERIFICATION_CONFIGURATION_FLAG not in e.flags
    # the key only breaks ties: a located saddle from the verification tier is taken before a
    # full-tier path maximum, and a Tier-1 record before either
    scan = replace(full, saddle_located=False, value_eV=1.2)
    e = bs.estimate_barriers([scan, verify], req)["basal/monomer_hop"]
    assert e.configuration_tier == "verify" and bs.VERIFICATION_CONFIGURATION_FLAG in e.flags
    t1 = at(_rec("basal", "monomer_hop", "T1", 1.05), "verify", "graphene_9x9")
    assert bs.estimate_barriers([full, t1], req)["basal/monomer_hop"].tier == "T1"
    # the pair of a class offset takes the full-tier member of a tie at each tier
    t1_full = at(_rec("basal", "para_recomb", "T1", 1.6), "full", "graphene_12x12")
    t2 = _rec("basal", "para_recomb", "T2", 1.3)
    t2_verify, t2_full = (
        at(t2, "verify", "graphene_9x9"),
        at(replace(t2, value_eV=1.4), "full", "graphene_12x12"),
    )
    para = [bs.BarrierRequest("basal", "para_recomb")]
    for order in ([t2_verify, t2_full, t1_full], [t1_full, t2_full, t2_verify]):
        off = bs.class_offsets(order, para)["basal"]
        assert off["mean_eV"] == pytest.approx(0.2)
        assert off["verification_configuration_pairs"] == []


def test_verification_configuration_barriers_mark_the_kinetics_provisional():
    """Manual Section 16 and C4: a barrier from a run in the verification-tier configuration is
    flagged, listed among the provisional inputs, and makes the kinetics benchmarks provisional
    and the kinetics hypotheses dependent; a full-tier record carries none of this."""
    from dataclasses import replace

    from sitewindow.evaluate.hypotheses import (
        VERIFICATION_CONFIGURATION_PENDING,
        _kinetics_dependencies,
    )

    verify = replace(
        _rec("basal", "para_recomb", "T2", 1.3), source_file="data/verify/barriers_verify.parquet"
    )
    full = replace(
        _rec("basal", "ortho_recomb", "T1", 1.9), source_file="data/tier1/barriers_full.parquet"
    )
    assert verify.configuration_tier == "verify" and full.configuration_tier == "full"
    assert _rec("basal", "para_recomb", "T2", 1.3).configuration_tier == ""
    est = bs.estimate_barriers(
        [verify, full],
        [bs.BarrierRequest("basal", "para_recomb"), bs.BarrierRequest("basal", "ortho_recomb")],
    )
    para, ortho = est["basal/para_recomb"], est["basal/ortho_recomb"]
    assert bs.VERIFICATION_CONFIGURATION_FLAG in para.flags and para.configuration_tier == "verify"
    assert bs.VERIFICATION_CONFIGURATION_FLAG not in ortho.flags
    prov = provisional_inputs({"status": "applied"}, est, {}, tier1_queue=[])
    assert prov["barriers_from_verification_configuration"] == ["basal/para_recomb"]
    assert prov["provisional"]
    report = {"provisional_inputs": prov}
    reasons = runners.provisional_reasons(report)
    assert reasons == [
        "1 barriers from the verification-tier configuration (full-tier barrier runs pending)"
    ]
    assert VERIFICATION_CONFIGURATION_PENDING in _kinetics_dependencies(
        {**report, "zero_point_shift": {"status": "applied"}}
    )
    only_full = provisional_inputs({"status": "applied"}, {"basal/ortho_recomb": ortho}, {}, [])
    assert not only_full["barriers_from_verification_configuration"]
    assert not only_full["provisional"]
    # A full-tier tube value calibrated by the pooled offset of a pair with a verification-tier
    # member is flagged as well; with full-tier pairs only, it is not.
    full_t2 = "data/full/barriers_full.parquet"
    tube = replace(
        _rec("cnt_armchair", "ortho_exterior_recomb", "T2", 2.4, d=0.68), source_file=full_t2
    )
    para_t1 = replace(_rec("basal", "para_recomb", "T1", 1.6), source_file=full_t2)
    tube_req = [bs.BarrierRequest("cnt_armchair", "ortho_exterior_recomb", 0.68)]
    reqs = [bs.BarrierRequest("basal", "para_recomb"), *tube_req]
    key = "cnt_armchair/ortho_exterior_recomb@d=0.68nm"
    mixed = bs.estimate_barriers([para_t1, verify, tube], reqs)[key]
    assert mixed.configuration_tier == "full" and mixed.calibrated
    assert bs.VERIFICATION_CONFIGURATION_FLAG in mixed.flags
    clean = bs.estimate_barriers([para_t1, replace(verify, source_file=full_t2), tube], reqs)[key]
    assert clean.calibrated and bs.VERIFICATION_CONFIGURATION_FLAG not in clean.flags


def test_scan_rising_to_its_product_takes_the_product_state_as_its_maximum():
    """Manual C4 (path maximum of a scan that rises to its product): a recombination scan that
    reaches its product with every converged point below the product state enters with the
    reaction energy as its path maximum, flagged; a scan with an interior maximum, a located
    saddle, a path that ends in another product and a pathway that is not a recombination keep
    their values."""
    from dataclasses import replace

    scan = replace(
        _rec("basal", "graphane_pair_recomb", "T1", 4.03, located=False),
        method="constrained_scan",
        kind=bs.RECOMBINATION_KIND,
        product_reached=True,
        reaction_energy_eV=4.35,
    )
    rising = bs.product_state_maximum(scan)
    assert rising.value_eV == pytest.approx(4.35) and rising.maximum_at_product
    for kept in (
        replace(scan, reaction_energy_eV=2.0),
        replace(scan, saddle_located=True),
        replace(scan, product_reached=False),
        replace(scan, kind="stick"),
        replace(scan, method="ci_neb"),
        replace(scan, reaction_energy_eV=None),
    ):
        same = bs.product_state_maximum(kept)
        assert same.value_eV == pytest.approx(kept.value_eV) and not same.maximum_at_product
    req = [bs.BarrierRequest("basal", "graphane_pair_recomb")]
    e = bs.estimate_barriers([rising], req)["basal/graphane_pair_recomb"]
    assert e.value_eV == pytest.approx(4.35)
    assert {"path_maximum_not_a_saddle", "path_maximum_at_product_state"} <= set(e.flags)

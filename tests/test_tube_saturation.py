"""Tube saturation pathways: the structures, the own-or-proxy decision and what H4 may cite."""

import json

import numpy as np
import pandas as pd
import pytest

from sitewindow.atomistic.workflows.barriers import (
    BarrierSpec,
    detached_hydrogens,
    pathways,
)
from sitewindow.evaluate import capacity as cap
from sitewindow.evaluate import hypotheses as hyp
from sitewindow.evaluate import sites
from sitewindow.evaluate.coverage_map import coverage_map
from sitewindow.kinetics import saturation as sat
from sitewindow.kinetics.barrier_sources import BarrierRecord
from sitewindow.theory.window import OperatingWindow


def _record(cls, substrate, name, tier, value, located=True, product=None):
    return BarrierRecord(
        pathway=f"{cls}/{substrate}/{name}", site_class=cls, name=name, substrate=substrate,
        method="ci_neb", tier=tier, engine="e", value_eV=value, sigma_eV=0.05,
        saddle_located=located, quantity="E_barrier_recomb", reaction_energy_eV=None,
        reverse_barrier_eV=None, diameter_nm=0.54, created="", source_file="t",
        product_reached=product,
    )  # fmt: skip


def test_tube_pathways_are_exterior_same_side_pairs():
    spec = BarrierSpec(
        tier="verify", tube_saturation=(("cnt_armchair", 0.54), ("cnt_zigzag", 0.63))
    )
    pws = pathways(spec)
    assert [p.name for p in pws] == list(sat.PATHWAYS) * 2
    for p in pws:
        sub = p.config.substrate
        sides = dict(p.config.placements)
        assert all(sides[c] == "up" for c in p.pair_carbons) and p.side == "up"
        d = sub.get_distance(*p.pair_carbons, mic=True)
        expected = {
            "graphane_pair_recomb": 2.4,
            "cluster_para_recomb": 2.8,
            "cluster_ortho_recomb": 1.42,
        }
        assert d == pytest.approx(expected[p.name], abs=0.1)
        n_sub = len(sub)
        placed = [int(c) for c, _ in p.config.placements]
        assert [placed[h - n_sub] for h in p.pair] == list(p.pair_carbons)
    chair = pws[0].config
    up = sum(s == "up" for _, s in chair.placements)
    assert chair.n_H == len(chair.substrate) and 2 * up == chair.n_H


def test_detached_hydrogens_are_found():
    spec = BarrierSpec(tier="verify", tube_saturation=(("cnt_armchair", 0.54),))
    from sitewindow.atomistic.structures.builders import add_hydrogens

    tet = pathways(spec)[1].config
    a = add_hydrogens(tet.substrate, tet.placements)
    assert detached_hydrogens(a, tet.placements) == []
    a.positions[len(tet.substrate) + 2] += [3.0, 0.0, 0.0]
    assert detached_hydrogens(a, tet.placements) == [2]


def test_tube_is_own_only_when_one_deciding_tier_is_complete():
    S = "swcnt_4_4_x4"
    pair2 = _record("cnt_armchair", S, sat.PAIR, "T2", 2.0)
    para2 = _record("cnt_armchair", "swcnt_4_4_x6", sat.CLUSTER[0], "T2", 1.5)
    orth2 = _record("cnt_armchair", "swcnt_4_4_x6", sat.CLUSTER[1], "T2", 1.0)
    d = sat.tube_classes()[0][1]
    assert sat.resolve("cnt_armchair", d, [], {}).source == sat.SHEET_PROXY
    part = sat.resolve("cnt_armchair", d, [pair2, para2], {})
    assert part.source == sat.SHEET_PROXY and "T2" in part.detail and sat.PROXY_FLAG in part.flags
    own = sat.resolve("cnt_armchair", d, [pair2, para2, orth2], {})
    assert own.is_own and own.tier == "T2" and set(own.estimates) == set(sat.PATHWAYS)
    assert sat.PROXY_FLAG not in own.flags and "own_saturation_pathways_t2" in own.flags
    # an attempted and excluded third pathway completes the tier; a higher tier that is
    # incomplete does not mix into it
    excl = {("T2", "cnt_armchair/swcnt_4_4_x6/cluster_ortho_recomb"): "failed"}
    pair1 = _record("cnt_armchair", S, sat.PAIR, "T1", 4.0)
    mixed = sat.resolve("cnt_armchair", d, [pair2, para2, pair1], excl)
    assert mixed.is_own and mixed.tier == "T2"
    assert mixed.estimates[sat.PAIR].value_eV == pytest.approx(2.0)
    assert "saturation_channel_excluded" in mixed.flags
    assert sat.resolve("cnt_armchair", 1.36, [pair2, para2, orth2], {}).source == sat.SHEET_PROXY


def test_a_tier3_tube_set_is_reported_and_never_replaces_the_proxy():
    S = "swcnt_4_4_x4"
    t3 = [
        _record("cnt_armchair", S, sat.PAIR, "T3", 2.0),
        _record("cnt_armchair", "swcnt_4_4_x6", sat.CLUSTER[0], "T3", 1.5),
        _record("cnt_armchair", "swcnt_4_4_x6", sat.CLUSTER[1], "T3", 1.0),
    ]
    d = sat.tube_classes()[0][1]
    ts = sat.resolve("cnt_armchair", d, t3, {})
    assert ts.source == sat.SHEET_PROXY and not ts.is_own and ts.estimates == {}
    assert ts.reported_tier == "T3" and set(ts.reported_estimates) == set(sat.PATHWAYS)
    assert sat.REPORTED_FLAG in ts.flags and "does not replace the proxy" in ts.detail
    # the evaluation never reads the reported set: the tube stays on the sheet's release
    landscape = _tube("cnt_armchair_d0.54", ts)
    assert landscape.on_sheet_proxy
    # a Tier-2 set decides even when Tier 3 is complete as well
    t2 = [
        _record("cnt_armchair", S, sat.PAIR, "T2", 4.0),
        _record("cnt_armchair", "swcnt_4_4_x6", sat.CLUSTER[0], "T2", 1.8),
        _record("cnt_armchair", "swcnt_4_4_x6", sat.CLUSTER[1], "T2", 1.9),
    ]
    both = sat.resolve("cnt_armchair", d, t3 + t2, {})
    assert both.is_own and both.tier == "T2" and both.reported_tier is None


def test_measured_tier_discrepancy_widens_every_uncalibrated_estimate():
    from sitewindow.kinetics.barrier_sources import (
        CLASS_OFFSET_PRIOR_SD_EV,
        DISCREPANCY_REFERENCE_TIER3_FALLBACK,
        BarrierRequest,
        estimate_barriers,
        tier_discrepancy,
    )

    recs = []
    for i, (v2, v3) in enumerate([(1.0, 2.0), (2.0, 1.0), (1.5, 1.5)]):
        recs += [
            _record("basal", "g", f"p{i}", "T2", v2),
            _record("basal", "g", f"p{i}", "T3", v3),
        ]
    disc = tier_discrepancy(recs)
    rms = float(np.sqrt(2.0 / 3.0))
    assert disc["T3"]["against"] == "T2" and disc["T3"]["rms_eV"] == pytest.approx(rms)
    extra = float(np.sqrt(rms**2 - 0.2**2))
    assert disc["T3"]["extra_sd_eV"] == pytest.approx(extra)
    # registered (C3): Tier 2 against Tier 1; without a Tier-1 pair, the prior of the offset
    assert disc["T2"]["against"] == "T1" and disc["T2"]["n_pairs"] == 0
    assert disc["T2"]["basis"] == "prior"
    assert disc["T2"]["extra_sd_eV"] == CLASS_OFFSET_PRIOR_SD_EV
    req = [BarrierRequest("basal", "p0")]
    plain = estimate_barriers(recs, req)["basal/p0"]
    wide = estimate_barriers(recs, req, discrepancy=disc)["basal/p0"]
    assert plain.sigma_independent_eV == pytest.approx(0.05)
    prior = CLASS_OFFSET_PRIOR_SD_EV
    assert wide.sigma_independent_eV == pytest.approx(np.hypot(0.05, prior))
    assert wide.sigma_discrepancy_eV == pytest.approx(prior) and wide.value_eV == plain.value_eV
    assert "t2_discrepancy_against_t1_propagated" in wide.flags
    # the fallback after registration: Tier 2 carries the disagreement it is part of
    fallback = tier_discrepancy(recs, reference=DISCREPANCY_REFERENCE_TIER3_FALLBACK)
    assert fallback["T2"]["against"] == "T3" and fallback["T2"]["n_pairs"] == 3
    alt = estimate_barriers(recs, req, discrepancy=fallback)["basal/p0"]
    assert alt.sigma_independent_eV == pytest.approx(np.hypot(0.05, extra))
    assert "t2_discrepancy_against_t3_propagated" in alt.flags
    # fewer than three Tier-3/Tier-2 pairs measure nothing
    assert "T3" not in tier_discrepancy(recs[:4])


def test_type_shared_discrepancy_keeps_each_barrier_and_correlates_one_pathway_type():
    from sitewindow.kinetics.barrier_sources import (
        BarrierEstimate,
        discrepancy_components,
        pathway_type,
    )
    from sitewindow.kinetics.workflow import TypeSharedDiscrepancy, _barrier_draws

    assert pathway_type("cnt_armchair/swcnt_4_4_x4/graphane_pair_recomb") == sat.PAIR
    assert pathway_type("cnt_armchair/ortho_exterior_recomb@d=0.68nm") == "ortho_exterior_recomb"
    assert pathway_type("basal/g/p - swcnt_8_0_x4") == "p"
    diffs = {"basal/a/p": 0.9, "c/b/p": 1.1, "basal/a/q": -0.5, "basal/a/r": 0.2}
    disc = {"T2": {"against": "T3", "n_pairs": 4, "extra_sd_eV": 1.0, "differences_eV": diffs}}
    comp = discrepancy_components(disc)["T2"]
    assert comp["residual_estimable"] and comp["df_within"] == 1
    assert comp["within_type_sd_eV"] == pytest.approx(np.sqrt(0.02))
    assert comp["residual_sd_eV"] ** 2 + comp["type_sd_eV"] ** 2 == pytest.approx(1.0)
    assert comp["types"]["p"] == {"n_pairs": 2, "mean_eV": pytest.approx(1.0)}
    # no pathway type paired twice: the residual is not estimable and the limit is fully shared
    lone = {"T2": {**disc["T2"], "differences_eV": {"basal/a/p": 0.9, "basal/a/q": -0.5}}}
    single = discrepancy_components(lone)["T2"]
    assert not single["residual_estimable"] and single["residual_sd_eV"] == 0.0
    assert single["type_sd_eV"] == pytest.approx(1.0)

    def est(key, disc_sd=1.0):
        return BarrierEstimate(
            key=key, value_eV=2.0, sigma_independent_eV=float(np.hypot(0.05, disc_sd)),
            tier="T2", engine="e", method="m", saddle_located=True, calibrated=False,
            offset_applied_eV=0.0, reaction_energy_eV=None, reverse_barrier_eV=None,
            source="s", flags=(), sigma_discrepancy_eV=disc_sd,
        )  # fmt: skip

    n = 200_000
    model = TypeSharedDiscrepancy({"T2": comp}, np.random.default_rng(1), n)
    rng = np.random.default_rng(2)
    a = _barrier_draws(est("cnt_armchair/p@d=0.68nm"), {}, rng, n, model)
    b = _barrier_draws(est("cnt_armchair/p@d=1.36nm"), {}, rng, n, model)
    c = _barrier_draws(est("cnt_armchair/q@d=1.36nm"), {}, rng, n, model)
    total = 0.05**2 + 1.0
    for x in (a, b, c):
        assert np.var(x) == pytest.approx(total, rel=0.02)
    # one pathway on two diameters shares the type component; two pathways do not
    assert np.var(a - b) == pytest.approx(2 * (0.05**2 + comp["residual_sd_eV"] ** 2), rel=0.05)
    assert np.var(a - c) == pytest.approx(2 * total, rel=0.02)
    # an estimate without a propagated discrepancy and the registered draws are unchanged
    plain = est("basal/p", disc_sd=0.0)
    assert model.split(plain) == (0.0, plain.sigma_independent_eV)
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    expected = 2.0 + 1.0 + r2.normal(0.0, plain.sigma_independent_eV, 5)
    assert np.array_equal(_barrier_draws(plain, {"T2": np.ones(5)}, r1, 5), expected)


def test_large_diameter_limit_compares_the_widest_tube_with_the_sheet_at_each_tier():
    from sitewindow.kinetics.workflow import RunSettings, large_diameter_limit

    d = max(dd for cls, dd in sat.tube_classes() if cls == "cnt_armchair")
    sub = "swcnt_18_18_x4"

    def rec(cls, substrate, name, value, diameter=None):
        r = _record(cls, substrate, name, "T3", value)
        return BarrierRecord(**{**r.__dict__, "diameter_nm": diameter})

    sheet = [rec("basal", "graphene_6x6", n, v) for n, v in zip(sat.PATHWAYS, (2.5, 2.8, 1.0))]
    near = [rec("cnt_armchair", sub, n, v, d) for n, v in zip(sat.PATHWAYS, (2.4, 2.7, 1.1))]
    far = [rec("cnt_armchair", sub, n, v, d) for n, v in zip(sat.PATHWAYS, (2.4, 2.7, 4.0))]
    tubes = sat.tube_saturation(roots=())
    settings = RunSettings(T_r_K=473.15)
    ok = large_diameter_limit(sheet + near, tubes, settings)
    assert ok["label"].startswith("registered criterion")
    assert ok["tolerance_eV"] == pytest.approx(0.05)
    assert ok["tiers"]["T3"]["status"] == "not met"
    assert ok["tiers"]["T3"]["status_at_earlier_tolerance"] == "approached"
    close = [rec("cnt_armchair", sub, n, v, d) for n, v in zip(sat.PATHWAYS, (2.47, 2.83, 1.02))]
    assert large_diameter_limit(sheet + close, tubes, settings)["tiers"]["T3"]["status"] == "met"
    assert ok["tiers"]["T2"]["status"].startswith("not assessable")
    bad = large_diameter_limit(sheet + far, tubes, settings)["tiers"]["T3"]
    assert bad["status"] == "not met"
    row = bad["widest_tubes"][0]["pathways"][sat.CLUSTER[1]]
    assert row["difference_eV"] == pytest.approx(3.0) and row["comparable"]


def _tube(name, saturation):
    s = [sites.SiteEnergy("exterior_top", -0.5, 0.1, 1, "offset_calibrated")]
    from sitewindow.kinetics.pathways import tube_network

    return sites.ClassLandscape(
        name, name, s, 0.0, True, 0.54, tube_network(0.68), saturation.flags, False,
        "offset_calibrated", None, saturation,
    )  # fmt: skip


def _own(barrier, tier="T2"):
    recs = [
        _record("cnt_armchair", "swcnt_4_4_x4", sat.PAIR, tier, barrier),
        _record("cnt_armchair", "swcnt_4_4_x6", sat.CLUSTER[0], tier, barrier),
        _record("cnt_armchair", "swcnt_4_4_x6", sat.CLUSTER[1], tier, barrier),
    ]
    return sat.resolve("cnt_armchair", sat.tube_classes()[0][1], recs, {})


def _draws(f_flat):
    n = 50
    return pd.concat(
        [
            pd.DataFrame({"network": net, "isotope": "H", "release_fraction": np.full(n, f)})
            for net, f in (("basal", 0.9), ("basal_saturated", f_flat))
        ]
    )


def test_graphene_limit_is_decided_on_the_tube_of_each_chirality_nearest_2_5_nm():
    from sitewindow.validation.runners import evaluate_graphene_limit

    def row(cls, cell, site, curv, value):
        return {
            "quantity": "E_bind_H_atom", "n_H": 1, "site_class": cls, "supercell": cell,
            "site_id": site, "curvature_inv_nm": curv, "value_eV": value,
        }  # fmt: skip

    rows = [
        row("basal", "graphene_12x12", "top", 0.0, -0.80),
        row("cnt_armchair", "swcnt_18_18", "exterior_top", 1 / 2.44, -0.83),
        row("cnt_armchair", "swcnt_18_18", "interior_top", 1 / 2.44, -0.78),
        row("cnt_armchair", "swcnt_5_5", "exterior_top", 1 / 0.68, -1.6),
        row("cnt_zigzag", "swcnt_32_0", "exterior_top", 1 / 2.51, -0.82),
        row("cnt_zigzag", "swcnt_32_0", "interior_top", 1 / 2.51, -0.79),
    ]
    met = evaluate_graphene_limit({"T2": pd.DataFrame(rows)}, None)
    assert met["id"] == "C2(v)" and met["passed"] is True
    b = met["predicted"]["binding_energies"]["T2"]
    assert set(b["tubes"]) == {"swcnt_18_18", "swcnt_32_0"} and b["status"] == "met"
    assert b["tubes"]["swcnt_18_18"]["difference_eV"]["exterior_top"] == pytest.approx(-0.03)
    # one site beyond the tolerance fails the tier, though the mean of the two sites is within it
    rows[1] = row("cnt_armchair", "swcnt_18_18", "exterior_top", 1 / 2.44, -1.0)
    rows[2] = row("cnt_armchair", "swcnt_18_18", "interior_top", 1 / 2.44, -0.62)
    off = evaluate_graphene_limit({"T2": pd.DataFrame(rows)}, None)
    t = off["predicted"]["binding_energies"]["T2"]["tubes"]["swcnt_18_18"]
    assert off["passed"] is False and not t["met"]
    assert abs(t["mean_exterior_interior_difference_eV"]) < 0.05
    # barrier tiers count only when assessable; nothing comparable leaves it undecided
    lim = {"tiers": {"T2": {"status": "not assessable"}, "T3": {"status": "met"}}}
    assert evaluate_graphene_limit({}, lim)["passed"] is True
    assert (
        evaluate_graphene_limit({}, {"tiers": {"T2": {"status": "not assessable"}}})["passed"]
        is None
    )


def test_h4_cites_no_release_fraction_from_the_sheet_proxy():
    proxy = sat.TubeSaturation("cnt_armchair", 0.5425, sat.SHEET_PROXY)
    W = [
        OperatingWindow(
            "W4_473", T_c=300.0, P_c=0.0, T_r=473.15, P_r=5.0, charging_mode="atomic_H_source"
        )
    ]
    settings = cap.EvalSettings(n_samples=60, seed=0, x_grid_points=3)

    def run(landscape, f_flat):
        L = {landscape.name: landscape}
        sampler = cap.ReleaseSampler(L, settings)
        table, _ = cap.evaluate_classes(L, W, settings, sampler)
        rep = {"paired_tier_spread_T2_T3": {"rms_eV": 1.0}}
        return hyp.h4_statement(table, L, _draws(f_flat), kinetics_report=rep, sampler=sampler)

    h = run(_tube("cnt_armchair_d0.54", proxy), 0.1)
    assert h["tube_classes_on_sheet_proxy"] == ["cnt_armchair_d0.54"]
    assert h["curved_and_vacancy_classes"] == {} and h["best_curved_or_vacancy_class"] is None
    assert h["status"] == "undetermined" and "sheet proxy" in " ".join(h["depends_on"])
    # the flat clause still falsifies on its own
    assert run(_tube("cnt_armchair_d0.54", proxy), 0.9)["status"].startswith("falsified")
    # a tube on its own pathways decides the curved clause
    low = run(_tube("cnt_armchair_d0.54", _own(0.9)), 0.1)
    assert low["status"] == "supported" and low["tube_classes_on_sheet_proxy"] == []
    high = run(_tube("cnt_armchair_d0.54", _own(3.0)), 0.1)
    assert high["status"] == "falsified at the registered criterion"
    assert high["best_curved_or_vacancy_class"]["saturation_source"] == sat.OWN
    json.dumps(high, default=float)


def test_evaluation_streams_are_reproducible_and_optimum_is_undefined_without_capacity():
    tube = _tube("cnt_armchair_d0.54", _own(3.0))
    W = [
        OperatingWindow(
            "W4_473", T_c=300.0, P_c=0.0, T_r=473.15, P_r=5.0, charging_mode="atomic_H_source"
        )
    ]
    settings = cap.EvalSettings(n_samples=40, seed=3, x_grid_points=3)
    a, b = (cap.ReleaseSampler({tube.name: tube}, settings) for _ in range(2))
    for theta in (0.0, 0.3, 1.0):
        assert np.array_equal(
            a.release_fraction(tube, 473.15, 1e3, theta),
            b.release_fraction(tube, 473.15, 1e3, theta),
        )
    table, opt = coverage_map({tube.name: tube}, W, settings, a)
    o = opt[tube.name]["W4_473"]
    assert o["theta_optimum"] is None and o["saturation_source"] == sat.OWN
    assert (table["saturation_source"] == sat.OWN).all()


def test_paired_tier_spread_uses_located_pairs_only():
    recs = [
        _record("basal", "graphene_9x9", "para_recomb", "T2", 1.3),
        _record("basal", "graphene_9x9", "para_recomb", "T3", 2.3),
        _record("basal", "graphene_9x9", "ortho_recomb", "T2", 1.6, located=False),
        _record("basal", "graphene_9x9", "ortho_recomb", "T3", 1.1),
    ]
    s = sat.paired_tier_spread(recs)
    assert s["n_pairs"] == 1 and s["rms_eV"] == pytest.approx(1.0)


def test_a_path_that_misses_its_product_never_replaces_one_that_reaches_it():
    from sitewindow.kinetics.barrier_sources import BarrierRequest, estimate_barriers

    req = [BarrierRequest("basal", "cluster_para_recomb")]
    missed = _record("basal", "g", "cluster_para_recomb", "T2", 1.09, False, product=False)
    reached = _record("basal", "g", "cluster_para_recomb", "T3", 2.79, True, product=True)
    passed = {"basal": {"passed": True}}  # a class whose Tier-3 values are admitted
    e = estimate_barriers([missed, reached], req, validation=passed)["basal/cluster_para_recomb"]
    assert e.tier == "T3" and e.value_eV == pytest.approx(2.79)
    assert any(v == pytest.approx(1.09) for v in e.alternatives.values())
    alone = estimate_barriers([missed], req)["basal/cluster_para_recomb"]
    assert "product_not_reached" in alone.flags
    # without a passed validation the Tier-3 record is withheld and the flagged record stays
    held = estimate_barriers([missed, reached], req)["basal/cluster_para_recomb"]
    assert held.tier == "T2" and "product_not_reached" in held.flags
    # A pathway whose path is not known to miss its product keeps the registered tier order.
    located = _record("basal", "g", "cluster_para_recomb", "T2", 1.30, False, product=None)
    assert (
        estimate_barriers([located, reached], req, validation=passed)[
            "basal/cluster_para_recomb"
        ].tier
        == "T2"
    )


def test_a_tube_path_that_misses_its_product_counts_as_excluded():
    sub = "swcnt_4_4_x4"
    pair = _record("cnt_armchair", sub, "graphane_pair_recomb", "T2", 3.0)
    para = _record("cnt_armchair", sub, "cluster_para_recomb", "T2", 1.1, False, product=False)
    ortho = _record("cnt_armchair", sub, "cluster_ortho_recomb", "T2", 1.1)
    own = sat.resolve("cnt_armchair", 0.542, [pair, para, ortho], {})
    assert own.is_own and "cluster_para_recomb" in own.excluded
    assert "cluster_para_recomb" not in own.estimates
    lost_pair = _record(
        "cnt_armchair", sub, "graphane_pair_recomb", "T2", 3.0, False, product=False
    )
    assert not sat.resolve("cnt_armchair", 0.542, [lost_pair, para, ortho], {}).is_own


@pytest.mark.parametrize(("cls", "diameter"), [("cnt_armchair", 1.76), ("cnt_zigzag", 2.51)])
def test_tube_saturation_pathways_keep_the_registered_registry(cls, diameter):
    from sitewindow.landscape.classes import (
        REGISTRY_TOLERANCE_DEG,
        TUBE_REGISTRY_DEG,
        pair_axis_angle_deg,
        tube_saturation_configurations,
    )
    from sitewindow.schema import SiteClassName

    lengths = {"cnt_armchair": (4, 6), "cnt_zigzag": (3, 4)}[cls]
    target = TUBE_REGISTRY_DEG["armchair" if cls == "cnt_armchair" else "zigzag"]
    cfg = tube_saturation_configurations(SiteClassName(cls), diameter, *lengths)
    chair, ring = cfg["graphane"]
    tet, h = cfg["tetramer"]
    side = {int(c): s for c, s in chair.placements}
    assert side[ring[0]] == "up" and side[ring[2]] == "up"
    tol = REGISTRY_TOLERANCE_DEG
    assert abs(pair_axis_angle_deg(chair.substrate, ring[0], ring[2]) - target["pair"]) < tol
    assert abs(pair_axis_angle_deg(tet.substrate, h[0], h[1]) - target["ortho"]) < tol
    assert abs(pair_axis_angle_deg(tet.substrate, h[0], h[3]) - target["para"]) < tol
    assert [int(c) for c, _ in tet.placements] == [h[0], h[1], h[3], h[4]]


def test_a_failed_saddle_search_withdraws_the_located_status_across_tables():
    from sitewindow.kinetics.barrier_sources import apply_saddle_verdicts

    old = _record("basal", "g", "cluster_ortho_recomb", "T2", 1.0)
    other_tier = _record("basal", "g", "cluster_ortho_recomb", "T3", 1.2)
    other_path = _record("basal", "g", "cluster_para_recomb", "T2", 1.5)
    recs = [old, other_tier, other_path]
    out = apply_saddle_verdicts(recs, {("basal/g/cluster_ortho_recomb", "T2"): False})
    assert [r.saddle_located for r in out] == [False, True, True]
    assert out[0].value_eV == 1.0 and out[0].method == old.method
    kept = apply_saddle_verdicts(recs, {("basal/g/cluster_ortho_recomb", "T2"): True})
    assert all(r.saddle_located for r in kept)


def test_located_class_offset_uses_pairs_whose_saddles_both_tiers_located():
    from sitewindow.kinetics.workflow import located_class_offsets

    def rec(name, tier, value, located):
        r = _record("basal", "g", name, tier, value, located=located)
        return BarrierRecord(**{**r.__dict__, "diameter_nm": None})

    recs = [
        rec("monomer_stick", "T1", 0.14, True),
        rec("monomer_stick", "T2", 0.25, True),
        rec("ortho_recomb", "T1", 2.5, False),
        rec("ortho_recomb", "T2", 1.6, False),
        rec("para_recomb", "T1", 1.6, False),
        rec("para_recomb", "T1", 1.5, True),
        rec("para_recomb", "T2", 1.3, True),
        rec("meta_recomb", "T2", 2.4, True),
    ]
    out = located_class_offsets(recs, {})["basal"]
    assert out["all_pairs"]["n_pairs"] == 3 and out["located_only"]["n_pairs"] == 2
    # the located Tier-1 record ranks before the path maximum of the same pathway
    para = next(p for p in out["pairs"] if p["pathway"] == "para_recomb")
    assert para["T1_eV"] == 1.5 and para["T1_located"]
    assert out["located_only"]["mean_eV"] == pytest.approx(((0.14 - 0.25) + 0.2) / 2)
    assert out["all_pairs"]["mean_eV"] == pytest.approx(((0.14 - 0.25) + 0.9 + 0.2) / 3)


def test_barrier_sources_rank_a_verified_saddle_before_other_methods():
    from sitewindow.kinetics.barrier_sources import BarrierRecord, _rank

    def rec(method, located, tier="T2"):
        return BarrierRecord(
            pathway="basal/graphene_9x9/para_recomb",
            site_class="basal",
            name="para_recomb",
            substrate="graphene_9x9",
            method=method,
            tier=tier,
            engine="tblite",
            value_eV=1.0,
            sigma_eV=0.05,
            saddle_located=located,
            quantity="E_barrier_recomb",
            reaction_energy_eV=None,
            reverse_barrier_eV=None,
            diameter_nm=None,
            created="",
            source_file="",
            product_reached=True,
        )

    recs = [rec("ci_neb", True), rec("saddle_search", True), rec("constrained_scan", False)]
    assert sorted(recs, key=_rank)[0].method == "saddle_search"
    t1 = [rec("constrained_scan_refined", True, "T1"), rec("saddle_search_refined", True, "T1")]
    assert sorted(t1, key=_rank)[0].method == "saddle_search_refined"

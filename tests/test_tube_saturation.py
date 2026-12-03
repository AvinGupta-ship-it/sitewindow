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
    # no Tier-1 pairs: Tier 2 carries the disagreement it is part of
    assert disc["T2"]["against"] == "T3" and disc["T2"]["n_pairs"] == 3
    extra = float(np.sqrt(rms**2 - 0.2**2))
    assert disc["T3"]["extra_sd_eV"] == pytest.approx(extra)
    req = [BarrierRequest("basal", "p0")]
    plain = estimate_barriers(recs, req)["basal/p0"]
    wide = estimate_barriers(recs, req, discrepancy=disc)["basal/p0"]
    assert plain.sigma_independent_eV == pytest.approx(0.05)
    assert wide.sigma_independent_eV == pytest.approx(np.hypot(0.05, extra))
    assert wide.sigma_discrepancy_eV == pytest.approx(extra) and wide.value_eV == plain.value_eV
    assert "t2_discrepancy_against_t3_propagated" in wide.flags
    # fewer than three pairs measure nothing
    assert tier_discrepancy(recs[:4]) == {}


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
    assert ok["label"] == "diagnostic added after registration"
    assert ok["tiers"]["T3"]["status"] == "approached"
    assert ok["tiers"]["T2"]["status"].startswith("not assessable")
    bad = large_diameter_limit(sheet + far, tubes, settings)["tiers"]["T3"]
    assert bad["status"] == "not approached"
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
    e = estimate_barriers([missed, reached], req)["basal/cluster_para_recomb"]
    assert e.tier == "T3" and e.value_eV == pytest.approx(2.79)
    assert any(v == pytest.approx(1.09) for v in e.alternatives.values())
    alone = estimate_barriers([missed], req)["basal/cluster_para_recomb"]
    assert "product_not_reached" in alone.flags
    # A pathway whose path is not known to miss its product keeps the registered tier order.
    located = _record("basal", "g", "cluster_para_recomb", "T2", 1.30, False, product=None)
    assert estimate_barriers([located, reached], req)["basal/cluster_para_recomb"].tier == "T2"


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

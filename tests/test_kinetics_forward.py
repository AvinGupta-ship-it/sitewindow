"""Forward desorption model (C4): network kinetics, Redhead check, barrier sources, benchmarks."""

import json

import numpy as np
import pandas as pd
import pytest

from sitewindow.kinetics import admissibility, pathways
from sitewindow.kinetics import barrier_sources as bs
from sitewindow.kinetics import tpd_forward as tf
from sitewindow.kinetics.polanyi_wigner import redhead_peak_temperature, t90_first_order
from sitewindow.validation import runners


def _single(barrier=1.4, order=1):
    step = pathways.Step("rec", "p", None, "basal/para_recomb", order=order, h2_released=1)
    return pathways.Network("one", "basal", "one step", ("p",), {"p": 2}, (step,), {"p": 1.0})


def test_single_step_ramp_reproduces_redhead_within_one_kelvin():
    net = _single()
    bar = tf.resolve_step_barriers(net, {"basal/para_recomb": 1.4}, {})
    ramp = tf.integrate_ramp(net, bar, {"rec": 1e13}, 1.0, 300.0, 800.0, 5001)
    peak = tf.find_peaks(ramp.T, ramp.rate_h2_per_K)
    assert len(peak) == 1
    assert abs(peak[0].T_K - redhead_peak_temperature(1.4, 1e13, 1.0)) < 1.0
    assert ramp.released_fraction[-1] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(ramp.released_fraction) >= -1e-12)


def test_release_temperature_closed_form_and_isothermal_fraction():
    net = _single()
    bar = {"rec": 1.4}
    pre = {"rec": 1e13}
    t90 = tf.release_temperature(net, bar, pre, 1e3)
    assert t90 == pytest.approx(float(t90_first_order(1.4, 1e13, 1e3)), rel=1e-9)
    assert tf.integrate_isothermal(net, bar, pre, t90, 1e3) == pytest.approx(0.9, abs=1e-6)
    # The multi-species integrator agrees with the closed form on a two-step chain that
    # releases through one channel only.
    chain = pathways.Network(
        "chain",
        "basal",
        "chain",
        ("o", "p"),
        {"o": 2, "p": 2},
        (
            pathways.Step("hop", "o", "p", "k1"),
            pathways.Step("rec", "p", None, "k2", h2_released=1),
        ),
        {"o": 0.0, "p": 1.0},
    )
    bar2 = tf.resolve_step_barriers(chain, {"k1": 1.6, "k2": 1.4}, {})
    pre2 = {"hop": 1e13, "rec": 1e13}
    assert tf.integrate_isothermal(chain, bar2, pre2, t90, 1e3) == pytest.approx(0.9, abs=1e-4)
    assert abs(tf.release_temperature(chain, bar2, pre2, 1e3) - t90) < 0.5


def test_reverse_steps_follow_detailed_balance_and_hydrogen_is_conserved():
    net = pathways.basal_network(ortho_fraction=0.5)
    barriers = {
        "basal/para_recomb": 1.4,
        "basal/ortho_recomb": 2.5,
        "basal/meta_recomb": 2.0,
        "basal/meta_to_ortho_hop": 0.5,
        "basal/para_to_meta_hop": 1.6,
        pathways.MONOMER_DESORPTION_KEY: 1.07,
        "basal/monomer_hop": 1.0,
    }
    reaction = {"basal/meta_to_ortho_hop": -1.1, "basal/para_to_meta_hop": 1.1}
    steps = tf.resolve_step_barriers(net, barriers, reaction)
    assert steps["ortho_to_meta"] == pytest.approx(0.5 + 1.1)
    assert steps["meta_to_para"] == pytest.approx(1.6 - 1.1)
    pre = {s.name: 1e13 for s in net.steps}
    ramp = tf.integrate_ramp(net, steps, pre, 1.0, 300.0, 900.0, 601)
    # Hydrogen accounting: atoms in populations plus released atoms equal the initial atoms.
    h_pop = ramp.populations @ np.array([net.h_per_unit[s] for s in net.species])
    total = h_pop + ramp.released_fraction * net.initial_hydrogen
    assert np.allclose(total, net.initial_hydrogen, atol=1e-5)
    peaks = tf.find_peaks(ramp.T, ramp.rate_h2_per_K)
    # Para dimers recombine first; ortho dimers release later through the meta route.
    assert len(peaks) == 2 and peaks[0].T_K < peaks[1].T_K
    with pytest.raises(ValueError):
        tf.resolve_step_barriers(net, barriers, {})
    with pytest.raises(KeyError):
        tf.resolve_step_barriers(net, {"basal/para_recomb": 1.4}, reaction)


def test_second_order_pairing_consumes_two_monomers():
    net = pathways.Network(
        "pair",
        "basal",
        "pairing",
        ("m", "p"),
        {"m": 1, "p": 2},
        (pathways.Step("pairing", "m", "p", "hop", order=2, consumes=2),),
        {"m": 1.0, "p": 0.0},
    )
    # dm/dt = -2 m^2 with m(0) = 1: m(t) = 1/(1 + 2 t).
    nu, react, order, h2, h = tf._stoichiometry(net)
    assert nu[0, 0] == -2 and nu[0, 1] == 1 and order[0] == 2
    from scipy.integrate import solve_ivp

    sol = solve_ivp(
        lambda t, y: tf._rates(np.array([1.0]), y, react, order) @ nu,
        (0, 3),
        [1.0, 0.0],
        rtol=1e-10,
        atol=1e-12,
    )
    assert sol.y[0, -1] == pytest.approx(1 / 7, rel=1e-5)
    assert sol.y[1, -1] == pytest.approx(0.5 * (1 - 1 / 7), rel=1e-5)


def test_analytic_jacobian_matches_finite_differences():
    net = pathways.basal_network(ortho_fraction=0.4, monomer_fraction=0.3)
    nu, react, order, h2, h = tf._stoichiometry(net)
    rng = np.random.default_rng(1)
    k = 10.0 ** rng.uniform(-3, 3, len(net.steps))
    y = np.array([0.2, 0.15, 0.05, 0.1])
    weight = 2.0 * h2 + h

    def f(state):
        r = tf._rates(k, state[: len(y)], react, order)
        return np.concatenate([r @ nu, [weight @ r]])

    # At positive populations, and with the monomer below zero, where its first-order desorption
    # stays linear and its second-order pairing is zero.
    for pops in (y, np.array([-1e-3, 0.15, 0.05, 0.1])):
        state = np.concatenate([pops, [0.0]])
        numeric = np.empty((len(state), len(state)))
        for j in range(len(state)):
            e = np.zeros(len(state))
            e[j] = 1e-6
            numeric[:, j] = (f(state + e) - f(state - e)) / 2e-6
        analytic = tf._jacobian(k, pops, nu, react, order, weight)
        assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-8)


def test_net_flux_of_reversible_pairs_keeps_the_rate_law_and_matches_the_exact_solution():
    net = pathways.basal_network(ortho_fraction=0.5)
    nu, react, order, h2, h = tf._stoichiometry(net)
    P = tf._net_flux_matrix(net, nu)
    r = np.random.default_rng(2).uniform(0.0, 1.0, len(net.steps))
    assert np.allclose((P @ r) @ nu, r @ nu, rtol=1e-14, atol=1e-15)
    # The two reverse hops carry no flux of their own; their forward steps carry the net flux.
    assert [s.name for s, row in zip(net.steps, P) if not row.any()] == [
        "ortho_to_meta",
        "meta_to_para",
    ]
    # A draw of the basal network whose para-meta hop has no barrier in either direction: the
    # hop rates exceed the slow steps by up to 10^16 over the hold. The network is linear (no
    # monomer), and the matrix exponential of its rate matrix at 60 significant digits gives the
    # released fraction 0.462334777122 after 10^3 s at 600 K. Evaluated step by step, the
    # rounding of the two hop rates drifts the para plus meta population and the integration
    # converges to 0.46042 at every tolerance.
    steps = {
        "para_recomb": 1.68,
        "ortho_recomb": 3.02,
        "meta_recomb": 3.43,
        "meta_to_ortho": 2.49,
        "ortho_to_meta": 3.13,
        "para_to_meta": 0.0,
        "meta_to_para": 0.0,
        "monomer_desorption": 1.07,
        "monomer_pairing": 0.81,
    }
    pre = {
        "para_recomb": 1.5e12,
        "ortho_recomb": 4.5e13,
        "meta_recomb": 3.7e12,
        "meta_to_ortho": 2.8e13,
        "ortho_to_meta": 7.9e12,
        "para_to_meta": 1.5e13,
        "meta_to_para": 4.3e12,
        "monomer_desorption": 3.3e13,
        "monomer_pairing": 5.3e13,
    }
    assert tf.integrate_isothermal(net, steps, pre, 600.0, 1e3) == pytest.approx(
        0.462334777122, abs=1e-6
    )
    assert tf.integrate_isothermal(net, steps, pre, 900.0, 1e3) == pytest.approx(
        0.718239569667, abs=1e-6
    )


def test_find_peaks_and_complete_release():
    T = np.linspace(300, 800, 1001)
    rate = np.exp(-(((T - 450) / 15) ** 2)) + 0.4 * np.exp(-(((T - 560) / 20) ** 2))
    peaks = tf.find_peaks(T, rate)
    assert [round(p.T_K) for p in peaks] == [450, 560]
    assert peaks[0].fwhm_K == pytest.approx(2 * 15 * np.sqrt(np.log(2)), abs=1.0)
    ramp = tf.RampResult(
        T, np.zeros((len(T), 1)), rate, np.zeros(len(T)), np.linspace(0, 1, len(T)), 1.0, 2.0
    )
    assert tf.complete_release_temperature(ramp, 0.99) == pytest.approx(300 + 0.99 * 500, abs=0.5)
    never = tf.RampResult(
        T, np.zeros((len(T), 1)), rate, np.zeros(len(T)), np.linspace(0, 0.5, len(T)), 1.0, 2.0
    )
    assert tf.complete_release_temperature(never, 0.99) == np.inf


def test_classify_release():
    assert admissibility.classify_release(np.full(100, 0.95)) == ("admissible", 1.0)
    assert admissibility.classify_release(np.full(100, 0.2))[0] == "inadmissible"
    mixed = np.r_[np.full(50, 0.95), np.full(50, 0.2)]
    assert admissibility.classify_release(mixed) == ("undecided", 0.5)


def _rec(
    cls, name, tier, value, located=True, method="ci_neb", substrate="graphene_9x9", d=None, de=None
):
    return bs.BarrierRecord(
        pathway=f"{cls}/{substrate}/{name}",
        site_class=cls,
        name=name,
        substrate=substrate,
        method=method,
        tier=tier,
        engine=f"engine_{tier}",
        value_eV=value,
        sigma_eV=0.05,
        saddle_located=located,
        quantity="E_barrier_recomb",
        reaction_energy_eV=de,
        reverse_barrier_eV=None,
        diameter_nm=d,
        created="2026",
        source_file="x.parquet",
    )


def test_estimate_barriers_prefers_tiers_and_applies_class_offsets():
    recs = [
        _rec("basal", "para_recomb", "T2", 1.3, de=-1.1),
        _rec("basal", "para_recomb", "T3", 2.2),
        _rec("basal", "ortho_recomb", "T2", 1.6, located=False, method="constrained_scan"),
        _rec(
            "basal",
            "ortho_recomb",
            "T1",
            1.9,
            method="constrained_scan_refined",
            substrate="graphene_5x5",
        ),
        _rec(
            "basal", "ortho_recomb", "T1", 1.8, method="constrained_scan", substrate="graphene_5x5"
        ),
        _rec("cnt_armchair", "ortho_exterior_recomb", "T2", 2.46, d=0.68, substrate="swcnt_5_5_x6"),
        _rec(
            "cnt_armchair", "ortho_exterior_recomb", "T2", 2.62, d=1.36, substrate="swcnt_10_10_x6"
        ),
    ]
    reqs = [
        bs.BarrierRequest("basal", "para_recomb"),
        bs.BarrierRequest("basal", "ortho_recomb"),
        bs.BarrierRequest("cnt_armchair", "ortho_exterior_recomb", 0.68),
        bs.BarrierRequest("cnt_armchair", "ortho_exterior_recomb", 1.36),
        bs.BarrierRequest("basal", "meta_recomb"),
    ]
    est = bs.estimate_barriers(recs, reqs, tier1_queue={"para_recomb", "ortho_recomb"})
    assert "basal/meta_recomb" not in est
    ortho = est["basal/ortho_recomb"]
    assert (
        ortho.tier == "T1" and ortho.method == "constrained_scan_refined" and ortho.value_eV == 1.9
    )
    assert ortho.calibrated and "tier1_anchor" in ortho.flags and not ortho.tier1_pending
    para = est["basal/para_recomb"]
    # Tier 2 preferred over Tier 3; the class offset of the ortho pair (1.9 - 1.6 = +0.3) applied.
    assert para.tier == "T2" and para.value_eV == pytest.approx(1.6)
    assert para.offset_applied_eV == pytest.approx(0.3) and para.calibrated
    assert para.reaction_energy_eV == -1.1 and para.tier1_pending
    assert para.alternatives["T3:ci_neb:engine_T3"] == 2.2
    small = est["cnt_armchair/ortho_exterior_recomb@d=0.68nm"]
    large = est["cnt_armchair/ortho_exterior_recomb@d=1.36nm"]
    # The tube class has no Tier-1 pair: it takes the pooled offset of the paired classes (manual
    # C3 and C4), the between-class spread at its prior with a single paired class.
    assert small.value_eV == pytest.approx(2.76) and large.value_eV == pytest.approx(2.92)
    assert small.calibrated and small.offset_applied_eV == pytest.approx(0.3)
    assert "class_offset_pooled_from_1_tier1_pair(s)" in small.flags
    assert small.sigma_class_shared_eV == pytest.approx(bs.CLASS_OFFSET_PRIOR_SD_EV)
    assert small.class_shared_key == large.class_shared_key == "class:cnt_armchair:T2"
    # Without Tier-1 records the Tier-2 value stands, flagged uncalibrated and pending.
    est2 = bs.estimate_barriers(recs[:1] + recs[2:3], reqs[:2], tier1_queue={"para_recomb"})
    assert est2["basal/para_recomb"].value_eV == 1.3 and est2["basal/para_recomb"].tier1_pending
    unloc = est2["basal/ortho_recomb"]
    assert (
        "path_maximum_not_a_saddle" in unloc.flags
        and unloc.sigma_independent_eV == bs.UNLOCATED_SIGMA_EV
    )


def test_load_barrier_records_reads_the_repository_tables():
    recs = bs.load_barrier_records(["data/processed/verify"])
    names = {(r.site_class, r.name, r.tier) for r in recs}
    assert ("basal", "para_recomb", "T2") in names and ("basal", "monomer_stick", "T2") in names
    para = [r for r in recs if r.name == "para_recomb" and r.tier == "T2"][0]
    assert para.saddle_located and para.reaction_energy_eV is not None
    tubes = [r for r in recs if r.name == "ortho_exterior_recomb" and r.tier == "T2"]
    assert {round(r.diameter_nm, 2) for r in tubes} == {0.68, 1.36}
    assert bs.tier1_barrier_queue() >= {"monomer_stick", "ortho_recomb", "para_recomb"}


def _report(peaks_h=(445.0, 560.0), peaks_d=(490.0, 580.0), n=200, pending=False):
    rng = np.random.default_rng(0)
    rows = []
    for iso, pk in (("H", peaks_h), ("D", peaks_d)):
        rows.append(
            pd.DataFrame(
                {
                    "sample": np.arange(n),
                    "network": "basal",
                    "isotope": iso,
                    "T90_K": 500.0,
                    "release_fraction": 0.1,
                    "T99_ramp_K": 700.0,
                    "n_peaks": 2,
                    "peak1_K": pk[0] + rng.normal(0, 10, n),
                    "peak2_K": pk[1] + rng.normal(0, 10, n),
                }
            )
        )
    for name, _d, t90 in (("cnt_armchair_d0.68", 0.68, 800.0), ("cnt_armchair_d1.36", 1.36, 850.0)):
        rows.append(
            pd.DataFrame(
                {
                    "sample": np.arange(n),
                    "network": name,
                    "isotope": "H",
                    "T90_K": t90 + rng.normal(0, 10, n),
                    "release_fraction": 0.0,
                    "T99_ramp_K": t90 + 20 + rng.normal(0, 10, n),
                    "n_peaks": 1,
                    "peak1_K": t90,
                    "peak2_K": np.nan,
                }
            )
        )
    rows.append(
        pd.DataFrame(
            {
                "sample": np.arange(n),
                "network": "graphane",
                "isotope": "H",
                "T90_K": 600.0,
                "release_fraction": 0.97 + rng.normal(0, 0.01, n),
                "T99_ramp_K": 700.0,
                "n_peaks": 1,
                "peak1_K": 600.0,
                "peak2_K": np.nan,
            }
        )
    )
    draws = pd.concat(rows, ignore_index=True)
    q = lambda x: {
        "q05": float(np.quantile(x, 0.05)),
        "q50": float(np.median(x)),
        "q95": float(np.quantile(x, 0.95)),
        "p_undefined": 0.0,
    }
    nets = {}
    for name, g in draws.groupby("network"):
        iso = {}
        for i, gg in g.groupby("isotope"):
            iso[i] = {
                "T90_K": q(gg["T90_K"]),
                "release_fraction_at_window": q(gg["release_fraction"]),
                "T99_ramp_K": q(gg["T99_ramp_K"]),
                "p_T99_below_900K": float(np.mean(gg["T99_ramp_K"] < 900)),
                "peak1_K": q(gg["peak1_K"].fillna(0)),
                "peak2_K": q(gg["peak2_K"].fillna(0)),
            }
        nets[name] = {
            "label": name,
            "site_class": name.split("_")[0],
            "diameter_nm": {"cnt_armchair_d0.68": 0.68, "cnt_armchair_d1.36": 1.36}.get(name),
            "isotopes": iso,
            "barrier_keys": {"s": "k"},
            "pending_tier1": pending,
            "omitted_steps": [],
        }
    report = {
        "networks": nets,
        "barriers": {
            "k": {
                "value_eV": 1.4,
                "tier": "T2",
                "saddle_located": True,
                "calibrated": False,
                "flags": ["t2_uncalibrated"],
            }
        },
        "settings": {"beta_K_s": 1.0},
        "tier1": {"records_present": False},
    }
    return draws, report


def test_kinetics_benchmark_evaluators():
    reg = runners._registry()
    draws, report = _report()
    b5 = runners.evaluate_B5(draws, report, reg)
    assert b5["id"] == "B5" and b5["passed"] is True
    assert b5["predicted"]["isotopes"]["H"]["p_within_tolerance"][0] > 0.95
    off, rep2 = _report(peaks_h=(445.0, 680.0))
    assert runners.evaluate_B5(off, rep2, reg)["passed"] is False
    b6 = runners.evaluate_B6(draws, report, reg)
    assert b6["id"] == "B6" and b6["passed"] is True and b6["predicted"]["p_ordering"] > 0.95
    b12 = runners.evaluate_B12(draws, report, reg)
    assert b12["id"] == "B12" and b12["passed"] is True and b12["predicted"]["p_release_gt"] == 1.0
    pend, rep3 = _report(pending=True)
    assert "pending Tier-1" in runners.evaluate_B5(pend, rep3, reg)["summary"]
    assert runners.evaluate_B5(None, {}, reg)["passed"] is None
    assert runners.evaluate_B6(None, {}, reg)["passed"] is None
    assert runners.evaluate_B12(None, {}, reg)["passed"] is None


def test_workflow_runs_on_the_repository_barriers(tmp_path):
    from sitewindow.kinetics import workflow as wf

    settings = wf.RunSettings(n_samples=6, seed=1, ramp_points=121, ramp_T1_K=1000.0)
    report = wf.run_kinetics(tmp_path, settings)
    assert (tmp_path / "kinetics_report.json").exists() and (
        tmp_path / "kinetics_draws.parquet"
    ).exists()
    nets = report["networks"]
    basal = nets["basal"]
    assert "para_recomb" in basal["steps"] and "H" in basal["isotopes"] and "D" in basal["isotopes"]
    assert set(basal["barrier_keys"]) == set(basal["steps"])
    assert all(k in report["barriers"] for k in basal["barrier_keys"].values())
    for iso in ("H", "D"):
        e = basal["isotopes"][iso]
        assert (
            np.isfinite(e["T90_K"]["q50"]) and 0.0 <= e["release_fraction_at_window"]["q50"] <= 1.0
        )
        assert e["admissibility"] in {"admissible", "inadmissible", "undecided"}
    tube = nets["cnt_armchair_d0.68"]
    assert tube["isotopes"]["H"]["T90_K"]["q50"] > 300.0
    assert "model_form" in basal and "ramp_rate_sensitivity" in basal
    draws = pd.read_parquet(tmp_path / "kinetics_draws.parquet")
    expected = {"basal", "cnt_armchair_d0.68", "cnt_armchair_d1.36"}
    # The vacancy network runs only on a barrier that passes the validity test of path maxima.
    if "monovacancy/dangling_pair_recomb" in report["barriers"]:
        expected.add("monovacancy")
    else:
        assert "monovacancy" not in set(draws["network"])
    assert set(draws["network"]) >= expected
    assert len(draws[(draws["network"] == "basal") & (draws["isotope"] == "H")]) == 6
    # The report is JSON-serializable with the barrier flags and the Tier-1 dependence.
    j = json.loads((tmp_path / "kinetics_report.json").read_text())
    assert isinstance(j["tier1"]["pending_pathways"], list)
    assert all(a["reason"] for a in j["path_maxima_set_aside"])
    shared = j["sensitivity"].get("discrepancy_shared_by_pathway_type")
    if shared is not None:
        assert shared["used_in_decisions"] is False
        for comp in shared["components"].values():
            assert comp["residual_sd_eV"] ** 2 + comp["type_sd_eV"] ** 2 == pytest.approx(
                comp["extra_sd_eV"] ** 2
            )
        b6 = shared["B6"]
        assert b6["networks"] == ["cnt_armchair_d0.68", "cnt_armchair_d1.36"]
        assert set(b6["p_ordering"]) == {
            "registered",
            "shared_by_type",
            "shared_by_type_and_prefactor",
        }
    assert any(x.startswith("physisorption_") for x in nets)

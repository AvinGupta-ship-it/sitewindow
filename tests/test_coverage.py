"""Coverage-dependent release pathways (manual C4 revision; DERIVATIONS 4.10)."""

import numpy as np
import pytest

from sitewindow.kinetics import coverage as cov
from sitewindow.kinetics.pathways import cluster_edge_network
from sitewindow.kinetics.workflow import RunSettings, standard_networks


def test_isolated_and_edge_fractions_have_the_right_limits():
    assert cov.isolated_fraction(0.0) == 1.0 and cov.isolated_fraction(1.0) == 0.0
    assert 0.6 < cov.isolated_fraction(0.1) < 0.7
    assert cov.edge_fraction(4) == 1.0 and cov.edge_fraction(100) == pytest.approx(
        cov.EDGE_FRACTION_COEFFICIENT / 10.0
    )
    assert 3.0 < cov.EDGE_FRACTION_COEFFICIENT < 3.2
    f = cov.edge_fraction(np.array([10.0, 1e3, 1e5]))
    assert np.all(np.diff(f) < 0)


def test_combined_release_reduces_to_the_regimes():
    n = 5
    f_dimer, f_edge, f_gra = np.full(n, 0.9), np.full(n, 0.5), np.zeros(n)
    x_nuc = np.full(n, 1e-6)  # huge domains: no edge
    assert np.allclose(cov.combine_release(0.0, f_dimer, f_edge, f_gra, x_nuc), f_dimer)
    assert np.allclose(cov.combine_release(1.0, f_dimer, f_edge, f_gra, x_nuc), 0.0, atol=1e-2)
    small = np.full(n, 0.25)  # four-atom domains: all edge
    assert np.allclose(cov.combine_release(1.0, f_dimer, f_edge, f_gra, small), f_edge)
    mid = cov.combine_release(0.5, f_dimer, f_edge, f_gra, np.full(n, 1e-3))
    assert np.all((mid < f_dimer) & (mid > 0.0))


def test_saturated_release_temperature_and_bracket():
    rng = np.random.default_rng(0)
    n = 50
    E_e = np.full(n, 1.5)
    E_g = np.full(n, 4.6)
    lognu = np.full(n, 13.0)
    T90_edge_only = cov.saturated_release_temperature(np.ones(n), E_e, lognu, E_g, lognu, 1e3)
    T90_interior = cov.saturated_release_temperature(np.zeros(n), E_e, lognu, E_g, lognu, 1e3)
    assert np.allclose(
        T90_edge_only, 1.5 / (8.617333e-5 * np.log(1e13 * 1e3 / np.log(10.0))), rtol=1e-3
    )
    assert np.all(T90_interior > 1300.0)
    E = cov.bracket_barrier_draws(1.335, 4.61, rng, 1000)
    assert 1.335 <= E.min() and E.max() <= 4.61 and abs(E.mean() - 2.97) < 0.1


def test_cluster_edge_network_is_in_the_standard_set():
    names = [n.name for n in standard_networks(RunSettings())]
    assert "cluster_edge" in names and "graphane" in names
    net = cluster_edge_network()
    assert (
        net.barrier_keys == ("basal/cluster_para_recomb", "basal/cluster_ortho_recomb")
        and net.initial_hydrogen == 2.0
    )


def test_coverage_map_reports_optima_and_saturation(tmp_path):
    import json

    import numpy as np

    from sitewindow.evaluate import capacity as cap
    from sitewindow.evaluate import sites
    from sitewindow.evaluate.coverage_map import THETA_GRID, coverage_map, write_coverage_map
    from sitewindow.theory.window import OperatingWindow

    s = [sites.SiteEnergy("s", -1.5, 0.1, 3, "offset_calibrated")]
    cl = sites.ClassLandscape(
        "test",
        "test",
        s,
        -12.0,
        False,
        None,
        None,
        ("barrier_prior_no_pathway",),
        False,
        "offset_calibrated",
        (1.3, 2.6),
    )
    w = OperatingWindow(
        "W4_473", T_c=300.0, P_c=0.0, T_r=473.15, P_r=5.0, charging_mode="atomic_H_source"
    )
    settings = cap.EvalSettings(n_samples=60, seed=1, x_grid_points=3)
    sampler = cap.ReleaseSampler({"test": cl}, settings)
    table, opt = coverage_map({"test": cl}, [w], settings, sampler)
    assert len(table) == len(THETA_GRID) and set(table.theta) == set(THETA_GRID)
    # a coverage-independent pathway releases the same fraction at every coverage, so the released hydrogen grows with theta
    rel = table.sort_values("theta")["D_released_q50"].to_numpy()
    assert np.all(np.diff(rel) >= -1e-12) and opt["test"]["W4_473"]["theta_optimum_released"] == 1.0
    write_coverage_map(table, opt, tmp_path)
    assert (tmp_path / "coverage_map.parquet").exists() and "classes" in json.loads(
        (tmp_path / "coverage_optimum.json").read_text()
    )

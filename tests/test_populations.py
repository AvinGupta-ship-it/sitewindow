"""Defect populations (C5): smearing formulations, tube thresholds, rate equations, E7 driver."""

import json

import numpy as np
import pandas as pd
import pytest

from sitewindow.defects import populations as pop
from sitewindow.defects import raman, rates, thermal
from sitewindow.defects.knockon import debye_mean_square_velocity, t_max_eV


def test_source_velocity_convention_is_three_halves_of_the_component_variance_at_zero_kelvin():
    comp = debye_mean_square_velocity(1287.0, 0.0)
    total = thermal.debye_mean_square_velocity_total(1287.0, 0.0)
    assert total == pytest.approx(3.0 * comp, rel=1e-9)
    assert thermal.velocity_variance("source", 1287.0, 0.0, 12.0) == pytest.approx(
        1.5 * comp, rel=1e-9
    )
    assert thermal.debye_mean_square_velocity_total(1287.0, 300.0) > total


def test_moving_target_kinematics_agree_and_reduce_to_the_static_transfer():
    v = np.array([0.0, 1000.0, -1000.0, 3000.0])
    t_src = thermal.moving_target_tmax_eV(90.0, v, 12.0, "source")
    t_mom = thermal.moving_target_tmax_eV(90.0, v, 12.0, "momentum")
    assert t_src[0] == pytest.approx(float(t_max_eV(90.0)), rel=1e-6)
    assert np.allclose(t_src, t_mom, rtol=2e-4)
    assert t_src[1] > t_src[0] > t_src[2]


def test_formulations_against_the_published_endpoints():
    cmp_ = thermal.compare_formulations(energies_keV=(80.0, 100.0))
    f = cmp_["formulations"]
    assert abs(cmp_["static_onset_keV"] - 108.7) < 0.5
    # The source's variance convention reproduces its 80 keV tail; the per-component form does not.
    assert f["source"]["reproduces_80keV_tail"] and f["source"]["reproduces_100keV"]
    assert not f["component_momentum"]["reproduces_80keV_tail"]
    # The two kinematic forms coincide: only the variance convention separates the first two.
    assert f["source_kinematics_component_variance"]["sigma_80keV_barn"] == pytest.approx(
        f["component_momentum"]["sigma_80keV_barn"], rel=1e-2
    )
    assert all(r["13C_below_12C"] for r in f.values())
    assert "source" in cmp_["formulations_reproducing_80keV_tail"]


def test_tube_threshold_lowers_the_onset_and_reduces_to_the_sheet():
    thr = thermal.TubeThreshold(22.0, 4.5, 30.0)
    assert thr.normal_eV(1.0) == pytest.approx(17.5) and thr.normal_eV(2.0) == pytest.approx(19.75)
    chi = np.array([0.0, np.pi / 2])
    assert np.allclose(thr.threshold_eV(chi, 1.0), [17.5, 30.0])
    sheet = thermal.smeared_cross_section_barn(100.0, 22.0, "source")
    same = thermal.tube_cross_section_barn(
        100.0, 1.0, thermal.TubeThreshold(22.0, 0.0, 22.0), "source", n_angles=4
    )
    assert same == pytest.approx(sheet, rel=1e-9)
    assert (
        thermal.tube_cross_section_barn(80.0, 1.0, thr, "source")
        > thermal.tube_cross_section_barn(80.0, 2.0, thr, "source")
        > thermal.smeared_cross_section_barn(80.0, 22.0, "source")
    )


def test_sub_threshold_branch_reaches_its_steady_state_and_conserves_carbon():
    phi = 1e6
    out = rates.integrate_population(
        phi,
        2.0e6,
        300.0,
        sigma_V_barn=0.0,
        sigma_H_barn=1.0,
        sigma_ESD_barn=0.5,
        n_ads=0.1,
        theta_sat=0.5,
        n_points=50,
    )
    a = 1.0 * rates.BARN_TO_NM2 * phi * 0.1
    b = 0.5 * rates.BARN_TO_NM2 * phi
    steady = a / (a / 0.5 + b)
    assert out["theta_H"][-1] == pytest.approx(steady, rel=1e-3)
    assert np.all(out["x_total"] == 0.0)
    out2 = rates.integrate_population(
        1e6,
        100.0,
        300.0,
        sigma_V_barn=0.2,
        sigma_DV_barn=0.01,
        sigma_SW_barn=0.001,
        t_eval=np.logspace(-2, 2, 20),
    )
    assert np.max(np.abs(out2["conservation_residual"])) < 1e-10
    assert rates.amorphization_x_max(1.0) == pytest.approx(1.0 / (np.pi * 38.2))
    assert rates.amorphization_x_max(2.0) == pytest.approx(rates.amorphization_x_max(1.0) / 4.0)


def test_population_raman_coordinates():
    r = raman.population_raman(np.array([0.0, 1e-4, 1e-3]), 0.0, 0.0, 0.0)
    assert r["L_D_nm"][0] == np.inf and r["ID_IG"][0] == 0.0
    assert r["L_D_nm"][1] > r["L_D_nm"][2] and r["ID_IG"][2] > r["ID_IG"][1] > 0.0
    assert np.isnan(r["ID_IDprime"][0]) and r["ID_IDprime"][1] == pytest.approx(7.0)
    mixed = raman.population_raman(1e-4, 0.0, 0.0, 1e-4)
    assert mixed["ID_IDprime"] == pytest.approx(10.0)
    assert raman.population_raman(1e-4, 0.0, 1e-4, 0.0, stone_wales_class="sp3")[
        "ID_IDprime"
    ] == pytest.approx(10.0)


def test_population_driver_writes_tables_and_respects_the_bound(tmp_path):
    reg = pop.load_irradiation_parameters()
    rng = np.random.default_rng(0)
    s = pop.sample_parameters(reg, rng, 3)
    assert len(s) == 3 and 19.0 <= s[0]["E_d_eV"] <= 25.0 and 1.0 <= s[0]["L_D_min_nm"] <= 2.0
    tr = pop.trajectory(100.0, pop.Material("graphene"), s[0], reg, pop.FLUENCE_GRID[:12])
    assert np.all(np.diff(tr["x_total"]) >= -1e-12) and tr["sigma_V_barn"][0] > 0.1
    report = pop.run_populations(tmp_path, n_samples=3, energies_keV=(60.0, 100.0), seed=1)
    table = pd.read_parquet(tmp_path / "populations.parquet")
    draws = pd.read_parquet(tmp_path / "populations_draws.parquet")
    assert set(table["material"]) == {"graphene", "swcnt_d1.0nm", "swcnt_d2.0nm"}
    e = report["entries"]["graphene@100keV"]
    assert e["sigma_V_barn"]["q50"] > 0.1 and np.isfinite(
        e["fluence_to_bound_e_nm2"]["L_D_min_1nm"]["q50"]
    )
    assert report["entries"]["graphene@60keV"]["sigma_V_barn"]["q50"] < 1e-9
    assert (tmp_path / "knockon_formulations.json").exists()
    j = json.loads((tmp_path / "populations_report.json").read_text())
    assert j["knockon_formulations"]["adopted"] == "source"
    assert len(draws) == 3 * 2 * len(pop.COARSE_FLUENCE_INDEX) * 3
    # Admissibility probability falls with fluence at 100 keV and the bound is never exceeded
    # where the population is admissible.
    g = table[(table["material"] == "graphene") & (table["E_keV"] == 100.0)].sort_values(
        "fluence_e_nm2"
    )
    assert g["p_admissible_L1nm"].iloc[0] == 1.0 and g["p_admissible_L1nm"].iloc[-1] == 0.0


def test_vacancy_accumulation_matches_the_source_loss_rate_without_fitting():
    """At 100 keV and the source's dose rate the model loses about 1.4 carbons per nm2 after
    1.3e9 e/nm2 (the source's Fig. 2 slope gives 1.3), a check that is not a fit."""
    from sitewindow.defects.thermal import smeared_cross_section_barn

    s_v = smeared_cross_section_barn(100.0, 22.0, "source")
    s_dv = smeared_cross_section_barn(100.0, 14.7, "source")
    out = rates.integrate_population(1e6, 1300.0, 300.0, s_v, sigma_DV_barn=s_dv)
    lost_per_nm2 = (out["x_V"][-1] + 2 * out["x_DV"][-1]) * 38.2
    assert 0.8 < lost_per_nm2 < 2.6
    assert out["x_DV"][-1] > 0.1 * out["x_V"][-1]

"""Thermal-smearing kinematics of the knock-on cross section and the angular threshold of
nanotubes (manual C5; DERIVATIONS 6.2-6.3; benchmark B9).

Four formulations of the smearing are implemented and compared against the published 80 and
100 keV values and the static onset (``compare_formulations``), none with a fitted parameter:

``component_momentum`` (the form first written in DERIVATIONS 6.2, superseded by the correction
to the source's variance convention and kept on record): the beam-direction
velocity v_z is Gaussian with the per-component Debye variance <v_z^2> = (3/8) k_B theta_D / M at
0 K plus the thermal term, and a nucleus moving toward the electron gains the lab-frame recoil
energy T' = (sqrt(T_max) + sqrt(E_v))^2 with E_v = M v_z^2 / 2 (momentum addition);
``source`` (the form of the source's supplement, Meyer et al. 2012, arXiv:1203.2372, equations
4, 10 and 11): the relativistic moving-target transfer T_max(v, E) = (p_e + p_e' + M v)^2 / (2 M)
with p_e the electron momentum at E and p_e' at E + E_n, E_n = M v^2 / 2, and the beam-direction
velocity drawn from P(v) = (pi v2)^(-1/2) exp(-v^2 / v2), whose variance is half of the full
Debye mean-square velocity v2 = (9/8) k_B theta_D / M + (9 k_B T / M)(T/theta_D)^3
int_0^(theta_D/T) x^3/(e^x - 1) dx, that is 1.5 times the per-component variance at 0 K;
``source_kinematics_component_variance``: the source's kinematics with the per-component
variance, which isolates the variance convention as the difference between the first two
(the two kinematic forms agree to the order E_n/E);
``isotropic_speed``: the three-dimensional Debye speed distribution (the chi distribution of
three components) with the recoil taken along the thermal velocity, an upper-bound form that
over-counts the in-plane motion.

In every form the McKinley-Feshbach cross section is evaluated with the moving-target transfer
in place of T_max (the electron's beta unchanged) and set to zero below the threshold; the
Gaussian average is a trapezoidal sum over +/-8 standard deviations on a dense grid, which
resolves the far tail that an adaptive quadrature of a function vanishing over most of its
range can miss.

Nanotubes (DERIVATIONS 6.3): the displacement threshold of a wall atom depends on the angle
chi between the recoil (along the beam) and the local surface normal and on the diameter,
E_d(chi, d) = E_perp(d) + [E_par - E_perp(d)] sin^2 chi with E_perp(d) = E_d,graphene - A / d; the
constants A and E_par are configuration intervals (``data/registry/irradiation_parameters.yaml``),
and the tube cross section is the average over the circumference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad

from sitewindow.constants import ALPHA_FS, AMU_KG, C_LIGHT, K_B_J, M_C12_AMU, M_E_C2_EV, R_E_M
from sitewindow.defects.knockon import BARN_M2, beta_squared, debye_mean_square_velocity, t_max_eV

FORMULATIONS: tuple[str, ...] = (
    "component_momentum",
    "source",
    "source_kinematics_component_variance",
    "isotropic_speed",
)
REGISTERED_FORMULATION = "source"
"""The formulation of DERIVATIONS 6.2 as corrected (the source's variance convention), which decides B9."""
FIRST_FORMULATION = "component_momentum"
"""The form first written in DERIVATIONS 6.2 (per-component variance), superseded and kept on record."""
ADOPTED_FORMULATION = "source"
EV_J = 1.602176634e-19
M_C13_AMU = 13.003355
THETA_D_GRAPHENE_K = 1287.0


def debye_mean_square_velocity_total(
    theta_D_K: float = THETA_D_GRAPHENE_K, T_K: float = 300.0, mass_amu: float = M_C12_AMU
) -> float:
    """Full mean-square velocity v2 (m^2 s^-2) of the Debye model, equation 10 of the source:
    (9/8) k_B theta_D / M + (9 k_B T / M) (T/theta_D)^3 int_0^(theta_D/T) x^3/(e^x - 1) dx."""
    M = mass_amu * AMU_KG
    zero = 9.0 * K_B_J * theta_D_K / (8.0 * M)
    if T_K <= 0:
        return float(zero)
    upper = theta_D_K / T_K
    integral, _ = quad(lambda x: x**3 / np.expm1(x), 0.0, upper, limit=200)
    return float(zero + 9.0 * K_B_J * T_K / M * (T_K / theta_D_K) ** 3 * integral)


def velocity_variance(formulation: str, theta_D_K: float, T_K: float, mass_amu: float) -> float:
    """Variance (m^2 s^-2) of the beam-direction velocity under each formulation."""
    if formulation in ("component_momentum", "source_kinematics_component_variance"):
        return debye_mean_square_velocity(theta_D_K, T_K, mass_amu)
    if formulation == "source":
        return 0.5 * debye_mean_square_velocity_total(theta_D_K, T_K, mass_amu)
    if formulation == "isotropic_speed":
        return debye_mean_square_velocity(theta_D_K, T_K, mass_amu)
    raise ValueError(f"unknown formulation {formulation!r}")


def moving_target_tmax_eV(
    E_keV: float, v_m_s: NDArray[np.float64], mass_amu: float, kinematics: str
) -> NDArray[np.float64]:
    """Lab-frame recoil energy (eV) of a head-on collision with a target moving at v along the
    beam (positive toward the electron)."""
    E = E_keV * 1.0e3 * EV_J
    M = mass_amu * AMU_KG
    v = np.asarray(v_m_s, dtype=float)
    mec2 = M_E_C2_EV * EV_J
    if kinematics == "momentum":
        tmax = float(t_max_eV(E_keV, mass_amu))
        e_v = 0.5 * M * v * v / EV_J
        return (np.sqrt(tmax) + np.sign(v) * np.sqrt(e_v)) ** 2
    if kinematics == "source":
        E_n = 0.5 * M * v * v
        p_e = np.sqrt(E * (E + 2.0 * mec2)) / C_LIGHT
        p_e2 = np.sqrt((E + E_n) * (E + 2.0 * mec2 + E_n)) / C_LIGHT
        return (p_e + p_e2 + M * v) ** 2 / (2.0 * M) / EV_J
    raise ValueError(kinematics)


def _mckinley_feshbach_from_transfer(
    E_keV: float, T_eV: NDArray[np.float64], E_d_eV: float, Z: int = 6
) -> NDArray[np.float64]:
    """McKinley-Feshbach cross section (barn) as a function of the maximum transfer ``T_eV``
    with the electron's beta at ``E_keV`` (equation 9 of the source); zero below threshold."""
    b2 = float(beta_squared(E_keV))
    b = np.sqrt(b2)
    alpha = Z * ALPHA_FS
    x = np.asarray(T_eV, dtype=float) / E_d_eV
    pref = np.pi * Z**2 * R_E_M**2 * (1.0 - b2) / b2**2
    with np.errstate(invalid="ignore", divide="ignore"):
        bracket = (
            (x - 1.0) - b2 * np.log(x) + np.pi * alpha * b * (2.0 * (np.sqrt(x) - 1.0) - np.log(x))
        )
    return np.where(x >= 1.0, pref * bracket, 0.0) / BARN_M2


def smeared_cross_section_barn(
    E_keV: float,
    E_d_eV: float = 22.0,
    formulation: str = ADOPTED_FORMULATION,
    theta_D_K: float = THETA_D_GRAPHENE_K,
    T_K: float = 300.0,
    mass_amu: float = M_C12_AMU,
    Z: int = 6,
    n_sigma: float = 8.0,
    n_grid: int = 16001,
) -> float:
    """Effective displacement cross section (barn) under one smearing formulation."""
    var = velocity_variance(formulation, theta_D_K, T_K, mass_amu)
    s = np.sqrt(var)
    kinematics = (
        "momentum" if formulation in ("component_momentum", "isotropic_speed") else "source"
    )
    if formulation == "isotropic_speed":
        # Speed of a three-dimensional Gaussian velocity with per-component variance var; the
        # recoil along the thermal velocity (upper bound).
        v = np.linspace(0.0, n_sigma * s, n_grid)
        pdf = np.sqrt(2.0 / np.pi) * v**2 / s**3 * np.exp(-0.5 * (v / s) ** 2)
    else:
        v = np.linspace(-n_sigma * s, n_sigma * s, n_grid)
        pdf = np.exp(-0.5 * (v / s) ** 2) / (s * np.sqrt(2.0 * np.pi))
    T = moving_target_tmax_eV(E_keV, v, mass_amu, kinematics)
    sig = _mckinley_feshbach_from_transfer(E_keV, T, E_d_eV, Z)
    return float(np.trapezoid(sig * pdf, v))


def static_onset_keV(E_d_eV: float = 22.0, mass_amu: float = M_C12_AMU) -> float:
    from scipy.optimize import brentq

    return float(brentq(lambda E: float(t_max_eV(E, mass_amu)) - E_d_eV, 10.0, 1000.0))


def compare_formulations(
    energies_keV: Sequence[float] = (80.0, 90.0, 95.0, 100.0, 105.0, 110.0),
    E_d_eV: float = 22.0,
    T_K: float = 300.0,
    reference: dict[str, float] | None = None,
) -> dict[str, object]:
    """Cross sections of every formulation at the energies, the static onset, and the ratios to
    the published 80 and 100 keV values; records which formulations reproduce the 80 keV tail
    (within one order of magnitude of the reference) and the 100 keV value (within a factor of two)."""
    ref = {
        "sigma_80keV_barn": 1.0e-4,
        "sigma_100keV_barn": 0.2,
        "onset_keV": 108.0,
        **(reference or {}),
    }
    out: dict[str, object] = {
        "energies_keV": list(energies_keV),
        "E_d_eV": E_d_eV,
        "T_K": T_K,
        "reference": ref,
        "static_onset_keV": static_onset_keV(E_d_eV),
        "formulations": {},
    }
    for f in FORMULATIONS:
        sig = {
            float(E): smeared_cross_section_barn(float(E), E_d_eV, f, T_K=T_K) for E in energies_keV
        }
        s80 = smeared_cross_section_barn(80.0, E_d_eV, f, T_K=T_K)
        s100 = smeared_cross_section_barn(100.0, E_d_eV, f, T_K=T_K)
        s100_13 = smeared_cross_section_barn(
            100.0,
            E_d_eV,
            f,
            theta_D_K=THETA_D_GRAPHENE_K * np.sqrt(12.0 / 13.0),
            T_K=T_K,
            mass_amu=M_C13_AMU,
        )
        s95_13 = smeared_cross_section_barn(
            95.0,
            E_d_eV,
            f,
            theta_D_K=THETA_D_GRAPHENE_K * np.sqrt(12.0 / 13.0),
            T_K=T_K,
            mass_amu=M_C13_AMU,
        )
        s95 = smeared_cross_section_barn(95.0, E_d_eV, f, T_K=T_K)
        var = velocity_variance(f, THETA_D_GRAPHENE_K, T_K, M_C12_AMU)
        out["formulations"][f] = {
            "sigma_barn": sig,
            "sigma_80keV_barn": s80,
            "sigma_100keV_barn": s100,
            "sigma_100keV_13C_barn": s100_13,
            "ratio_80keV_to_reference": s80 / ref["sigma_80keV_barn"],
            "ratio_100keV_to_reference": s100 / ref["sigma_100keV_barn"],
            "reproduces_80keV_tail": bool(0.1 <= s80 / ref["sigma_80keV_barn"] <= 10.0),
            "reproduces_100keV": bool(0.5 <= s100 / ref["sigma_100keV_barn"] <= 2.0),
            "13C_below_12C": bool(s100_13 < s100 and s95_13 < s95),
            "velocity_sd_m_s": float(np.sqrt(var)),
            "kinematics": "momentum addition"
            if f in ("component_momentum", "isotropic_speed")
            else "source equation 4",
            "variance_convention": {
                "component_momentum": "per-component Debye variance",
                "source": "half of the full Debye mean-square velocity (source equations 10 and 11)",
                "source_kinematics_component_variance": "per-component Debye variance",
                "isotropic_speed": "three-dimensional speed with the recoil along the velocity",
            }[f],
        }
    out["registered_formulation"] = REGISTERED_FORMULATION
    out["first_formulation"] = FIRST_FORMULATION
    out["adopted_formulation"] = ADOPTED_FORMULATION
    out["formulations_reproducing_80keV_tail"] = [
        f for f, r in out["formulations"].items() if r["reproduces_80keV_tail"]
    ]  # type: ignore[union-attr]
    return out


# --------------------------------------------------------------------------- nanotubes


@dataclass(frozen=True)
class TubeThreshold:
    """Angular and diameter dependence of the displacement threshold of a tube wall atom."""

    E_d_graphene_eV: float = 22.0
    A_eV_nm: float = 4.5
    E_parallel_eV: float = 30.0

    def normal_eV(self, diameter_nm: float) -> float:
        return max(self.E_d_graphene_eV - self.A_eV_nm / diameter_nm, 1.0)

    def threshold_eV(self, chi_rad: NDArray[np.float64], diameter_nm: float) -> NDArray[np.float64]:
        e_perp = self.normal_eV(diameter_nm)
        return e_perp + (self.E_parallel_eV - e_perp) * np.sin(np.asarray(chi_rad)) ** 2


def tube_cross_section_barn(
    E_keV: float,
    diameter_nm: float,
    threshold: TubeThreshold | None = None,
    formulation: str = ADOPTED_FORMULATION,
    T_K: float = 300.0,
    n_angles: int = 24,
) -> float:
    """Knock-on cross section per wall atom averaged over the circumference (the beam normal to
    the axis; the atoms' surface normals span every angle to the beam)."""
    thr = threshold or TubeThreshold()
    chi = (np.arange(n_angles) + 0.5) * np.pi / n_angles
    e_d = thr.threshold_eV(chi, diameter_nm)
    vals = [smeared_cross_section_barn(E_keV, float(e), formulation, T_K=T_K) for e in e_d]
    return float(np.mean(vals))


__all__ = [
    "FIRST_FORMULATION",
    "ADOPTED_FORMULATION",
    "FORMULATIONS",
    "REGISTERED_FORMULATION",
    "THETA_D_GRAPHENE_K",
    "TubeThreshold",
    "compare_formulations",
    "debye_mean_square_velocity_total",
    "moving_target_tmax_eV",
    "smeared_cross_section_barn",
    "static_onset_keV",
    "tube_cross_section_barn",
    "velocity_variance",
]

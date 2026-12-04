"""Forward desorption model: coupled Polanyi-Wigner kinetics of a pathway network under a
linear ramp or an isothermal hold (manual C4; DERIVATIONS 4.1-4.7).

For a network with species populations y (per site, in species units) and steps i with rate
constants k_i(T) = nu_i exp(-E_i / k_B T), the rate of step i is r_i = k_i y_{reactant}^{n_i}
(n_i = 1, or 2 for the pairing of monomers). Under a linear ramp T = T_0 + beta t the populations
obey dy/dT = (1/beta) sum_i r_i (products - reactants), the H2 release rate per kelvin is
(1/beta) sum_i h2_i r_i and the H-atom rate (1/beta) sum_i h_i r_i; the integrator is scipy's
Radau at the manual's tolerance with the analytic Jacobian of the rate law, and every reversible
pair of steps enters the populations as one net flux (``_net_flux_matrix``; manual C4). Reverse steps take
E_rev = E_fwd - dE with dE the reaction energy of the forward pathway (detailed balance). The release fraction is the released hydrogen (two
atoms per H2) over the initial hydrogen of the network. T90 is the temperature at which the
isothermal release within tau reaches 0.9 (DERIVATIONS 4.6; closed form for a single
first-order step, root finding otherwise), and the complete-release temperature of a ramp the
first temperature at which the cumulative release passes 0.99 (benchmark B6).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from sitewindow.constants import K_B_EV
from sitewindow.kinetics.pathways import Network, Step

RTOL = 1e-8
ATOL = 1e-12
METHOD = "Radau"
"""Stiff integrator of the ramp and the isothermal hold (manual C4): the implicit Runge-Kutta method
of order 5 (Radau IIA), whose error estimate is filtered through the stiff part of the Jacobian.
BDF, used first, estimates the error without that filter, so that when a hop pair equilibrates at
up to 10^13 s^-1 a deviation the tolerance of the larger population allows, along the fast
direction of the pair, counts as an error of the smaller population; its steps then stayed near
10^-12 s for the rest of the hold (14 of the 2000 basal draws of one run)."""


def resolve_step_barriers(
    network: Network,
    barriers: Mapping[str, float],
    reaction_energies: Mapping[str, float | None],
) -> dict[str, float]:
    """Barrier of every step from the pathway barriers (keyed by ``barrier_key``) and the
    reaction energies of the forward pathways; a reverse step takes E_fwd - dE. Raises
    ``KeyError`` for a step whose pathway has no barrier and ``ValueError`` for a reverse step
    whose pathway has no reaction energy."""
    out: dict[str, float] = {}
    for s in network.steps:
        if s.barrier_key not in barriers:
            raise KeyError(s.barrier_key)
        e = float(barriers[s.barrier_key])
        if s.reverse_of is not None:
            de = reaction_energies.get(s.barrier_key)
            if de is None:
                raise ValueError(f"no reaction energy for the reverse step {s.name}")
            e = e - float(de)
        out[s.name] = max(e, 0.0)
    return out


def rate_constants(
    network: Network, step_barriers: Mapping[str, float], prefactors: Mapping[str, float], T: float
) -> NDArray[np.float64]:
    """k_i(T) for every step, in the log domain."""
    return np.asarray(
        [
            math.exp(math.log(prefactors[s.name]) - step_barriers[s.name] / (K_B_EV * T))
            for s in network.steps
        ],
        dtype=float,
    )


def _stoichiometry(
    network: Network,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int_],
    NDArray[np.int_],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    idx = {s: k for k, s in enumerate(network.species)}
    n_sp, n_st = len(network.species), len(network.steps)
    nu = np.zeros((n_st, n_sp))
    react = np.zeros(n_st, dtype=int)
    order = np.zeros(n_st, dtype=int)
    h2 = np.zeros(n_st)
    h = np.zeros(n_st)
    for i, s in enumerate(network.steps):
        react[i] = idx[s.reactant]
        order[i] = s.order
        nu[i, idx[s.reactant]] -= s.consumes
        if s.product is not None:
            nu[i, idx[s.product]] += s.produces
        h2[i] = s.h2_released
        h[i] = s.h_released
    return nu, react, order, h2, h


def _net_flux_matrix(network: Network, nu: NDArray[np.float64]) -> NDArray[np.float64]:
    """Matrix P with P @ r the step rates in which every forward step of a reversible pair carries
    the net flux of the pair (forward minus reverse rate, one subtraction) and the reverse step
    none. Mathematically P @ r @ nu equals r @ nu; numerically the pair's two rates, which can
    exceed the slow fluxes by thirteen orders of magnitude when a hop barrier is near zero, then
    enter the two populations as one rounded value with opposite signs, so that their rounding
    error never reaches the sum of the two populations, which is what the slow steps change. A
    reverse step whose stoichiometry is not the exact opposite of its forward step is kept
    separate."""
    n_st = len(network.steps)
    index = {s.name: i for i, s in enumerate(network.steps)}
    P = np.eye(n_st)
    for j, s in enumerate(network.steps):
        i = index.get(s.reverse_of) if s.reverse_of is not None else None
        if i is not None and np.array_equal(nu[j], -nu[i]):
            P[i, j] = -1.0
            P[j, j] = 0.0
    return P


def _rates(
    k: NDArray[np.float64], y: NDArray[np.float64], react: NDArray[np.int_], order: NDArray[np.int_]
) -> NDArray[np.float64]:
    """Step rates k_i y^n_i. A first-order rate is linear in its population on both sides of zero,
    so that a population driven a rounding error below zero decays back and the rate law has no
    kink where a population is exhausted; a second-order rate takes a negative population as
    zero, since its square would otherwise consume a population that is not there."""
    pop = y[react]
    return np.where(order == 1, k * pop, k * np.maximum(pop, 0.0) ** order)


def _jacobian(
    k: NDArray[np.float64],
    y: NDArray[np.float64],
    nu: NDArray[np.float64],
    react: NDArray[np.int_],
    order: NDArray[np.int_],
    released: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Analytic Jacobian of the state derivative (populations, then released hydrogen) with
    respect to the state: dr_i/dy_j = n_i k_i y_j^(n_i - 1) for the reactant j of step i (k_i for
    a first-order step, zero for a higher-order step whose reactant is not positive, as in
    ``_rates``), mapped through the stoichiometry. The released hydrogen enters no rate, so its
    column is zero."""
    n_st, n_sp = nu.shape
    drdy = np.zeros((n_st, n_sp + 1))
    pop = np.maximum(y[react], 0.0)
    drdy[np.arange(n_st), react] = np.where(
        order == 1, k, k * order * pop ** np.maximum(order - 1, 0)
    )
    return np.vstack([nu.T @ drdy, released @ drdy])


@dataclass
class RampResult:
    T: NDArray[np.float64]
    populations: NDArray[np.float64]
    rate_h2_per_K: NDArray[np.float64]
    rate_h_per_K: NDArray[np.float64]
    released_fraction: NDArray[np.float64]
    beta_K_s: float
    initial_hydrogen: float


def integrate_ramp(
    network: Network,
    step_barriers: Mapping[str, float],
    prefactors: Mapping[str, float],
    beta_K_s: float,
    T0: float = 300.0,
    T1: float = 1000.0,
    n_points: int = 701,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> RampResult:
    """Populations, release rates per kelvin and cumulative release along a linear ramp."""
    nu, react, order, h2, h = _stoichiometry(network)
    y0 = np.array([network.initial.get(s, 0.0) for s in network.species], dtype=float)
    h_init = network.initial_hydrogen
    E = np.array([step_barriers[s.name] for s in network.steps])
    lognu = np.array([math.log(prefactors[s.name]) for s in network.steps])
    n_sp = len(network.species)

    def k_of(T: float) -> NDArray[np.float64]:
        return np.exp(lognu - E / (K_B_EV * T))

    net = _net_flux_matrix(network, nu)

    # The integration variable is the temperature rise s = T - T0, so that the first steps,
    # which resolve rates up to 10^13 per kelvin, are not limited by the spacing of floating-point
    # numbers near T0 (5.7e-14 K at 300 K).
    def rhs(s: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
        y = state[:n_sp]
        r = _rates(k_of(T0 + s), y, react, order)
        dy = (net @ r) @ nu
        return np.concatenate([dy, [2.0 * (h2 @ r) + (h @ r)]]) / beta_K_s

    released_weight = 2.0 * h2 + h

    def jac(s: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
        k = k_of(T0 + s)
        return _jacobian(k, state[:n_sp], nu, react, order, released_weight) / beta_K_s

    T_grid = np.linspace(T0, T1, n_points)
    sol = solve_ivp(
        rhs,
        (0.0, T1 - T0),
        np.concatenate([y0, [0.0]]),
        t_eval=T_grid - T0,
        method=METHOD,
        jac=jac,
        rtol=rtol,
        atol=atol,
    )
    y_sol = np.asarray(sol.y, dtype=float) if sol.success else np.empty((n_sp + 1, 0))
    if y_sol.ndim != 2 or y_sol.shape[1] != n_points:
        # A ramp the stiff solver could not follow (rates far above the ramp rate at its start):
        # the result is undefined rather than partial.
        nan = np.full(n_points, np.nan)
        return RampResult(
            T_grid, np.full((n_points, n_sp), np.nan), nan, nan, nan, beta_K_s, h_init
        )
    pops = np.clip(y_sol[:n_sp].T, 0.0, None)
    rate_h2 = np.zeros(n_points)
    rate_h = np.zeros(n_points)
    for n, T in enumerate(T_grid):
        r = _rates(k_of(float(T)), pops[n], react, order)
        rate_h2[n] = (h2 @ r) / beta_K_s
        rate_h[n] = (h @ r) / beta_K_s
    released = np.clip(y_sol[n_sp], 0.0, None) / h_init if h_init > 0 else np.zeros(n_points)
    return RampResult(T_grid, pops, rate_h2, rate_h, np.minimum(released, 1.0), beta_K_s, h_init)


def integrate_isothermal(
    network: Network,
    step_barriers: Mapping[str, float],
    prefactors: Mapping[str, float],
    T: float,
    tau_s: float,
    rtol: float = 1e-7,
    atol: float = 1e-12,
) -> float:
    """Released hydrogen fraction after ``tau_s`` at temperature ``T`` from the initial state."""
    if len(network.steps) == 1 and network.steps[0].order == 1 and len(network.species) == 1:
        s = network.steps[0]
        k = math.exp(math.log(prefactors[s.name]) - step_barriers[s.name] / (K_B_EV * T))
        return float(-math.expm1(-k * tau_s))
    nu, react, order, h2, h = _stoichiometry(network)
    y0 = np.array([network.initial.get(sp, 0.0) for sp in network.species], dtype=float)
    h_init = network.initial_hydrogen
    rates = rate_constants(network, step_barriers, prefactors, T)
    n_sp = len(network.species)

    net = _net_flux_matrix(network, nu)

    def rhs(t: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
        r = _rates(rates, state[:n_sp], react, order)
        return np.concatenate([(net @ r) @ nu, [2.0 * (h2 @ r) + (h @ r)]])

    released_weight = 2.0 * h2 + h

    def jac(t: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
        return _jacobian(rates, state[:n_sp], nu, react, order, released_weight)

    sol = solve_ivp(
        rhs,
        (0.0, tau_s),
        np.concatenate([y0, [0.0]]),
        method=METHOD,
        jac=jac,
        rtol=rtol,
        atol=atol,
    )
    return float(min(max(sol.y[n_sp, -1], 0.0) / h_init, 1.0)) if h_init > 0 else 0.0


def release_temperature(
    network: Network,
    step_barriers: Mapping[str, float],
    prefactors: Mapping[str, float],
    tau_s: float = 1.0e3,
    fraction: float = 0.9,
    bounds: tuple[float, float] = (50.0, 3000.0),
) -> float:
    """Temperature at which the isothermal release within ``tau_s`` reaches ``fraction``
    (T90 for the default); ``inf`` when the upper bound does not reach it, the lower bound when
    it is exceeded there already."""
    if len(network.steps) == 1 and network.steps[0].order == 1 and len(network.species) == 1:
        s = network.steps[0]
        denom = math.log(prefactors[s.name] * tau_s / (-math.log1p(-fraction)))
        return float("inf") if denom <= 0 else step_barriers[s.name] / (K_B_EV * denom)

    def g(T: float) -> float:
        return integrate_isothermal(network, step_barriers, prefactors, T, tau_s) - fraction

    lo, hi = bounds
    if g(lo) >= 0.0:
        return lo
    if g(hi) < 0.0:
        return float("inf")
    return float(brentq(g, lo, hi, xtol=0.05))


def complete_release_temperature(ramp: RampResult, fraction: float = 0.99) -> float:
    """First ramp temperature at which the cumulative release reaches ``fraction`` (linear
    interpolation between grid points); ``inf`` when the ramp ends below it."""
    f = ramp.released_fraction
    above = np.flatnonzero(f >= fraction)
    if len(above) == 0:
        return float("inf")
    k = int(above[0])
    if k == 0:
        return float(ramp.T[0])
    t0, t1, f0, f1 = ramp.T[k - 1], ramp.T[k], f[k - 1], f[k]
    return float(t0 + (fraction - f0) / (f1 - f0) * (t1 - t0)) if f1 > f0 else float(t1)


@dataclass(frozen=True)
class Peak:
    T_K: float
    height: float
    fwhm_K: float


def find_peaks(
    T: ArrayLike,
    rate: ArrayLike,
    min_fraction: float = 0.02,
    min_separation_K: float = 5.0,
) -> list[Peak]:
    """Local maxima of a spectrum higher than ``min_fraction`` of its maximum, with the full
    width at half maximum measured on each side down to the nearer of half height and the
    adjacent minimum; maxima closer than ``min_separation_K`` keep the higher one."""
    t = np.asarray(T, dtype=float)
    r = np.asarray(rate, dtype=float)
    if len(r) < 3 or not np.isfinite(r).any() or r.max() <= 0:
        return []
    cand = [
        k
        for k in range(1, len(r) - 1)
        if r[k] >= r[k - 1] and r[k] > r[k + 1] and r[k] >= min_fraction * r.max()
    ]
    peaks: list[Peak] = []
    for k in cand:
        half = 0.5 * r[k]
        left = k
        while left > 0 and r[left] > half and r[left - 1] <= r[left]:
            left -= 1
        right = k
        while right < len(r) - 1 and r[right] > half and r[right + 1] <= r[right]:
            right += 1
        peaks.append(Peak(float(t[k]), float(r[k]), float(t[right] - t[left])))
    merged: list[Peak] = []
    for p in sorted(peaks, key=lambda q: q.T_K):
        if merged and p.T_K - merged[-1].T_K < min_separation_K:
            if p.height > merged[-1].height:
                merged[-1] = p
        else:
            merged.append(p)
    return merged


def single_step_network_peak(step: Step, barrier_eV: float, nu_s: float, beta_K_s: float) -> float:
    """Redhead peak of a single first-order step (analytic check of the integrator)."""
    from sitewindow.kinetics.polanyi_wigner import redhead_peak_temperature

    return redhead_peak_temperature(barrier_eV, nu_s, beta_K_s, order=step.order)


__all__ = [
    "ATOL",
    "Peak",
    "RTOL",
    "RampResult",
    "complete_release_temperature",
    "find_peaks",
    "integrate_isothermal",
    "integrate_ramp",
    "rate_constants",
    "release_temperature",
    "resolve_step_barriers",
    "single_step_network_peak",
]

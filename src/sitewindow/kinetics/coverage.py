"""Coverage-dependent release pathways (manual C4, revision after the W4 result; DERIVATIONS 4.10).

The release pathway of chemisorbed hydrogen on a sheet or tube depends on its coverage theta
(hydrogen atoms per carbon). At low coverage the hydrogen sits in isolated ortho and para
dimers and releases through the dimer network of 4.7 (the regime of the graphite TPD
benchmarks). As the coverage grows the dimers merge into compact clusters and, at saturation,
into graphane-like domains; the hydrogen inside a domain releases through the graphane same-side
pair pathway (the full-coverage step of B12) and the hydrogen at the domain edges through the
cluster-edge pathways (the ortho and para pairs at the periphery of a same-side tetramer).

Model. The fraction of hydrogen in isolated dimers is the probability that none of the z
carbons neighbouring a dimer carries hydrogen under random occupancy, w_iso(theta) =
(1 - theta)^z with z = 4 (the first-neighbour shell of a dimer on the honeycomb lattice). The
clustered hydrogen forms compact domains of N atoms, N = theta / x_nuc for a nucleation density
x_nuc of domains per carbon (the defects of a defective sheet, or a prior for the pristine
sheet); the fraction of a compact domain within one bond length of its boundary is
f_edge(N) = min(1, 2 delta sqrt(pi n_C / N)) with delta = 0.142 nm and n_C = 38.2 nm^-2, that is
3.1 / sqrt(N). The release fraction at (T_r, tau_r) is

    f(theta) = w_iso f_dimer + (1 - w_iso) [ f_edge f_cluster_edge + (1 - f_edge) f_graphane ].

Until the cluster-edge barriers are computed (pathways ``cluster_para_recomb`` and
``cluster_ortho_recomb`` of the barrier workflow, queued at Tiers 2 and 3) the cluster-edge
barrier is drawn uniformly between the lowest dimer recombination barrier and the graphane pair
barrier of the same tier and flagged ``cluster_edge_barrier_bracket``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from sitewindow.constants import K_B_EV

REGISTRY = Path("data/registry/coverage_model.yaml")


def _registry() -> dict:
    try:
        return yaml.safe_load(REGISTRY.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


_REG = _registry()
Z_DIMER_NEIGHBOURS = int(_REG.get("isolated_dimer_neighbours", {}).get("z", 4))
"""Carbons neighbouring a dimer on the honeycomb lattice (the first shell of the pair)."""
BOND_LENGTH_NM = float(_REG.get("edge_fraction", {}).get("bond_length_nm", 0.142))
AREAL_CARBON_DENSITY_NM2 = float(
    _REG.get("edge_fraction", {}).get("areal_carbon_density_nm2", 38.2)
)
_PRIOR = _REG.get("domain_nucleation_density_per_C", {}).get("prior", (1.0e-4, 1.0e-2))
NUCLEATION_DENSITY_PRIOR: tuple[float, float] = (float(_PRIOR[0]), float(_PRIOR[1]))
"""Log-uniform prior on the domain nucleation density of a pristine sheet (domains per carbon):
saturated domains of 100 to 10^4 hydrogen atoms (registry ``data/registry/coverage_model.yaml``)."""
ASSUMPTION_STATUS = {k: v.get("status") for k, v in _REG.items() if isinstance(v, dict)}
"""Status of every constant of the model as registered (unanchored assumptions are listed on the limitations page)."""
EDGE_FRACTION_COEFFICIENT = 2.0 * BOND_LENGTH_NM * float(np.sqrt(np.pi * AREAL_CARBON_DENSITY_NM2))
"""f_edge = min(1, coefficient / sqrt(N)) for a compact domain of N atoms (about 3.1)."""


def isolated_fraction(theta: np.ndarray | float, z: int = Z_DIMER_NEIGHBOURS) -> np.ndarray:
    """Fraction of the hydrogen in isolated dimers at coverage theta (atoms per carbon)."""
    th = np.clip(np.asarray(theta, dtype=float), 0.0, 1.0)
    return np.asarray((1.0 - th) ** z, dtype=float)


def edge_fraction(n_atoms: np.ndarray | float) -> np.ndarray:
    """Fraction of a compact domain of ``n_atoms`` hydrogen atoms within one bond of its edge."""
    n = np.maximum(np.asarray(n_atoms, dtype=float), 1.0)
    return np.asarray(np.minimum(1.0, EDGE_FRACTION_COEFFICIENT / np.sqrt(n)), dtype=float)


def domain_size(theta: np.ndarray | float, x_nuc: np.ndarray | float) -> np.ndarray:
    """Atoms per domain when the clustered hydrogen gathers around x_nuc nuclei per carbon."""
    size = np.asarray(theta, dtype=float) / np.maximum(np.asarray(x_nuc, dtype=float), 1e-12)
    return np.asarray(size, dtype=float)


def nucleation_density_draws(
    rng: np.random.Generator, n: int, prior: tuple[float, float] = NUCLEATION_DENSITY_PRIOR
) -> np.ndarray:
    lo, hi = np.log10(prior[0]), np.log10(prior[1])
    return 10.0 ** rng.uniform(lo, hi, n)


def combine_release(
    theta: float,
    f_dimer: np.ndarray,
    f_cluster_edge: np.ndarray,
    f_graphane: np.ndarray,
    x_nuc: np.ndarray,
) -> np.ndarray:
    """Release fraction at coverage theta from the three pathway regimes (module docstring)."""
    w = isolated_fraction(theta)
    fe = (
        edge_fraction(domain_size(theta, x_nuc))
        if theta > 0
        else np.ones_like(np.asarray(x_nuc, dtype=float))
    )
    f = w * f_dimer + (1.0 - w) * (fe * f_cluster_edge + (1.0 - fe) * f_graphane)
    return np.asarray(f, dtype=float)


def first_order_release(
    E_eV: np.ndarray, log10_nu: np.ndarray, T_K: float, tau_s: float
) -> np.ndarray:
    k = 10.0**log10_nu * np.exp(-np.asarray(E_eV, dtype=float) / (K_B_EV * T_K))
    return -np.expm1(-k * tau_s)


def bracket_barrier_draws(
    lo_eV: float, hi_eV: float, rng: np.random.Generator, n: int
) -> np.ndarray:
    """Uniform draws between the lowest dimer recombination barrier and the graphane pair barrier."""
    lo, hi = (lo_eV, hi_eV) if lo_eV <= hi_eV else (hi_eV, lo_eV)
    return rng.uniform(lo, hi, n)


def saturated_release_temperature(
    f_edge: np.ndarray,
    E_edge: np.ndarray,
    lognu_edge: np.ndarray,
    E_gra: np.ndarray,
    lognu_gra: np.ndarray,
    tau_s: float,
    target: float = 0.9,
    T_lo: float = 150.0,
    T_hi: float = 4000.0,
    n_iter: int = 60,
) -> np.ndarray:
    """T90 of the saturated sheet: the temperature at which the edge and interior first-order
    channels together release ``target`` of the hydrogen within tau (bisection per sample)."""
    lo = np.full_like(np.asarray(E_gra, dtype=float), T_lo)
    hi = np.full_like(lo, T_hi)
    E_edge, lognu_edge, E_gra, lognu_gra, f_edge = (
        np.asarray(a, dtype=float) for a in (E_edge, lognu_edge, E_gra, lognu_gra, f_edge)
    )
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        k_e = 10.0**lognu_edge * np.exp(-E_edge / (K_B_EV * mid))
        k_g = 10.0**lognu_gra * np.exp(-E_gra / (K_B_EV * mid))
        f = f_edge * (-np.expm1(-k_e * tau_s)) + (1.0 - f_edge) * (-np.expm1(-k_g * tau_s))
        below = f < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return np.asarray(0.5 * (lo + hi), dtype=float)


__all__ = [
    "AREAL_CARBON_DENSITY_NM2",
    "ASSUMPTION_STATUS",
    "REGISTRY",
    "BOND_LENGTH_NM",
    "EDGE_FRACTION_COEFFICIENT",
    "NUCLEATION_DENSITY_PRIOR",
    "Z_DIMER_NEIGHBOURS",
    "bracket_barrier_draws",
    "combine_release",
    "domain_size",
    "edge_fraction",
    "first_order_release",
    "isolated_fraction",
    "nucleation_density_draws",
    "saturated_release_temperature",
]

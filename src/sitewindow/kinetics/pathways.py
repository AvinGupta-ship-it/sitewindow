"""Pathway networks of the forward desorption model (manual C4; DERIVATIONS 4.7).

A network is a set of adsorbate species on one site class with the elementary steps between
them and to the gas phase. Every step is first order in its reactant (a pre-formed dimer
recombines unimolecularly, a hydrogen hops) except the pairing of two monomers, which is second
order; every step has a barrier from the landscape (``barrier_key``) and a prefactor drawn from
the prior of the forward model. A transformation step and its reverse share one computed
pathway: the reverse barrier follows by detailed balance from the forward barrier and the
reaction energy of that pathway (final minus initial state), so that the network conserves the
relative energies of the dimer configurations the landscape computed.

Basal plane (the published mechanism of Hornekaer et al. 2006, as restated by Sljivancanin et
al. 2009 and Gavardi, Cuppen and Hornekaer 2009): the para dimer recombines directly with the
lowest barrier; the ortho dimer converts through the meta dimer to the para dimer and
recombines from there, its direct recombination carrying a higher barrier; the meta dimer may
also recombine directly; monomers desorb as atoms (binding energy plus the sticking barrier) or
pair by diffusion. The dimer populations are those formed during dosing: the forward model
starts from dimers alone at low coverage, with the ortho fraction a parameter of the run
(peak positions of first-order steps do not depend on it; peak heights do).

Tubes, vacancies, graphane and physisorption are single-species networks: the exterior ortho
dimer of an armchair tube recombining at its own barrier, the two dangling-bond hydrogens of a
monovacancy, a same-side (meta-type) pair of chair graphane as the representative full-coverage
step of benchmark B12, and molecular desorption of physisorbed H2 with the site energy as the
barrier (no activation beyond the well depth).

Populations are per site and counted in units of the species; ``h_per_unit`` converts them to
hydrogen atoms so that the release fraction is the released hydrogen over the initial hydrogen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MONOMER_DESORPTION_KEY = "basal/monomer_atom_desorption"
"""Composite barrier of the atom desorption of a basal monomer: the calibrated binding energy of
the H atom plus the sticking barrier of the reverse process (the workflow builds it)."""


@dataclass(frozen=True)
class Step:
    """An elementary step: ``reactant`` -> ``product`` (``None``: the gas phase)."""

    name: str
    reactant: str
    product: str | None
    barrier_key: str
    order: int = 1
    h2_released: int = 0
    h_released: int = 0
    reverse_of: str | None = None
    """Name of the forward step whose pathway this step reverses (detailed balance)."""
    consumes: int = 1
    produces: int = 1

    @property
    def releases(self) -> bool:
        return self.product is None


@dataclass(frozen=True)
class Network:
    name: str
    site_class: str
    label: str
    species: tuple[str, ...]
    h_per_unit: dict[str, int]
    steps: tuple[Step, ...]
    initial: dict[str, float]
    diameter_nm: float | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def initial_hydrogen(self) -> float:
        return float(sum(self.h_per_unit[s] * self.initial.get(s, 0.0) for s in self.species))

    @property
    def barrier_keys(self) -> tuple[str, ...]:
        seen: list[str] = []
        for s in self.steps:
            if s.barrier_key not in seen:
                seen.append(s.barrier_key)
        return tuple(seen)

    def step(self, name: str) -> Step:
        for s in self.steps:
            if s.name == name:
                return s
        raise KeyError(name)

    def without_steps(self, names: set[str]) -> Network:
        """A copy without the named steps (a step whose barrier has no record is omitted and
        the omission is recorded by the workflow)."""
        return Network(
            self.name,
            self.site_class,
            self.label,
            self.species,
            dict(self.h_per_unit),
            tuple(s for s in self.steps if s.name not in names),
            dict(self.initial),
            self.diameter_nm,
            self.notes,
            dict(self.extra),
        )


def basal_network(
    ortho_fraction: float = 0.5, monomer_fraction: float = 0.0, label: str = "basal dimers"
) -> Network:
    """Monomer, ortho, meta and para populations on the basal plane with the published
    transformation and recombination steps (module docstring). ``ortho_fraction`` is the ortho
    share of the dimer population and ``monomer_fraction`` the share of the initial hydrogen
    held in monomers."""
    if not 0.0 <= ortho_fraction <= 1.0 or not 0.0 <= monomer_fraction <= 1.0:
        raise ValueError("fractions must lie in [0, 1]")
    dimers = 1.0 - monomer_fraction
    steps = (
        Step("para_recomb", "p", None, "basal/para_recomb", h2_released=1),
        Step("ortho_recomb", "o", None, "basal/ortho_recomb", h2_released=1),
        Step("meta_recomb", "t", None, "basal/meta_recomb", h2_released=1),
        Step("meta_to_ortho", "t", "o", "basal/meta_to_ortho_hop"),
        Step("ortho_to_meta", "o", "t", "basal/meta_to_ortho_hop", reverse_of="meta_to_ortho"),
        Step("para_to_meta", "p", "t", "basal/para_to_meta_hop"),
        Step("meta_to_para", "t", "p", "basal/para_to_meta_hop", reverse_of="para_to_meta"),
        Step("monomer_desorption", "m", None, MONOMER_DESORPTION_KEY, h_released=1),
        Step("monomer_pairing", "m", "p", "basal/monomer_hop", order=2, consumes=2),
    )
    return Network(
        name="basal",
        site_class="basal",
        label=label,
        species=("m", "o", "t", "p"),
        h_per_unit={"m": 1, "o": 2, "t": 2, "p": 2},
        steps=steps,
        initial={
            "m": monomer_fraction,
            "o": 0.5 * dimers * ortho_fraction,
            "t": 0.0,
            "p": 0.5 * dimers * (1.0 - ortho_fraction),
        },
        notes="populations per basal site in hydrogen-atom units of one; dimers hold two atoms",
        extra={"ortho_fraction": ortho_fraction, "monomer_fraction": monomer_fraction},
    )


def tube_network(diameter_nm: float, site_class: str = "cnt_armchair") -> Network:
    """Exterior ortho dimer of a nanotube recombining at its own barrier."""
    return Network(
        name=f"{site_class}_d{diameter_nm:.2f}",
        site_class=site_class,
        label=f"{site_class} exterior ortho dimer, d = {diameter_nm:.2f} nm",
        species=("o",),
        h_per_unit={"o": 2},
        steps=(
            Step(
                "ortho_exterior_recomb",
                "o",
                None,
                f"{site_class}/ortho_exterior_recomb",
                h2_released=1,
            ),
        ),
        initial={"o": 1.0},
        diameter_nm=diameter_nm,
    )


def vacancy_network() -> Network:
    """The two dangling-bond hydrogens of a monovacancy recombining."""
    return Network(
        name="monovacancy",
        site_class="monovacancy",
        label="monovacancy dangling-bond pair",
        species=("v",),
        h_per_unit={"v": 2},
        steps=(
            Step(
                "dangling_pair_recomb", "v", None, "monovacancy/dangling_pair_recomb", h2_released=1
            ),
        ),
        initial={"v": 1.0},
    )


def graphane_network() -> Network:
    """A same-side pair of chair graphane recombining (the full-coverage step of B12)."""
    return Network(
        name="graphane",
        site_class="basal",
        label="chair graphane same-side pair",
        species=("g",),
        h_per_unit={"g": 2},
        steps=(
            Step("graphane_pair_recomb", "g", None, "basal/graphane_pair_recomb", h2_released=1),
        ),
        initial={"g": 1.0},
        notes="one representative pair pathway of the hydrogenated sheet",
    )


def cluster_edge_network() -> Network:
    """Hydrogen at the periphery of a cluster or graphane domain: the para and the ortho pair at
    the edge of a same-side tetramer recombine in parallel (first order per channel), the lower
    barrier dominating (coverage model of ``kinetics.coverage``)."""
    return Network(
        name="cluster_edge",
        site_class="basal",
        label="cluster-edge pairs of a same-side tetramer",
        species=("e",),
        h_per_unit={"e": 2},
        steps=(
            Step("cluster_para_recomb", "e", None, "basal/cluster_para_recomb", h2_released=1),
            Step("cluster_ortho_recomb", "e", None, "basal/cluster_ortho_recomb", h2_released=1),
        ),
        initial={"e": 1.0},
        notes="the edge channel of the saturated sheet; bracketed between the para dimer and the graphane pair until computed",
    )


def physisorption_network(site_class: str, site_id: str) -> Network:
    """Molecular desorption of physisorbed H2 from a site, with the site energy as the barrier."""
    key = f"physisorption/{site_class}/{site_id}"
    return Network(
        name=f"physisorption_{site_class}",
        site_class=site_class,
        label=f"physisorbed H2, {site_class} ({site_id})",
        species=("h2",),
        h_per_unit={"h2": 2},
        steps=(Step("desorption", "h2", None, key, h2_released=1),),
        initial={"h2": 1.0},
        notes="barrierless desorption from the well; the site energy is the barrier",
    )


__all__ = [
    "cluster_edge_network",
    "MONOMER_DESORPTION_KEY",
    "Network",
    "Step",
    "basal_network",
    "graphane_network",
    "physisorption_network",
    "tube_network",
    "vacancy_network",
]

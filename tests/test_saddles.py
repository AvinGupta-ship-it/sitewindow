"""Located first-order saddles: P-RFO search, partial-Hessian modes and endpoint verification."""

from dataclasses import dataclass, field

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator as ASECalculator
from ase.calculators.calculator import all_changes

from sitewindow.atomistic.workflows.saddles import (
    Evaluator,
    active_atoms,
    bofill_update,
    channel_check,
    deuterium_shift,
    endpoint_structures,
    locate_saddle,
    normal_modes,
    partial_hessian,
    prfo_search,
    recombination_classifier,
    transplant,
)

A_WELL = 1.0
K_SIDE = 4.0
COUPLING = 0.3


class DoubleWell(ASECalculator):
    """One hydrogen on V = a (x^2 - 1)^2 + k (y^2 + z^2) / 2 + c x y: minima near x = -1 and
    x = +1 and a first-order saddle at the origin."""

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, z = self.atoms.positions[0]
        e = A_WELL * (x * x - 1.0) ** 2 + 0.5 * K_SIDE * (y * y + z * z) + COUPLING * x * y
        f = np.zeros((len(self.atoms), 3))
        f[0] = [
            -(4.0 * A_WELL * x * (x * x - 1.0) + COUPLING * y),
            -(K_SIDE * y + COUPLING * x),
            -K_SIDE * z,
        ]
        self.results = {"energy": float(e), "forces": f}


@dataclass
class ModelCalculator:
    name: str = "double_well"
    tier: str = "T3"
    extra: dict = field(default_factory=dict)

    def attach(self, atoms: Atoms) -> None:
        atoms.calc = DoubleWell()

    def settings(self) -> dict:
        return {"model": "double_well", **self.extra}


def _one_atom(x, y, z) -> Atoms:
    return Atoms("H", positions=[[x, y, z]], cell=[20, 20, 20], pbc=False)


def test_normal_modes_reproduce_harmonic_frequencies_and_sign():
    k = np.diag([-5.0, 10.0, 20.0])
    modes = normal_modes(k, [1.008])
    assert modes.frequencies_cm1[0] < 0 < modes.frequencies_cm1[1] < modes.frequencies_cm1[2]
    assert modes.n_imaginary() == 1
    ratio = modes.frequencies_cm1[2] / modes.frequencies_cm1[1]
    assert ratio == pytest.approx(np.sqrt(2.0), rel=1e-12)
    assert np.allclose(np.linalg.norm(modes.vectors, axis=0), 1.0)


def test_bofill_update_satisfies_the_secant_condition():
    rng = np.random.default_rng(1)
    B = np.diag(rng.uniform(1, 3, 6))
    s = rng.normal(size=6)
    y = rng.normal(size=6)
    B1 = bofill_update(B, s, y)
    assert np.allclose(B1 @ s, y)
    assert np.allclose(B1, B1.T)


def test_partial_hessian_of_the_model_matches_the_analytic_block(tmp_path):
    ev = Evaluator(_one_atom(0.0, 0.0, 0.0), ModelCalculator(), tmp_path)
    H = partial_hessian(ev, np.zeros((1, 3)), [0], delta_A=1e-3)
    exact = np.array([[-4.0 * A_WELL, COUPLING, 0.0], [COUPLING, K_SIDE, 0.0], [0, 0, K_SIDE]])
    assert np.allclose(H, exact, atol=1e-5)
    again = Evaluator(_one_atom(0.0, 0.0, 0.0), ModelCalculator(), tmp_path)
    partial_hessian(again, np.zeros((1, 3)), [0], delta_A=1e-3)
    assert again.n_computed == 0 and again.n_cached == 6


def test_prfo_converges_to_the_saddle_from_a_displaced_start(tmp_path):
    ev = Evaluator(_one_atom(0.35, -0.2, 0.15), ModelCalculator(), tmp_path)
    res = prfo_search(ev, _one_atom(0.35, -0.2, 0.15), [0], fmax=1e-4, max_steps=60)
    assert res.converged
    assert np.allclose(res.positions[0], 0.0, atol=1e-4)
    assert res.energy_eV == pytest.approx(A_WELL, abs=1e-6)


def test_prfo_climbs_from_near_a_minimum(tmp_path):
    ev = Evaluator(_one_atom(-0.8, 0.1, 0.0), ModelCalculator(), tmp_path)
    res = prfo_search(ev, _one_atom(-0.8, 0.1, 0.0), [0], fmax=1e-4, max_steps=100)
    assert res.converged and np.allclose(res.positions[0], 0.0, atol=1e-4)


def test_locate_saddle_verifies_one_imaginary_mode_and_both_endpoints(tmp_path):
    def classify(a: Atoms) -> str:
        x = a.positions[0, 0]
        return "initial" if x < -0.5 else ("product" if x > 0.5 else "other")

    res = locate_saddle(
        _one_atom(0.2, 0.1, -0.05),
        ModelCalculator(),
        [0],
        classify,
        tmp_path,
        fmax=1e-3,
    )
    assert res.located and res.caveat is None
    assert res.n_imaginary == 1 and res.imaginary_cm1 is not None and res.imaginary_cm1 < 0
    assert sorted(res.endpoints.values()) == ["initial", "product"]
    assert res.energy_eV == pytest.approx(A_WELL, abs=1e-5)


def test_locate_saddle_rejects_a_minimum_and_names_the_reason(tmp_path):
    def classify(a: Atoms) -> str:
        x = a.positions[0, 0]
        return "initial" if x < -0.5 else ("product" if x > 0.5 else "other")

    res = locate_saddle(
        _one_atom(-1.0, 0.0, 0.0),
        ModelCalculator(extra={"variant": "minimum"}),
        [0],
        classify,
        tmp_path,
        fmax=1e-3,
        max_steps=0,
    )
    assert not res.located
    assert "0 imaginary modes" in res.caveat


def test_endpoint_structures_scale_the_largest_displacement():
    a = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    v = np.array([[0.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
    out = endpoint_structures(a, v, step_A=0.1)
    d = np.linalg.norm(out["plus"].positions - a.positions, axis=1)
    assert d.max() == pytest.approx(0.1)
    assert np.allclose(out["minus"].positions - a.positions, -(out["plus"].positions - a.positions))


def _sheet_pair() -> Atoms:
    a = Atoms(
        "C4H2",
        positions=[
            [0.0, 0.0, 0.0],
            [1.42, 0.0, 0.0],
            [2.84, 0.0, 0.0],
            [4.26, 0.0, 0.0],
            [0.0, 0.0, 1.12],
            [1.42, 0.0, 1.12],
        ],
        cell=[12, 12, 12],
        pbc=False,
    )
    return a


def test_active_atoms_are_the_hydrogens_and_their_carbon_neighbours():
    a = _sheet_pair()
    assert active_atoms(a, [4, 5]) == [4, 5, 0, 1]
    far = a.copy()
    far.positions[4] = [0.0, 0.0, 4.0]
    assert active_atoms(far, [4, 5], initial=a) == [4, 5, 0, 1]


def test_channel_check_flags_detached_atoms_and_classifier_names_endpoints():
    a = _sheet_pair()
    assert channel_check(a, [4, 5])[0]
    out = a.copy()
    out.positions[4] = [0.0, 0.0, 4.5]
    out.positions[5] = [3.0, 0.0, 6.0]
    ok, why = channel_check(out, [4, 5])
    assert not ok and "leaves the recombination channel" in why
    classify = recombination_classifier(a, [4, 5], h2_bond_A=0.75)
    assert classify(a) == "initial"
    h2 = a.copy()
    h2.positions[4] = [0.6, 0.0, 3.0]
    h2.positions[5] = [1.35, 0.0, 3.0]
    assert classify(h2) == "product"
    assert classify(out) == "other"


def test_deuterium_shift_combines_the_four_zero_point_energies():
    init = {"H": {"zpe_eV": 0.40}, "D": {"zpe_eV": 0.29}}
    ts = {"H": {"zpe_eV": 0.30}, "D": {"zpe_eV": 0.22}}
    d = deuterium_shift(init, ts)
    assert d["zpe_barrier_correction_H_eV"] == pytest.approx(-0.10)
    assert d["zpe_barrier_correction_D_eV"] == pytest.approx(-0.07)
    assert d["delta_barrier_D_minus_H_eV"] == pytest.approx(0.03)


def test_transplant_copies_the_local_geometry_around_the_pair():
    target = _sheet_pair()
    source = _sheet_pair()
    source.translate([5.0, 1.0, 0.0])
    source.positions[4] = [5.5, 1.0, 1.6]
    source.positions[5] = [6.2, 1.0, 1.6]
    source.positions[1, 2] = 0.3
    out = transplant(target, source, [0, 1], [0, 1], [4, 5], [4, 5], radius_A=3.0)
    # Offsets are taken from the anchor midpoint, which the raised source carbon lifts by 0.15 A.
    assert np.allclose(out.positions[4], [0.5, 0.0, 1.45])
    assert np.allclose(out.positions[5], [1.2, 0.0, 1.45])
    assert out.positions[1, 2] == pytest.approx(0.15)
    assert out.positions[0, 2] == pytest.approx(-0.15)
    assert np.allclose(out.positions[3], target.positions[3])
    turned = target.copy()
    rot = np.array([[0.5, -np.sqrt(3) / 2, 0], [np.sqrt(3) / 2, 0.5, 0], [0, 0, 1]])
    turned.positions = turned.positions @ rot.T
    again = transplant(turned, source, [0, 1], [0, 1], [4, 5], [4, 5], radius_A=3.0)
    assert np.allclose(again.positions[4], np.array([0.5, 0.0, 1.45]) @ rot.T)


def test_zero_point_shift_comes_from_verified_saddles_only(tmp_path):
    import json

    from sitewindow.atomistic.workflows.zpe import saddle_zpe_corrections
    from sitewindow.kinetics.workflow import ZPE_SHIFT_D_MEAN_EV, zero_point_prior

    def prof(key, located, shift):
        z = {
            "initial": {"H": {"zpe_eV": 0.4}, "D": {"zpe_eV": 0.29}},
            "saddle": {"H": {"zpe_eV": 0.3}, "D": {"zpe_eV": 0.22}},
            "zpe_barrier_correction_H_eV": -0.1,
            "zpe_barrier_correction_D_eV": -0.1 + shift,
            "delta_barrier_D_minus_H_eV": shift,
        }
        return {
            "pathway": key,
            "methods": {"saddle_search": {"saddle_located": located, "barrier_eV": 1.0, "zpe": z}},
        }

    profiles = tmp_path / "p.json"
    profiles.write_text(
        json.dumps(
            [
                prof("basal/graphene_5x5/ortho_recomb", True, 0.03),
                prof("basal/graphene_5x5/para_recomb", True, 0.05),
                prof("basal/graphene_5x5/meta_recomb", False, 0.50),
            ]
        )
    )
    out = tmp_path / "zpe.json"
    doc = saddle_zpe_corrections(profiles, out)
    assert doc["source"] == "saddle_search" and len(doc["pathways"]) == 2
    none = tmp_path / "no_anchors.json"
    prior, info = zero_point_prior(out, none)
    assert prior.zpe_shift_D_mean_eV == pytest.approx(0.04)
    assert prior.zpe_shift_D_sd_eV == pytest.approx(np.std([0.03, 0.05], ddof=1))
    assert info["n_pathways"] == 2
    base, info0 = zero_point_prior(tmp_path / "missing.json", none)
    assert base.zpe_shift_D_mean_eV == ZPE_SHIFT_D_MEAN_EV and info0["source"] == "baseline"
    scan_doc = json.loads(out.read_text())
    scan_doc["source"] = "constrained_scan"
    out.write_text(json.dumps(scan_doc))
    assert zero_point_prior(out, none)[0].zpe_shift_D_mean_eV == ZPE_SHIFT_D_MEAN_EV


def test_transplant_of_displacements_keeps_the_target_curvature():
    target = _sheet_pair()
    bent = target.copy()
    bent.positions[3, 2] = -0.4  # a carbon of the target lies off the plane
    source_init = _sheet_pair()
    source = source_init.copy()
    source.positions[4] += [0.3, 0.0, 0.5]
    source.positions[5] += [-0.3, 0.0, 0.5]
    source.positions[1, 2] += 0.2
    out = transplant(
        bent, source, [0, 1], [0, 1], [4, 5], [4, 5], radius_A=6.0, source_initial=source_init
    )
    assert np.allclose(out.positions[4] - bent.positions[4], [0.3, 0.0, 0.5])
    assert np.allclose(out.positions[5] - bent.positions[5], [-0.3, 0.0, 0.5])
    assert out.positions[1, 2] == pytest.approx(0.2)
    assert out.positions[3, 2] == pytest.approx(-0.4)

"""Barrier workflow (C2, B2): coordinate scan, climbing-image NEB, pathway catalogue, tables."""

import json
from dataclasses import dataclass, field

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.constraints import FixAtoms, FixBondLength

from sitewindow.atomistic.structures.builders import hydrogen_molecule
from sitewindow.atomistic.workflows.adsorption import relax, single_point
from sitewindow.atomistic.workflows.barriers import (
    CI_NEB,
    CONSTRAINED_SCAN,
    PAIR_COORDINATE_LABEL,
    BarrierSpec,
    ScanPoint,
    build_barriers,
    h2_above,
    largest_step,
    mark_islands,
    neb_barrier,
    pathways,
    primary_method,
    product_distance,
    resample_path,
    saddle_caveat,
    scan_profile,
    set_coordinate,
)
from sitewindow.io import read_table
from sitewindow.schema import frame_to_records


@dataclass
class EMTCalculator:
    """Effective-medium test calculator (crude C/H parameters); tier label T3 for the pipeline."""

    name: str = "emt"
    tier: str = "T3"
    extra: dict = field(default_factory=dict)

    def attach(self, atoms: Atoms) -> None:
        from ase.calculators.emt import EMT

        atoms.calc = EMT()

    def settings(self) -> dict:
        return {"model": "emt", **self.extra}


def test_scan_profile_refines_the_maximum_to_the_fine_grid():
    calls: list[float] = []

    def evaluate(d, prev):
        calls.append(d)
        return ScanPoint(d, float(np.exp(-((d - 1.57) ** 2) / 0.02)), True, None)

    pts = scan_profile(evaluate, [1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8], 0.02, 0.1)
    top = max(pts, key=lambda p: p.energy_eV)
    assert abs(top.coordinate_A - 1.57) <= 0.011
    assert [p.coordinate_A for p in pts] == sorted(p.coordinate_A for p in pts)
    assert len(set(calls)) == len(calls)
    assert calls[:7] == [1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]


def test_mark_islands_excludes_upper_scf_solutions_but_not_valley_jumps():
    # The 10x10 sticking scan pattern: a physical barrier, then isolated points that converged
    # to a solution 1.6 eV above the ground state of their neighbours.
    energies = {1.5: 0.12, 1.6: 0.23, 1.7: 0.25, 1.8: 0.21, 2.9: -0.04, 3.0: 1.53, 3.1: -0.04}
    energies.update({3.2: 1.54, 3.3: 1.54, 3.32: 1.66, 3.34: 1.66, 3.36: 1.55, 3.44: -0.03})
    energies.update({3.5: -0.03, 3.6: -0.02})
    pts = [ScanPoint(d, e, True, None) for d, e in energies.items()]
    marked = mark_islands(pts)
    excluded = {p.coordinate_A for p in marked if p.excluded}
    assert excluded == {3.0, 3.2, 3.3, 3.32, 3.34, 3.36}
    assert all(p.excluded is None for p in marked if p.coordinate_A < 2.95)
    assert [p.coordinate_A for p in marked] == sorted(energies)
    # A jump between two valleys keeps both branches: the lower branch holds the end point.
    valley = [ScanPoint(d, 0.8 * (d - 1.1), True, None) for d in (1.1, 1.5, 1.9, 2.1, 2.16)]
    valley += [ScanPoint(d, -1.1, True, None) for d in (2.18, 2.5, 3.0)]
    assert all(p.excluded is None for p in mark_islands(valley))
    # A run above its left neighbour but below its right one is not an island.
    middle = [ScanPoint(1.0, 0.0, True, None), ScanPoint(1.1, 1.0, True, None)]
    middle += [ScanPoint(1.12, 2.0, True, None), ScanPoint(1.14, 3.0, True, None)]
    assert all(p.excluded is None for p in mark_islands(middle))
    assert mark_islands([]) == []


def test_scan_profile_refines_around_the_ground_state_maximum_not_an_island():
    def evaluate(d, prev):
        spike = 1.6 if 2.95 < d < 3.45 and round(d * 100) % 20 == 0 else 0.0
        return ScanPoint(d, spike + float(np.exp(-((d - 1.73) ** 2) / 0.02)), True, None)

    grid = [1.2 + 0.1 * k for k in range(25)]
    pts = scan_profile(evaluate, grid, 0.02, 0.1)
    accepted = [p for p in pts if p.accepted]
    top = max(accepted, key=lambda p: p.energy_eV)
    assert abs(top.coordinate_A - 1.73) <= 0.011
    assert any(p.excluded for p in pts)
    assert all(abs(p.coordinate_A - 1.73) < 0.12 for p in pts if p.coordinate_A * 10 % 1 > 1e-6)


def test_set_coordinate_moves_only_the_hydrogen_for_sticking_and_both_for_recombination():
    h2 = hydrogen_molecule()
    stick = set_coordinate(h2, (0, 1), 1.5, "stick")
    assert np.allclose(stick.positions[0], h2.positions[0])
    assert abs(stick.get_distance(0, 1) - 1.5) < 1e-9
    rec = set_coordinate(h2, (0, 1), 1.5, "recomb")
    assert abs(rec.get_distance(0, 1) - 1.5) < 1e-9
    assert np.allclose(
        0.5 * (rec.positions[0] + rec.positions[1]), 0.5 * (h2.positions[0] + h2.positions[1])
    )


def test_relax_with_fixed_bond_keeps_the_distance_and_caches_separately(tmp_path):
    h2 = set_coordinate(hydrogen_molecule(), (0, 1), 1.0, "recomb")
    calc = EMTCalculator()
    fixed, res = relax(h2, calc, tmp_path, fmax=0.05, constraints=[FixBondLength(0, 1)])
    assert abs(fixed.get_distance(0, 1) - 1.0) < 1e-6
    free, res_free = relax(h2, calc, tmp_path, fmax=0.05)
    assert abs(free.get_distance(0, 1) - 1.0) > 1e-3
    assert res_free.energy_eV < res.energy_eV
    again, res2 = relax(h2, calc, tmp_path, fmax=0.05, constraints=[FixBondLength(0, 1)])
    assert res2.cached and abs(res2.energy_eV - res.energy_eV) < 1e-12


def _adatom_states():
    slab = fcc100("Al", size=(2, 2, 2), vacuum=6.0)
    add_adsorbate(slab, "Au", 1.7, "hollow")
    slab.set_constraint(FixAtoms(mask=[a.tag > 1 for a in slab]))
    slab.pbc = (True, True, False)
    final = slab.copy()
    final.positions[-1, 0] += slab.cell[0, 0] / 2.0
    return slab, final


def test_neb_barrier_on_the_emt_adatom_hop_is_positive_and_resumes(tmp_path):
    calc = EMTCalculator()
    initial, final = _adatom_states()
    initial, _ = relax(initial, calc, None, fmax=0.05)
    final, _ = relax(final, calc, None, fmax=0.05)
    traj = tmp_path / "band.traj"
    res = neb_barrier(initial, final, calc, n_images=3, fmax=0.3, steps=60, trajectory=traj)
    assert len(res.energies_eV) == 3 and len(res.images) == 3
    assert res.forward_barrier_eV > 0.0 and res.reverse_barrier_eV > 0.0
    assert traj.exists()
    again = neb_barrier(initial, final, calc, n_images=3, fmax=0.3, steps=60, trajectory=traj)
    if res.converged:
        assert again.cached and again.n_steps == res.n_steps
        assert again.energies_eV == res.energies_eV
    else:
        assert not again.cached and again.n_steps > res.n_steps
    # a band that has taken twice the budget without converging is returned as it stands
    sidecar = traj.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    meta.update(converged=False, n_steps=120)
    sidecar.write_text(json.dumps(meta))
    stale = neb_barrier(initial, final, calc, n_images=3, fmax=0.3, steps=60, trajectory=traj)
    assert stale.cached and not stale.converged and stale.n_steps == 120
    assert stale.energies_eV == tuple(meta["energies_eV"])


def test_pathways_follow_the_catalogue_configurations():
    spec = BarrierSpec(
        tier="verify", recipes={"basal": {"supercell": 3}, "monovacancy": {"supercell": 3}}
    )
    pws = pathways(spec)
    names = {p.key for p in pws}
    assert "basal/graphene_3x3/monomer_stick" in names
    assert "basal/graphene_3x3/ortho_recomb" in names
    assert "basal/graphene_3x3/para_recomb" in names
    assert "monovacancy/monovacancy_3x3/dangling_pair_recomb" in names
    tubes = [p for p in pws if p.name == "ortho_exterior_recomb"]
    assert len(tubes) == 2 and len({p.config.substrate_name for p in tubes}) == 2
    for p in pws:
        if p.kind == "migration" or p.pair is not None:
            continue  # the C4 pathways are checked by their own test
        n_sub = len(p.config.substrate)
        assert p.coordinate == (p.config.placements[0][0], n_sub)
        if p.kind == "stick":
            assert p.hydrogens == (n_sub,)
            assert p.quantity.value == "E_barrier_stick" and p.reference_state.value == "H_atom"
        else:
            assert p.hydrogens == (n_sub, n_sub + 1) and p.config.n_H == 2
            assert p.quantity.value == "E_barrier_recomb"
            assert p.reference_state.value == "adsorbed_state"
    only = pathways(BarrierSpec(tier="verify", pathways=["monomer_stick"], recipes=spec.recipes))
    bigger = pathways(
        BarrierSpec(tier="verify", recipes=spec.recipes, stick_recipes={"basal": {"supercell": 4}})
    )
    by_name = {p.name: p for p in bigger}
    assert by_name["monomer_stick"].config.substrate_name == "graphene_4x4"
    assert by_name["ortho_recomb"].config.substrate_name == "graphene_3x3"
    assert [p.name for p in only] == ["monomer_stick"]


def test_tube_pathways_sit_on_the_registered_tubes_at_every_tier():
    """The exterior ortho pathways sit on the (5,5) and (10,10) tubes at both tiers: the full
    tier's nominal diameters (0.6 nm nearest to 0.68 nm) must not replace the (5,5) tube by the
    (4,4) tube."""
    for tier, diameters in (
        ("verify", [0.68, 1.09, 1.36]),
        ("full", [0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5]),
    ):
        recipes = {"cnt_armchair": {"diameters_nm": diameters, "length": 6}}
        tubes = [
            p
            for p in pathways(BarrierSpec(tier=tier, recipes=recipes))
            if p.name == "ortho_exterior_recomb"
        ]
        assert sorted(p.config.substrate_name for p in tubes) == [
            "swcnt_10_10_x6",
            "swcnt_5_5_x6",
        ], tier


def test_h2_above_places_the_molecule_over_the_pair():
    from sitewindow.atomistic.structures.builders import add_hydrogens, graphene_supercell

    g = graphene_supercell(3)
    gh = add_hydrogens(g, [(0, "up"), (1, "up")])
    n = np.array([0.0, 0.0, 1.0])
    mol = h2_above(gh, [len(g), len(g) + 1], [0, 1], n, 3.0)
    assert abs(mol.get_distance(len(g), len(g) + 1) - 0.75) < 1e-9
    mid = 0.5 * (g.positions[0] + g.positions[1])
    assert (
        abs(0.5 * (mol.positions[len(g), 2] + mol.positions[len(g) + 1, 2]) - mid[2] - 3.0) < 1e-9
    )
    assert np.allclose(mol.positions[: len(g)], gh.positions[: len(g)])


def test_primary_method_prefers_scan_for_sticking_and_converged_neb_for_recombination():
    both = {
        CONSTRAINED_SCAN: {"barrier_eV": 1.0, "converged": True},
        CI_NEB: {"barrier_eV": 0.9, "converged": True},
    }
    assert primary_method("stick", both) == CONSTRAINED_SCAN
    assert primary_method("recomb", both) == CI_NEB
    unconverged = {
        CONSTRAINED_SCAN: {"barrier_eV": 1.0, "converged": True},
        CI_NEB: {"barrier_eV": 0.9, "converged": False},
    }
    assert primary_method("recomb", unconverged) == CONSTRAINED_SCAN
    assert primary_method("recomb", {CI_NEB: {"barrier_eV": 0.9, "converged": False}}) == CI_NEB
    failed = {CI_NEB: {"barrier_eV": None, "converged": False}}
    assert primary_method("recomb", failed) is None
    assert primary_method("stick", {}) is None
    neither = {
        CONSTRAINED_SCAN: {"barrier_eV": 2.5, "converged": True, "saddle_located": False},
        CI_NEB: {"barrier_eV": 31.0, "converged": False, "saddle_located": False},
    }
    assert primary_method("recomb", neither) == CONSTRAINED_SCAN
    wrong_product = {
        CONSTRAINED_SCAN: {"barrier_eV": 1.0, "converged": True, "saddle_located": True},
        CI_NEB: {"barrier_eV": 0.9, "converged": True, "saddle_located": False},
    }
    assert primary_method("recomb", wrong_product) == CONSTRAINED_SCAN
    assert primary_method("stick", wrong_product) == CONSTRAINED_SCAN


def test_product_distance_and_saddle_caveat_name_the_wrong_product():
    h2 = hydrogen_molecule()
    d, ok = product_distance("recomb", h2, (0, 1), [0, 1], 3.6, 0.75)
    assert ok and d == pytest.approx(h2.get_distance(0, 1))
    far = set_coordinate(h2, (0, 1), 2.9, "recomb")
    d, ok = product_distance("recomb", far, (0, 1), [0, 1], 3.6, 0.75)
    assert not ok and d == pytest.approx(2.9)
    assert product_distance("stick", far, (0, 1), [1], 3.6, 0.75)[1]
    assert not product_distance("stick", h2, (0, 1), [1], 3.6, 0.75)[1]
    assert saddle_caveat("recomb", True, True, False, 0.75) is None
    text = saddle_caveat("recomb", False, False, True, 2.9)
    assert text is not None
    assert "not every point converged" in text
    assert "H-H distance 2.90 A" in text and "end of the grid" in text
    assert (
        saddle_caveat("stick", True, True, True, 3.6, CI_NEB) == "the highest image is an end point"
    )
    assert saddle_caveat("stick", False, True, False, 3.6, CI_NEB) == "the band did not converge"
    smooth = saddle_caveat("recomb", True, True, False, 0.75, discontinuity=(0.3, 1.9, 2.0))
    assert smooth is None
    jump = saddle_caveat("recomb", True, True, False, 0.75, discontinuity=(2.69, 2.16, 2.18))
    assert jump == "the constrained path is discontinuous (2.69 eV between 2.16 and 2.18 A)"
    assert saddle_caveat("stick", True, True, False, 3.6, far_offset_eV=0.012) is None
    off = saddle_caveat("stick", True, True, False, 3.6, far_offset_eV=0.47)
    assert off == "the far end of the path lies +0.47 eV from the separated reactants"
    pts = [ScanPoint(1.1, -1.0, True, None), ScanPoint(1.2, -0.5, True, None)]
    pts += [ScanPoint(1.3, float("nan"), False, None), ScanPoint(1.4, 1.5, True, None)]
    assert largest_step(pts) == (2.0, 1.2, 1.4)
    assert largest_step(pts[:1]) is None


def test_build_barriers_writes_validated_tables_with_both_methods(tmp_path):
    spec = BarrierSpec(
        tier="verify",
        pathways=["monomer_stick", "ortho_recomb"],
        recipes={"basal": {"supercell": 3}},
        methods=(CONSTRAINED_SCAN, CI_NEB),
        fmax=0.3,
        steps=60,
        grid_step_A=0.3,
        refine_step_A=0.1,
        refine_halfwidth_A=0.3,
        far_distance_A=2.6,
        recomb_distance_A=2.4,
        neb_images=3,
        neb_steps=30,
        stick_calculator_settings={"extra": {"variant": "stick"}},
    )
    out = build_barriers(spec, EMTCalculator(), tmp_path / "cache", tmp_path / "out")
    frame = out["records"]
    recs = frame_to_records(frame)
    assert len(recs) == len(frame) == 2
    assert set(frame["quantity"]) == {"E_barrier_stick", "E_barrier_recomb"}
    assert set(frame["reference_state"]) == {"H_atom", "adsorbed_state"}
    methods = dict(zip(frame["quantity"], frame["identifier"].str.split("@").str[1]))
    assert methods["E_barrier_stick"] == CONSTRAINED_SCAN
    table, meta = read_table(tmp_path / "out" / "barriers_verify.parquet")
    assert len(table) == 2 and meta["tier"] == "verify"
    profiles = out["profiles"]
    assert len(profiles) == 2
    for prof in profiles:
        assert set(prof["methods"]) == {CONSTRAINED_SCAN, CI_NEB}
        assert prof["primary_method"] in prof["methods"]
        scan = prof["methods"][CONSTRAINED_SCAN]
        pts = scan["points"]
        assert all(p["coordinate_A"] < q["coordinate_A"] for p, q in zip(pts, pts[1:]))
        # the initial state is the first point of an increasing coordinate (sticking) and the
        # last of a decreasing one (the pair coordinate of recombination)
        start = pts[0] if prof["kind"] == "stick" else pts[-1]
        assert start["energy_eV"] == pytest.approx(prof["E_initial_eV"])
        assert scan["transition_structure"].splitlines()[0].strip().isdigit()
        assert len(prof["methods"][CI_NEB]["image_energies_eV"]) == 3
    for prof in profiles:
        pts = prof["methods"][CONSTRAINED_SCAN]["points"]
        start = pts[0] if prof["kind"] == "stick" else pts[-1]
        assert start["coordinate_A"] == pytest.approx(prof["initial_coordinate_A"])
    recomb_scan = next(p for p in profiles if p["kind"] == "recomb")
    assert recomb_scan["coordinate"] == PAIR_COORDINATE_LABEL
    assert recomb_scan["pair_carbon_indices"] is not None
    recomb = next(p for p in profiles if p["kind"] == "recomb")
    assert recomb["initial_H_H_distance_A"] > 1.0 and len(recomb["hydrogen_indices"]) == 2
    for prof in profiles:
        for r in prof["methods"].values():
            assert isinstance(r["product_reached"], bool)
            assert isinstance(r["saddle_located"], bool)
            assert (r["saddle_caveat"] is None) == r["saddle_located"]
            assert r["final_distance_A"] is None or r["final_distance_A"] > 0.0
        primary = prof["methods"][prof["primary_method"]]
        row = frame[frame["identifier"] == f"{prof['pathway']}@{prof['primary_method']}"].iloc[0]
        assert bool(row["converged"]) == primary["saddle_located"]
    stick = next(p for p in profiles if p["kind"] == "stick")
    stick_row = frame[frame["quantity"] == "E_barrier_stick"].iloc[0]
    recomb_row = frame[frame["quantity"] == "E_barrier_recomb"].iloc[0]
    assert stick_row["settings_hash"] != recomb_row["settings_hash"]
    assert out["manifest"]["stick_settings_hash"] == stick_row["settings_hash"]
    assert out["manifest"]["calculator"]["settings_hash"] == recomb_row["settings_hash"]
    assert stick["methods"][CONSTRAINED_SCAN]["n_excluded_points"] == 0
    assert stick["methods"][CONSTRAINED_SCAN]["far_point_offset_eV"] is not None
    assert stick["methods"][CI_NEB]["far_point_offset_eV"] is not None
    assert stick["methods"][CONSTRAINED_SCAN]["largest_step_eV"] >= 0.0
    assert len(stick["methods"][CONSTRAINED_SCAN]["largest_step_between_A"]) == 2
    assert recomb["methods"][CONSTRAINED_SCAN]["far_point_offset_eV"] is None
    assert (tmp_path / "out" / "barrier_profiles_verify.json").exists()
    assert (tmp_path / "out" / "barriers_manifest_verify.json").exists()
    rerun = build_barriers(spec, EMTCalculator(), tmp_path / "cache", tmp_path / "out")
    scan_vals = [p["methods"][CONSTRAINED_SCAN]["barrier_eV"] for p in rerun["profiles"]]
    assert np.allclose(scan_vals, [p["methods"][CONSTRAINED_SCAN]["barrier_eV"] for p in profiles])


def test_resample_path_keeps_the_end_points_and_spaces_images_evenly():
    h2 = hydrogen_molecule()
    geoms = []
    for d in (0.75, 0.9, 1.3, 2.0, 2.1):
        geoms.append(set_coordinate(h2, (0, 1), d, "recomb"))
    path = resample_path(geoms, 5)
    assert len(path) == 5
    assert np.allclose(path[0].positions, geoms[0].positions)
    assert np.allclose(path[-1].positions, geoms[-1].positions)
    dists = [p.get_distance(0, 1) for p in path]
    gaps = np.diff(dists)
    assert np.allclose(gaps, gaps[0], atol=1e-9)
    with pytest.raises(ValueError):
        resample_path([h2], 3)


def test_relax_retries_a_failed_scf_with_the_robust_calculator(tmp_path):
    from ase.calculators.calculator import CalculationFailed

    calls = {"n": 0}

    @dataclass
    class FlakyCalculator(EMTCalculator):
        name: str = "flaky"

        def attach(self, atoms):
            from ase.calculators.emt import EMT

            calls["n"] += 1
            if calls["n"] == 1:

                class Failing(EMT):
                    def calculate(self, *args, **kwargs):
                        raise CalculationFailed("SCF not converged")

                atoms.calc = Failing()
            else:
                atoms.calc = EMT()

        def robust(self):
            return self

    h2 = hydrogen_molecule()
    relaxed, res = relax(h2, FlakyCalculator(), tmp_path, fmax=0.05)
    assert res.scf_retried and res.converged and calls["n"] == 2
    again, res2 = relax(h2, FlakyCalculator(), tmp_path, fmax=0.05)
    assert res2.cached and res2.scf_retried


def test_relax_retries_once_without_symmetry_and_keeps_the_key(tmp_path):
    class SymmetryBrokenError(Exception):
        pass

    attached = []

    @dataclass
    class SymmetricCalculator(EMTCalculator):
        name: str = "symmetric"
        point_group: bool = True
        recover: bool = True

        def attach(self, atoms):
            from ase.calculators.emt import EMT

            attached.append(self.point_group)
            broken = self.point_group or not self.recover

            class Maybe(EMT):
                def calculate(self, *args, **kwargs):
                    if broken:
                        raise SymmetryBrokenError
                    super().calculate(*args, **kwargs)

            atoms.calc = Maybe()

        def without_symmetry(self):
            return SymmetricCalculator(point_group=False, recover=self.recover)

    relaxed, res = relax(hydrogen_molecule(), SymmetricCalculator(), tmp_path, fmax=0.05)
    assert attached == [True, False] and res.converged and res.scf_retried
    _, cached = relax(hydrogen_molecule(), SymmetricCalculator(), tmp_path, fmax=0.05)
    assert cached.cached and len(attached) == 2
    from sitewindow.errors import ConvergenceError

    with pytest.raises(ConvergenceError):
        relax(hydrogen_molecule(), SymmetricCalculator(recover=False), tmp_path / "x", fmax=0.05)


def test_cached_relaxation_returns_the_positions_of_the_uninterrupted_run(tmp_path):
    fresh, res = relax(hydrogen_molecule(), EMTCalculator(), tmp_path, fmax=0.05)
    again, cached = relax(hydrogen_molecule(), EMTCalculator(), tmp_path, fmax=0.05)
    assert cached.cached and not res.cached
    assert np.array_equal(fresh.positions, again.positions)
    # An entry written before the positions were kept in full is read from its structure file.
    meta = next(tmp_path.glob("*.json"))
    data = json.loads(meta.read_text())
    data.pop("positions")
    meta.write_text(json.dumps(data))
    old, _ = relax(hydrogen_molecule(), EMTCalculator(), tmp_path, fmax=0.05)
    assert np.allclose(old.positions, fresh.positions, atol=1e-7)


def test_engine_error_on_one_rank_ends_the_run_and_the_next_starts_damped(tmp_path, monkeypatch):
    from sitewindow.atomistic.workflows import adsorption
    from sitewindow.errors import ConvergenceError

    ended = []

    class Ended(BaseException):
        pass

    def abort(code):
        ended.append(code)
        raise Ended

    monkeypatch.setattr(adsorption, "abort", abort)
    monkeypatch.setattr(adsorption, "size", lambda: 5)
    scope = {}
    source = "def solve():\n    raise NotImplementedError('charged system')\n"
    exec(compile(source, "gpaw/poisson.py", "exec"), scope)
    attached = []

    @dataclass
    class ChargedCalculator(EMTCalculator):
        name: str = "charged"
        damped: bool = False
        recover: bool = True

        def attach(self, atoms):
            from ase.calculators.emt import EMT

            attached.append(self.damped)
            broken = not (self.damped and self.recover)

            class Maybe(EMT):
                def calculate(self, *args, **kwargs):
                    if broken:
                        scope["solve"]()
                    super().calculate(*args, **kwargs)

            atoms.calc = Maybe()

        def robust(self):
            return ChargedCalculator(damped=True, recover=self.recover)

    with pytest.raises(Ended):
        relax(hydrogen_molecule(), ChargedCalculator(), tmp_path, fmax=0.05)
    assert ended == [adsorption.RANK_FAILURE_EXIT]
    _, res = relax(hydrogen_molecule(), ChargedCalculator(), tmp_path, fmax=0.05)
    assert attached == [False, True] and res.converged and res.scf_retried

    failing, calc = tmp_path / "x", ChargedCalculator(recover=False)
    for _ in range(adsorption.MAX_RANK_FAILURES):
        with pytest.raises(Ended):
            relax(hydrogen_molecule(), calc, failing, fmax=0.05)
    with pytest.raises(ConvergenceError):
        relax(hydrogen_molecule(), calc, failing, fmax=0.05)
    with pytest.raises(Ended):
        single_point(hydrogen_molecule(), calc, failing)
    # A serial run and an error raised outside the engine propagate unchanged.
    monkeypatch.setattr(adsorption, "size", lambda: 1)
    with pytest.raises(NotImplementedError):
        relax(hydrogen_molecule(), ChargedCalculator(), tmp_path / "serial", fmax=0.05)


def test_gpaw_without_symmetry_keeps_its_settings():
    from sitewindow.atomistic.calculators.gpaw_adapter import GPAWCalculator

    c = GPAWCalculator()
    w = c.without_symmetry()
    assert w.extra["symmetry"] == {"point_group": False} and w.settings() == c.settings()
    both = c.robust().without_symmetry()
    assert "mixer" in both.extra and both.settings() == c.settings()


def test_profile_seed_returns_the_located_transition_structure(tmp_path):
    import io
    import json

    from ase.io import write as ase_write

    from sitewindow.atomistic.workflows.barriers import profile_seed

    def xyz(a):
        buf = io.StringIO()
        ase_write(buf, a, format="extxyz")
        return buf.getvalue()

    scan_ts = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[8, 8, 8], pbc=True)
    neb_ts = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.5]], cell=[8, 8, 8], pbc=True)
    profiles = [
        {
            "pathway": "basal/x/ortho_recomb",
            "methods": {
                "constrained_scan": {"saddle_located": False, "transition_structure": xyz(scan_ts)},
                "ci_neb": {"saddle_located": True, "transition_structure": xyz(neb_ts)},
            },
        }
    ]
    p = tmp_path / "profiles.json"
    p.write_text(json.dumps(profiles))
    cache = {}
    seed = profile_seed(p, "basal/x/ortho_recomb", 2, cache)
    assert len(seed) == 1 and abs(seed[0].get_distance(0, 1) - 1.5) < 1e-6
    assert profile_seed(p, "basal/x/ortho_recomb", 3, cache) == []
    assert profile_seed(p, "basal/x/other", 2, cache) == []
    assert profile_seed(None, "basal/x/ortho_recomb", 2) == []


def test_refinement_single_points_add_a_refined_scan_record(tmp_path):
    from sitewindow.atomistic.workflows.barriers import REFINED_SCAN

    spec = BarrierSpec(
        tier="verify",
        pathways=["monomer_stick"],
        recipes={"basal": {"supercell": 3}},
        methods=(CONSTRAINED_SCAN,),
        fmax=0.3,
        steps=60,
        grid_step_A=0.3,
        refine_step_A=0.1,
        far_distance_A=2.2,
        refine_calculator=EMTCalculator(extra={"role": "refine"}),
    )
    out = build_barriers(spec, EMTCalculator(), tmp_path / "cache", tmp_path / "out")
    frame = out["records"]
    methods = frame["identifier"].str.split("@").str[1].tolist()
    assert CONSTRAINED_SCAN in methods and REFINED_SCAN in methods
    scan = frame[frame["identifier"].str.endswith(CONSTRAINED_SCAN)].iloc[0]
    refined = frame[frame["identifier"].str.endswith(REFINED_SCAN)].iloc[0]
    # the same calculator evaluates both, so the refined barrier reproduces the scan barrier
    assert refined["value_eV"] == pytest.approx(scan["value_eV"], abs=1e-6)
    assert refined["settings_hash"] != scan["settings_hash"]
    profile = out["profiles"][0]["methods"][REFINED_SCAN]
    assert profile["structures_from"] == CONSTRAINED_SCAN and "E_transition_eV" in profile
    assert out["manifest"]["refinement"]["method"] == REFINED_SCAN


def test_migration_pathways_hop_to_the_ring_partners():
    from sitewindow.atomistic.structures.builders import hexagon

    spec = BarrierSpec(
        tier="verify",
        recipes={"basal": {"supercell": 3}, "monovacancy": {"supercell": 3}},
        graphane_supercell=3,
    )
    by_name = {p.name: p for p in pathways(spec)}
    for name in ("monomer_hop", "para_to_meta_hop", "meta_to_ortho_hop"):
        p = by_name[name]
        assert p.kind == "migration" and p.target is not None
        assert p.quantity.value == "E_migration" and p.reference_state.value == "adsorbed_state"
        assert p.hydrogens == (p.coordinate[1],)
    ring = hexagon(by_name["monomer_hop"].config.substrate, by_name["monomer_hop"].coordinate[0])
    assert by_name["monomer_hop"].target == ring[1]
    para = by_name["para_to_meta_hop"]
    assert para.coordinate[0] == ring[3] and para.target == ring[2]
    meta = by_name["meta_to_ortho_hop"]
    assert meta.coordinate[0] == ring[2] and meta.target == ring[1]
    assert by_name["meta_recomb"].config.name == "meta" and by_name["meta_recomb"].kind == "recomb"
    g = by_name["graphane_pair_recomb"]
    assert g.config.name == "graphane" and g.pair is not None and len(g.pair) == 2
    n_sub = len(g.config.substrate)
    assert g.hydrogens == g.pair and all(h >= n_sub for h in g.pair)
    # The pair sits on the same side of the sheet (same sublattice of chair graphane).
    sides = {side for c, side in g.config.placements if int(c) in g.pair_carbons}
    assert sides == {"up"} and g.side == "up"
    assert g.coordinate == (g.pair_carbons[0], g.pair[0])


def test_hop_coordinate_placement_and_product_check():
    from sitewindow.atomistic.structures.builders import add_hydrogens, surface_normal
    from sitewindow.atomistic.workflows.barriers import (
        hop_constraint,
        hop_coordinate,
        set_hop_coordinate,
    )

    spec = BarrierSpec(tier="verify", recipes={"basal": {"supercell": 3}})
    pw = next(p for p in pathways(spec) if p.name == "monomer_hop")
    init = add_hydrogens(pw.config.substrate, pw.config.placements)
    i, j = pw.coordinate
    t = pw.target
    n = surface_normal(init, i, "up")
    q0 = hop_coordinate(init, i, t, j)
    assert q0 > 0.5
    for q in (q0, 0.3, 0.0, -0.3, -q0):
        a = set_hop_coordinate(init, i, t, j, q, n)
        assert hop_coordinate(a, i, t, j) == pytest.approx(q, abs=1e-6)
    end = set_hop_coordinate(init, i, t, j, -q0, n)
    d, ok = product_distance("migration", end, (i, j), [j], 3.6, 0.75, target=t)
    assert ok and d == pytest.approx(end.get_distance(t, j, mic=True))
    assert not product_distance("migration", init, (i, j), [j], 3.6, 0.75, target=t)[1]
    # A longer engine bond length widens the product criterion.
    assert not product_distance("migration", end, (i, j), [j], 3.6, 0.75, target=t, ch_bond_A=0.8)[
        1
    ]
    with pytest.raises(ValueError):
        product_distance("migration", init, (i, j), [j], 3.6, 0.75)
    c = hop_constraint(i, t, j, 0.2)
    a = init.copy()
    a.set_constraint(c)
    assert c.todict()["name"] == "FixInternals"
    assert saddle_caveat("migration", True, False, False, 1.9).startswith(
        "the path does not end in the product (target C-H distance 1.90 A)"
    )


def test_build_barriers_runs_a_migration_pathway_with_both_methods(tmp_path):
    spec = BarrierSpec(
        tier="verify",
        pathways=["monomer_hop"],
        recipes={"basal": {"supercell": 3}},
        methods=(CONSTRAINED_SCAN, CI_NEB),
        fmax=0.3,
        steps=60,
        grid_step_A=0.4,
        refine_step_A=0.2,
        refine_halfwidth_A=0.4,
        neb_images=3,
        neb_steps=30,
    )
    out = build_barriers(spec, EMTCalculator(), tmp_path / "cache", tmp_path / "out")
    frame = out["records"]
    assert len(frame) == 1 and frame["quantity"].iloc[0] == "E_migration"
    assert frame["reference_state"].iloc[0] == "adsorbed_state"
    prof = out["profiles"][0]
    assert prof["kind"] == "migration" and prof["target_index"] is not None
    assert prof["coordinate"].startswith("d(C_target-H)")
    scan = prof["methods"][CONSTRAINED_SCAN]
    pts = scan["points"]
    # Points are listed by coordinate; the migration scan runs from +q0 down to -q0.
    assert all(p["coordinate_A"] < q["coordinate_A"] for p, q in zip(pts, pts[1:]))
    assert pts[-1]["coordinate_A"] == pytest.approx(prof["initial_coordinate_A"])
    assert pts[0]["coordinate_A"] == pytest.approx(-prof["initial_coordinate_A"], abs=0.4)
    assert pts[-1]["energy_eV"] == pytest.approx(prof["E_initial_eV"])
    assert scan["barrier_from_initial_eV"] >= 0.0
    assert scan["product_reached"] and scan["final_distance_A"] < 1.5
    band = prof["methods"][CI_NEB]
    assert band["final_state"] == "H on the target carbon"
    assert len(band["image_energies_eV"]) == 3
    assert out["manifest"]["primary_method"]["migration"] == CI_NEB


def test_zero_point_corrections_of_a_pathway_with_the_test_calculator(tmp_path):
    from sitewindow.atomistic.structures.builders import add_hydrogens
    from sitewindow.atomistic.workflows import zpe

    spec = BarrierSpec(tier="verify", recipes={"basal": {"supercell": 3}})
    pw = next(p for p in pathways(spec) if p.name == "monomer_stick")
    calc = EMTCalculator()
    init = add_hydrogens(pw.config.substrate, pw.config.placements)
    init, res = relax(init, calc, tmp_path / "cache", fmax=0.005, steps=400)
    assert res.converged
    h = list(pw.hydrogens)
    ts = init.copy()
    ts.positions[h[0], 2] += 0.6  # a stretched C-H as a stand-in for the scan maximum
    r = zpe.pathway_zpe(init, ts, h, calc, tmp_path / "cache")
    f_h = np.asarray(r["H"]["frequencies_initial_cm1"])
    f_d = np.asarray(r["D"]["frequencies_initial_cm1"])
    assert f_h.shape == (3,) and np.all(f_h > 0)
    # With the framework held, deuterium modes are the hydrogen modes scaled by sqrt(m_H/m_D).
    assert np.allclose(f_d, f_h * np.sqrt(zpe.M_H_AMU / zpe.M_D_AMU), rtol=1e-6)
    assert r["H"]["zpe_initial_eV"] > r["D"]["zpe_initial_eV"] > 0.0
    assert r["H"]["stretch_initial_cm1"] == pytest.approx(f_h.max())
    # The transition structure drops its lowest mode; the shift is the difference of corrections.
    assert len([f for f in r["H"]["frequencies_transition_cm1"]]) == 3
    assert r["delta_barrier_D_minus_H_eV"] == pytest.approx(
        r["D"]["zpe_barrier_correction_eV"] - r["H"]["zpe_barrier_correction_eV"]
    )
    # Cached force evaluations make a second call free of new calculations and identical.
    r2 = zpe.pathway_zpe(init, ts, h, calc, tmp_path / "cache")
    assert r2["H"]["zpe_initial_eV"] == pytest.approx(r["H"]["zpe_initial_eV"])
    # Frequencies of a known diagonal Hessian: k = 1 eV/A^2 on a hydrogen gives 1.0e-20/... check.
    H = np.diag([1.0, 1.0, 1.0])
    f = zpe.frequencies_cm1(H, np.array([1.0]))
    omega = np.sqrt(1.0 * 1.602176634e-19 / 1e-20 / (1.0 * 1.66053906660e-27))
    assert np.allclose(f, omega / (2 * np.pi * 2.99792458e10))
    assert zpe.zero_point_energy_eV(
        np.array([-500.0, 1000.0, 3000.0]), drop_lowest=True
    ) == pytest.approx(0.5 * (1000.0 + 3000.0) * 1.2398e-4, rel=1e-3)


def test_pathway_order_follows_the_registry_listing():
    spec = BarrierSpec(
        tier="verify",
        recipes={"basal": {"supercell": 3}},
        graphane_supercell=3,
        pathways=["monomer_stick", "ortho_recomb", "para_recomb", "graphane_pair_recomb"],
        order=("monomer_stick", "ortho_recomb", "para_recomb", "graphane_pair_recomb"),
    )
    assert [p.name for p in pathways(spec)] == [
        "monomer_stick",
        "ortho_recomb",
        "para_recomb",
        "graphane_pair_recomb",
    ]
    spec2 = BarrierSpec(
        tier="verify",
        recipes={"basal": {"supercell": 3}},
        graphane_supercell=3,
        pathways=["graphane_pair_recomb", "para_recomb"],
    )
    assert [p.name for p in pathways(spec2)] == ["para_recomb", "graphane_pair_recomb"]


def _saddle_spec(**kw):
    from sitewindow.atomistic.workflows.barriers import SADDLE

    base = dict(
        tier="verify",
        pathways=["ortho_recomb"],
        recipes={"basal": {"supercell": 3}},
        methods=(CONSTRAINED_SCAN, CI_NEB, SADDLE),
        fmax=0.3,
        steps=60,
        grid_step_A=0.3,
        refine_step_A=0.1,
        refine_halfwidth_A=0.3,
        recomb_distance_A=2.4,
        neb_images=3,
        neb_steps=30,
        saddle_steps=15,
        saddle_attempts=2,
    )
    base.update(kw)
    return BarrierSpec(**base)


def test_saddle_search_is_recorded_with_its_verification_and_governs_located(tmp_path):
    from sitewindow.atomistic.workflows.barriers import REFINED_SADDLE, SADDLE

    spec = _saddle_spec(refine_calculator=EMTCalculator(extra={"role": "refine"}))
    out = build_barriers(spec, EMTCalculator(), tmp_path / "cache", tmp_path / "out")
    prof = out["profiles"][0]
    r = prof["methods"][SADDLE]
    assert r["attempts"] or r["rejected_starts"]
    for a in r["attempts"]:
        assert "start" in a
    if r["saddle_located"]:
        assert prof["primary_method"] == SADDLE
        assert r["n_imaginary"] == 1 and r["imaginary_cm1"] < 0
        assert sorted(r["endpoints"].values()) == ["initial", "product"]
        assert REFINED_SADDLE in prof["methods"]
    else:
        assert r["barrier_eV"] is None
        assert REFINED_SADDLE not in prof["methods"]
        for m, other in prof["methods"].items():
            if m != SADDLE:
                assert not other["saddle_located"]
    row = out["records"][out["records"]["identifier"].str.endswith(prof["primary_method"])]
    assert (
        bool(row["converged"].iloc[0]) == prof["methods"][prof["primary_method"]]["saddle_located"]
    )


def test_saddle_seeds_transplant_a_transition_structure_from_another_cell(tmp_path):
    import io

    from ase.io import read as ase_read

    from sitewindow.atomistic.structures.builders import add_hydrogens
    from sitewindow.atomistic.workflows.barriers import SADDLE, saddle_seeds

    first = build_barriers(
        _saddle_spec(methods=(CONSTRAINED_SCAN,)), EMTCalculator(), tmp_path / "c", tmp_path / "a"
    )
    src = first["profiles"][0]
    src_ts = ase_read(
        io.StringIO(src["methods"][CONSTRAINED_SCAN]["transition_structure"]), format="extxyz"
    )
    s1, s2 = src["hydrogen_indices"]
    files = (tmp_path / "a" / "barrier_profiles_verify.json",)
    pw = pathways(_saddle_spec(recipes={"basal": {"supercell": 4}}, methods=(SADDLE,)))[0]
    init = add_hydrogens(pw.config.substrate, pw.config.placements)
    seeds = saddle_seeds(pw, init, list(pw.hydrogens), files)
    assert len(seeds) == 1
    label, start = seeds[0]
    assert label.startswith("transplanted constrained_scan of basal/graphene_3x3/ortho_recomb")
    assert len(start) == len(init)
    h1, h2 = pw.hydrogens
    assert start.get_distance(h1, h2) == pytest.approx(src_ts.get_distance(s1, s2), abs=0.05)
    src_init = ase_read(io.StringIO(src["initial_structure"]), format="extxyz")
    same = saddle_seeds(pathways(_saddle_spec())[0], src_init, [s1, s2], files)
    assert same[0][0].startswith("constrained_scan of basal/graphene_3x3/ortho_recomb")
    assert np.allclose(same[0][1].positions, src_ts.positions)

"""Zero-point corrections as the registered protocol applies them (manual C2 and C4): class-level
corrections of the barriers for H and D from the Tier-1 verified saddles, the baseline D shift
while they are pending, and the class-level correction of the binding energies from the C-H
stretch of the Tier-1 anchors."""

import json
import math

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator as AseCalculator
from ase.calculators.calculator import all_changes

from sitewindow.atomistic.workflows import zpe
from sitewindow.evaluate import hypotheses as hyp
from sitewindow.evaluate import sites
from sitewindow.kinetics import pathways
from sitewindow.kinetics import workflow as wf
from sitewindow.kinetics.barrier_sources import BarrierEstimate


def _corrections(tmp_path, rows):
    pw = {
        key: {
            "site_class": key.split("/")[0],
            "name": key.split("/")[-1],
            "saddle_located": located,
            "H": {"zpe_barrier_correction_eV": h},
            "D": {"zpe_barrier_correction_eV": h + s},
            "delta_barrier_D_minus_H_eV": s,
        }
        for key, h, s, located in rows
    }
    path = tmp_path / "zpe_corrections.json"
    path.write_text(json.dumps({"source": "saddle_search", "pathways": pw}))
    return path


def test_pending_zero_point_keeps_the_baseline_shift_and_marks_the_status(tmp_path):
    prior, info = wf.zero_point_prior(tmp_path / "missing.json", tmp_path / "no_anchors.json")
    assert info["status"] == "pending" and not prior.has_h_zero_point
    assert prior.zero_point("basal/para_recomb", "H") == (0.0, 0.0)
    assert prior.zero_point("basal/para_recomb", "D") == pytest.approx(
        (wf.ZPE_SHIFT_D_MEAN_EV, wf.ZPE_SHIFT_D_SD_EV)
    )


def test_class_level_barrier_corrections_for_both_isotopes(tmp_path):
    path = _corrections(
        tmp_path,
        [
            ("basal/graphene_5x5/ortho_recomb", -0.10, 0.03, True),
            ("basal/graphene_5x5/para_recomb", -0.14, 0.05, True),
            ("basal/graphene_5x5/monomer_stick", 0.20, 0.10, True),  # sticking: not a release
            ("basal/graphene_5x5/meta_recomb", -0.90, 0.50, False),  # no verified saddle
            ("cnt_armchair/swcnt_5_5_x3/ortho_exterior_recomb", -0.06, 0.02, True),
        ],
    )
    prior, info = wf.zero_point_prior(path, tmp_path / "no_anchors.json")
    assert info["status"] == "applied" and info["n_pathways"] == 3 and prior.has_h_zero_point
    assert info["level"] == "verified_saddles"
    h, sd = prior.zero_point("basal/para_recomb", "H")
    assert h == pytest.approx(-0.12) and sd == pytest.approx(np.std([-0.10, -0.14], ddof=1))
    d, _ = prior.zero_point("basal/para_recomb", "D")
    assert d == pytest.approx(-0.12 + 0.04)
    # a class with one pathway takes the baseline standard deviation
    assert prior.zero_point("cnt_armchair/ortho_exterior_recomb@d=0.68nm", "H") == pytest.approx(
        (-0.06, wf.ZPE_SHIFT_D_SD_EV)
    )
    # a class without a verified saddle takes the pooled correction
    pooled = np.mean([-0.10, -0.14, -0.06])
    assert prior.zero_point("monovacancy/pair_recomb", "H")[0] == pytest.approx(pooled)
    # physisorption breaks no C-H bond: the D-H shift only
    assert prior.zero_point("physisorption/basal", "H") == (0.0, 0.0)
    assert prior.zero_point("physisorption/basal", "D")[0] == pytest.approx(
        np.mean([0.03, 0.05, 0.02])
    )


def _anchor_stretches(tmp_path, rows):
    anchors = {
        f"{cls}/{k}": {
            "site_class": cls,
            "hydrogens": [{"hydrogen": 0, "carbon": 1, "stretch_cm1": nu} for nu in nus],
        }
        for k, (cls, nus) in enumerate(rows)
    }
    path = tmp_path / "zpe_anchors.json"
    path.write_text(json.dumps({"anchors": anchors}))
    return path


def test_pathways_without_a_verified_saddle_take_the_anchor_stretch_estimate(tmp_path):
    """Level (iii) of the rule of manual C4: with no verified bond-breaking Tier-1 saddle in any
    class, every barrier takes the class-level estimate from the C-H stretch of the Tier-1
    anchors in the stretch form of DERIVATIONS 4.8, scaled from the 2900 cm^-1 baseline."""
    anchors = _anchor_stretches(
        tmp_path,
        [("basal", [2610.0, 2650.0]), ("cnt_armchair", [2900.0]), ("edge_zigzag", [3000.0])],
    )
    # no saddle corrections at all, or only a sticking pathway and an unverified one
    only_stick = _corrections(
        tmp_path,
        [
            ("basal/graphene_5x5/monomer_stick", 0.20, 0.10, True),
            ("basal/graphene_5x5/ortho_recomb", -0.90, 0.50, False),
        ],
    )
    for saddles in (tmp_path / "missing.json", only_stick):
        prior, info = wf.zero_point_prior(saddles, anchors)
        assert info["status"] == "applied" and info["level"] == "anchor_stretch"
        assert prior.has_h_zero_point and prior.zpe_correlated
        # at the baseline stretch the D-H shift is the 4.8 baseline and c_D = c_H / sqrt(2)
        h, h_sd = prior.zero_point("cnt_armchair/ortho_exterior_recomb@d=0.68nm", "H")
        d, d_sd = prior.zero_point("cnt_armchair/ortho_exterior_recomb@d=0.68nm", "D")
        assert d - h == pytest.approx(wf.ZPE_SHIFT_D_MEAN_EV)
        assert h == pytest.approx(-wf.ZPE_SHIFT_D_MEAN_EV / (1 - 1 / math.sqrt(2)))
        assert d == pytest.approx(h / math.sqrt(2)) and d_sd == pytest.approx(h_sd / math.sqrt(2))
        # the basal class at its own mean stretch, ortho without a saddle like para
        scale = 2630.0 / 2900.0
        for name in ("ortho_recomb", "para_recomb"):
            hb, sb = prior.zero_point(f"basal/{name}", "H")
            assert hb == pytest.approx(h * scale) and sb == pytest.approx(h_sd * scale)
        # a class without an anchor takes the mean over every anchor hydrogen
        pooled = np.mean([2610.0, 2650.0, 2900.0, 3000.0]) / 2900.0
        assert prior.zero_point("monovacancy/dangling_pair_recomb", "H")[0] == pytest.approx(
            h * pooled
        )
        # physisorption takes the D-H shift only, at the pooled stretch
        assert prior.zero_point("physisorption/basal", "H") == (0.0, 0.0)
        assert prior.zero_point("physisorption/basal", "D")[0] == pytest.approx(
            wf.ZPE_SHIFT_D_MEAN_EV * pooled
        )
    # a verified bond-breaking saddle in any class replaces the anchor estimate (levels i, ii)
    verified = _corrections(tmp_path, [("basal/graphene_5x5/para_recomb", -0.14, 0.05, True)])
    prior, info = wf.zero_point_prior(verified, anchors)
    assert info["level"] == "verified_saddles" and not prior.zpe_correlated
    assert prior.zero_point("basal/ortho_recomb", "H") == pytest.approx(
        (-0.14, wf.ZPE_SHIFT_D_SD_EV)
    )
    assert prior.zero_point("cnt_zigzag/cluster_ortho_recomb", "H")[0] == pytest.approx(-0.14)
    # no anchor stretch yet: still pending
    _, info = wf.zero_point_prior(tmp_path / "missing.json", tmp_path / "no_anchors.json")
    assert info["status"] == "pending"


def _flat(net):
    return {
        s.barrier_key: BarrierEstimate(
            key=s.barrier_key, value_eV=1.4, sigma_independent_eV=0.0, tier="T1", engine="e",
            method="m", saddle_located=True, calibrated=True, offset_applied_eV=0.0,
            reaction_energy_eV=0.0 if s.reverse_of or "hop" in s.barrier_key else None,
            reverse_barrier_eV=None, source="t", flags=(),
        )
        for s in net.steps
    }  # fmt: skip


def test_propagation_applies_the_h_correction_and_keeps_the_pending_draws():
    net = pathways.basal_network(ortho_fraction=0.5)
    est = _flat(net)
    settings = wf.RunSettings(n_samples=4, seed=3, ramp_points=81, ramp_T1_K=1200.0)
    offsets = {"T1": np.zeros(4)}
    pending = wf.PriorSettings(nu_log10_sd=0.0)
    lowered = wf.PriorSettings(
        nu_log10_sd=0.0, zpe_H_mean_eV=-0.15, zpe_class_eV=(("basal", -0.15, 0.0, 0.04, 0.0),)
    )
    base = wf.propagate_network(
        net, est, offsets, np.random.default_rng(0), pending, settings, want_ramp=False
    )
    corr = wf.propagate_network(
        net, est, offsets, np.random.default_rng(0), lowered, settings, want_ramp=False
    )
    # lower barriers release at lower temperature
    assert np.all(corr.T90_K < base.T90_K)
    # with no H corrections the H draws are those of the earlier propagation
    again = wf.propagate_network(
        net, est, offsets, np.random.default_rng(0), pending, settings, want_ramp=False
    )
    assert np.array_equal(base.T90_K, again.T90_K)
    d = wf.median_ramp(net, est, settings, lowered, isotope="D")
    h = wf.median_ramp(net, est, settings, lowered, isotope="H")
    assert d.T[np.argmax(d.rate_h2_per_K)] > h.T[np.argmax(h.rate_h2_per_K)]


class _Harmonic(AseCalculator):
    """A C-H bond of force constant k along the bond and a free H2 of force constant k2."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, k, r0):
        super().__init__()
        self.k, self.r0 = k, r0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        p = self.atoms.positions
        v = p[1] - p[0]
        r = float(np.linalg.norm(v))
        f = -self.k * (r - self.r0) * v / r
        forces = np.zeros_like(p)
        forces[1], forces[0] = f, -f
        self.results = {"energy": 0.5 * self.k * (r - self.r0) ** 2, "forces": forces}


class _Wrap:
    name = "harmonic"

    def __init__(self, k, r0):
        self.k, self.r0 = k, r0

    def attach(self, atoms):
        atoms.calc = _Harmonic(self.k, self.r0)
        return atoms

    def settings(self):
        return {"k": self.k, "r0": self.r0}


def test_anchor_stretch_correction_against_half_h2(tmp_path):
    k_ch, k_hh = 30.0, 36.0
    ch = Atoms("CH", positions=[[0, 0, 0], [0, 0, 1.1]], cell=[10, 10, 10])
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10])
    anchors = [{"key": "basal/x/monomer", "site_class": "basal", "n_H": 1, "atoms": ch}]
    doc = zpe.anchor_stretch_zpe(
        anchors,
        _Wrap(k_ch, 1.1),
        h2,
        _Wrap(k_hh, 0.74),
        tmp_path / "cache",
        tmp_path / "zpe_anchors.json",
    )
    nu_ch = doc["anchors"]["basal/x/monomer"]["hydrogens"][0]["stretch_cm1"]
    nu_hh = doc["H2"]["stretch_cm1"]
    # harmonic frequencies with the hydrogen mass (carbon held) and the H2 reduced mass
    assert nu_hh / nu_ch == pytest.approx(math.sqrt(k_hh / (k_ch / 2.0)), rel=1e-3)
    corr = doc["anchors"]["basal/x/monomer"]["correction_half_H2_eV"]
    assert corr == pytest.approx(zpe.half_hnu_eV(nu_ch) - 0.5 * zpe.half_hnu_eV(nu_hh))
    assert doc["classes"]["basal"]["mean_eV"] == pytest.approx(corr)
    zp = sites.anchor_zero_point(tmp_path / "zpe_anchors.json")
    assert zp["status"] == "applied" and zp["classes"]["basal"] == pytest.approx(corr)
    assert sites.anchor_zero_point(tmp_path / "missing.json")["status"] == "pending"


def test_pending_zero_point_enters_the_dependencies():
    cl = sites.ClassLandscape(
        name="basal", label="basal", sites=[], delta_mass_per_defect_amu=1.0,
        whole_material=True, network=pathways.basal_network(), zero_point_status="pending",
        barrier_zero_point_status="pending",
    )  # fmt: skip
    deps = hyp._dependencies(cl)
    assert hyp.ZERO_POINT_BINDING_PENDING in deps and hyp.ZERO_POINT_BARRIER_PENDING in deps
    assert hyp.ZERO_POINT_BARRIER_PENDING in hyp._kinetics_dependencies({})
    applied = {"zero_point_shift": {"status": "applied"}, "tier1": {"pending_pathways": []}}
    assert hyp._kinetics_dependencies(applied) == []

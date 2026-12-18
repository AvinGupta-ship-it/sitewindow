"""Benchmark runners. Thresholds are read from ``data/registry/benchmarks.yaml``.

Each runner returns a dict with ``id``, ``passed`` (True/False/None when not executable at the
requested tier), ``predicted``, ``reference``, ``metric`` and ``summary``.
"""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from sitewindow import paths
from sitewindow.constants import EV_TO_KJ_PER_MOL

if TYPE_CHECKING:
    import pandas as pd


def _registry() -> dict:
    p = Path("data/registry/benchmarks.yaml")
    if not p.exists():
        p = Path(str(files("sitewindow").joinpath("data/benchmarks.yaml")))
    return yaml.safe_load(p.read_text())


def run_B8(reg: dict) -> dict:
    from sitewindow.theory.entropy import ConstantEntropy
    from sitewindow.theory.window import BHATIA_MYERS, OperatingWindow, optimum_energy, swing

    thr = reg["B8"]["thresholds"]
    eps_star, _ = optimum_energy(BHATIA_MYERS, ConstantEntropy())
    dH = eps_star * EV_TO_KJ_PER_MOL
    Ts = np.linspace(60.0, 300.0, 2401)
    eps = -5.8 / EV_TO_KJ_PER_MOL
    vals = [
        float(swing(eps, OperatingWindow("t", T, 30.0, T, 1.5, fugacity=False), ConstantEntropy()))
        for T in Ts
    ]
    T_opt = float(Ts[int(np.argmax(vals))])
    ok = abs(dH - (-15.1)) < thr["dH_kJ_mol"] and abs(T_opt - 115.0) < thr["T_opt_K"]
    return {
        "id": "B8",
        "passed": bool(ok),
        "predicted": {"dH_opt_kJ_mol": dH, "T_opt_K": T_opt},
        "reference": {"dH_opt_kJ_mol": -15.1, "T_opt_K": 115.0},
        "metric": "absolute difference",
        "summary": f"dH*={dH:.2f} kJ/mol (ref -15.1), T_opt={T_opt:.0f} K (ref 115)",
    }


def _b9_checks(r: dict, onset: float, ref: dict, thr: dict) -> dict:
    return {
        "onset": abs(onset - float(ref["onset_keV"])) < thr["onset_keV"],
        "100keV_within_factor": 1 / thr["factor_100keV"]
        < r["sigma_100keV_barn"] / float(ref["sigma_100keV_barn"])
        < thr["factor_100keV"],
        "80keV_within_decade": 0.1 < r["sigma_80keV_barn"] / float(ref["sigma_80keV_barn"]) < 10.0,
        "13C_below_12C": bool(r["13C_below_12C"]),
    }


def run_B9_endpoints(reg: dict) -> dict:
    """Benchmark B9 under DERIVATIONS 6.2 as corrected to the source's variance convention
    (the Gaussian of the beam-direction velocity carries half of the full Debye mean-square
    velocity): that formulation decides; every alternative is evaluated beside it without a
    fitted parameter, and the form first written in 6.2 (per-component variance), whose failure
    of the 80 keV criterion exposed the derivation error, is kept on record (``run_B9_first``)."""
    from sitewindow.defects.thermal import (
        FIRST_FORMULATION,
        REGISTERED_FORMULATION,
        compare_formulations,
    )

    thr = reg["B9"]["thresholds"]
    ref = reg["B9"]["reference"]
    cmp_ = compare_formulations(
        reference={
            "sigma_80keV_barn": float(ref["sigma_80keV_barn"]),
            "sigma_100keV_barn": float(ref["sigma_100keV_barn"]),
            "onset_keV": float(ref["onset_keV"]),
        }
    )
    onset = float(cmp_["static_onset_keV"])
    regd = cmp_["formulations"][REGISTERED_FORMULATION]
    first = cmp_["formulations"][FIRST_FORMULATION]
    s100, s80, s100_13 = (
        regd["sigma_100keV_barn"],
        regd["sigma_80keV_barn"],
        regd["sigma_100keV_13C_barn"],
    )
    checks = _b9_checks(regd, onset, ref, thr)
    first_checks = _b9_checks(first, onset, ref, thr)
    alt = {
        f: {
            k: r[k]
            for k in (
                "sigma_80keV_barn",
                "sigma_100keV_barn",
                "reproduces_80keV_tail",
                "reproduces_100keV",
                "13C_below_12C",
                "velocity_sd_m_s",
                "variance_convention",
                "kinematics",
            )
        }
        for f, r in cmp_["formulations"].items()
    }
    reproducing = cmp_["formulations_reproducing_80keV_tail"]
    return {
        "id": "B9",
        "passed": bool(all(checks.values())),
        "predicted": {
            "formulation": REGISTERED_FORMULATION,
            "derivation": "DERIVATIONS 6.2 corrected to the source's variance convention; the first form is kept on record as B9-first",
            "onset_keV": onset,
            "sigma_100keV_barn": s100,
            "sigma_80keV_barn": s80,
            "sigma_100keV_13C_barn": s100_13,
            "alternative_formulations": alt,
            "formulations_reproducing_80keV_tail": reproducing,
            "adopted_for_populations": cmp_["adopted_formulation"],
            "first_derivation": {
                "formulation": FIRST_FORMULATION,
                "sigma_80keV_barn": first["sigma_80keV_barn"],
                "sigma_100keV_barn": first["sigma_100keV_barn"],
                "checks": first_checks,
                "passed": bool(all(first_checks.values())),
            },
            "digitized_points_criterion": "not evaluated; the digitized points of the source's figures are not extracted",
        },
        "reference": {
            "onset_keV": float(ref["onset_keV"]),
            "sigma_100keV_barn": float(ref["sigma_100keV_barn"]),
            "sigma_80keV_barn": float(ref["sigma_80keV_barn"]),
        },
        "metric": "endpoint ratios; onset; the corrected derivation decides, alternatives and the first derivation recorded",
        "checks": checks,
        "summary": (
            f"corrected derivation ({REGISTERED_FORMULATION}): onset {onset:.1f} keV; sigma(100 keV)={s100:.3f} barn (ref ~{ref['sigma_100keV_barn']}); "
            f"sigma(80 keV)={s80:.1e} barn (ref ~{ref['sigma_80keV_barn']:.0e}); checks={checks}; "
            + "; ".join(
                f"{f}: 80 keV {r['sigma_80keV_barn']:.1e}, 100 keV {r['sigma_100keV_barn']:.3f} barn"
                for f, r in alt.items()
                if f != REGISTERED_FORMULATION
            )
            + f"; the 80 keV tail is reproduced by {', '.join(reproducing) if reproducing else 'no formulation'}; digitized-point criterion not evaluated"
        ),
    }


def run_B9_first(reg: dict) -> dict:
    """The B9 outcome under the form first written in DERIVATIONS 6.2 (per-component Debye
    variance), kept on record after the correction: it fails the 80 keV criterion by two orders
    of magnitude while passing the onset, the 100 keV factor and the isotope ordering."""
    from sitewindow.defects.thermal import FIRST_FORMULATION, compare_formulations

    thr = reg["B9"]["thresholds"]
    ref = reg["B9"]["reference"]
    cmp_ = compare_formulations(
        reference={
            "sigma_80keV_barn": float(ref["sigma_80keV_barn"]),
            "sigma_100keV_barn": float(ref["sigma_100keV_barn"]),
            "onset_keV": float(ref["onset_keV"]),
        }
    )
    onset = float(cmp_["static_onset_keV"])
    first = cmp_["formulations"][FIRST_FORMULATION]
    checks = _b9_checks(first, onset, ref, thr)
    return {
        "id": "B9-first",
        "passed": bool(all(checks.values())),
        "predicted": {
            "formulation": FIRST_FORMULATION,
            "onset_keV": onset,
            "sigma_100keV_barn": first["sigma_100keV_barn"],
            "sigma_80keV_barn": first["sigma_80keV_barn"],
            "status": "superseded derivation, kept on record",
        },
        "reference": {
            "onset_keV": float(ref["onset_keV"]),
            "sigma_100keV_barn": float(ref["sigma_100keV_barn"]),
            "sigma_80keV_barn": float(ref["sigma_80keV_barn"]),
        },
        "metric": "endpoint ratios; onset; the first derivation of 6.2, superseded",
        "checks": checks,
        "summary": (
            f"first derivation of 6.2 ({FIRST_FORMULATION}, per-component variance; superseded, kept on record): sigma(80 keV)={first['sigma_80keV_barn']:.1e} barn (ref ~{ref['sigma_80keV_barn']:.0e}), "
            f"sigma(100 keV)={first['sigma_100keV_barn']:.3f} barn; checks={checks}"
        ),
    }


def run_B10(reg: dict) -> dict:
    from sitewindow.defects.raman import LD_low_defect_regime_nm, id_ig_ratio

    thr = reg["B10"]["thresholds"]
    L = np.array([20.0, 30.0, 50.0])
    r = id_ig_ratio(L, 2.41)
    rel = np.abs(LD_low_defect_regime_nm(r, 2.41) / L - 1.0)
    Lmax = np.linspace(1.0, 20.0, 4000)[
        int(np.argmax(id_ig_ratio(np.linspace(1.0, 20.0, 4000), 2.41)))
    ]
    ok = bool(np.all(rel < thr["relative"]) and 2.0 < Lmax < 4.0)
    return {
        "id": "B10",
        "passed": ok,
        "predicted": {"max_rel_dev_low_defect": float(rel.max()), "L_D_at_max_nm": float(Lmax)},
        "reference": {
            "low_defect_relation": "L_D^2 = 4.3e3 E_L^-4 / (I_D/I_G)",
            "L_D_at_max_nm": "~3",
        },
        "metric": "relative deviation",
        "summary": f"asymptote deviation {rel.max():.3f}; I_D/I_G maximum at L_D={Lmax:.2f} nm",
    }


def evaluate_B1_T2(
    frame: pd.DataFrame, reg: dict, settings: dict | None = None, tier_label: str = "T2"
) -> dict:
    """Basal monomer of a Tier-2 or Tier-3 landscape table against B1; reported, not expected to
    pass without calibration. The summary names the cell and, for tblite, the electronic
    temperature because the Gamma-only sampling makes the value depend on both."""
    ref = reg["B1"]["reference"]
    rows = frame[
        (frame["site_class"] == "basal")
        & (frame["quantity"] == "E_bind_H_atom")
        & (frame["n_H"] == 1)
    ]
    if rows.empty:
        return {
            "id": "B1",
            "passed": None,
            "predicted": {},
            "reference": {"DMC_eV": ref["DMC"], "PBE_eV": ref["PBE"]},
            "metric": f"absolute difference (tier {tier_label}, uncalibrated)",
            "summary": f"no basal monomer in the {tier_label} landscape table",
        }
    r = rows.iloc[0]
    e = float(r["value_eV"])
    t_el = (settings or {}).get("electronic_temperature")
    energy_kind = (settings or {}).get("energy", "F")
    cell = str(r["supercell"]).replace("graphene_", "")
    return {
        "id": "B1",
        "passed": None,
        "predicted": {
            "E_bind_H_atom_eV": e,
            "tier": tier_label,
            "engine": str(r["engine"]) if "engine" in r else None,
            "supercell": str(r["supercell"]),
            "electronic_temperature_K": t_el,
            "energy": energy_kind,
        },
        "reference": {"DMC_eV": ref["DMC"], "PBE_eV": ref["PBE"]},
        "metric": f"absolute difference (tier {tier_label}, uncalibrated)",
        "summary": (
            f"{tier_label} basal monomer {e:.3f} eV ({cell}"
            + (f", {t_el:.0f} K smearing" if t_el else "")
            + (", zero-temperature extrapolation" if energy_kind == "E0" else "")
            + f") vs DMC {ref['DMC']} / PBE {ref['PBE']} eV: offsets {e - ref['DMC']:+.2f} / "
            f"{e - ref['PBE']:+.2f} eV (input to C3 calibration)"
        ),
    }


def _landscape_table(tier: str, sub: str = "") -> tuple[Path, dict | None] | None:
    """The landscape table of the full tier, else of ``tier``, in the optional subdirectory."""
    import json

    for t in ("full", tier):
        base = paths.results(t) / sub if sub else paths.results(t)
        table = base / f"landscape_raw_{t}.parquet"
        if table.exists():
            manifest = base / f"landscape_manifest_{t}.json"
            settings = None
            if manifest.exists():
                m = json.loads(manifest.read_text())
                settings = dict(m.get("calculator", {}).get("settings") or {})
                settings["energy"] = m.get("energy", "F")
            return table, settings
    return None


def run_B1_T3(reg: dict, tier: str = "verify") -> dict:
    """Tier-3 (MACE) basal monomer versus B1 from the ``tier3`` landscape table."""
    import pandas as pd

    found = _landscape_table(tier, "tier3")
    if found is None:
        return {
            "id": "B1",
            "passed": None,
            "summary": "Tier-3 landscape not present (run landscape build --calculator mace)",
        }
    table, settings = found
    return evaluate_B1_T2(pd.read_parquet(table), reg, settings, tier_label="T3")


def run_B1_T2(reg: dict, tier: str = "verify") -> dict:
    """Tier-2 (GFN2-xTB) basal monomer versus B1 from the landscape table of the full tier, else
    of the requested tier; the engine check of ``verify-atomistic`` is the last fallback."""
    import json

    import pandas as pd

    found = _landscape_table(tier)
    if found is not None:
        table, settings = found
        return evaluate_B1_T2(pd.read_parquet(table), reg, settings)
    p = paths.results("verify") / "atomistic_verify_T2.json"
    if not p.exists():
        return {
            "id": "B1",
            "passed": None,
            "summary": "Tier-2 landscape not present (run landscape build)",
        }
    d = json.loads(p.read_text())
    e = d["basal_monomer"]["E_bind_H_atom"]
    ref = reg["B1"]["reference"]
    return {
        "id": "B1",
        "passed": None,
        "predicted": {"E_bind_H_atom_T2_eV": e},
        "reference": {"DMC_eV": ref["DMC"], "PBE_eV": ref["PBE"]},
        "metric": "absolute difference (tier T2, uncalibrated)",
        "summary": (
            f"T2 basal monomer {e:.3f} eV (engine check, 4x4 cell, 300 K) vs DMC {ref['DMC']} / "
            f"PBE {ref['PBE']} eV"
        ),
    }


def run_B1_T1(reg: dict, tier: str = "verify") -> dict:
    """Tier-1 (GPAW, PBE) basal monomer versus the plane-wave PBE value of B1.

    The pass criterion applies to the converged Tier-1 protocol (5x5 cell, 500 eV, 4x4x1
    k-mesh, 15 A vacuum). A verification-tier anchor at reduced settings is reported without a
    pass flag.
    """
    import json

    candidates = [
        paths.processed() / "tier1" / "tier1_anchor_basal_5x5.json",
        paths.results(tier) / "tier1" / "tier1_anchor_basal_4x4.json",
    ]
    thr = reg["B1"]["thresholds"]["T1_PBE_abs_eV"]
    ref = reg["B1"]["reference"]
    for p in candidates:
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        e_pbe = d["binding_eV"]["E_bind_H_atom_PBE"]
        e_d3 = d["binding_eV"]["E_bind_H_atom_PBE_D3"]
        s = d["settings"]
        converged_protocol = s["supercell"] >= 5 and s["ecut_eV"] >= 500 and s["vacuum_A"] >= 15
        dev = e_pbe - ref["PBE"]
        return {
            "id": "B1",
            "passed": bool(abs(dev) < thr) if converged_protocol else None,
            "predicted": {
                "E_bind_H_atom_PBE_eV": e_pbe,
                "E_bind_H_atom_PBE_D3_eV": e_d3,
                "supercell": s["supercell"],
                "ecut_eV": s["ecut_eV"],
                "kmesh": s["kmesh_used"],
                "vacuum_A": s["vacuum_A"],
            },
            "reference": {"PBE_eV": ref["PBE"], "DMC_eV": ref["DMC"], "threshold_eV": thr},
            "metric": "absolute difference of the PBE binding energy (tier T1)",
            "summary": (
                f"T1 PBE basal monomer {e_pbe:.3f} eV ({s['supercell']}x{s['supercell']}, "
                f"{s['ecut_eV']:.0f} eV, k{s['kmesh_used'][0]}x{s['kmesh_used'][1]}) vs PBE ref "
                f"{ref['PBE']} eV: deviation {dev:+.3f} eV"
                + (
                    ""
                    if converged_protocol
                    else " (reduced verification settings; not a pass test)"
                )
            ),
        }
    return {
        "id": "B1-T1",
        "passed": None,
        "summary": "Tier-1 anchor not present (run tier1 anchor)",
    }


def _variant_label(base: dict, settings: dict) -> str:
    """Name the settings a convergence variant changes relative to the base protocol."""
    parts = []
    if settings["supercell"] != base["supercell"]:
        n = settings["supercell"]
        parts.append(f"{n}x{n} cell")
    if list(settings["kmesh_used"]) != list(base["kmesh_used"]):
        k = settings["kmesh_used"]
        parts.append(f"k{k[0]}x{k[1]}x{k[2]}")
    if settings["ecut_eV"] != base["ecut_eV"]:
        parts.append(f"{settings['ecut_eV']:.0f} eV")
    if settings["vacuum_A"] != base["vacuum_A"]:
        parts.append(f"{settings['vacuum_A']:.0f} A vacuum")
    return ", ".join(parts) if parts else "unchanged settings"


def evaluate_convergence(series: dict, threshold_eV: float) -> dict:
    """Acceptance criterion B1 (convergence) applied to one Tier-1 convergence series.

    Every variant must change the PBE binding energy of the basal monomer by less than
    ``threshold_eV`` relative to the base protocol. The pass flag is set only when the base is
    the converged protocol (5x5 cell or larger, 500 eV, 15 A vacuum); a reduced verification
    series is reported without one.
    """
    variants = series["variants"]
    base = variants["base"]
    bs = base["settings"]
    converged_protocol = bs["supercell"] >= 5 and bs["ecut_eV"] >= 500 and bs["vacuum_A"] >= 15
    deltas = {
        name: float(v["E_bind_H_atom_PBE"] - base["E_bind_H_atom_PBE"])
        for name, v in variants.items()
        if name != "base"
    }
    labels = {name: _variant_label(bs, variants[name]["settings"]) for name in deltas}
    checks = {name: bool(abs(d) < threshold_eV) for name, d in deltas.items()}
    all_within = bool(deltas) and all(checks.values())
    k = bs["kmesh_used"]
    base_label = (
        f"{bs['supercell']}x{bs['supercell']}, {bs['ecut_eV']:.0f} eV, k{k[0]}x{k[1]}x{k[2]}, "
        f"{bs['vacuum_A']:.0f} A"
    )
    detail = "; ".join(f"{labels[n]} {deltas[n]:+.4f}" for n in deltas)
    return {
        "id": "B1",
        "passed": all_within if converged_protocol else None,
        "predicted": {
            "E_bind_H_atom_PBE_base_eV": base["E_bind_H_atom_PBE"],
            "delta_PBE_eV": deltas,
            "variant_settings": labels,
            "max_abs_delta_eV": max(abs(d) for d in deltas.values()) if deltas else None,
        },
        "reference": {"threshold_eV": threshold_eV, "base": base_label},
        "checks": checks,
        "metric": "absolute change of the PBE binding energy between the base and each variant (tier T1)",
        "summary": (
            f"T1 convergence of the basal monomer PBE energy from the base ({base_label}): {detail} eV; "
            + (
                f"every change below {threshold_eV:g} eV in magnitude"
                if all_within
                else f"not every change below {threshold_eV:g} eV in magnitude"
            )
            + ("" if converged_protocol else " (reduced verification settings; not a pass test)")
        ),
    }


def run_B1_T1_convergence(reg: dict, tier: str = "verify") -> dict:
    """Acceptance criterion B1 (convergence): the Tier-1 convergence series of the basal monomer."""
    import json

    candidates = [
        paths.processed() / "tier1" / "tier1_convergence_basal_5x5.json",
        paths.results(tier) / "tier1" / "tier1_convergence_basal_4x4.json",
    ]
    thr = reg["B1"]["thresholds"]["T1_convergence_abs_eV"]
    for p in candidates:
        if p.exists():
            return evaluate_convergence(json.loads(p.read_text()), thr)
    return {
        "id": "B1",
        "passed": None,
        "summary": "Tier-1 convergence series not present (run tier1 converge)",
    }


def evaluate_B2(frame: pd.DataFrame, reg: dict) -> dict:
    """Benchmark B2 applied to a barrier table: the basal monomer sticking barrier per tier and
    method against 0.2 eV. The pass flag is set from the Tier-1 value only; Tier-2 and Tier-3
    values are reported as inputs to the calibration."""
    ref = float(reg["B2"]["reference"]["value"])
    thr = float(reg["B2"]["thresholds"]["T1_abs_eV"])
    rows = frame[
        (frame["quantity"] == "E_barrier_stick")
        & (frame["site_class"] == "basal")
        & (frame["reference_state"] == "H_atom")
    ]
    if rows.empty:
        return {
            "id": "B2",
            "passed": None,
            "predicted": {},
            "reference": {"value_eV": ref, "threshold_T1_eV": thr},
            "metric": "absolute difference of the sticking barrier (tier T1)",
            "summary": "no basal monomer sticking barrier in the barrier table",
        }
    predicted: dict[str, float] = {}
    saddle: dict[str, bool] = {}
    for _, r in rows.iterrows():
        method = str(r["identifier"]).split("@")[-1] if "@" in str(r["identifier"]) else "unknown"
        key = f"{r['tier']}:{method}:{r['supercell']}"
        predicted[key] = float(r["value_eV"])
        saddle[key] = bool(r["converged"]) if "converged" in rows.columns else True
    located = {k: v for k, v in predicted.items() if saddle[k]}
    t1 = {k: v for k, v in located.items() if k.startswith("T1:")}
    passed = None
    if t1:
        passed = bool(all(abs(v - ref) < thr for v in t1.values()))
    parts = "; ".join(
        f"{k} {v:+.3f}" + ("" if saddle[k] else " (path maximum, no saddle located)")
        for k, v in predicted.items()
    )
    return {
        "id": "B2",
        "passed": passed,
        "predicted": predicted,
        "saddle_located": saddle,
        "reference": {"value_eV": ref, "threshold_T1_eV": thr},
        "checks": {k: bool(abs(v - ref) < thr) for k, v in located.items()},
        "metric": "absolute difference of the sticking barrier (tier T1)",
        "summary": f"H sticking barrier on the basal plane, eV from H atom + substrate: {parts} vs {ref} eV"
        + ("" if t1 else " (no Tier-1 saddle value; reported as calibration input)"),
    }


def run_B2(reg: dict, tier: str = "verify") -> dict:
    """Benchmark B2 from the barrier tables of the full and the requested tier, including the
    sticking-cell and NEB image-count convergence runs kept in their own subdirectories."""
    import pandas as pd

    frames = []
    for t in ("full", tier):
        root = paths.results(t)
        bases = [root, root / "tier3"]
        bases += sorted(root.glob("stick_cell_*")) + sorted((root / "tier3").glob("neb_images_*"))
        for base in bases:
            p = base / f"barriers_{t}.parquet"
            if p.exists():
                frames.append(pd.read_parquet(p))
    for p in sorted((paths.processed() / "tier1").glob("barriers*.parquet")):
        frames.append(pd.read_parquet(p))
    # The verified saddles of the Tier-1 saddle searches (manual C2, barrier value of the
    # registered decisions).
    for p in sorted((paths.processed() / "saddles").glob("tier1*/barriers*.parquet")):
        frames.append(pd.read_parquet(p))
    if not frames:
        return {
            "id": "B2",
            "passed": None,
            "summary": "barrier table not present (run landscape barriers)",
        }
    return evaluate_B2(pd.concat(frames, ignore_index=True), reg)


B11_CLASSES = {
    "monovacancy": ("monovacancy_formation", "monovacancy formation"),
    "stone_wales": ("stone_wales_formation", "Stone-Wales formation"),
}


def _b11_deviation(value: float, ref: float | list[float]) -> float:
    """Signed distance of ``value`` from a reference value or from a reference interval (zero
    inside the interval)."""
    if isinstance(ref, list):
        lo, hi = float(ref[0]), float(ref[1])
        return 0.0 if lo <= value <= hi else (value - hi if value > hi else value - lo)
    return value - float(ref)


def evaluate_B11(frames: dict[str, pd.DataFrame], reg: dict) -> dict:
    """Benchmark B11 (defect energetics as engine sanity checks): the monovacancy and Stone-Wales
    formation energies of each tier against the registry values, with the Tier-1 and Tier-2
    thresholds; Tier-3 values are reported without a threshold. ``frames`` maps a tier label to
    a landscape or anchor table holding ``E_formation_defect`` records."""
    ref = reg["B11"]["reference"]
    thr = {k.split("_")[0]: float(v) for k, v in reg["B11"]["thresholds"].items()}
    predicted: dict[str, float] = {}
    checks: dict[str, bool] = {}
    for label, frame in frames.items():
        rows = frame[frame["quantity"] == "E_formation_defect"]
        if "engine" in rows.columns:
            rows = rows[~rows["engine"].astype(str).str.endswith(":PBE")]
        for cls, (ref_key, _) in B11_CLASSES.items():
            sub = rows[rows["site_class"] == cls]
            if sub.empty:
                continue
            r = sub.sort_values("n_atoms", ascending=False).iloc[0]
            key = f"{label}:{cls}:{r['supercell']}"
            value = float(r["value_eV"])
            predicted[key] = value
            if label in thr:
                checks[key] = bool(abs(_b11_deviation(value, ref[ref_key])) < thr[label])
    if not predicted:
        return {
            "id": "B11",
            "passed": None,
            "predicted": {},
            "reference": {k: ref[k] for k in ("monovacancy_formation", "stone_wales_formation")},
            "metric": "absolute deviation of defect formation energies per tier",
            "summary": "no defect formation energies in the landscape or anchor tables",
        }
    missing = [t for t in thr if not any(k.startswith(f"{t}:") for k in predicted)]
    parts = "; ".join(
        f"{k} {v:.2f}" + ("" if k not in checks else (" ok" if checks[k] else " off"))
        for k, v in predicted.items()
    )
    return {
        "id": "B11",
        "passed": bool(all(checks.values())) if checks else None,
        "predicted": predicted,
        "checks": checks,
        "reference": {
            "monovacancy_formation_eV": ref["monovacancy_formation"],
            "stone_wales_formation_eV": ref["stone_wales_formation"],
            "thresholds_eV": thr,
        },
        "metric": "absolute deviation of defect formation energies per tier",
        "summary": f"defect formation energies, eV: {parts} vs monovacancy {ref['monovacancy_formation']} "
        f"and Stone-Wales {ref['stone_wales_formation']} (thresholds T1 {thr.get('T1')}, T2 {thr.get('T2')})"
        + (f"; no {', '.join(missing)} values yet" if missing else ""),
    }


def run_B11(reg: dict, tier: str = "verify") -> dict:
    """Benchmark B11 from the Tier-2 landscape table (full tier, else the requested tier), the
    Tier-3 table and the Tier-1 anchor table."""
    import pandas as pd

    frames: dict[str, pd.DataFrame] = {}
    found = _landscape_table(tier)
    if found is not None:
        frames["T2"] = pd.read_parquet(found[0])
    found3 = _landscape_table(tier, "tier3")
    if found3 is not None:
        frames["T3"] = pd.read_parquet(found3[0])
    anchors = paths.processed() / "tier1" / "anchors_tier1.parquet"
    if anchors.exists():
        frames["T1"] = pd.read_parquet(anchors)
    return evaluate_B11(frames, reg)


def run_B3_pair_potential(reg: dict) -> dict:
    """Classical pair-potential minimum over coronene versus the CCSD(T)/CBS value (B3).

    The literature parameter sets are the prediction; the B3-calibrated set reproduces the
    reference by construction and is reported, not tested.
    """
    from sitewindow.atomistic import physisorption as ph

    ref = reg["B3"]["reference"]["value"]
    thr = reg["B3"]["thresholds"]["pair_potential_abs_kJ_mol"]
    predicted = {name: ph.coronene_binding_kJ_mol(p)[0] for name, p in ph.PARAMETER_SETS.items()}
    cal = ph.calibrated_potential()
    checks = {name: bool(abs(e - ref) < thr) for name, e in predicted.items()}
    return {
        "id": "B3",
        "passed": bool(all(checks.values())),
        "predicted": {
            **{f"{k}_kJ_mol": v for k, v in predicted.items()},
            "calibrated_epsilon_K": cal.epsilon_K,
        },
        "reference": {"CCSD_T_kJ_mol": ref, "threshold_kJ_mol": thr},
        "metric": "absolute difference of the classical minimum (single-site LJ, no orientation)",
        "checks": checks,
        "summary": "pair potential on coronene: "
        + "; ".join(f"{k} {v:.2f}" for k, v in predicted.items())
        + f" kJ/mol vs {ref} (tol {thr}); calibrated set eps/k={cal.epsilon_K:.1f} K reproduces B3 by construction",
    }


def run_B4_computed(reg: dict) -> dict:
    """Computed basal and slit-pore site energies versus the isosteric-heat interval of B4.

    Evaluated for every parameter set on the basal plane and the verification-tier pore
    widths; the pass flag refers to the B3-calibrated set used for the landscape.
    """
    from sitewindow.atomistic import physisorption as ph
    from sitewindow.atomistic.structures import builders as b
    from sitewindow.landscape import catalogue

    lo, hi = reg["B4"]["reference"]["interval"]
    widths = catalogue()["pore_slit"].recipe("verify")["widths_nm"]
    g = b.graphene_supercell(4)
    pores = {float(w): b.slit_pore(float(w), n=4) for w in widths}
    out: dict[str, dict[str, float]] = {}
    for name, p in ph.all_potentials().items():
        row = {"basal": -ph.sheet_site_energy(g, p)[0]}
        for w, pore in pores.items():
            row[f"slit_{w:.2f}nm"] = -ph.pore_site_energy(pore, p)[0]
        out[name] = row
    cal = ph.calibrated_potential().name
    checks = {name: bool(all(lo <= v <= hi for v in row.values())) for name, row in out.items()}
    return {
        "id": "B4",
        "passed": checks[cal],
        "predicted": out,
        "reference": {
            "interval_kJ_mol": [lo, hi],
            "AX21_average": reg["B4"]["reference"]["AX21_average"],
        },
        "metric": "site energies (minus sign) within the isosteric-heat interval",
        "checks": checks,
        "summary": "B3-calibrated potential: "
        + ", ".join(f"{k} {v:.1f}" for k, v in out[cal].items())
        + f" kJ/mol vs [{lo}, {hi}]; literature sets within interval: "
        + ", ".join(f"{k}={v}" for k, v in checks.items() if k != cal),
    }


def _corpus_summary(path: Path = paths.results() / "isosteric_heats_summary.parquet"):
    import pandas as pd

    return pd.read_parquet(path) if path.exists() else None


def evaluate_B4_corpus(summary, reg: dict) -> dict:
    """Corpus medians of the low-loading isosteric heat by material group against the B4 interval.

    The pass criterion is the registry's: the median over activated carbons lies inside the
    interval. The graphitic group (graphene, graphite, nanotubes) and the subsets with cryogenic
    data (a temperature at or below 100 K) are reported beside it, since Clausius-Clapeyron heats
    from room-temperature pairs of digitized isotherms are poorly conditioned.
    """
    import numpy as np

    lo, hi = reg["B4"]["reference"]["interval"]
    q = summary["q_st_low_kJ_mol"].astype(float)
    cryo = summary["temperatures_K"].apply(lambda t: min(t) <= 100.0)
    groups = {
        "activated_carbon": summary["material_class"] == "activated_carbon",
        "graphitic": summary["graphitic"].astype(bool),
        "all_carbons": np.ones(len(summary), dtype=bool),
    }
    out: dict[str, dict] = {}
    for name, mask in groups.items():
        for label, m in ((name, mask), (name + "_cryogenic", mask & cryo)):
            vals = q[m]
            out[label] = {
                "n": int(len(vals)),
                "median_kJ_mol": float(vals.median()) if len(vals) else None,
                "q25_kJ_mol": float(vals.quantile(0.25)) if len(vals) else None,
                "q75_kJ_mol": float(vals.quantile(0.75)) if len(vals) else None,
                "within_interval": bool(lo <= vals.median() <= hi) if len(vals) else None,
            }
    ac = out["activated_carbon"]
    passed = ac["within_interval"] if ac["n"] >= 3 else None
    return {
        "id": "B4-corpus",
        "passed": passed,
        "predicted": out,
        "reference": {
            "interval_kJ_mol": [lo, hi],
            "AX21_average": reg["B4"]["reference"]["AX21_average"],
        },
        "metric": "corpus median of the low-loading isosteric heat (activated carbons) within the interval",
        "summary": "; ".join(
            f"{k}: n={v['n']}, median {v['median_kJ_mol']:.1f} kJ/mol"
            for k, v in out.items()
            if v["n"]
        )
        + f" vs [{lo}, {hi}]"
        + ("" if ac["n"] >= 3 else "; fewer than three activated carbons, not decided"),
    }


def run_B4_corpus(reg: dict) -> dict:
    """Benchmark B4 from the corpus isosteric heats (``sitewindow corpus isosteric``)."""
    summary = _corpus_summary()
    if summary is None or summary.empty:
        return {
            "id": "B4-corpus",
            "passed": None,
            "summary": "isosteric-heat table not present (run corpus isosteric)",
        }
    return evaluate_B4_corpus(summary, reg)


def evaluate_B7(points, reg: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Slope of the maximum 77 K excess uptake (wt%) against the BET area (per 1000 m2/g).

    The Chahine-type rule is a proportionality, so the statistic is the through-origin
    least-squares slope with a bootstrap over materials; the free-intercept fit is reported
    beside it. ``points`` holds one row per material with ``bet_area_m2_g`` and
    ``uptake_wt_percent``.
    """
    import numpy as np

    lo, hi = reg["B7"]["reference"]["interval"]
    x = points["bet_area_m2_g"].to_numpy(dtype=float) / 1000.0
    y = points["uptake_wt_percent"].to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return {
            "id": "B7",
            "passed": None,
            "predicted": {"n_materials": n},
            "reference": {"interval_wt_percent_per_1000m2_g": [lo, hi]},
            "metric": "through-origin slope with bootstrap 95 % interval overlapping the interval",
            "summary": f"{n} material(s) with a verified BET area and a 77 K isotherm reaching the plateau pressure; three are needed",
        }
    slope = float(np.sum(x * y) / np.sum(x * x))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        boots.append(np.sum(xb * yb) / np.sum(xb * xb))
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    a1, a0 = np.polyfit(x, y, 1)
    passed = bool(ci[0] <= hi and ci[1] >= lo)
    return {
        "id": "B7",
        "passed": passed,
        "predicted": {
            "n_materials": n,
            "slope_through_origin_wt_percent_per_1000m2_g": slope,
            "bootstrap_95_interval": ci,
            "free_intercept_fit": {"slope": float(a1), "intercept_wt_percent": float(a0)},
            "materials": points.to_dict(orient="records"),
        },
        "reference": {"interval_wt_percent_per_1000m2_g": [lo, hi]},
        "metric": "through-origin slope with bootstrap 95 % interval overlapping the interval",
        "summary": f"slope {slope:.2f} wt% per 1000 m2/g (95 % bootstrap [{ci[0]:.2f}, {ci[1]:.2f}], n={n}; free-intercept slope {a1:.2f}) vs [{lo}, {hi}]",
    }


def evaluate_B4c(summary, aed_table, reg: dict) -> dict:
    """Diagnostic benchmark B4c: the corpus median of the low-loading isosteric heat over the
    materials whose data identify the energy scale, qualified by the synthetic recovery tests
    (isotherms at two or more temperatures spanning at least the registry's identifiable span)
    and by the posterior predictive check of the AED fit (p-value inside [0.05, 0.95]). The
    median over every qualifying carbon is the statistic; the activated-carbon and graphitic
    subsets are reported. Three qualifying materials are needed for a decision."""

    q = reg["B4c"]["qualification"]
    span_min = float(q["min_temperature_span_K"])
    t_anchor = q.get("requires_temperature_at_or_below_K")
    require_ppc = bool(q.get("requires_ppc_pass", True))
    lo, hi = (float(x) for x in reg["B4c"]["reference"]["interval"])
    metric = (
        f"median low-loading isosteric heat over carbons with isotherms spanning >= {span_min:.0f} K"
        + (f" including a temperature <= {float(t_anchor):.0f} K" if t_anchor is not None else "")
        + (" and a passing posterior predictive check" if require_ppc else "")
        + f" within [{lo}, {hi}] kJ/mol (n >= 3)"
    )
    if summary is None or summary.empty:
        return {
            "id": "B4c",
            "passed": None,
            "predicted": None,
            "reference": reg["B4c"]["reference"],
            "metric": metric,
            "summary": "isosteric-heat summary not present",
        }
    t = summary.copy()
    t["span_K"] = t["temperatures_K"].apply(lambda x: float(max(x) - min(x)))
    t["T_min_K"] = t["temperatures_K"].apply(lambda x: float(min(x)))
    t["multi_T"] = t["n_temperatures"] >= 2
    t["anchored"] = True if t_anchor is None else (t["T_min_K"] <= float(t_anchor))
    ppc = {}
    converged = {}
    if aed_table is not None and not aed_table.empty:
        ppc = dict(zip(aed_table["material_id"], aed_table["ppc_p_value"]))
        if "converged" in aed_table:
            converged = dict(zip(aed_table["material_id"], aed_table["converged"]))
    t["ppc_p_value"] = t["material_id"].map(ppc)
    t["ppc_pass"] = t["ppc_p_value"].apply(
        lambda p: bool(p is not None and np.isfinite(p) and 0.05 <= p <= 0.95)
    )
    t["aed_converged"] = t["material_id"].map(converged)
    t["qualifies"] = (
        t["multi_T"]
        & t["anchored"]
        & (t["span_K"] >= span_min)
        & (t["ppc_pass"] if require_ppc else True)
    )
    qual = t[t["qualifies"]]
    n = int(len(qual))
    groups = {}
    for name, sel in (
        ("all_carbons", qual),
        ("activated_carbon", qual[qual["material_class"] == "activated_carbon"]),
        ("graphitic", qual[qual["graphitic"]]),
    ):
        groups[name] = {
            "n": int(len(sel)),
            "median_kJ_mol": float(sel["q_st_low_kJ_mol"].median()) if len(sel) else None,
        }
    median = groups["all_carbons"]["median_kJ_mol"]
    passed = None if n < 3 else bool(lo <= median <= hi)
    excluded = t[~t["qualifies"]]
    reasons = {
        "single_temperature": int((~excluded["multi_T"]).sum()),
        "no_temperature_at_or_below_anchor": int(
            (excluded["multi_T"] & ~excluded["anchored"]).sum()
        ),
        "span_below_minimum": int(
            (excluded["multi_T"] & excluded["anchored"] & (excluded["span_K"] < span_min)).sum()
        ),
        "ppc_fail_or_missing": int(
            (
                excluded["multi_T"]
                & excluded["anchored"]
                & (excluded["span_K"] >= span_min)
                & ~excluded["ppc_pass"]
            ).sum()
        ),
    }
    cols = [
        "material_id",
        "adsorbent_name",
        "material_class",
        "T_min_K",
        "span_K",
        "q_st_low_kJ_mol",
        "q_st_low_sd_kJ_mol",
        "ppc_p_value",
        "aed_converged",
    ]
    return {
        "id": "B4c",
        "passed": passed,
        "predicted": {
            "groups": groups,
            "qualifying_materials": qual[cols].to_dict(orient="records"),
            "n_materials_in_summary": int(len(t)),
            "excluded_by_reason": reasons,
            "qualification": {
                "min_temperature_span_K": span_min,
                "requires_temperature_at_or_below_K": t_anchor,
                "requires_ppc_pass": require_ppc,
                "source": q.get("source"),
            },
        },
        "reference": reg["B4c"]["reference"],
        "metric": metric,
        "summary": (
            f"{n} qualifying material(s) (span >= {span_min:.0f} K"
            + (", PPC pass" if require_ppc else "")
            + f"): median {median:.1f} kJ/mol"
            if n
            else f"no qualifying material (span >= {span_min:.0f} K"
            + (", PPC pass" if require_ppc else "")
            + ")"
        )
        + (
            f"; activated carbons n={groups['activated_carbon']['n']}"
            + (
                f" median {groups['activated_carbon']['median_kJ_mol']:.1f}"
                if groups["activated_carbon"]["n"]
                else ""
            )
            + f"; graphitic n={groups['graphitic']['n']}"
            + (
                f" median {groups['graphitic']['median_kJ_mol']:.1f}"
                if groups["graphitic"]["n"]
                else ""
            )
            + f" vs [{lo}, {hi}]"
            + ("; three are needed" if n < 3 else "")
        ),
    }


def run_B4c(reg: dict) -> dict | None:
    """Benchmark B4c from the isosteric-heat summary and the AED corpus table (registry entry
    required; absent before the identifiable span was fixed)."""
    import pandas as pd

    if "B4c" not in reg:
        return None
    summary = _corpus_summary()
    aed_path = paths.results() / "aed_corpus.parquet"
    aed = pd.read_parquet(aed_path) if aed_path.exists() else None
    return evaluate_B4c(summary, aed, reg)


def b7_points(plateau_pressure_bar: float = 20.0):
    """Materials with a verified, unambiguous BET area whose 77 K isotherm reaches the plateau
    pressure, with the maximum reported (excess) uptake in wt%."""
    import pandas as pd

    from sitewindow.experimental.corpus import load_corpus, material_id
    from sitewindow.experimental.metadata import load_metadata
    from sitewindow.units import mol_per_kg_to_wt_percent

    path = paths.processed() / "isodb_carbon_h2.parquet"
    meta = load_metadata()
    if not path.exists() or not meta:
        return pd.DataFrame(columns=["material_id", "bet_area_m2_g", "uptake_wt_percent"])
    t = load_corpus(path)
    rows = []
    t = t[(t["temperature_K"] - 77.0).abs() < 1.5]
    for (hk, doi), g in t.groupby(["adsorbent_hashkey", "doi"]):
        mid = material_id(hk, doi)
        m = meta.get(mid)
        if m is None or not m.usable_area:
            continue
        pmax = max(float(p.max()) for p in g["pressure_bar"])
        if pmax < plateau_pressure_bar:
            continue
        nmax = max(float(n.max()) for n in g["loading_mol_kg"])
        rows.append(
            {
                "material_id": mid,
                "adsorbent_name": g["adsorbent_name"].iloc[0],
                "doi": doi,
                "bet_area_m2_g": m.bet_area_m2_g,
                "max_pressure_bar": pmax,
                "uptake_wt_percent": float(mol_per_kg_to_wt_percent(nmax)),
                "where_read": m.where_read,
            }
        )
    return pd.DataFrame(rows)


def run_B7(reg: dict) -> dict:
    """Benchmark B7 from the corpus and the material metadata registry."""
    return evaluate_B7(b7_points(), reg)


# --------------------------------------------------------------------------- C4 benchmarks

KINETICS_REPORT = paths.results() / "kinetics_report.json"
KINETICS_DRAWS = paths.results() / "kinetics_draws.parquet"


def kinetics_outputs(
    report_path: Path = KINETICS_REPORT, draws_path: Path = KINETICS_DRAWS
) -> tuple[dict | None, pd.DataFrame | None]:
    import pandas as pd

    if not report_path.exists():
        return None, None
    report = json.loads(report_path.read_text())
    draws = pd.read_parquet(draws_path) if draws_path.exists() else None
    return report, draws


def _not_executed(bid: str, metric: str) -> dict:
    return {
        "id": bid,
        "passed": None,
        "predicted": None,
        "reference": None,
        "metric": metric,
        "summary": "kinetics outputs not present (run sitewindow kinetics run)",
    }


PAIRING_SENSITIVITY_DIR = paths.results() / "sensitivity" / "pairing_located"
"""Kinetics outputs under the located-only pairing rule (manual C4, pairing rule): a sensitivity
analysis beside the registered rule, written by ``sitewindow kinetics run --pairing
located_at_both_tiers``."""


def provisional_reasons(report: dict, tubes: bool = False) -> list[str]:
    """The pending inputs that make a kinetics benchmark provisional (manual C4 and C8): the
    zero-point corrections of the barriers, the Tier-1 verified saddles of the designated
    pathways, the barriers from runs in the verification-tier configuration (manual Section 16)
    and, for the tube benchmarks, the tubes whose saturated regime rests on the sheet proxy."""
    prov = report.get("provisional_inputs") or {}
    zp = prov.get("zero_point_barriers") or (report.get("zero_point_shift") or {}).get("status")
    reasons = []
    if zp != "applied":
        reasons.append("zero-point corrections of the barriers pending")
    pending = prov.get("tier1_verified_saddles_pending") or (report.get("tier1") or {}).get(
        "pending_pathways"
    )
    if pending:
        reasons.append(f"Tier-1 verified saddles pending ({', '.join(pending)})")
    verify_cfg = prov.get("barriers_from_verification_configuration") or []
    if verify_cfg:
        reasons.append(
            f"{len(verify_cfg)} barriers from the verification-tier configuration "
            "(full-tier barrier runs pending)"
        )
    proxy = prov.get("tubes_on_sheet_proxy") or []
    if tubes and proxy:
        reasons.append(f"{len(proxy)} tube saturation regimes on the sheet proxy")
    return reasons


def _with_provisional(result: dict, report: dict, tubes: bool = False) -> dict:
    reasons = provisional_reasons(report, tubes)
    if result.get("passed") is None or not reasons:
        return {**result, "provisional": False, "provisional_reasons": []}
    return {
        **result,
        "provisional": True,
        "provisional_reasons": reasons,
        "summary": f"{result['summary']}; provisional: {', '.join(reasons)}",
    }


def _with_pairing_sensitivity(result: dict, evaluate, reg: dict, used: str | None) -> dict:
    """The benchmark under the located-only pairing rule (sensitivity, rule added after
    registration), when its kinetics outputs exist; the registered decision is unchanged."""
    report, draws = kinetics_outputs(
        PAIRING_SENSITIVITY_DIR / "kinetics_report.json",
        PAIRING_SENSITIVITY_DIR / "kinetics_draws.parquet",
    )
    if report is None or result.get("passed") is None:
        return result
    alt = evaluate(draws, report, reg)
    if alt.get("passed") is None:
        return result
    word = "pass" if alt["passed"] else "fail"
    return {
        **result,
        "sensitivity_located_pairing": {
            "rule": report.get("pairing_rule"),
            "registered_rule": used,
            "passed": alt["passed"],
            "summary": alt["summary"],
            "label": "sensitivity analysis; the located-only pairing rule was introduced after registration and changes no registered decision",
        },
        "summary": f"{result['summary']}; located-only pairing (sensitivity): {word}",
    }


def _with_channel_sensitivity(result: dict, evaluate, reg: dict) -> dict:
    """The benchmark at the channel radius of the sensitivity run (manual C4, validity of path
    maxima; ``CHANNEL_SENSITIVITY_RADIUS_A``), when its kinetics outputs exist; the registered
    decision is unchanged."""
    from sitewindow.kinetics.barrier_sources import CHANNEL_SENSITIVITY_DIR

    report, draws = kinetics_outputs(
        CHANNEL_SENSITIVITY_DIR / "kinetics_report.json",
        CHANNEL_SENSITIVITY_DIR / "kinetics_draws.parquet",
    )
    if report is None or result.get("passed") is None:
        return result
    alt = evaluate(draws, report, reg)
    if alt.get("passed") is None:
        return result
    radius = report.get("channel_radius")
    word = "pass" if alt["passed"] else "fail"
    return {
        **result,
        "sensitivity_channel_radius": {
            "channel_radius_A": radius,
            "passed": alt["passed"],
            "summary": alt["summary"],
            "label": "sensitivity analysis at a channel radius where the Tier-1 ortho scan passes the validity test; changes no registered decision",
        },
        "summary": f"{result['summary']}; channel radius {radius:g} A (sensitivity): {word}",
    }


def _dependence(report: dict, network: str) -> dict:
    net = (report.get("networks") or {}).get(network) or {}
    keys = list((net.get("barrier_keys") or {}).values())
    bars = report.get("barriers") or {}
    return {
        "pending_tier1": bool(net.get("pending_tier1")),
        "barriers": {
            k: {
                kk: bars[k][kk]
                for kk in ("value_eV", "tier", "saddle_located", "calibrated", "flags")
            }
            for k in keys
            if k in bars
        },
        "omitted_steps": net.get("omitted_steps") or [],
    }


def evaluate_B5(draws, report: dict, reg: dict, level: float = 0.9) -> dict:
    """Benchmark B5: the two lowest TPD peaks of H2 (D2) from the basal dimer network against
    the graphite peaks, at the registry's ramp rate; both peaks within the tolerance at the
    posterior level, the two-peak structure and the H/D ordering reproduced."""
    import pandas as pd

    ref = reg["B5"]["reference"]
    tol = float(reg["B5"]["thresholds"]["peak_abs_K_at_90pct_posterior"])
    metric = f"two lowest H2/D2 peak temperatures within +/-{tol:.0f} K at {level:.0%} posterior, two peaks, D above H"
    if draws is None or "basal" not in (report.get("networks") or {}):
        return _not_executed("B5", metric)
    net = report["networks"]["basal"]
    if net.get("status") == "not_computable":
        return {**_not_executed("B5", metric), "summary": "basal network has no barrier records"}
    per_iso: dict[str, dict] = {}
    parts = []
    checks = []
    for iso, key in (("H", "H2"), ("D", "D2")):
        d = draws[(draws["network"] == "basal") & (draws["isotope"] == iso)]
        if d.empty:
            continue
        refs = [float(x) for x in ref[key]]
        p_two = float(np.mean(d["n_peaks"] >= 2))
        probs, meds = [], []
        for k, r in enumerate(refs):
            col = d["peak1_K"] if k == 0 else d["peak2_K"]
            vals = col.to_numpy(dtype=float)
            ok = np.isfinite(vals) & (np.abs(vals - r) <= tol)
            probs.append(float(np.mean(ok)))
            meds.append(float(np.nanmedian(vals)) if np.isfinite(vals).any() else float("nan"))
        per_iso[iso] = {
            "reference_K": refs,
            "peak_median_K": meds,
            "p_within_tolerance": probs,
            "p_two_or_more_peaks": p_two,
        }
        checks += [p >= level for p in probs] + [p_two >= level]
        parts.append(
            f"{key}: peaks {meds[0]:.0f}/{meds[1]:.0f} K vs {refs[0]:.0f}/{refs[1]:.0f} K (P within {tol:.0f} K {probs[0]:.2f}/{probs[1]:.2f}; two peaks {p_two:.2f})"
        )
    p_order = None
    if {"H", "D"} <= set(per_iso):
        h = draws[(draws["network"] == "basal") & (draws["isotope"] == "H")].set_index("sample")[
            "peak1_K"
        ]
        dd = draws[(draws["network"] == "basal") & (draws["isotope"] == "D")].set_index("sample")[
            "peak1_K"
        ]
        both = pd.concat([h, dd], axis=1, keys=["H", "D"]).dropna()
        p_order = float(np.mean(both["D"] > both["H"])) if not both.empty else None
        if p_order is not None:
            checks.append(p_order >= level)
            parts.append(f"P(D peak above H peak) {p_order:.2f}")
    dep = _dependence(report, "basal")
    passed = bool(checks) and all(checks)
    return {
        "id": "B5",
        "passed": passed,
        "predicted": {
            "isotopes": per_iso,
            "p_D_above_H": p_order,
            "ramp_rate_K_s": report["settings"]["beta_K_s"],
            **dep,
        },
        "reference": {
            "H2_K": ref["H2"],
            "D2_K": ref["D2"],
            "tolerance_K": tol,
            "ramp_rate_K_s": reg["B5"].get("conditions", {}).get("ramp_rate_K_s"),
        },
        "metric": metric,
        "summary": "; ".join(parts)
        + ("; depends on the pending Tier-1 barrier scans" if dep["pending_tier1"] else "")
        + (f"; steps omitted: {', '.join(dep['omitted_steps'])}" if dep["omitted_steps"] else ""),
    }


def evaluate_B6(draws, report: dict, reg: dict) -> dict:
    """Benchmark B6: the diameter ordering of the exterior-dimer release temperature (smaller
    diameter releases at lower temperature, posterior probability above the threshold) and
    complete release of the 1 to 2 nm tube below the reference temperature under the ramp."""
    import pandas as pd

    level = float(reg["B6"]["thresholds"]["ordering_posterior_probability"])
    below = float(reg["B6"]["reference"]["complete_release_below_K"])
    metric = f"P(T90 smaller d < T90 larger d) > {level} and P(complete release below {below:.0f} K) > {level} for d of 1 to 2 nm"
    if draws is None:
        return _not_executed("B6", metric)
    tubes = sorted(
        (
            (name, r)
            for name, r in (report.get("networks") or {}).items()
            if r.get("diameter_nm") is not None and r.get("isotopes")
        ),
        key=lambda x: x[1]["diameter_nm"],
    )
    if len(tubes) < 2:
        return {
            **_not_executed("B6", metric),
            "summary": "fewer than two tube networks with barrier records",
        }
    small, large = tubes[0], tubes[-1]
    ds = draws[(draws["network"] == small[0]) & (draws["isotope"] == "H")].set_index("sample")[
        "T90_K"
    ]
    dl = draws[(draws["network"] == large[0]) & (draws["isotope"] == "H")].set_index("sample")[
        "T90_K"
    ]
    both = pd.concat([ds, dl], axis=1, keys=["small", "large"]).dropna()
    p_order = float(np.mean(both["small"] < both["large"])) if not both.empty else float("nan")
    in_range = [t for t in tubes if 1.0 <= t[1]["diameter_nm"] <= 2.0] or [large]
    p_complete = {t[0]: t[1]["isotopes"]["H"]["p_T99_below_900K"] for t in in_range}
    t99 = {t[0]: t[1]["isotopes"]["H"]["T99_ramp_K"] for t in in_range}
    passed = bool(p_order >= level and all(p >= level for p in p_complete.values()))
    dep = {t[0]: _dependence(report, t[0]) for t in tubes}
    pending = any(d["pending_tier1"] for d in dep.values())
    sens = report.get("sensitivity") or {}
    shared = sens.get("tube_ordering_shared_prefactor") or {}
    by_type = (sens.get("discrepancy_shared_by_pathway_type") or {}).get("B6") or {}
    p_by_type = (by_type.get("p_ordering") or {}).get("shared_by_type")
    summary = (
        f"T90 {small[1]['isotopes']['H']['T90_K']['q50']:.0f} K at d = {small[1]['diameter_nm']:.2f} nm vs "
        f"{large[1]['isotopes']['H']['T90_K']['q50']:.0f} K at {large[1]['diameter_nm']:.2f} nm, P(ordering) {p_order:.2f}; "
        + "; ".join(
            f"complete release {t99[k]['q50']:.0f} K [{t99[k]['q05']:.0f}, {t99[k]['q95']:.0f}] at d = {report['networks'][k]['diameter_nm']:.2f} nm, P(< {below:.0f} K) {p_complete[k]:.2f}"
            for k in p_complete
        )
        + (
            f"; P(ordering) {shared['p_ordering']:.2f} with one prefactor shared across diameters (sensitivity)"
            if shared.get("p_ordering") is not None
            else ""
        )
        + (
            f"; P(ordering) {p_by_type:.2f} with the inter-tier discrepancy shared by pathway type (sensitivity)"
            if p_by_type is not None
            else ""
        )
        + (
            " (ramp to the anneal temperature; Tier-2 barriers)"
            if not report.get("tier1", {}).get("records_present")
            else ""
        )
        + ("; depends on the pending Tier-1 barrier scans" if pending else "")
    )
    return {
        "id": "B6",
        "passed": passed,
        "predicted": {
            "p_ordering": p_order,
            "p_ordering_shared_prefactor": shared.get("p_ordering"),
            "discrepancy_shared_by_pathway_type": by_type or None,
            "T90_K": {t[0]: t[1]["isotopes"]["H"]["T90_K"] for t in tubes},
            "T99_ramp_K": t99,
            "p_complete_release_below_reference": p_complete,
            "diameters_nm": {t[0]: t[1]["diameter_nm"] for t in tubes},
            "dependence": dep,
        },
        "reference": reg["B6"]["reference"],
        "metric": metric,
        "summary": summary,
    }


def evaluate_B12(draws, report: dict, reg: dict) -> dict:
    """Benchmark B12: release of more than 90 % of the hydrogen of graphane at 723 K within the
    annealing time, with posterior probability above the threshold."""
    level = float(reg["B12"]["thresholds"]["posterior_probability"])
    frac = float(reg["B12"]["reference"]["release_fraction_gt"])
    metric = f"P(release fraction > {frac} at 723 K over 8.6e4 s) > {level}"
    net = (report.get("networks") or {}).get("graphane")
    if draws is None or net is None:
        return _not_executed("B12", metric)
    if net.get("status") == "not_computable" or not net.get("isotopes"):
        return {
            **_not_executed("B12", metric),
            "summary": "graphane pair pathway has no barrier record yet",
        }
    d = draws[(draws["network"] == "graphane") & (draws["isotope"] == "H")][
        "release_fraction"
    ].to_numpy(dtype=float)
    p = float(np.mean(d > frac))
    e = net["isotopes"]["H"]
    dep = _dependence(report, "graphane")
    return {
        "id": "B12",
        "passed": bool(p >= level),
        "predicted": {
            "p_release_gt": p,
            "release_fraction": e["release_fraction_at_window"],
            "T90_K": e["T90_K"],
            "hold": e.get("hold"),
            **dep,
        },
        "reference": reg["B12"]["reference"],
        "metric": metric,
        "summary": f"graphane same-side pair: release {e['release_fraction_at_window']['q50']:.2f} [{e['release_fraction_at_window']['q05']:.2f}, {e['release_fraction_at_window']['q95']:.2f}] at 723 K over 8.6e4 s, P(> {frac}) {p:.2f}; T90 {e['T90_K']['q50']:.0f} K"
        + (
            "; representative pair pathway at Tier 2, uncalibrated"
            if not dep["barriers"]
            or any("uncalibrated" in f for b in dep["barriers"].values() for f in b["flags"])
            else ""
        ),
    }


def _run_kinetics_benchmark(evaluate, reg: dict, tubes: bool = False) -> dict:
    report, draws = kinetics_outputs()
    report = report or {}
    result = _with_provisional(evaluate(draws, report, reg), report, tubes)
    result = _with_pairing_sensitivity(result, evaluate, reg, report.get("pairing_rule"))
    return _with_channel_sensitivity(result, evaluate, reg)


def run_B5(reg: dict) -> dict:
    return _run_kinetics_benchmark(evaluate_B5, reg)


def run_B6(reg: dict) -> dict:
    return _run_kinetics_benchmark(evaluate_B6, reg, tubes=True)


def run_B12(reg: dict) -> dict:
    return _run_kinetics_benchmark(evaluate_B12, reg)


GRAPHENE_LIMIT_TOLERANCE_EV = 0.05
GRAPHENE_LIMIT_DIAMETER_NM = 2.5
"""Registered graphene limit of the curvature series (manual C2 acceptance (v), E2 acceptance,
ACCEPTANCE_CRITERIA B4; Section 18 physical consistency): within 0.05 eV of the flat sheet at
d = 2.5 nm."""


def evaluate_graphene_limit(frames: dict[str, pd.DataFrame], barrier_limit: dict | None) -> dict:
    """The registered graphene limit of the curvature series at every tier where comparable
    values exist. Binding energies: the exterior and the interior monomer of the tube of each
    chirality nearest 2.5 nm against the monomer of the 12x12 sheet of the same landscape table
    (``E_bind_H_atom``); each site series is a curvature series and must lie within the tolerance.
    Barriers: the saturation pathways of the same tubes against the sheet's
    (``large_diameter_limit`` of the kinetics report, verified saddles only). The mean of the
    exterior and interior monomers is reported beside the decision, not as part of it."""
    tol = GRAPHENE_LIMIT_TOLERANCE_EV
    binding: dict[str, dict] = {}
    for tier, f in frames.items():
        mono = f[(f["quantity"] == "E_bind_H_atom") & (f["n_H"] == 1)]
        sheet = mono[(mono["site_class"] == "basal") & (mono["supercell"] == "graphene_12x12")]
        if sheet.empty:
            continue
        e_sheet = float(sheet["value_eV"].iloc[0])
        rows = {}
        for cls in ("cnt_armchair", "cnt_zigzag"):
            tube = mono[(mono["site_class"] == cls) & (mono["curvature_inv_nm"] > 0)]
            if tube.empty:
                continue
            d = 1.0 / tube["curvature_inv_nm"].astype(float)
            pick = tube[
                np.isclose(d, d.iloc[int(np.argmin(np.abs(d - GRAPHENE_LIMIT_DIAMETER_NM)))])
            ]
            diffs = {str(r["site_id"]): float(r["value_eV"]) - e_sheet for _, r in pick.iterrows()}
            rows[str(pick["supercell"].iloc[0])] = {
                "diameter_nm": float(1.0 / float(pick["curvature_inv_nm"].iloc[0])),
                "difference_eV": diffs,
                "mean_exterior_interior_difference_eV": float(np.mean(list(diffs.values()))),
                "met": bool(all(abs(v) <= tol for v in diffs.values())),
            }
        if rows:
            binding[tier] = {
                "sheet_monomer_eV": e_sheet,
                "tubes": rows,
                "status": "met" if all(r["met"] for r in rows.values()) else "not met",
            }
    barriers = {t: e.get("status") for t, e in ((barrier_limit or {}).get("tiers") or {}).items()}
    decided = [v["status"] for v in binding.values()] + [
        v for v in barriers.values() if v in ("met", "not met")
    ]
    passed = None if not decided else all(v == "met" for v in decided)
    parts = []
    for tier, b in binding.items():
        for name, r in b["tubes"].items():
            dd = ", ".join(f"{k} {v:+.3f}" for k, v in r["difference_eV"].items())
            parts.append(f"{tier} binding {name} ({r['diameter_nm']:.2f} nm): {dd} eV")
    for tier, st in barriers.items():
        parts.append(f"{tier} saturation barriers: {st}")
    return {
        "id": "C2(v)",
        "passed": passed,
        "predicted": {"binding_energies": binding, "barriers": barriers},
        "reference": {"tolerance_eV": tol, "diameter_nm": GRAPHENE_LIMIT_DIAMETER_NM},
        "metric": "difference from the flat sheet at the tube of each chirality nearest 2.5 nm "
        "(registered criterion, C2 acceptance (v) and E2)",
        "summary": "Graphene limit of the curvature series: "
        + ("; ".join(parts) if parts else "no comparable values")
        + f"; tolerance {tol:g} eV",
    }


TIER1_ENGINE = "gpaw:PBE-D3(BJ)"
MATCHED_CELL = paths.results("full") / "diagnostics" / "tube_sheet_matched_cell.json"


def curvature_series(
    frame: pd.DataFrame, sheet_supercell: str | None = "graphene_12x12"
) -> tuple[float | None, dict[str, list[tuple[float, float]]]]:
    """The monomer binding energy of the flat sheet and, per tube class and site, the series of
    (diameter, binding energy) of a landscape or anchor table (``E_bind_H_atom``, one hydrogen;
    a Tier-1 anchor table at the production engine)."""
    mono = frame[(frame["quantity"] == "E_bind_H_atom") & (frame["n_H"] == 1)]
    if "engine" in mono.columns and (mono["engine"] == TIER1_ENGINE).any():
        mono = mono[mono["engine"] == TIER1_ENGINE]
    sheet = mono[mono["site_class"] == "basal"]
    if sheet_supercell is not None:
        sheet = sheet[sheet["supercell"] == sheet_supercell]
    e_sheet = None if sheet.empty else float(sheet["value_eV"].iloc[0])
    series: dict[str, list[tuple[float, float]]] = {}
    tubes = mono[mono["site_class"].isin(["cnt_armchair", "cnt_zigzag"])]
    tubes = tubes[tubes["curvature_inv_nm"].astype(float) > 0]
    for (cls, site), g in tubes.groupby(["site_class", "site_id"]):
        pts = sorted(
            {
                round(1.0 / float(c), 4): float(v)
                for c, v in zip(g["curvature_inv_nm"], g["value_eV"], strict=True)
            }.items()
        )
        series[f"{cls}/{site}"] = pts
    return e_sheet, series


def monotone_convergence(series: list[tuple[float, float]], e_sheet: float) -> dict:
    """The registered limiting case of the curvature series (manual C2, limiting cases): the
    binding energies, ordered by diameter, converge monotonically to the flat sheet, that is,
    they change strictly monotonically with the diameter, toward the sheet value, and stay on
    one side of it. A series of fewer than two diameters is not assessable."""
    pts = sorted(series)
    out: dict = {
        "diameters_nm": [d for d, _ in pts],
        "difference_from_sheet_eV": [e - e_sheet for _, e in pts],
    }
    if len(pts) < 2:
        return {**out, "status": "not assessable (fewer than two diameters)"}
    v = np.asarray([e for _, e in pts], dtype=float)
    step = np.diff(v)
    side = np.sign(v - e_sheet)
    monotone = bool(np.all(step > 0) or np.all(step < 0))
    one_side = bool(side[0] != 0 and np.all(side == side[0]))
    toward = bool(monotone and one_side and np.sign(step[0]) == -side[0])
    return {
        **out,
        "strictly_monotone": monotone,
        "one_side_of_sheet": one_side,
        "status": "met" if toward else "not met",
    }


LIMIT_FIT_MODELS: dict[str, tuple[int, ...]] = {"1/d": (1,), "1/d^2": (2,), "1/d+1/d^2": (1, 2)}
"""Diagnostic extrapolations of the curvature series to the flat sheet (manual C2, graphene
limit): E(d) = E_inf + a/d (primary), E_inf + b/d^2 (alternative), E_inf + a/d + b/d^2."""


def limit_fit(series: list[tuple[float, float]], e_sheet: float) -> dict:
    """Least-squares extrapolation of one curvature series to infinite diameter under each model
    of ``LIMIT_FIT_MODELS``: the intercept, its standard error, the difference from the sheet in
    standard errors, and whether the sheet lies within the 95 % interval of the intercept
    (Student t with the residual degrees of freedom)."""
    from scipy import stats

    x = np.asarray([1.0 / d for d, _ in series], dtype=float)
    y = np.asarray([e for _, e in series], dtype=float)
    out = {}
    for name, powers in LIMIT_FIT_MODELS.items():
        X = np.column_stack([np.ones_like(x)] + [x**k for k in powers])
        dof = len(y) - X.shape[1]
        if dof < 1:
            continue
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ beta
        s2 = float(r @ r) / dof
        se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0]))
        t95 = float(stats.t.ppf(0.975, dof))
        diff = float(beta[0]) - e_sheet
        out[name] = {
            "E_inf_eV": float(beta[0]),
            "se_eV": se,
            "difference_from_sheet_eV": diff,
            "difference_in_se": diff / se if se > 0 else None,
            "t95": t95,
            "sheet_within_95": bool(abs(diff) <= t95 * se),
            "rms_residual_eV": float(np.sqrt(np.mean(r**2))),
            "dof": dof,
        }
    return out


def evaluate_monotone_convergence(frames: dict[str, pd.DataFrame]) -> dict:
    """The registered limiting case of C2 (large-diameter tube to graphene values, monotone
    convergence required) at every tier where a curvature series of at least two diameters
    exists: Tier 2 and Tier 3 against the 12x12 sheet of the landscape table, Tier 1 against the
    5x5 sheet of the anchors."""
    tiers: dict[str, dict] = {}
    for tier, f in frames.items():
        e_sheet, series = curvature_series(f, "graphene_5x5" if tier == "T1" else "graphene_12x12")
        if e_sheet is None or not series:
            continue
        rows = {k: monotone_convergence(v, e_sheet) for k, v in series.items()}
        decided = [r["status"] for r in rows.values() if r["status"] in ("met", "not met")]
        tiers[tier] = {
            "sheet_monomer_eV": e_sheet,
            "series": rows,
            "status": "not assessable"
            if not decided
            else ("met" if all(v == "met" for v in decided) else "not met"),
        }
    decided = [t["status"] for t in tiers.values() if t["status"] != "not assessable"]
    parts = []
    for tier, t in tiers.items():
        n = sum(r["status"] in ("met", "not met") for r in t["series"].values())
        na = [k for k, r in t["series"].items() if r["status"] not in ("met", "not met")]
        parts.append(
            f"{tier}: {t['status']} over {n} series"
            + (f" ({', '.join(na)} not assessable)" if na else "")
        )
    return {
        "id": "C2 limiting case",
        "passed": None if not decided else all(v == "met" for v in decided),
        "predicted": tiers,
        "reference": {"criterion": "large-diameter tube to graphene values, monotone convergence"},
        "metric": "binding energies of each tube site series strictly monotone in the diameter, toward and on one side of the flat sheet (registered limiting case, C2)",
        "summary": "Monotone convergence of the curvature series to the flat sheet: "
        + ("; ".join(parts) if parts else "no series"),
    }


def run_graphene_limit(tier: str = "verify") -> dict:
    """The registered graphene limit from the Tier-2 and Tier-3 landscape tables and the kinetics
    report (``evaluate_graphene_limit``)."""
    import pandas as pd

    frames = {}
    for label, sub in (("T2", ""), ("T3", "tier3")):
        found = _landscape_table(tier, sub)
        if found is not None:
            frames[label] = pd.read_parquet(found[0])
    report, _ = kinetics_outputs()
    result = evaluate_graphene_limit(frames, (report or {}).get("large_diameter_limit"))
    # Diagnostics of the binding-energy miss (not part of the registered decision): the
    # extrapolation of each Tier-2 and Tier-3 series to the flat sheet, and the flat sheet in the
    # unrolled cell of the widest tube of each chirality under the landscape protocol.
    fits = {}
    for t, f in frames.items():
        e_sheet, series = curvature_series(f)
        if e_sheet is not None:
            fits[t] = {k: limit_fit(v, e_sheet) for k, v in series.items()}
    result["predicted"]["limit_fit_diagnostic"] = fits
    t2 = fits.get("T2") or {}
    misses = [k for k, v in t2.items() if "1/d" in v and not v["1/d"]["sheet_within_95"]]
    if t2:
        result["summary"] += (
            f"; 1/d extrapolation of the Tier-2 series (diagnostic): the sheet lies within the 95 % "
            f"interval for {len(t2) - len(misses)} of {len(t2)} series"
            + (f" (not {', '.join(misses)})" if misses else "")
        )
    if MATCHED_CELL.exists():
        mc = json.loads(MATCHED_CELL.read_text())
        result["predicted"]["matched_cell_diagnostic"] = matched_cell_comparison(
            mc, (result["predicted"]["binding_energies"].get("T2") or {}).get("tubes") or {}
        )
        parts = [
            f"{name} cell {r['sheet_matched_eV']:.3f} eV, tube {', '.join(f'{k} {v:+.3f}' for k, v in r['difference_from_matched_sheet_eV'].items())}"
            for name, r in result["predicted"]["matched_cell_diagnostic"]["tubes"].items()
        ]
        if parts:
            result["summary"] += (
                "; flat sheet in the unrolled tube cell (diagnostic; the 12x12 sheet "
                f"{mc['sheet_12x12']['E_bind_H_atom_eV']:.3f} eV): " + "; ".join(parts) + " eV"
            )
    return result


def matched_cell_comparison(matched: dict, tubes: dict) -> dict:
    """The Tier-2 tubes nearest 2.5 nm against the flat sheet in their own unrolled cell (the
    diagnostic of the graphene limit, manual C2): the sheet's binding energy in the matched cell,
    its difference from the 12x12 sheet, and the tube sites' differences from it."""
    out: dict = {"source": str(MATCHED_CELL), "tubes": {}}
    e12 = (matched.get("sheet_12x12") or {}).get("E_bind_H_atom_eV")
    for name, row in tubes.items():
        sheet = matched.get(f"sheet_matched_{name}")
        if sheet is None or e12 is None:
            continue
        e = float(sheet["E_bind_H_atom_eV"])
        diffs = {site: float(d) + float(e12) - e for site, d in row["difference_eV"].items()}
        out["tubes"][name] = {
            "sheet_matched_eV": e,
            "sheet_12x12_eV": float(e12),
            "cell_shift_eV": e - float(e12),
            "difference_from_matched_sheet_eV": diffs,
            "mean_exterior_interior_eV": float(np.mean(list(diffs.values()))),
            "within_tolerance": bool(
                all(abs(v) <= GRAPHENE_LIMIT_TOLERANCE_EV for v in diffs.values())
            ),
        }
    return out


def run_monotone_convergence(tier: str = "verify") -> dict:
    """The C2 limiting case at Tiers 1, 2 and 3 (``evaluate_monotone_convergence``)."""
    import pandas as pd

    frames = {}
    anchors = paths.processed() / "tier1" / "anchors_tier1.parquet"
    if anchors.exists():
        frames["T1"] = pd.read_parquet(anchors)
    for label, sub in (("T2", ""), ("T3", "tier3")):
        found = _landscape_table(tier, sub)
        if found is not None:
            frames[label] = pd.read_parquet(found[0])
    return evaluate_monotone_convergence(frames)


def evaluate_anchor_coverage(anchor_records: list[dict], frames: dict[str, pd.DataFrame]) -> dict:
    """C2 acceptance (iii): every class has at least one Tier-1 anchor and all Tier-2/3 values
    carry tier metadata. The class list is the registered class table of C2, which the catalogue
    holds as its classes, the physisorption set included (``tier1.anchor_class_coverage``); the
    anchors are the completed records, chemisorption (PBE-D3(BJ)) and physisorption
    (optB88-vdW)."""
    from sitewindow.atomistic.workflows.tier1 import anchor_class_coverage

    cov = anchor_class_coverage(anchor_records)
    n_phys = sum(1 for d in anchor_records if d.get("kind") == "physisorption")
    n_chem = len(anchor_records) - n_phys
    meta = {
        label: {"n_records": int(len(f)), "with_tier": int((f["tier"].astype(str) == label).sum())}
        for label, f in frames.items()
    }
    tiers_ok = all(v["n_records"] == v["with_tier"] for v in meta.values())
    passed = bool(cov["criterion_iii_met"] and tiers_ok) if anchor_records else None
    missing = cov["without_tier1_anchor"]
    summary = (
        f"Tier-1 anchor of every class of the C2 class list (the catalogue's "
        f"{cov['n_registered_classes']} classes, physisorption set included): "
        f"{len(cov['with_tier1_anchor'])} of {cov['n_registered_classes']} with a completed anchor "
        f"({n_chem} chemisorption, {n_phys} physisorption anchors)"
        + (f"; without an anchor: {', '.join(missing)}" if missing else "")
        + "; tier metadata: "
        + (
            ", ".join(f"{k} {v['with_tier']}/{v['n_records']}" for k, v in meta.items())
            or "no Tier-2/3 table"
        )
    )
    return {
        "id": "C2(iii)",
        "passed": passed,
        "predicted": {"class_coverage": cov, "tier_metadata": meta},
        "reference": {
            "criterion": "every class has >= 1 Tier-1 anchor (registered C2 acceptance (iii))"
        },
        "metric": "classes of the C2 class list with a completed Tier-1 anchor; Tier-2/3 records "
        "whose tier field names their tier",
        "summary": summary,
    }


def evaluate_physisorption_cross_check(cross: dict) -> dict | None:
    """The Tier-1 physisorption anchors as cross-checks of the pair-potential sets (manual C2,
    Tier 1 "for physisorption cross-checks"): the sets within the standard uncertainty of each
    anchor on the identical structure. No threshold is registered for it, so the row is reported;
    it calibrates no parameter (``evaluate.potential_sets.tier1_cross_check``)."""
    by_set = cross.get("by_set") or {}
    if not by_set:
        return None
    parts = [
        f"{k.removeprefix('LJ:')} {v['n_within_sigma']}/{v['n_anchors']} within sigma "
        f"(mean set minus Tier 1 {v['mean_difference_kJ_mol']:+.1f} kJ/mol)"
        for k, v in by_set.items()
    ]
    return {
        "id": "C2 cross-check",
        "passed": None,
        "predicted": cross,
        "reference": {"Tier1": "optB88-vdW, LCAO dzp with counterpoise (manual C2)"},
        "metric": "classical minimum of each pair-potential set against the Tier-1 binding "
        "energy on the identical structure, within the anchor's standard uncertainty",
        "summary": "Tier-1 physisorption anchors against the pair potentials: " + "; ".join(parts),
    }


def run_physisorption_cross_check() -> dict | None:
    """``evaluate_physisorption_cross_check`` from the completed physisorption anchors."""
    from sitewindow.evaluate.potential_sets import tier1_cross_check

    return evaluate_physisorption_cross_check(tier1_cross_check())


def run_anchor_coverage(tier: str = "verify") -> dict:
    """C2 acceptance (iii) from the Tier-1 anchor records and the Tier-2/3 landscape tables
    (``evaluate_anchor_coverage``)."""
    import pandas as pd

    root = paths.processed() / "tier1" / "anchors"
    records = (
        [json.loads(q.read_text()) for q in sorted(root.glob("*.json"))] if root.exists() else []
    )
    frames = {}
    for label, sub in (("T2", ""), ("T3", "tier3")):
        found = _landscape_table(tier, sub)
        if found is not None:
            frames[label] = pd.read_parquet(found[0])
    return evaluate_anchor_coverage(records, frames)


ZERO_POINT_CONVENTION: dict[str, str] = {
    "B1": "electronic: the reference is a 0 K electronic binding energy without zero-point energy (DMC and PBE, registry conditions), so the computed binding energy is compared without the C-H stretch correction",
    "B2": "electronic: the reference is the PBE sticking barrier of the cited calculations, an electronic barrier, so the computed barrier is compared without a zero-point correction",
    "B5": "zero-point included: measured desorption peaks include zero-point energy, so the H and D barriers carry the class-level zero-point corrections at the Tier-1 verified saddles (pending: H uncorrected, D on the DERIVATIONS 4.8 baseline)",
    "B6": "zero-point included: measured release temperatures include zero-point energy, so the H barriers carry the class-level zero-point correction (pending: H uncorrected)",
    "B12": "zero-point included: the measured dehydrogenation includes zero-point energy, so the H barriers carry the class-level zero-point correction (pending: H uncorrected)",
}
"""Zero-point convention of each benchmark that compares an energy or a barrier-controlled
temperature (manual C8): a zero-point correction is applied to the computed value only where the
benchmark's reference includes zero-point energy."""


def run_all(tier: str = "verify") -> dict:
    reg = _registry()
    results = [
        run_B8(reg),
        run_B9_endpoints(reg),
        run_B9_first(reg),
        run_B10(reg),
        run_B1_T2(reg, tier),
        run_B1_T3(reg, tier),
        run_B1_T1(reg, tier),
        run_B1_T1_convergence(reg, tier),
        run_B2(reg, tier),
        run_B3_pair_potential(reg),
        run_B4_computed(reg),
        run_B4_corpus(reg),
        run_B4c(reg),
        run_B5(reg),
        run_B6(reg),
        run_B7(reg),
        run_B11(reg, tier),
        run_B12(reg),
        run_anchor_coverage(tier),
        run_physisorption_cross_check(),
        run_graphene_limit(tier),
        run_monotone_convergence(tier),
    ]
    out = [
        {**r, "zero_point_convention": ZERO_POINT_CONVENTION[r["id"]]}
        if r.get("id") in ZERO_POINT_CONVENTION
        else r
        for r in results
        if r is not None
    ]
    return {"tier": tier, "benchmarks": out, "zero_point_convention": dict(ZERO_POINT_CONVENTION)}


__all__ = [
    "ZERO_POINT_CONVENTION",
    "curvature_series",
    "evaluate_monotone_convergence",
    "matched_cell_comparison",
    "limit_fit",
    "monotone_convergence",
    "provisional_reasons",
    "run_monotone_convergence",
    "run_all",
    "run_B8",
    "run_B9_endpoints",
    "run_B9_first",
    "run_B10",
    "run_B1_T2",
    "run_B1_T3",
    "evaluate_B1_T2",
    "run_B1_T1",
    "run_B1_T1_convergence",
    "evaluate_convergence",
    "run_B2",
    "evaluate_B2",
    "run_B3_pair_potential",
    "run_B4_computed",
    "evaluate_B4_corpus",
    "run_B4_corpus",
    "evaluate_B4c",
    "run_B4c",
    "evaluate_B7",
    "b7_points",
    "run_B7",
    "evaluate_B11",
    "run_B11",
    "run_graphene_limit",
    "run_anchor_coverage",
    "evaluate_anchor_coverage",
    "evaluate_graphene_limit",
    "evaluate_B5",
    "evaluate_B6",
    "evaluate_B12",
    "kinetics_outputs",
    "run_B5",
    "run_B6",
    "run_B12",
]

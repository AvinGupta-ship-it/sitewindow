"""Settling the convergence verdict of the corpus materials whose verdict a rerun changed (C6, H5).

The registered convergence criterion of the AED inversion is the largest split R-hat over the
sampled coordinates below 1.01, reached along a schedule of chain lengths (2000, 4000 and 8000
draws per chain, four chains). A regeneration of the archived inversion reproduced the posteriors
within their Monte Carlo band but changed the verdict of 17 of the 79 materials: twelve whose
R-hat lay within about 0.01 of the threshold in both runs, and five whose chains sat in distinct
posterior modes in one of the two runs.

For chains with integrated autocorrelation time tau, R-hat - 1 is close to tau / (2 n) for n draws
per split chain, and its run-to-run scatter with eight split chains is about half its value; the
twelve borderline materials, at R-hat - 1 of about 0.01 after 8000 draws per chain, therefore need
about four times that length for R-hat - 1 to fall to a quarter of the threshold's margin. The
five materials with distinct modes need more chains rather than longer ones, since a mode that
none of four chains visits leaves R-hat near one.

Rule, fixed before the extended fits ran (the threshold is unchanged):
    - each such material is fitted once more, with a seed that no earlier fit used, with the
      archived fit's model, error scales, tuning length and acceptance target, and with four times
      the post-tuning draws of the longest registered fit (128 000): 4 chains of 32 000 draws for a
      material whose chains were never in distinct modes, 8 chains of 16 000 draws for one whose
      chains were in distinct modes in either run (``ALLOCATION``);
    - its verdict is the registered criterion on that fit, and it is settled when the R-hat lies
      outside ``SETTLE_BAND`` = [1.005, 1.02], that is, when R-hat - 1 differs from the margin
      0.01 by more than a factor of two; a verdict inside the band is kept by the criterion and
      flagged as near the threshold.

Second pass, fixed when five of the seventeen extended fits were known and two of them (R-hat
1.0052 and 1.0070) lay inside the band, and before any second fit ran: a material whose extended
fit stays inside the band, on either side of the threshold, is fitted once more with the same
chains, four times the draws per chain again (``EXTENSION_FACTOR``, 512 000 in all) and the next
seed. At that length R-hat - 1 of a chain that mixes falls from anywhere inside the band to below
its lower edge. The second fit then carries the verdict; one that still lies inside the band keeps
the flag.

The last fit of each such material replaces its archived fit in the settled corpus report; the
other materials keep their archived fits.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

from sitewindow.experimental.aed import (
    RHAT_TARGET,
    TUNE_MAX,
    AEDResult,
    _save,
    assemble_report,
    convergence_diagnosis,
    fit_material,
    pooled_scales,
)
from sitewindow.experimental.corpus import MaterialSet

log = logging.getLogger(__name__)

SETTLE_DRAWS = 128000
"""Post-tuning draws of each extended fit: four times the longest registered fit (4 x 8000)."""
ALLOCATION = {"distinct_modes": (8, 16000), "near_threshold": (4, 32000)}
"""Chains and draws per chain by the diagnosis of the earlier runs."""
SETTLE_SEED = 101
"""Seed of the extended fits; the registered schedule used seeds 0 to 2."""
SETTLE_BAND = (1.005, 1.02)
EXTENSION_FACTOR = 4
"""Draws per chain of the second pass over those of the first."""
PASS_DIRS = ("aed", "aed_pass2")
"""Checkpoint directories of the first and second extended fits."""


def flipped_materials(archived: pd.DataFrame, regenerated: pd.DataFrame) -> list[dict[str, Any]]:
    """Materials whose convergence verdict differs between two runs of the inversion, with the
    R-hat, draw count and diagnosis of each run."""
    a = archived.set_index("material_id")
    b = regenerated.set_index("material_id")
    out = []
    for mid in sorted(a.index.intersection(b.index)):
        if bool(a.loc[mid, "converged"]) == bool(b.loc[mid, "converged"]):
            continue
        runs = {}
        for name, t in (("archived", a), ("regenerated", b)):
            runs[name] = {
                "converged": bool(t.loc[mid, "converged"]),
                "rhat_max": float(t.loc[mid, "rhat_max"]),
                "n_draws": int(t.loc[mid, "n_draws"]),
                "convergence_reasons": str(t.loc[mid, "convergence_reasons"] or ""),
            }
        out.append({"material_id": mid, "n_points": int(a.loc[mid, "n_points"]), **runs})
    return out


def diagnosis(flipped: dict[str, Any]) -> str:
    """``distinct_modes`` when the chains of either run sat in distinct modes, else
    ``near_threshold``."""
    reasons = (
        flipped["archived"]["convergence_reasons"] + flipped["regenerated"]["convergence_reasons"]
    )
    return "distinct_modes" if "chains_in_distinct_modes" in reasons else "near_threshold"


def settle_verdict(
    rhat: float, target: float = RHAT_TARGET, band: tuple[float, float] = SETTLE_BAND
) -> tuple[bool, bool]:
    """(converged, settled): converged by the registered criterion, settled when the R-hat lies
    outside the band around the threshold."""
    return bool(rhat < target), bool(rhat < band[0] or rhat > band[1])


def settle_material(
    ms: MaterialSet,
    flipped: dict[str, Any],
    *,
    common: dict[str, Any],
    seed: int = SETTLE_SEED,
    band: tuple[float, float] = SETTLE_BAND,
    allocation: dict[str, tuple[int, int]] | None = None,
    tune: int = TUNE_MAX,
    first: dict[str, Any] | None = None,
) -> AEDResult:
    """The extended fit of one material, with its verdict and the record of the earlier runs. With
    the record ``first`` of an extended fit that stayed inside the band, the second pass: the same
    chains at ``EXTENSION_FACTOR`` times the draws, on the next seed."""
    design = diagnosis(flipped)
    chains, draws = (allocation or ALLOCATION)[design]
    if first is not None:
        draws, seed = EXTENSION_FACTOR * draws, seed + 1
    earlier_fits = list(first["diagnostics"]["convergence_attempts"]) if first is not None else []
    t0 = time.time()
    res = fit_material(ms, draws=draws, tune=tune, chains=chains, seed=seed, **common)
    d = res.diagnostics
    converged, settled = settle_verdict(d["rhat_max"], band=band)
    d["convergence_attempts"] = [
        *earlier_fits,
        {
            "draws": draws,
            "tune": tune,
            "chains": chains,
            "seed": seed,
            "rhat_max": d["rhat_max"],
            "rhat_derived_max": d["rhat_derived_max"],
            "ess_min": d["ess_min"],
            "divergences": d["divergences"],
            "wall_s": time.time() - t0,
        },
    ]
    d.update(
        {
            "converged": converged,
            "rhat_target": RHAT_TARGET,
            "settle": {
                "design": design,
                "passes": 1 if first is None else 2,
                "band": list(band),
                "settled": settled,
                "near_threshold": not settled,
                "earlier_runs": {k: flipped[k] for k in ("archived", "regenerated")},
            },
        }
    )
    d["convergence_reasons"] = (
        [] if converged else convergence_diagnosis(res.as_dict(), RHAT_TARGET)
    )
    log.info(
        "%s (%s): %d chains x %d draws, rhat_max %.4f (derived %.4f), ess_min %.0f, "
        "divergences %d: %s, %s",
        ms.material_id,
        design,
        chains,
        draws,
        d["rhat_max"],
        d["rhat_derived_max"],
        d["ess_min"],
        d["divergences"],
        "converged" if converged else "not converged",
        "settled" if settled else "near the threshold",
    )
    return res


def extend_fits(
    sets: list[MaterialSet],
    flipped: list[dict[str, Any]],
    results_dir: Path,
    work_dir: Path,
    *,
    second_pass: bool,
    pore_volumes: dict[str, float] | None = None,
    seed: int = SETTLE_SEED,
    band: tuple[float, float] = SETTLE_BAND,
    allocation: dict[str, tuple[int, int]] | None = None,
    tune: int = TUNE_MAX,
    target_accept: float = 0.95,
    lambda_min: float = 0.05,
    parameterization: str = "log_capacity",
    cores: int = 1,
) -> list[str]:
    """Run the missing extended fits of one pass, cheapest first, each checkpointed in ``work_dir``
    under its pass's directory, and return the ids fitted. The first pass takes every flipped
    material, the second those whose first fit is done and lies inside the band."""
    results_dir, work_dir = Path(results_dir), Path(work_dir)
    pore_volumes = pore_volumes or {}
    stage1 = [
        json.loads(p.read_text()) for p in sorted((results_dir / "aed_stage1").glob("*.json"))
    ]
    by_id = {s.material_id: s for s in sets}
    done = []
    for f in sorted(flipped, key=lambda r: (r["n_points"], r["material_id"])):
        mid = f["material_id"]
        first = None
        if second_pass:
            p = work_dir / PASS_DIRS[0] / f"{mid}.json"
            if not p.exists():
                continue
            first = json.loads(p.read_text())
            if settle_verdict(first["diagnostics"]["rhat_max"], band=band)[1]:
                continue
        target = work_dir / PASS_DIRS[int(second_pass)] / f"{mid}.json"
        if target.exists():
            continue
        ms = by_id[mid]
        scales = pooled_scales(stage1, exclude_doi=ms.doi)
        log.info(
            "settling %s (pass %d) hierarchical scales a=%.3f (tau %.2f) b=%.3f (tau %.2f)",
            mid,
            1 + int(second_pass),
            scales.a_dig,
            scales.tau_a,
            scales.b_dig,
            scales.tau_b,
        )
        common = {
            "scales": scales,
            "free_scales": True,
            "pore_volume_cm3_g": pore_volumes.get(mid),
            "cores": cores,
            "parameterization": parameterization,
            "target_accept": target_accept,
            "lambda_min": lambda_min,
        }
        res = settle_material(
            ms,
            f,
            common=common,
            seed=seed,
            band=band,
            allocation=allocation,
            tune=tune,
            first=first,
        )
        _save(res, target)
        done.append(mid)
    return done


def settle_corpus(
    sets: list[MaterialSet],
    flipped: list[dict[str, Any]],
    results_dir: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    seed: int = SETTLE_SEED,
    band: tuple[float, float] = SETTLE_BAND,
    allocation: dict[str, tuple[int, int]] | None = None,
    tune: int = TUNE_MAX,
    **fit: Any,
) -> dict[str, Any]:
    """Run both passes of the extended fits (``extend_fits``) and assemble the settled corpus
    report in ``out_dir``: the archived stage-2 fits of ``results_dir/aed`` with the last extended
    fit in place of each flipped material's. Writes ``aed_report.json``, the corpus and
    distribution tables and ``settle_record.json`` only once every fit is done."""
    results_dir, out_dir, work_dir = Path(results_dir), Path(out_dir), Path(work_dir)
    for second_pass in (False, True):
        extend_fits(
            sets,
            flipped,
            results_dir,
            work_dir,
            second_pass=second_pass,
            seed=seed,
            band=band,
            allocation=allocation,
            tune=tune,
            **fit,
        )
    stage1 = [
        json.loads(p.read_text()) for p in sorted((results_dir / "aed_stage1").glob("*.json"))
    ]
    by_id = {s.material_id: s for s in sets}
    fits = {}
    records = []
    for f in sorted(flipped, key=lambda r: (r["n_points"], r["material_id"])):
        mid = f["material_id"]
        fits[mid] = [p for d in PASS_DIRS if (p := work_dir / d / f"{mid}.json").exists()][-1]
        r = json.loads(fits[mid].read_text())
        d = r["diagnostics"]
        records.append(
            {
                "material_id": mid,
                **d["settle"],
                "attempts": d["convergence_attempts"],
                "converged": d["converged"],
                "rhat_max": d["rhat_max"],
                "convergence_reasons": d["convergence_reasons"],
                "strong_fraction_q50": r["strong_fraction"]["q50"],
            }
        )
    flipped_ids = {f["material_id"] for f in flipped}
    results = []
    for p in sorted((results_dir / "aed").glob("*.json")):
        if p.stem in by_id:
            src = fits.get(p.stem, p)
            results.append(json.loads(src.read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aed").mkdir(exist_ok=True)
    for mid in sorted(flipped_ids):
        for suffix in (".json", ".npz"):
            src = fits[mid].with_suffix(suffix)
            if src.exists():
                shutil.copy2(src, out_dir / "aed" / src.name)
    report = assemble_report(results, stage1, out_dir)
    record = {
        "rule": {
            "rhat_target": RHAT_TARGET,
            "post_tuning_draws": SETTLE_DRAWS,
            "allocation": {
                k: {"chains": c, "draws": n} for k, (c, n) in (allocation or ALLOCATION).items()
            },
            "tune": tune,
            "seed": seed,
            "band": list(band),
            "second_pass": {"draws_factor": EXTENSION_FACTOR, "seed": seed + 1},
        },
        "n_second_pass": sum(r.get("passes", 1) == 2 for r in records),
        "n_materials": len(records),
        "n_converged": sum(r["converged"] for r in records),
        "n_settled": sum(r["settled"] for r in records),
        "materials": records,
    }
    (out_dir / "settle_record.json").write_text(json.dumps(record, indent=1, default=float))
    report["settle"] = {
        k: record[k] for k in ("rule", "n_materials", "n_second_pass", "n_converged", "n_settled")
    }
    (out_dir / "aed_report.json").write_text(json.dumps(report, indent=2, default=float))
    return report

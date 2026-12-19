"""Command-line interface for SiteWindow workflows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from sitewindow import __version__

app = typer.Typer(
    add_completion=False, help="SiteWindow: site-energy landscapes and deliverable-capacity limits."
)
landscape_app = typer.Typer(help="Site-energy landscape construction (C2).")
tier1_app = typer.Typer(help="Tier-1 density-functional anchors and convergence (C2, B1).")
tier2_app = typer.Typer(help="Tier-2 (GFN2-xTB) protocol studies (C2).")
schema_app = typer.Typer(help="Canonical data schema.")
corpus_app = typer.Typer(
    help="Experimental corpus inference: isosteric heats and AED inversion (C6)."
)
kinetics_app = typer.Typer(
    help="Kinetics and forward desorption model (C4; benchmarks B5, B6, B12)."
)
defects_app = typer.Typer(
    help="Defect populations under irradiation and Raman coordinates (C5; E7; B9)."
)
evaluate_app = typer.Typer(
    help="Deliverable-capacity evaluation, sensitivity and hypothesis tests (C7)."
)
app.add_typer(landscape_app, name="landscape")
app.add_typer(tier1_app, name="tier1")
app.add_typer(tier2_app, name="tier2")
app.add_typer(schema_app, name="schema")
app.add_typer(corpus_app, name="corpus")
app.add_typer(kinetics_app, name="kinetics")
app.add_typer(defects_app, name="defects")
app.add_typer(evaluate_app, name="evaluate")


def _data_root() -> Path:
    from sitewindow import paths

    return paths.data_root()


def _results() -> Path:
    from sitewindow import paths

    return paths.results()


def _registry() -> Path:
    from sitewindow import paths

    return paths.registry()


def _tier_config(tier: str, config: Path | None) -> dict:
    import yaml

    p = config or Path("configs") / "tiers" / f"{tier}.yaml"
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


def _calculator_settings(cfg: dict, calculator: str) -> dict:
    """Calculator keyword settings from the tier configuration: ``calculator_settings`` applies to
    every engine, ``calculator_settings_<name>`` to one engine."""
    out = dict(cfg.get("calculator_settings", {}) or {})
    out.update(cfg.get(f"calculator_settings_{calculator}", {}) or {})
    return out


def _is_master() -> bool:
    from sitewindow.atomistic.parallel import is_master

    return is_master()


def _configure_logging(verbose: bool) -> None:
    """Timing and settings logging on rank 0 only (manual Section 10.5)."""
    import logging

    logging.basicConfig(
        level=logging.INFO if (verbose and _is_master()) else logging.WARNING,
        format="%(asctime)s %(name)s %(message)s",
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", help="Print version and exit."),
) -> None:
    if version:
        typer.echo(f"sitewindow {__version__}")
        raise typer.Exit()
    # One core per process: the numerical libraries start no threads of their own (manual,
    # computational resources); SITEWINDOW_LIBRARY_THREADS=auto leaves them as they are.
    from sitewindow.threads import limit_library_threads

    limit_library_threads()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


@app.command("fetch-isodb")
def fetch_isodb(
    dest: Path = typer.Option(
        None, help="Clone directory (default: $SITEWINDOW_DATA/raw/isodb-library)"
    ),
    update: bool = typer.Option(
        False,
        "--update",
        help="Use the mirror's current HEAD instead of the commit pinned in sources.lock.",
    ),
) -> None:
    """Clone the NIST ISODB GitHub mirror at the pinned commit and harmonize the carbon H2 isotherms."""
    from sitewindow.experimental.isodb import (
        ISODB_GIT_URL,
        clone_mirror,
        load_carbon_h2,
        write_parquet,
    )

    dest = dest or _data_root() / "raw" / "isodb-library"
    lock_path = _data_root() / "sources.lock"
    pinned = None
    if lock_path.exists() and not update:
        pinned = json.loads(lock_path.read_text()).get("isodb_commit")
    commit = clone_mirror(dest, commit=pinned)
    res = load_carbon_h2(dest)
    out = write_parquet(res, _data_root() / "processed", commit)
    lock_path.write_text(
        json.dumps({"isodb_commit": commit, "isodb_url": ISODB_GIT_URL}, indent=2) + "\n"
    )
    typer.echo(json.dumps({"commit": commit, "output": str(out), **res.notes}, indent=2))


@app.command("reproduce")
def reproduce_command(
    tier: str = typer.Option("verify", help="Tier whose outputs are regenerated"),
    root: Path = typer.Option(
        None, help="Fresh data root of the regeneration (default: data/reproduction/<tier>)"
    ),
    config: Path = typer.Option(
        None, help="Tier configuration (default: configs/tiers/<tier>.yaml)"
    ),
    isodb: Path = typer.Option(
        Path("data/raw/isodb-library"), help="Existing ISODB clone to link (else it is cloned)"
    ),
    gpaw: str = typer.Option(
        None,
        envvar="SITEWINDOW_GPAW",
        help="Command prefix running a module under GPAW (for example 'gpaw python --module'); "
        "without it the Tier-1 stage is recorded as not regenerated",
    ),
    niceness: int = typer.Option(10, help="Niceness of every stage (0: none)"),
    workers: int = typer.Option(1, help="Stages run side by side, one thread each"),
    stages: str = typer.Option(None, help="Comma-separated stages to run (default: all)"),
    resume: bool = typer.Option(False, "--resume", help="Continue an interrupted regeneration"),
    check: Path = typer.Option(
        None, help="Reference file of an earlier regeneration that this one must match"
    ),
    write_reference: Path = typer.Option(
        None, help="Also store the reference file of this regeneration here"
    ),
    verbose: bool = typer.Option(True, "--verbose/--quiet"),
) -> None:
    """Regenerate every processed table, figure and macro of a tier from the raw sources into a
    fresh data root, label every output with the tier and write the reproducibility manifest beside
    every output set; with --check, compare the canonical hashes with an earlier regeneration and
    exit 1 on any difference (manual Section 12, acceptance criterion H5)."""
    from sitewindow.reproduce.manifest import compare
    from sitewindow.reproduce.workflow import ReproduceSettings, reproduce

    _configure_logging(verbose)
    ref = reproduce(
        ReproduceSettings(
            tier=tier,
            root=root or Path("data/reproduction") / tier,
            config=config,
            isodb=isodb,
            gpaw=gpaw,
            niceness=niceness,
            workers=workers,
            stages=tuple(x.strip() for x in stages.split(",")) if stages else None,
            resume=resume,
        )
    )
    if write_reference is not None:
        write_reference.parent.mkdir(parents=True, exist_ok=True)
        write_reference.write_text(json.dumps(ref, indent=1, default=str) + "\n")
    n = sum(len(v) for v in ref["sets"].values())
    unlabelled = [
        f"{k}/{f}" for k, v in ref["sets"].items() for f, r in v.items() if not r["labelled"]
    ]
    typer.echo(
        f"{n} files in {len(ref['sets'])} output sets, wall time {ref['wall_s']:.0f} s, processor time {ref['cpu_s']:.0f} s"
    )
    for name in unlabelled:
        typer.echo(f"not labelled: {name}")
    if check is not None:
        differences = compare(json.loads(check.read_text()), ref)
        for d in differences:
            typer.echo(d)
        typer.echo(
            "matches the reference" if not differences else f"{len(differences)} differences"
        )
        if differences:
            raise typer.Exit(code=1)
    if unlabelled:
        raise typer.Exit(code=1)


@app.command("figures")
def figures(
    manuscript: int = typer.Option(1, "--manuscript", help="1 (application) or 2 (theory)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Generate every figure, table, caption, number macro and the bibliography of a manuscript
    from the cached results (manual Sections 13 and 14)."""
    from sitewindow.figures.manuscript import build

    _configure_logging(verbose)
    m = build(manuscript)
    typer.echo(
        json.dumps(
            {
                "figures": [f["stem"] for f in m["figures"]],
                "tables": [t["stem"] for t in m["tables"]],
                "macros": m["macros"]["n_macros"],
                "flagged_macros": m["macros"]["n_flagged"],
                "bibliography": len(m["bibliography"]["included"]),
                "excluded_references": m["bibliography"]["excluded"],
            },
            indent=1,
        )
    )


@app.command("manuscript-check")
def manuscript_check(
    manuscript: int = typer.Option(1, "--manuscript"),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit with status 1 when any number is flagged preliminary (release gate)",
    ),
) -> None:
    """List every flagged (preliminary) number macro of a manuscript; with --strict, fail when any exists."""
    from sitewindow.figures.bib import unverified_citations
    from sitewindow.figures.manuscript import check, unavailable

    flagged = check(manuscript)
    for line in flagged:
        typer.echo(line)
    typer.echo(f"{len(flagged)} flagged macro(s) in manuscript {manuscript}")
    missing = unavailable(manuscript)
    for name in missing:
        typer.echo(f"macro without a value used in the text: {name}")
    unverified = unverified_citations(Path("manuscripts") / f"m{manuscript}")
    for key, files in unverified.items():
        typer.echo(f"citation of an unverified entry: {key} ({', '.join(sorted(set(files)))})")
    if missing or unverified or (strict and flagged):
        raise typer.Exit(code=1)


@app.command("theory-molecular-scale")
def theory_molecular_scale(
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/full)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Per-area isotherms of the basal surface against the corpus materials with a BET area, and the
    selection of the entropy model and the monolayer areal density (manual C1)."""
    from sitewindow.theory.molecular_scale import run_molecular_scale

    _configure_logging(verbose)
    out = out or _results()
    report = run_molecular_scale(out)
    typer.echo(json.dumps(report["selection"], indent=1, default=float))


@app.command("theory-tables")
def theory_tables(
    out: Path = typer.Option(None, help="Output directory (default: $SITEWINDOW_DATA/processed)"),
) -> None:
    """Window efficiencies, optimum and threshold energies, and bounds for the standard windows (E3)."""
    import pandas as pd

    from sitewindow.constants import EV_TO_KJ_PER_MOL
    from sitewindow.theory.deliverable import bound_wt_percent
    from sitewindow.theory.entropy import DEFAULT_MODEL_SET
    from sitewindow.theory.window import (
        BHATIA_MYERS,
        W1,
        W2,
        W3,
        heterogeneity_threshold,
        optimum_energy,
    )

    rows = []
    for w in (BHATIA_MYERS, W1, W2, W3):
        for m in DEFAULT_MODEL_SET:
            eps_star, eta = optimum_energy(w, m)
            b = bound_wt_percent(w, "molecular", m)
            eps_c = heterogeneity_threshold(-5.8 / EV_TO_KJ_PER_MOL, w, m)
            rows.append(
                {
                    "window": w.name,
                    "entropy_model": m.name,
                    "eps_star_kJ_mol": eps_star * EV_TO_KJ_PER_MOL,
                    "eta": eta,
                    "D_max_molecular_wt_percent": b["D_max_wt_percent"],
                    "eps_c_for_-5.8kJ_site_kJ_mol": None
                    if eps_c is None
                    else eps_c * EV_TO_KJ_PER_MOL,
                }
            )
    df = pd.DataFrame(rows)
    out = out or _data_root() / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "theory_window_tables.parquet", index=False)
    df.to_csv(out / "theory_window_tables.csv", index=False)
    typer.echo(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


@app.command("knockon")
def knockon(
    energies_keV: str = typer.Option("80,85,90,95,100,105,110,120"),
    E_d_eV: float = 22.0,
    theta_D_K: float = 1287.0,
    T_K: float = 300.0,
) -> None:
    """Knock-on cross sections (static and Debye-smeared) for graphene (C5, benchmark B9)."""
    from sitewindow.defects.knockon import (
        debye_mean_square_velocity,
        mckinley_feshbach_barn,
        thermally_smeared_cross_section_barn,
    )

    v2 = debye_mean_square_velocity(theta_D_K, T_K)
    for E in [float(x) for x in energies_keV.split(",")]:
        typer.echo(
            f"{E:7.1f} keV  static {float(mckinley_feshbach_barn(E, E_d_eV)):.4e} barn  "
            f"smeared {thermally_smeared_cross_section_barn(E, E_d_eV, v2):.4e} barn"
        )


@app.command("validate")
def validate(
    tier: str = typer.Option("verify", help="verify or full"),
    out: Path = typer.Option(None),
    markdown: Path = typer.Option(None, help="Also write the human-readable summary (Markdown)"),
) -> None:
    """Run the benchmark runners available at the requested tier and write validation_report.json."""
    from sitewindow.validation.report import render_markdown
    from sitewindow.validation.runners import run_all

    report = run_all(tier=tier)
    out = out or _data_root() / "processed" / tier
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_report.json").write_text(json.dumps(report, indent=2, default=float))
    if markdown is not None:
        ids = {r["id"].split("-")[0] for r in report["benchmarks"]}
        missing = [f"B{k}" for k in range(1, 13) if f"B{k}" not in ids]
        note = (
            "Benchmarks "
            + ", ".join(missing)
            + " require components not yet executed and are not listed."
            if missing
            else None
        )
        markdown.write_text(render_markdown(report, note))
    for r in report["benchmarks"]:
        status = "PASS" if r["passed"] else ("FAIL" if r["passed"] is False else "REPORTED")
        typer.echo(f"{r['id']:5s} {status:8s} {r['summary']}")


@app.command("verify-atomistic")
def verify_atomistic(cache: Path = typer.Option(None), supercell: int = 4) -> None:
    """Verification-tier GFN2-xTB calculations: basal monomer and vacancy dangling-bond H (C2, tier T2)."""
    from sitewindow.atomistic.calculators.tblite_adapter import TBLiteCalculator
    from sitewindow.atomistic.structures.builders import (
        add_hydrogen_top,
        central_atom_index,
        graphene_supercell,
        monovacancy,
    )
    from sitewindow.atomistic.workflows.adsorption import (
        binding_energies,
        reference_energies,
        relax,
    )

    cache = cache or _data_root() / "raw" / "cache_verify_tblite"
    calc = TBLiteCalculator()
    refs = reference_energies(calc, cache)
    g, rg = relax(graphene_supercell(supercell), calc, cache)
    ci = central_atom_index(g)
    gh, rgh = relax(add_hydrogen_top(g, ci), calc, cache)
    be = binding_energies(rg.energy_eV, rgh.energy_eV, refs)
    v, _ = monovacancy(supercell)
    v, rv = relax(v, calc, cache)
    rp = v.info["removed_position"]
    db = int(np.argmin(np.linalg.norm(v.positions - rp, axis=1)))
    vh = add_hydrogen_top(v, db)
    vh.positions[-1] = v.positions[db] + 1.1 * (rp - v.positions[db]) / np.linalg.norm(
        rp - v.positions[db]
    )
    vh, rvh = relax(vh, calc, cache)
    bev = binding_energies(rv.energy_eV, rvh.energy_eV, refs)
    result = {
        "tier": "T2",
        "engine": "GFN2-xTB (tblite)",
        "supercell": supercell,
        "basal_monomer": be,
        "monovacancy_formation_eV_approx": rv.energy_eV - rg.energy_eV * (len(v) / len(g)),
        "vacancy_dangling_bond_H": bev,
        "settings_hash": rg.settings_hash,
        "converged": all(r.converged for r in (rg, rgh, rv, rvh)),
    }
    out = _data_root() / "processed" / "verify"
    out.mkdir(parents=True, exist_ok=True)
    (out / "atomistic_verify_T2.json").write_text(json.dumps(result, indent=2))
    typer.echo(json.dumps(result, indent=2))


@landscape_app.command("build")
def landscape_build(
    tier: str = typer.Option("verify", help="verify or full (configs/tiers/<tier>.yaml)"),
    calculator: str = typer.Option("tblite", help="tblite, gpaw, mace or a registered plugin"),
    classes: str = typer.Option(None, help="Comma-separated site classes (default: tier config)"),
    config: Path = typer.Option(None, help="Tier configuration file"),
    cache: Path = typer.Option(
        None, help="Cache directory (default: $SITEWINDOW_DATA/raw/cache_<tier>_<calculator>)"
    ),
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/<tier>)"
    ),
    fmax: float = typer.Option(None, help="Force tolerance (eV/A); default from the tier config"),
    spin_search: bool = typer.Option(False, help="Also relax in the next higher spin multiplicity"),
    energy: str = typer.Option(
        None,
        help="F (reported energy) or E0 (zero-temperature extrapolation, tblite only); default "
        "from the tier config key energy_<calculator>, else F",
    ),
    restarts: Path = typer.Option(
        None,
        help="Configurations table of an earlier landscape run whose relaxed structures are "
        "relaxed as second starting points; the lower minimum enters the table",
    ),
    restart_keys: str = typer.Option(
        None, help="Comma-separated configuration keys the restart applies to (default: all)"
    ),
    cnt_length: int = typer.Option(
        None,
        help="Tube length in unit cells for every tube class, overriding the tier configuration "
        "(the anchor-cell table pairs each tube anchor with the Tier-2 value of its own cell)",
    ),
    cnt_diameters: str = typer.Option(
        None,
        help="Comma-separated tube diameters (nm) of the armchair and zigzag tube classes, "
        "overriding the tier configuration (the anchor-counterpart table holds the 0.68 nm (5,5) "
        "tube of the Tier-1 anchors, which the full-tier diameter series lacks)",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Relax every catalogue configuration of the tier and write landscape_raw_<tier>.parquet (E1)."""
    from sitewindow.atomistic.calculators import make_calculator
    from sitewindow.atomistic.workflows.landscape import LandscapeSpec, build_landscape
    from sitewindow.landscape import catalogue

    _configure_logging(verbose)
    cfg = _tier_config(tier, config).get("atomistic", {})
    cls_list = [c.strip() for c in classes.split(",")] if classes else list(cfg.get("classes", []))
    cls_list = cls_list or None
    recipes: dict[str, dict] = {}
    if "supercell" in cfg:
        for name, d in catalogue().items():
            if "supercell" in d.recipe(tier if tier in d.recipes else "full"):
                recipes.setdefault(name, {})["supercell"] = int(cfg["supercell"])
    cnt_cfg = dict(cfg.get("cnt", {}))
    if "cnt_diameters_nm" in cfg:
        cnt_cfg.setdefault("diameters_nm", list(cfg["cnt_diameters_nm"]))
    if cnt_cfg:
        for name in ("cnt_armchair", "cnt_zigzag"):
            recipes.setdefault(name, {}).update(
                {k: v for k, v in cnt_cfg.items() if k in ("diameters_nm", "length")}
            )
        lengths = {
            "cnt_armchair": cnt_cfg.get("length_armchair"),
            "cnt_zigzag": cnt_cfg.get("length_zigzag"),
            "mixed_vacancy_cnt": cnt_cfg.get("length_armchair", cnt_cfg.get("length")),
            "mixed_sw_cnt": cnt_cfg.get("length_armchair", cnt_cfg.get("length")),
        }
        for name, length in lengths.items():
            if length is not None:
                recipes.setdefault(name, {})["length"] = int(length)
    if cnt_length is not None:
        for name in ("cnt_armchair", "cnt_zigzag", "mixed_vacancy_cnt", "mixed_sw_cnt"):
            recipes.setdefault(name, {})["length"] = int(cnt_length)
    if cnt_diameters is not None:
        diameters = [float(d) for d in cnt_diameters.split(",") if d.strip()]
        if not diameters:
            raise typer.BadParameter("--cnt-diameters needs at least one diameter")
        for name in ("cnt_armchair", "cnt_zigzag"):
            recipes.setdefault(name, {})["diameters_nm"] = diameters
    spec = LandscapeSpec(
        tier=tier,
        classes=cls_list,
        recipes=recipes,
        fmax=float(fmax if fmax is not None else cfg.get("fmax_eV_A", 0.05)),
        spin_states=(0, 2) if spin_search else (0,),
        energy=str(energy or cfg.get(f"energy_{calculator}", "F")),
        restarts=restarts,
        restart_keys=None
        if restart_keys is None
        else tuple(k.strip() for k in restart_keys.split(",") if k.strip()),
    )
    calc = make_calculator(calculator, **_calculator_settings(cfg, calculator))
    cache = cache or _data_root() / "raw" / f"cache_{tier}_{calculator}"
    out = out or _data_root() / "processed" / tier
    result = build_landscape(spec, calc, cache, out)
    m = result.get("manifest", {})
    typer.echo(
        json.dumps(
            {
                k: m.get(k)
                for k in ("tier", "energy", "n_records", "n_configurations", "n_excluded", "wall_s")
            },
            indent=2,
        )
    )


@landscape_app.command("calibrate")
def landscape_calibrate(
    tier: str = typer.Option("full", help="Landscape tier whose tables are calibrated"),
    processed: Path = typer.Option(
        None, help="Directory of the landscape tables (default: $SITEWINDOW_DATA/processed/<tier>)"
    ),
    anchors: Path = typer.Option(
        None,
        help="Tier-1 anchor table (default: $SITEWINDOW_DATA/processed/tier1/anchors_tier1.parquet)",
    ),
    registry: Path = typer.Option(
        None,
        help="Published-value registry (default: $SITEWINDOW_DATA/registry/published_values.yaml)",
    ),
    out: Path = typer.Option(None, help="Output directory (default: the processed directory)"),
    meta: bool = typer.Option(
        True, help="Fit the hierarchical meta-analysis of the published values (PyMC)"
    ),
    meta_draws: int = typer.Option(1000, help="Posterior draws per chain of the meta-analysis"),
    meta_chains: int = typer.Option(4, help="Chains of the meta-analysis"),
    recovery: int = typer.Option(
        100, help="Replicates of the synthetic recovery test of the calibration (0 to skip)"
    ),
    kernel: str = typer.Option("matern52", help="Discrepancy kernel: matern52 or matern32"),
    sigma_t2: float = typer.Option(
        None, help="Tier-2 numerical uncertainty (eV); default from the calibration module"
    ),
    seed: int = typer.Option(0),
    cores: int = typer.Option(
        None, help="Cores for the meta-analysis sampler (default: one per chain)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Assemble landscape_calibrated.parquet from the anchors that exist and report the
    calibration status of every class (C3); rerun as anchors land."""
    from sitewindow.landscape.assemble import assemble_calibrated

    _configure_logging(verbose)
    processed = processed or _data_root() / "processed" / tier
    anchors = anchors or _data_root() / "processed" / "tier1" / "anchors_tier1.parquet"
    registry = registry or _registry() / "published_values.yaml"
    result = assemble_calibrated(
        processed,
        tier=tier,
        anchors_path=anchors,
        registry_path=registry,
        out_dir=out,
        meta=meta,
        meta_draws=meta_draws,
        meta_chains=meta_chains,
        recovery_replicates=recovery,
        kernel=kernel,
        sigma_t2=sigma_t2,
        seed=seed,
        meta_cores=cores,
    )
    status = result["status"]
    typer.echo(status.to_string(index=False))
    rep = result["report"]
    offset = rep["tier0_offset"]
    typer.echo(
        f"Tier-0 offset {offset['offset_eV']:+.3f} eV (carried sigma {offset['sigma_carried_eV']:.3f} eV, "
        f"{offset['n_pairs']} pair(s)); LOO coverage "
        f"{rep['T2']['loo'].get('coverage', float('nan')):.2f} over {rep['T2']['loo'].get('n', 0)} anchors; "
        f"records {len(result['table'])}"
    )


@landscape_app.command("sensitivity")
def landscape_sensitivity(
    tier: str = typer.Option("full", help="Landscape tier whose calibration is studied"),
    processed: Path = typer.Option(None, help="Directory of the landscape tables"),
    anchors: Path = typer.Option(None, help="Tier-1 anchor table"),
    registry: Path = typer.Option(None, help="Published-value registry"),
    out: Path = typer.Option(
        None, help="Output JSON (default: <processed>/calibration_sensitivity.json)"
    ),
    prior: bool = typer.Option(True, help="Prior-scale study of the meta-analysis (PyMC)"),
    kernel: bool = typer.Option(
        True, help="Kernel study of the calibration (Matérn-3/2 against 5/2)"
    ),
    draws: int = typer.Option(1000),
    tune: int = typer.Option(1000),
    chains: int = typer.Option(4),
    cores: int = typer.Option(None, help="Parallel chains of the meta-analysis (default: PyMC's)"),
    seed: int = typer.Option(0),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Prior and kernel sensitivity studies of the C3 meta-analysis and calibration."""
    from sitewindow.landscape.sensitivity import run_sensitivity

    _configure_logging(verbose)
    processed = processed or _data_root() / "processed" / tier
    anchors = anchors or _data_root() / "processed" / "tier1" / "anchors_tier1.parquet"
    registry = registry or _registry() / "published_values.yaml"
    out = out or processed / "calibration_sensitivity.json"
    rep = run_sensitivity(
        processed,
        anchors,
        registry,
        out,
        tier=tier,
        prior=prior,
        kernel=kernel,
        draws=draws,
        tune=tune,
        chains=chains,
        seed=seed,
        cores=cores,
    )
    if "kernel" in rep:
        for t, v in rep["kernel"].get("tiers", {}).items():
            if "max_class_offset_shift_eV" in v:
                typer.echo(
                    f"{t}: kernel change shifts class offsets by at most {v['max_class_offset_shift_eV']:.3f} eV, "
                    f"predictive sd ratio {v['predictive_sd_ratio_mean']:.3f}, LOO coverage {v['loo_coverage']}"
                )
    if "prior" in rep:
        typer.echo(
            f"prior scales {rep['prior']['scales']}: largest site-mean shift {rep['prior']['max_site_shift_eV']:.3f} eV "
            f"({rep['prior']['max_site_shift_over_sd']:.2f} posterior sd)"
        )
    typer.echo(f"written {out}")


@landscape_app.command("barriers")
def landscape_barriers(
    tier: str = typer.Option("verify", help="verify or full (configs/tiers/<tier>.yaml)"),
    calculator: str = typer.Option("tblite", help="tblite, gpaw, mace or a registered plugin"),
    pathways: str = typer.Option(
        None, help="Comma-separated pathway names or keys (default: all designated pathways)"
    ),
    method: str = typer.Option(
        "constrained_scan", help="Comma-separated: constrained_scan, ci_neb, saddle_search"
    ),
    saddle_seeds: str = typer.Option(
        None,
        help="Comma-separated profile files whose transition structures of the same pathway "
        "start the saddle search (transplanted when the configuration differs)",
    ),
    config: Path = typer.Option(None, help="Tier configuration file"),
    cache: Path = typer.Option(None, help="Cache directory (default: landscape cache of the tier)"),
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/<tier>)"
    ),
    fmax: float = typer.Option(None, help="Force tolerance (eV/A); default from the tier config"),
    neb_images: int = typer.Option(None, help="Number of NEB images (default: tier config, 7)"),
    seed_profiles: Path = typer.Option(
        None,
        help="Profile file of another run whose transition structures seed the bands of "
        "--seed-pathways (default: every pathway it holds)",
    ),
    seed_pathways: str = typer.Option(None, help="Comma-separated pathway names or keys to seed"),
    seed_label: str = typer.Option("seeded", help="Label of the seeded band trajectories"),
    tube_saturation: str = typer.Option(
        None,
        help="Comma-separated <class>:<diameter in nm> tubes whose saturated-regime pathways are "
        "computed (for example cnt_armchair:0.54); only these pathways run",
    ),
    recomb_coordinate: str = typer.Option(
        "pair",
        "--recomb-coordinate",
        help="Coordinate of the recombination scan: pair (the H-H distance of the designated pair, "
        "manual C2) or bond (the C-H distance of the first hydrogen, the first construction, kept "
        "for reproduction)",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Sticking and recombination barriers along the designated pathways (C2; benchmark B2)."""
    from sitewindow.atomistic.calculators import make_calculator
    from sitewindow.atomistic.workflows.barriers import BarrierSpec, build_barriers
    from sitewindow.landscape import catalogue

    _configure_logging(verbose)
    cfg = _tier_config(tier, config).get("atomistic", {})
    recipes: dict[str, dict] = {}
    if "supercell" in cfg:
        for name, d in catalogue().items():
            if "supercell" in d.recipe(tier if tier in d.recipes else "full"):
                recipes.setdefault(name, {})["supercell"] = int(cfg["supercell"])
    cnt_cfg = dict(cfg.get("cnt", {}))
    if "cnt_diameters_nm" in cfg:
        cnt_cfg.setdefault("diameters_nm", list(cfg["cnt_diameters_nm"]))
    if cnt_cfg:
        recipes.setdefault("cnt_armchair", {}).update(
            {k: v for k, v in cnt_cfg.items() if k in ("diameters_nm", "length")}
        )
        if cnt_cfg.get("length_armchair") is not None:
            recipes["cnt_armchair"]["length"] = int(cnt_cfg["length_armchair"])
    stick_cfg = dict((cfg.get("barriers", {}) or {}).get("stick", {}) or {})
    stick_recipes: dict[str, dict] = {}
    if "supercell" in stick_cfg:
        stick_recipes["basal"] = {"supercell": int(stick_cfg["supercell"])}
    spec = BarrierSpec(
        tier=tier,
        pathways=[x.strip() for x in pathways.split(",")] if pathways else None,
        recipes=recipes,
        methods=tuple(m.strip() for m in method.split(",")),
        fmax=float(fmax if fmax is not None else cfg.get("fmax_eV_A", 0.05)),
        stick_recipes=stick_recipes,
        stick_calculator_settings=_calculator_settings(stick_cfg, calculator),
        neb_images=int(
            neb_images
            if neb_images is not None
            else (cfg.get("tier3", {}) or {}).get("neb_images", 7)
        ),
        seed_profiles=seed_profiles,
        seed_pathways=(
            tuple(x.strip() for x in seed_pathways.split(",")) if seed_pathways else None
        ),
        seed_label=seed_label,
        saddle_seed_profiles=tuple(
            Path(x.strip()) for x in (saddle_seeds or "").split(",") if x.strip()
        ),
        graphane_supercell=int((cfg.get("barriers") or {}).get("graphane_supercell", 6)),
        tube_saturation=tuple(
            (t.split(":")[0].strip(), float(t.split(":")[1]))
            for t in (tube_saturation or "").split(",")
            if t.strip()
        ),
        recomb_coordinate=recomb_coordinate,
    )
    barrier_cfg = {
        **cfg,
        **{
            k: v
            for k, v in (cfg.get("barriers") or {}).items()
            if k not in ("stick", "graphane_supercell")
        },
    }
    calc = make_calculator(calculator, **_calculator_settings(barrier_cfg, calculator))
    cache = cache or _data_root() / "raw" / f"cache_{tier}_{calculator}"
    out = out or _data_root() / "processed" / tier
    result = build_barriers(spec, calc, cache, out)
    if not _is_master():
        return
    rows = []
    for prof in result["profiles"]:
        for m, r in prof["methods"].items():
            rows.append(
                {
                    "pathway": prof["pathway"],
                    "method": m,
                    "barrier_eV": None if r["barrier_eV"] is None else round(r["barrier_eV"], 3),
                    "reference": prof["reference_state"],
                    "saddle_located": r.get("saddle_located", False),
                }
            )
    if rows:
        import pandas as pd

        typer.echo(pd.DataFrame(rows).to_string(index=False))
    m = result["manifest"]
    typer.echo(
        json.dumps({k: m.get(k) for k in ("tier", "n_records", "n_excluded", "wall_s")}, indent=2)
    )


@landscape_app.command("physisorption")
def landscape_physisorption(
    tier: str = typer.Option("verify", help="verify or full"),
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/<tier>)"
    ),
    supercell: int = typer.Option(4),
) -> None:
    """Pair-potential H2 site energies for the physisorption set with Feynman-Hibbs corrections (E5)."""
    from sitewindow.atomistic.workflows.physisorption import PhysisorptionSpec, build_physisorption

    out = out or _data_root() / "processed" / tier
    res = build_physisorption(PhysisorptionSpec(tier=tier, supercell=supercell), out)
    t = res["table"]
    classical = t[t["T_K"].isna()].pivot(
        index=["geometry", "site_id"], columns="potential", values="E_kJ_mol"
    )
    typer.echo(classical.round(2).to_string())
    typer.echo(
        json.dumps({k: res["manifest"][k] for k in ("tier", "n_records", "wall_s")}, indent=2)
    )


@tier1_app.command("anchor")
def tier1_anchor(
    supercell: int = typer.Option(5),
    ecut: float = typer.Option(500.0, help="Plane-wave cutoff (eV)"),
    kmesh: str = typer.Option(
        None, help="Explicit k-mesh 'k1,k2,k3' (default: scaled from 4x4x1 on 5x5)"
    ),
    vacuum: float = typer.Option(15.0),
    fmax: float = typer.Option(0.02),
    no_prerelax: bool = typer.Option(False, help="Skip the Tier-2 pre-relaxation"),
    cache: Path = typer.Option(None),
    out: Path = typer.Option(None),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Tier-1 basal-monomer anchor with GPAW (PBE-D3(BJ)); compares the PBE value with B1."""
    from sitewindow.atomistic.workflows.tier1 import Tier1Settings, anchor_basal_monomer

    _configure_logging(verbose)
    km = tuple(int(x) for x in kmesh.split(",")) if kmesh else None
    settings = Tier1Settings(
        supercell=supercell,
        vacuum_A=vacuum,
        ecut_eV=ecut,
        kmesh=km,
        fmax_eV_A=fmax,
        prerelax_tier2=not no_prerelax,
    )
    cache = cache or _data_root() / "raw" / "cache_tier1_gpaw"
    out = out or _data_root() / "processed" / "tier1"
    res = anchor_basal_monomer(settings, cache, out, log_dir=cache / "logs")
    if not _is_master():
        return
    typer.echo(
        json.dumps(
            {
                "binding_eV": res["binding_eV"],
                "benchmark_B1": res["benchmark_B1"],
                "wall_s": res["wall_s"],
            },
            indent=2,
        )
    )


@tier1_app.command("anchors")
def tier1_anchors(
    registry: Path = typer.Option(
        None, help="Anchor registry (default: $SITEWINDOW_DATA/registry/tier1_anchors.yaml)"
    ),
    rounds: str = typer.Option(None, help="Comma-separated rounds to run (default: all)"),
    keys: str = typer.Option(None, help="Comma-separated anchor keys to run (default: all)"),
    ecut: float = typer.Option(500.0, help="Plane-wave cutoff (eV)"),
    vacuum: float = typer.Option(15.0),
    fmax: float = typer.Option(0.02),
    relax_steps: int = typer.Option(200),
    kmesh: str = typer.Option(
        None, help="Explicit k-mesh 'k1,k2,k3' (default: scaled from 4x4x1 on 5x5)"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the ordered plan and exit"),
    retry_failed: bool = typer.Option(
        False, "--retry-failed", help="Run anchors recorded as failed again"
    ),
    zero_point: bool = typer.Option(
        True,
        "--zero-point/--no-zero-point",
        help="C-H stretch zero-point corrections of the completed anchors (registered C2 "
        "assumption), first for those that lack them and after every anchor",
    ),
    zero_point_only: bool = typer.Option(
        False,
        "--zero-point-only",
        help="Only the C-H stretch zero-point corrections of the completed anchors, then stop",
    ),
    cache: Path = typer.Option(None),
    out: Path = typer.Option(None),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Tier-1 anchor set (PBE-D3(BJ) at the converged protocol) over the registry, checkpointed
    per structure and per anchor; rebuilds anchors_tier1.parquet after every anchor (C2, C3),
    and the C-H stretch zero-point corrections of the anchors (tier1/zpe_anchors.json)."""
    from sitewindow.atomistic.workflows.tier1 import Tier1Settings, run_anchor_set

    _configure_logging(verbose)
    km = tuple(int(x) for x in kmesh.split(",")) if kmesh else None
    settings = Tier1Settings(
        vacuum_A=vacuum, ecut_eV=ecut, fmax_eV_A=fmax, relax_steps=relax_steps, kmesh=km
    )
    registry = registry or _registry() / "tier1_anchors.yaml"
    cache = cache or _data_root() / "raw" / "cache_tier1_gpaw"
    out = out or _data_root() / "processed" / "tier1"
    res = run_anchor_set(
        settings,
        cache,
        out,
        registry_path=registry,
        rounds=[int(r) for r in rounds.split(",")] if rounds else None,
        keys=[k.strip() for k in keys.split(",")] if keys else None,
        log_dir=cache / "logs",
        dry_run=dry_run,
        retry_failed=retry_failed,
        zero_point=zero_point,
        zero_point_only=zero_point_only,
    )
    if not _is_master():
        return
    import pandas as pd

    plan = pd.DataFrame(res["plan"])
    typer.echo(plan.drop(columns=["record"]).to_string(index=False))
    if "manifest" in res:
        m = res["manifest"]
        typer.echo(
            json.dumps(
                {k: m.get(k) for k in ("n_anchors", "n_records", "classes", "wall_s_total")},
                indent=2,
            )
        )


@tier1_app.command("barriers")
def tier1_barriers(
    registry: Path = typer.Option(
        None,
        help="Anchor registry holding the barrier_anchors section (default: tier1_anchors.yaml)",
    ),
    pathways: str = typer.Option(
        None, help="Comma-separated pathway names (default: the registry's)"
    ),
    ecut: float = typer.Option(
        500.0, help="Plane-wave cutoff of the refinement single points (eV)"
    ),
    vacuum: float = typer.Option(15.0),
    fmax: float = typer.Option(0.02, help="Force tolerance of the constrained relaxations (eV/A)"),
    grid_step: float = typer.Option(0.1, help="Scan step along the scan coordinate (A)"),
    method: str = typer.Option(
        "constrained_scan",
        help="Comma-separated: constrained_scan, saddle_search (the saddle search records the "
        "zero-point energies of the hydrogen block and the deuterium shift)",
    ),
    saddle_seeds: str = typer.Option(
        None,
        help="Comma-separated profile files whose transition structures of the same pathway "
        "start the saddle search (transplanted when the configuration differs)",
    ),
    cache: Path = typer.Option(None, help="Cache directory (default: the Tier-1 anchor cache)"),
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/tier1)"
    ),
    tube_diameters: str = typer.Option(
        None,
        help="Comma-separated tube diameters (nm) of the tube pathways of this run (default: the "
        "registry's tube_diameters_nm)",
    ),
    recomb_coordinate: str = typer.Option(
        "pair",
        "--recomb-coordinate",
        help="Coordinate of the recombination scan: pair (the H-H distance of the designated pair, "
        "manual C2) or bond (the first construction)",
    ),
    dry_run: bool = typer.Option(False, help="List the pathways and exit"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Tier-1 barrier anchors (manual C2 and C3; benchmark B2): constrained scans (the C-H
    distance for sticking, the H-H distance of the pair for recombination) in the LCAO basis with
    plane-wave single points on the stationary structures, for the pathways listed under
    barrier_anchors in the anchor registry."""
    import yaml

    from sitewindow.atomistic.workflows.barriers import (
        SADDLE,
        BarrierSpec,
        build_barriers,
    )
    from sitewindow.atomistic.workflows.barriers import pathways as list_pathways
    from sitewindow.atomistic.workflows.tier1 import Tier1Settings, _require_gpaw

    _configure_logging(verbose)
    registry = registry or _registry() / "tier1_anchors.yaml"
    reg = yaml.safe_load(Path(registry).read_text()) or {}
    section = reg.get("barrier_anchors") or {}
    names = (
        [p.strip() for p in pathways.split(",")] if pathways else list(section.get("pathways", []))
    )
    recipes = {k: dict(v) for k, v in (section.get("recipes") or {}).items()}
    stick_recipes = {k: dict(v) for k, v in (section.get("stick_recipes") or {}).items()}
    diameters = (
        tuple(float(d) for d in tube_diameters.split(",") if d.strip())
        if tube_diameters
        else tuple(float(d) for d in section.get("tube_diameters_nm", [0.68]))
    )
    settings = Tier1Settings(vacuum_A=vacuum, ecut_eV=ecut, fmax_eV_A=fmax)
    spec = BarrierSpec(
        tier="full",
        pathways=names or None,
        recipes=recipes,
        methods=tuple(m.strip() for m in method.split(",") if m.strip()),
        fmax=fmax,
        steps=settings.relax_steps,
        saddle_seed_profiles=tuple(
            Path(x.strip()) for x in (saddle_seeds or "").split(",") if x.strip()
        ),
        saddle_zpe=SADDLE in method,
        grid_step_A=grid_step,
        stick_recipes=stick_recipes,
        tube_diameters_nm=diameters,
        graphane_supercell=int(section.get("graphane_supercell", 6)),
        order=tuple(names) if section.get("order_as_listed", False) else None,
        recomb_coordinate=recomb_coordinate,
    )
    if dry_run:
        for pw in list_pathways(spec):
            typer.echo(
                f"{pw.key}  kind={pw.kind}  atoms={len(pw.config.substrate) + pw.config.n_H}"
            )
        return
    _require_gpaw()
    cache = cache or _data_root() / "raw" / "cache_tier1_gpaw"
    out = out or _data_root() / "processed" / "tier1"
    spec.refine_calculator = settings.pw()
    result = build_barriers(spec, settings.lcao(), cache, out)
    if not _is_master():
        return
    frame = result["records"]
    typer.echo(
        frame[["identifier", "tier", "engine", "value_eV", "converged"]].to_string(index=False)
    )


@tier1_app.command("zpe")
def tier1_zpe(
    profiles: str = typer.Option(
        None,
        help="Barrier profile file(s), comma-separated for the saddle search (default: "
        "saddles/tier1*/barrier_profiles_*.json, or tier1/barrier_profiles_full.json for the "
        "scans)",
    ),
    pathways: str = typer.Option(None, help="Comma-separated pathway names (default: all)"),
    vacuum: float = typer.Option(15.0),
    ecut: float = typer.Option(500.0),
    delta: float = typer.Option(0.01, help="Finite-difference displacement (A)"),
    method: str = typer.Option(
        "saddle_search",
        help="saddle_search: collect the hydrogen blocks the saddle search recorded at the "
        "verified saddles (no calculation); constrained_scan: Hessians at the scan maxima",
    ),
    cache: Path = typer.Option(None, help="Cache directory (default: the Tier-1 anchor cache)"),
    out: Path = typer.Option(None, help="Output JSON (default: tier1/zpe_corrections.json)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Zero-point corrections of the Tier-1 barrier pathways for H and D (manual C2, C4):
    finite-difference hydrogen Hessians with the Tier-1 LCAO calculator at the initial state and
    at the verified saddle (recorded by the saddle search), or at the scan maximum."""
    from sitewindow.atomistic.workflows.tier1 import Tier1Settings, _require_gpaw
    from sitewindow.atomistic.workflows.zpe import (
        barrier_zpe_corrections,
        saddle_zpe_corrections,
    )

    _configure_logging(verbose)
    out = out or _data_root() / "processed" / "tier1" / "zpe_corrections.json"
    if method == "saddle_search":
        root = _data_root() / "processed" / "saddles"
        files = (
            [Path(x.strip()) for x in profiles.split(",") if x.strip()]
            if profiles
            else sorted(root.glob("tier1*/barrier_profiles_*.json"))
        )
        if not files or not all(f.exists() for f in files):
            raise typer.BadParameter(f"saddle profiles {files} not found (run the saddle search)")
        doc0 = saddle_zpe_corrections(files, out)
        if _is_master():
            for key, r in doc0["pathways"].items():
                typer.echo(
                    f"{key}: correction H {r['H']['zpe_barrier_correction_eV']:+.3f} eV, "
                    f"D {r['D']['zpe_barrier_correction_eV']:+.3f} eV, "
                    f"shift D-H {r['delta_barrier_D_minus_H_eV']:+.3f} eV"
                )
            typer.echo(json.dumps(doc0["classes"], indent=2))
        return
    scan_profiles = (
        Path(profiles)
        if profiles
        else _data_root() / "processed" / "tier1" / "barrier_profiles_full.json"
    )
    if not scan_profiles.exists():
        raise typer.BadParameter(f"{scan_profiles} not found (run tier1 barriers first)")
    _require_gpaw()
    cache = cache or _data_root() / "raw" / "cache_tier1_gpaw"
    settings = Tier1Settings(vacuum_A=vacuum, ecut_eV=ecut)
    doc = barrier_zpe_corrections(
        scan_profiles,
        settings.lcao(),
        cache,
        out,
        pathways=[p.strip() for p in pathways.split(",")] if pathways else None,
    )
    if not _is_master():
        return
    for key, r in doc["pathways"].items():
        typer.echo(
            f"{key}: stretch {r['H']['stretch_initial_cm1']:.0f} cm^-1, shift D-H {r['delta_barrier_D_minus_H_eV']:+.3f} eV"
        )
    typer.echo(json.dumps(doc["classes"], indent=2))


@tier1_app.command("converge")
def tier1_converge(
    supercell: int = typer.Option(5),
    ecut: float = typer.Option(500.0),
    vacuum: float = typer.Option(15.0),
    variants: str = typer.Option(
        None, help="Comma-separated subset of base,cell_plus_one,kmesh_dense,cutoff_600,vacuum_20"
    ),
    cache: Path = typer.Option(None),
    out: Path = typer.Option(None),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Convergence of the Tier-1 basal-monomer binding energy (acceptance criterion B1)."""
    from sitewindow.atomistic.workflows.tier1 import Tier1Settings, convergence_series

    _configure_logging(verbose)
    base = Tier1Settings(supercell=supercell, vacuum_A=vacuum, ecut_eV=ecut)
    cache = cache or _data_root() / "raw" / "cache_tier1_gpaw"
    out = out or _data_root() / "processed" / "tier1"
    res = convergence_series(
        base, cache, out, variants.split(",") if variants else None, log_dir=cache / "logs"
    )
    if not _is_master():
        return
    typer.echo(
        json.dumps(
            {
                k: {kk: v[kk] for kk in ("E_bind_H_atom_PBE", "delta_vs_base_PBE_eV")}
                for k, v in res["variants"].items()
            },
            indent=2,
        )
    )


@tier2_app.command("smearing")
def tier2_smearing(
    cells: str = typer.Option("9,10,12", help="Comma-separated graphene cell sizes"),
    temperatures: str = typer.Option("1500,3000,6000", help="Electronic temperatures (K)"),
    classes: str = typer.Option("basal,monovacancy,epoxide"),
    cache: Path = typer.Option(None),
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/tier2)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Free energy, internal energy and zero-temperature extrapolation of Tier-2 binding energies
    under Fermi smearing: far hydrogen, basal monomer, monovacancy and epoxide (C2, Tier 2)."""
    from sitewindow.atomistic.workflows.smearing import SmearingSpec, build_smearing_study

    _configure_logging(verbose)
    spec = SmearingSpec(
        cells=tuple(int(x) for x in cells.split(",")),
        temperatures_K=tuple(float(x) for x in temperatures.split(",")),
        classes=tuple(c.strip() for c in classes.split(",")),
    )
    cache = cache or _data_root() / "raw" / "cache_tier2_smearing"
    out = out or _data_root() / "processed" / "tier2"
    res = build_smearing_study(spec, cache, out)
    if not _is_master():
        return
    import pandas as pd

    far = pd.DataFrame(res["far_hydrogen"])
    typer.echo(
        far[["cell", "T_K", "offset_F_eV", "offset_E_internal_eV", "offset_E0_eV"]]
        .round(3)
        .to_string(index=False)
    )
    b = pd.DataFrame(res["binding"])
    cols = [
        "site_class",
        "cell",
        "T_K",
        "E_bind_H_atom_F",
        "E_bind_H_atom_E_internal",
        "E_bind_H_atom_E0",
        "delta_TS_eV",
    ]
    typer.echo(b[cols].round(3).to_string(index=False))


def _corpus_sets(processed: Path, metadata: Path):
    from sitewindow.experimental.corpus import apply_metadata, load_corpus, material_sets
    from sitewindow.experimental.metadata import load_metadata, simulated_ids

    table = load_corpus(processed / "isodb_carbon_h2.parquet")
    sets, excluded = material_sets(table)
    meta = load_metadata(metadata)
    sets, excluded = apply_metadata(sets, excluded, simulated_ids(meta))
    return sets, excluded, meta


@corpus_app.command("isosteric")
def corpus_isosteric(
    processed: Path = typer.Option(None, help="Directory holding isodb_carbon_h2.parquet"),
    metadata: Path = typer.Option(None, help="Material metadata registry"),
    out: Path = typer.Option(None, help="Output directory (default: <processed>/full)"),
    grid: int = typer.Option(25, help="Loadings of the common grid"),
    boot: int = typer.Option(200, help="Bootstrap replicates"),
    seed: int = typer.Option(0),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Isosteric heats versus loading for every material with isotherms at two or more
    temperatures (Clausius-Clapeyron with bootstrap uncertainty); feeds benchmark B4."""
    from sitewindow.experimental.isosteric import corpus_isosteric_heats
    from sitewindow.io.tables import write_table

    _configure_logging(verbose)
    processed = processed or _data_root() / "processed"
    metadata = metadata or _registry() / "material_metadata.yaml"
    out = out or _results()
    out.mkdir(parents=True, exist_ok=True)
    sets, excluded, _ = _corpus_sets(processed, metadata)
    curves, summary, log = corpus_isosteric_heats(sets, n_grid=grid, n_boot=boot, seed=seed)
    write_table(curves, out / "isosteric_heats.parquet")
    summary.to_parquet(out / "isosteric_heats_summary.parquet", index=False)
    log.to_csv(out / "isosteric_heats_log.csv", index=False)
    excluded.to_csv(out / "corpus_excluded_isotherms.csv", index=False)
    multi = sum(1 for s in sets if s.n_temperatures >= 2)
    typer.echo(
        f"{len(sets)} material sets ({multi} with two or more temperatures); isosteric heats for "
        f"{len(summary)} materials, {len(log)} without a common loading range; "
        f"{len(excluded)} isotherms excluded with reasons"
    )
    if len(summary):
        cols = [
            "adsorbent_name",
            "material_class",
            "n_temperatures",
            "q_st_low_kJ_mol",
            "q_st_low_sd_kJ_mol",
        ]
        typer.echo(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


@corpus_app.command("aed")
def corpus_aed(
    processed: Path = typer.Option(None, help="Directory holding isodb_carbon_h2.parquet"),
    metadata: Path = typer.Option(None, help="Material metadata registry"),
    out: Path = typer.Option(None, help="Output directory (default: <processed>/full)"),
    stage: str = typer.Option("both", help="1 (free error scales), 2 (pooled scales) or both"),
    draws: int = typer.Option(1000),
    tune: int = typer.Option(1000),
    chains: int = typer.Option(4),
    cores: int = typer.Option(2),
    stage1_draws: int = typer.Option(500),
    lambda0: float = typer.Option(1.0, help="Scale of the smoothness hyperprior"),
    grid_step: float = typer.Option(0.5, help="Energy grid spacing (kJ/mol)"),
    material: list[str] = typer.Option(None, help="Restrict to these material ids"),
    max_materials: int = typer.Option(
        None,
        help="Restrict to this many materials, those with the most temperatures first (the "
        "reduced corpus of the verification tier)",
    ),
    seed: int = typer.Option(0),
    parameterization: str = typer.Option(
        "log_capacity", help="Sampled coordinates: log_capacity (default) or softmax"
    ),
    rhat_target: float = typer.Option(
        None, help="Rerun each stage-2 material along --schedule until max R-hat is below this"
    ),
    schedule: str = typer.Option("2000,4000,8000", help="Draws per attempt with --rhat-target"),
    stage2_dir: str = typer.Option("aed", help="Name of the stage-2 checkpoint directory"),
    target_accept: float = typer.Option(0.95, help="NUTS acceptance target"),
    lambda_min: float = typer.Option(0.05, help="Lower truncation of the smoothness scale"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Bayesian adsorption-energy-distribution inversion of every material set with per-material
    checkpoints (two-stage error-scale estimation); writes aed_corpus.parquet,
    aed_distributions.parquet and aed_report.json."""
    from sitewindow.experimental.aed import run_corpus
    from sitewindow.experimental.metadata import pore_volumes

    _configure_logging(verbose)
    processed = processed or _data_root() / "processed"
    metadata = metadata or _registry() / "material_metadata.yaml"
    out = out or _results()
    out.mkdir(parents=True, exist_ok=True)
    sets, excluded, meta = _corpus_sets(processed, metadata)
    excluded.to_csv(out / "corpus_excluded_isotherms.csv", index=False)
    if max_materials is not None:
        sets = sorted(sets, key=lambda x: (-x.n_temperatures, x.material_id))[:max_materials]
    report = run_corpus(
        sets,
        out,
        pore_volumes=pore_volumes(meta),
        stage=stage,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=cores,
        stage1_draws=stage1_draws,
        lambda0=lambda0,
        grid_step=grid_step,
        seed=seed,
        only=set(material) if material else None,
        parameterization=parameterization,
        rhat_target=rhat_target,
        schedule=tuple(int(x) for x in schedule.split(",")),
        stage2_dir=stage2_dir,
        target_accept=target_accept,
        lambda_min=lambda_min,
    )
    typer.echo(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "n_materials",
                    "convergence",
                    "pooled_error_scales",
                    "ppc_p_in_[0.05,0.95]",
                    "strong_sites",
                    "strong_sites_converged",
                )
                if k in report
            },
            indent=2,
            default=float,
        )
    )


@corpus_app.command("aed-settle")
def corpus_aed_settle(
    regenerated: Path = typer.Option(
        ..., help="Corpus table of the rerun whose verdicts are compared with the archived run"
    ),
    processed: Path = typer.Option(None, help="Directory holding isodb_carbon_h2.parquet"),
    metadata: Path = typer.Option(None, help="Material metadata registry"),
    results: Path = typer.Option(None, help="Directory of the archived run (default: results)"),
    out: Path = typer.Option(None, help="Output directory (default: <results>/aed_settled)"),
    work: Path = typer.Option(None, help="Checkpoint directory of the extended fits"),
    material: list[str] = typer.Option(None, help="Restrict to these material ids"),
    second_pass_only: bool = typer.Option(
        False,
        "--second-pass-only",
        help="Fit only the materials whose finished first extended fit lies inside the band, and "
        "write no report",
    ),
    cores: int = typer.Option(1),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Extended fits of the materials whose convergence verdict differs between the archived run
    and a rerun, under the settling rule of the manual (C6); writes the settled corpus report."""
    import pandas as pd

    from sitewindow.experimental.aed_settle import extend_fits, flipped_materials, settle_corpus
    from sitewindow.experimental.metadata import pore_volumes

    _configure_logging(verbose)
    processed = processed or _data_root() / "processed"
    metadata = metadata or _registry() / "material_metadata.yaml"
    results = results or _results()
    out = out or results / "aed_settled"
    work = work or _data_root() / "raw" / "aed_settle"
    sets, _excluded, meta = _corpus_sets(processed, metadata)
    flipped = flipped_materials(
        pd.read_parquet(results / "aed_corpus.parquet"), pd.read_parquet(regenerated)
    )
    if material:
        flipped = [f for f in flipped if f["material_id"] in set(material)]
    if second_pass_only:
        fitted = extend_fits(
            sets,
            flipped,
            results,
            work,
            second_pass=True,
            pore_volumes=pore_volumes(meta),
            cores=cores,
        )
        typer.echo(json.dumps({"second_pass_fitted": fitted}))
        return
    report = settle_corpus(
        sets, flipped, results, out, work, pore_volumes=pore_volumes(meta), cores=cores
    )
    typer.echo(
        json.dumps(
            {k: report[k] for k in ("settle", "convergence", "strong_sites_converged")},
            indent=2,
            default=float,
        )
    )


@corpus_app.command("aed-recovery")
def corpus_aed_recovery(
    out: Path = typer.Option(
        None, help="Output JSON (default: $SITEWINDOW_DATA/processed/full/aed_recovery.json)"
    ),
    replicates: int = typer.Option(5),
    draws: int = typer.Option(1000),
    tune: int = typer.Option(1000),
    chains: int = typer.Option(4),
    cores: int = typer.Option(2),
    seed: int = typer.Option(11),
    sensitivity: bool = typer.Option(
        False, help="Run the smoothness-scale and grid-spacing variants instead of the designs"
    ),
    spans: bool = typer.Option(
        False,
        help="Run the temperature-span series (single site, free entropy) that fixes the "
        "identifiable span of benchmark B4c, before the designs",
    ),
    parameterization: str = typer.Option("log_capacity", help="log_capacity or softmax"),
    designs: int = typer.Option(None, help="Run only the first designs of the list"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Synthetic recovery tests of the AED inversion (planted single-site and bimodal
    distributions under several temperature designs; acceptance criterion F2). With
    --sensitivity, the 77 and 298 K designs are repeated with the smoothness hyperprior scale
    at 0.5 and 2 and the grid spacing at 1.0 and 0.25 kJ/mol. With --spans, the single-site
    recovery with a free entropy offset is run over a series of two-temperature designs
    anchored at 77 K and at 298 K whose spans bracket those of the corpus (the qualifying
    criterion of benchmark B4c)."""
    from sitewindow.experimental.aed import RECOVERY_SPAN_DESIGNS, recovery_test

    _configure_logging(verbose)
    name = "aed_recovery_sensitivity.json" if sensitivity else "aed_recovery.json"
    out = out or _results() / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if sensitivity:
        configs = [
            ("bimodal", (77.0, 298.0), None, 0.5, 0.5),
            ("bimodal", (77.0, 298.0), None, 2.0, 0.5),
            ("single", (77.0, 298.0), None, 0.5, 0.5),
            ("single", (77.0, 298.0), None, 2.0, 0.5),
            ("single", (77.0, 298.0), None, 1.0, 1.0),
            ("single", (77.0, 298.0), None, 1.0, 0.25),
            ("bimodal", (77.0, 298.0), None, 1.0, 1.0),
            ("bimodal", (77.0, 298.0), None, 1.0, 0.25),
        ]
    else:
        configs = [
            ("single", (77.0, 87.0), None, 1.0, 0.5),
            ("bimodal", (77.0, 87.0), None, 1.0, 0.5),
            ("single", (77.0, 87.0), False, 1.0, 0.5),
            ("bimodal", (77.0, 87.0), False, 1.0, 0.5),
            ("single", (77.0, 298.0), None, 1.0, 0.5),
            ("bimodal", (77.0, 298.0), None, 1.0, 0.5),
            ("single", (77.0,), None, 1.0, 0.5),
            ("bimodal", (77.0,), None, 1.0, 0.5),
            ("single", (298.0, 318.0), None, 1.0, 0.5),
            ("bimodal", (298.0, 318.0), None, 1.0, 0.5),
        ]
        if spans:
            configs = [
                ("single", temps, None, 1.0, 0.5) for temps in RECOVERY_SPAN_DESIGNS
            ] + configs
    if designs is not None:
        configs = configs[:designs]
    results = json.loads(out.read_text()) if out.exists() else []
    done = {
        (
            r["kind"],
            tuple(r["temperatures_K"]),
            r["entropy"],
            r.get("lambda0", 1.0),
            r.get("grid_step_kJ", 0.5),
        )
        for r in results
    }
    for kind, temps, ef, lam0, step in configs:
        entropy = "free" if (len(temps) >= 2 if ef is None else ef) else "fixed"
        if (kind, temps, entropy, lam0, step) in done:
            continue
        r = recovery_test(
            kind,
            replicates=replicates,
            draws=draws,
            tune=tune,
            chains=chains,
            cores=cores,
            temperatures=temps,
            entropy_free=ef,
            seed=seed,
            lambda0=lam0,
            grid_step=step,
            parameterization=parameterization,
        )
        results.append(r)
        out.write_text(json.dumps(results, indent=1, default=float))
        typer.echo(
            f"{kind} {temps} entropy {entropy} lambda0 {lam0} grid {step}: pass fraction "
            f"{r['pass_fraction']:.2f} (resolvable modes {r['pass_fraction_resolvable']:.2f})"
        )
    typer.echo(f"written {out}")


@kinetics_app.command("run")
def kinetics_run(
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/full)"
    ),
    samples: int = typer.Option(1000, help="Posterior samples of barriers and prefactors"),
    seed: int = typer.Option(0),
    beta: float = typer.Option(1.0, help="Ramp rate of the TPD spectra (K/s)"),
    ortho_fraction: float = typer.Option(0.5, help="Ortho share of the initial basal dimers"),
    tau_r: float = typer.Option(1.0e3, help="Release time of the admissibility condition (s)"),
    t_r: float = typer.Option(473.0, help="Release temperature of the admissibility condition (K)"),
    pairing: str = typer.Option(
        "computed_at_both_tiers",
        help="Pairing rule of the class offsets and the measured tier discrepancy: "
        "computed_at_both_tiers (registered) or located_at_both_tiers (sensitivity)",
    ),
    channel_radius: float = typer.Option(
        2.5,
        help="Channel radius of the validity test of path maxima in angstrom: 2.5 (registered) "
        "or another radius (sensitivity)",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Forward desorption model over the standard networks: barrier estimates from every
    barrier table present (Tier-1 scans replace Tier-2 values when they land), posterior
    propagation, release fractions and T90 per class, admissibility, TPD spectra; writes
    kinetics_report.json, kinetics_draws.parquet, kinetics_release.parquet and
    kinetics_tpd.parquet."""
    from sitewindow.kinetics.barrier_sources import PAIRING_RULES
    from sitewindow.kinetics.workflow import RunSettings, run_kinetics

    if pairing not in PAIRING_RULES:
        raise typer.BadParameter(f"pairing must be one of {PAIRING_RULES}")

    _configure_logging(verbose)
    out = out or _results()
    settings = RunSettings(
        n_samples=samples,
        seed=seed,
        beta_K_s=beta,
        ortho_fraction=ortho_fraction,
        tau_r_s=tau_r,
        T_r_K=t_r,
        channel_limit_A=channel_radius,
    )
    report = run_kinetics(out, settings, pairing=pairing)
    rows = []
    for name, r in report["networks"].items():
        for iso, e in (r.get("isotopes") or {}).items():
            rows.append(
                {
                    "network": name,
                    "isotope": iso,
                    "T90_K": round(e["T90_K"]["q50"], 1),
                    "release_at_window": round(e["release_fraction_at_window"]["q50"], 3),
                    "status": e["admissibility"],
                    "peaks_K": [round(e["peak1_K"]["q50"], 1), round(e["peak2_K"]["q50"], 1)],
                    "pending_tier1": r["pending_tier1"],
                }
            )
    import pandas as pd

    if rows:
        typer.echo(pd.DataFrame(rows).to_string(index=False))
    typer.echo(
        json.dumps(
            {
                "omitted_steps": report["omitted_steps"],
                "tier1": report["tier1"],
                "wall_s": round(report["wall_s"], 1),
            },
            indent=2,
        )
    )


@defects_app.command("populations")
def defects_populations(
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/full)"
    ),
    samples: int = typer.Option(300, help="Parameter samples from the registry intervals"),
    seed: int = typer.Option(0),
    formulation: str = typer.Option(
        None, help="Smearing formulation (default: the registry's adopted one)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Experiment E7: defect-class populations versus beam energy and fluence for graphene and
    nanotubes, the amorphization interval, the Raman coordinates and the sub-threshold branch;
    writes populations.parquet, populations_draws.parquet, populations_report.json and the
    knock-on formulation comparison of benchmark B9."""
    from sitewindow.defects.populations import run_populations

    _configure_logging(verbose)
    out = out or _results()
    report = run_populations(out, n_samples=samples, seed=seed, formulation=formulation)
    for key, e in report["entries"].items():
        f1 = e["fluence_to_bound_e_nm2"]["L_D_min_1nm"]
        typer.echo(
            f"{key:24s} sigma_V {e['sigma_V_barn']['q50']:.3e} barn; fluence to the 1 nm bound {f1['q50']:.2e} e/nm2 (reached in {f1['p_reached']:.0%}); shares V/DV/SW at the bound {e['composition_at_bound']['L_D_min_1nm']['share_V_q50']:.2f}/{e['composition_at_bound']['L_D_min_1nm']['share_DV_q50']:.2f}/{e['composition_at_bound']['L_D_min_1nm']['share_SW_q50']:.2f}; I_D/I_G {e['composition_at_bound']['L_D_min_1nm']['ID_IG_q50']:.2f}"
        )
    typer.echo(json.dumps(report["knockon_formulations"], indent=2))


@defects_app.command("knockon-compare")
def defects_knockon_compare(
    out: Path = typer.Option(
        None,
        help="Output JSON (default: $SITEWINDOW_DATA/processed/full/knockon_formulations.json)",
    ),
) -> None:
    """Compare the thermal-smearing formulations of the knock-on cross section against the
    published 80 and 100 keV values and the static onset (benchmark B9), without fitting."""
    from sitewindow.defects.thermal import compare_formulations

    cmp_ = compare_formulations()
    out = out or _results() / "knockon_formulations.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cmp_, indent=1, default=float))
    typer.echo(f"static onset {cmp_['static_onset_keV']:.1f} keV")
    for f, r in cmp_["formulations"].items():
        typer.echo(
            f"{f:40s} 80 keV {r['sigma_80keV_barn']:.2e}  100 keV {r['sigma_100keV_barn']:.3f} barn  tail {r['reproduces_80keV_tail']}  100 keV {r['reproduces_100keV']}  13C below 12C {r['13C_below_12C']}"
        )
    typer.echo(f"written {out}")


@evaluate_app.command("run")
def evaluate_run(
    out: Path = typer.Option(
        None, help="Output directory (default: $SITEWINDOW_DATA/processed/full/evaluation)"
    ),
    samples: int = typer.Option(
        10000, help="Posterior samples per class and window (the manual's Monte Carlo size)"
    ),
    seed: int = typer.Option(0),
    maps: int = typer.Option(60, help="Grid points per axis of the E3 window maps"),
    sobol_max_power: int = typer.Option(14, help="Largest Saltelli sample size as a power of two"),
    skip_sobol: bool = typer.Option(False, help="Skip the Sobol study"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Experiments E3, E4, E5, E7 (capacity side), E9, the Sobol study and the hypothesis
    statements H1 to H6 from the calibrated landscape, the forward model and the populations as
    they stand; every outcome carries the pending inputs it depends on."""
    from sitewindow.evaluate.capacity import EvalSettings
    from sitewindow.evaluate.workflow import run_evaluation

    _configure_logging(verbose)
    out = out or _results() / "evaluation"
    powers = tuple(p for p in (10, 12, 14) if p <= sobol_max_power) or (10,)
    report = run_evaluation(
        out,
        EvalSettings(n_samples=samples, seed=seed),
        maps_grid=(maps, maps),
        sobol_powers=powers,
        skip_sobol=skip_sobol,
    )
    for w, b in report["best_class_by_window"].items():
        typer.echo(
            f"{w:8s} best {b['best_class']:22s} D {b['D_q50_wt']:.3f} wt% [{b['limiting_mechanism']}] pending Tier-1 {b['pending_tier1']}"
        )
    for h, v in report["hypotheses"].items():
        typer.echo(f"{h}: {v['status']}{' (preliminary)' if v['preliminary'] else ''}")
    typer.echo(
        json.dumps(
            {
                "negative_controls": {
                    k: v
                    for k, v in report["negative_controls"].items()
                    if k.endswith(("near_zero", "recovers_bound"))
                },
                "bound_never_violated": report["bound_never_violated_G3"],
                "sobol_G2": report["sobol_G2"],
                "wall_s": round(report["wall_s"]),
            },
            indent=2,
        )
    )


@schema_app.command("export")
def schema_export(
    out: Path = typer.Option(Path("docs/schema"), help="Directory for JSON Schema files"),
) -> None:
    """Write the JSON Schema of every canonical model."""
    from sitewindow import schema as sch

    out.mkdir(parents=True, exist_ok=True)
    names = [
        "Provenance",
        "UncertainScalar",
        "SiteClass",
        "SiteConfiguration",
        "SiteEnergyRecord",
        "PublishedValue",
        "Isotherm",
        "Material",
        "DefectPopulation",
        "OperatingWindow",
        "CapacityResult",
        "BenchmarkRecord",
    ]
    for name in names:
        (out / f"{name}.json").write_text(
            json.dumps(sch.json_schema(getattr(sch, name)), indent=2, sort_keys=True) + "\n"
        )
    typer.echo(f"wrote {len(names)} schema files to {out}")


if __name__ == "__main__":  # pragma: no cover
    app()

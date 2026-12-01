"""``sitewindow reproduce`` (manual Section 12): every processed table, figure and macro of a tier
regenerated from the raw sources into a fresh data root, each stage in its own process.

Raw sources are the NIST ISODB mirror at the pinned commit, the registries under
``data/registry`` (published values, benchmark thresholds, material metadata, potentials,
irradiation and Raman parameters, coverage model) and the configuration files. Every energy of the
verification tier is computed: the Tier-2 landscape of the reduced class set, its barrier scans in
the reduced cells, the Tier-2 value of the Tier-1 anchor's own cell and, when a GPAW command is
given, the anchor itself at the reduced settings of ``configs/tiers/verify.yaml``. Nothing of the
full tier is read, so a stage whose external engine is not installed is recorded as not
regenerated and the stages after it run without its output."""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from sitewindow.paths import TIER_LABEL
from sitewindow.reproduce import manifest as mf

log = logging.getLogger(__name__)

SOURCE_DATE_EPOCH = "315532800"
"""Timestamp figure writers embed (1980-01-01), so that regenerated figures are byte-identical."""
REFERENCE = "reproduction_{tier}.json"


@dataclass(frozen=True)
class Stage:
    """One command of the workflow; ``engine`` names an external engine it needs."""

    name: str
    argv: tuple[str, ...]
    engine: str | None = None
    optional: bool = False
    after: tuple[str, ...] = ()
    """Stages whose outputs this one reads."""


@dataclass
class ReproduceSettings:
    tier: str = "verify"
    root: Path = Path("data/reproduction/verify")
    config: Path | None = None
    isodb: Path = Path("data/raw/isodb-library")
    gpaw: str | None = None
    """Command prefix that runs a module under GPAW, such as ``gpaw python --module``."""
    niceness: int = 10
    workers: int = 1
    """Stages run side by side when their inputs are ready (one thread each)."""
    stages: tuple[str, ...] | None = None
    resume: bool = False
    env: dict[str, str] = field(default_factory=dict)


def load_settings(tier: str, config: Path | None = None) -> dict[str, Any]:
    """The tier configuration with its ``reproduce`` section."""
    path = config or Path("configs/tiers") / f"{tier}.yaml"
    cfg = yaml.safe_load(path.read_text())
    if "reproduce" not in cfg:
        raise ValueError(f"{path} has no 'reproduce' section")
    return cfg


def derived_configs(cfg: dict[str, Any], root: Path) -> dict[str, Path]:
    """Tier configurations of the barrier and the anchor-cell stages, derived from the reduced
    cells of the ``reproduce`` section and written beside the outputs."""
    rep = cfg["reproduce"]
    out: dict[str, Path] = {}
    atom = cfg["atomistic"]
    barriers = {**atom, **rep["barriers"]["atomistic"]}
    cells = {**atom, "supercell": rep["tier1_anchor"]["supercell"]}
    root.mkdir(parents=True, exist_ok=True)
    for name, body in (("barriers", barriers), ("anchor_cells", cells)):
        p = root / f"config_{name}.yaml"
        p.write_text(
            "# Derived from the reproduce section of the tier configuration.\n"
            + yaml.safe_dump({"tier": cfg["tier"], "atomistic": body}, sort_keys=False)
        )
        out[name] = p
    anchor = rep["tier1_anchor"]
    p = root / "config_tier1_anchors.yaml"
    p.write_text(
        "# Derived from the reproduce section of the tier configuration.\n"
        + yaml.safe_dump(
            {
                "protocol": {k: anchor[k] for k in ("engine", "ecut_eV", "vacuum_A", "fmax_eV_A")},
                "anchors": [
                    {
                        "round": 1,
                        "site_class": anchor["site_class"],
                        "configuration": anchor["configuration"],
                        "recipe": {"supercell": anchor["supercell"]},
                    }
                ],
            },
            sort_keys=False,
        )
    )
    out["tier1_anchors"] = p
    return out


def stages(cfg: dict[str, Any], s: ReproduceSettings, configs: dict[str, Path]) -> list[Stage]:
    """The ordered stages of the workflow for one tier configuration."""
    rep = cfg["reproduce"]
    t = s.tier
    res = s.root / "processed" / t
    seed = str(rep["seed"])
    corpus, anchor = rep["corpus"], rep["tier1_anchor"]
    barrier_pathways = [
        Stage(
            "barriers",
            (
                *("landscape", "barriers", "--tier", t, "--config", str(configs["barriers"])),
                *("--method", "constrained_scan"),
                *("--pathways", ",".join(rep["barriers"]["pathways"])),
                *("--cache", str(s.root / "raw" / "cache_barriers")),
            ),
            engine="tblite",
        )
    ]
    return [
        Stage("isodb", ("fetch-isodb", "--dest", str(s.root / "raw" / "isodb-library"))),
        Stage("theory", ("theory-tables", "--out", str(res))),
        Stage("knockon", ("defects", "knockon-compare")),
        Stage("isosteric", ("corpus", "isosteric"), after=("isodb",)),
        Stage("physisorption", ("landscape", "physisorption", "--tier", t)),
        Stage(
            "molecular_scale",
            ("theory-molecular-scale",),
            after=("isodb", "physisorption"),
        ),
        Stage("atomistic_check", ("verify-atomistic",), engine="tblite"),
        Stage("landscape", ("landscape", "build", "--tier", t), engine="tblite"),
        Stage(
            "anchor_cells",
            (
                *("landscape", "build", "--tier", t, "--classes", anchor["site_class"]),
                *("--config", str(configs["anchor_cells"])),
                *("--out", str(res / "anchor_cells")),
            ),
            engine="tblite",
        ),
        Stage(
            "tier1_anchor",
            (
                *("tier1", "anchors", "--registry", str(configs["tier1_anchors"])),
                *("--ecut", str(anchor["ecut_eV"]), "--vacuum", str(anchor["vacuum_A"])),
                *("--fmax", str(anchor["fmax_eV_A"]), "--relax-steps", str(anchor["relax_steps"])),
                *("--kmesh", ",".join(str(k) for k in anchor["kmesh"])),
            ),
            engine="gpaw",
            optional=True,
        ),
        *barrier_pathways,
        Stage(
            "calibrate",
            (
                *("landscape", "calibrate", "--tier", t, "--cores", "1", "--seed", seed),
                *("--meta-draws", str(rep["calibrate"]["draws"])),
                *("--meta-chains", str(rep["calibrate"]["chains"])),
                *("--recovery", str(rep["calibrate"]["recovery"])),
            ),
            after=("landscape", "anchor_cells", "tier1_anchor", "physisorption"),
        ),
        Stage(
            "aed",
            (
                *("corpus", "aed", "--cores", "1", "--seed", seed),
                *("--max-materials", str(cfg["corpus"]["max_materials"])),
                *("--draws", str(corpus["draws"]), "--tune", str(corpus["tune"])),
                *("--stage1-draws", str(corpus["stage1_draws"])),
                *("--chains", str(corpus["chains"])),
            ),
            after=("isodb", "isosteric"),
        ),
        Stage(
            "aed_recovery",
            (
                *("corpus", "aed-recovery", "--cores", "1"),
                *("--replicates", str(corpus["recovery_replicates"])),
                *("--draws", str(corpus["draws"]), "--tune", str(corpus["tune"])),
                *("--chains", str(corpus["chains"])),
                *("--designs", str(corpus["recovery_designs"])),
            ),
        ),
        Stage(
            "kinetics",
            ("kinetics", "run", "--seed", seed, "--samples", str(rep["kinetics"]["samples"])),
            after=("calibrate", "barriers", "physisorption"),
        ),
        Stage(
            "populations",
            (
                *("defects", "populations", "--seed", seed),
                *("--samples", str(rep["populations"]["samples"])),
            ),
        ),
        Stage(
            "evaluate",
            (
                *("evaluate", "run", "--seed", seed),
                *("--samples", str(rep["evaluate"]["samples"])),
                *("--maps", str(rep["evaluate"]["maps"])),
                *("--sobol-max-power", str(rep["evaluate"]["sobol_max_power"])),
            ),
            after=("kinetics", "populations", "aed", "molecular_scale"),
        ),
        Stage(
            "validate",
            ("validate", "--tier", t, "--markdown", str(res / "validation.md")),
            after=("evaluate", "aed_recovery", "knockon", "theory", "atomistic_check"),
        ),
        *(
            Stage(f"figures_m{m}", ("figures", "--manuscript", str(m)), after=("validate",))
            for m in (1, 2)
        ),
    ]


def environment(s: ReproduceSettings) -> dict[str, str]:
    """Environment of every stage: the data root and tier, one thread, fixed hash seed and the
    pinned figure timestamp."""
    return {
        **os.environ,
        "SITEWINDOW_DATA": str(s.root),
        "SITEWINDOW_TIER": s.tier,
        "SOURCE_DATE_EPOCH": SOURCE_DATE_EPOCH,
        "PYTHONHASHSEED": "0",
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        **s.env,
    }


def prepare_root(s: ReproduceSettings) -> None:
    """A fresh data root holding only the raw sources: the source lock and the ISODB clone (linked
    when one exists at the pinned commit, else cloned by the first stage)."""
    processed = s.root / "processed"
    if processed.exists() and not s.resume:
        raise FileExistsError(
            f"{processed} holds an earlier regeneration; remove it or pass --resume"
        )
    (s.root / "raw").mkdir(parents=True, exist_ok=True)
    (s.root / "logs").mkdir(exist_ok=True)
    (s.root / "sources.lock").write_text(Path("data/sources.lock").read_text())
    link = s.root / "raw" / "isodb-library"
    if s.isodb.is_dir() and not link.exists():
        link.symlink_to(s.isodb.resolve(), target_is_directory=True)


def _available(engine: str | None, s: ReproduceSettings) -> bool:
    if engine is None:
        return True
    if engine == "gpaw":
        return s.gpaw is not None
    import importlib.util

    return importlib.util.find_spec(engine) is not None


def _label_outputs(s: ReproduceSettings, text: bool = False) -> None:
    for d in mf.output_sets(s.root / "processed"):
        for p in d.iterdir():
            if p.is_file() and p.name != mf.MANIFEST:
                mf.label_file(p, s.tier, text=text)


def run_stage(stage: Stage, s: ReproduceSettings, env: dict[str, str]) -> dict[str, Any]:
    """Run one stage; the output goes to ``logs/<stage>.log``."""
    if not _available(stage.engine, s):
        if not stage.optional:
            raise RuntimeError(f"stage {stage.name} needs {stage.engine}, which is not installed")
        log.info("stage %s: %s not available, not regenerated", stage.name, stage.engine)
        return {"status": "not_regenerated", "reason": f"{stage.engine} not available"}
    prefix = [sys.executable, "-m", "sitewindow.workflows.cli"]
    if stage.engine == "gpaw" and s.gpaw is not None:
        prefix = [*shlex.split(s.gpaw), "sitewindow.workflows.cli"]
    if s.niceness:
        prefix = ["nice", "-n", str(s.niceness), *prefix]
    t0 = time.perf_counter()
    path = s.root / "logs" / f"{stage.name}.log"
    with path.open("w") as f:
        p = subprocess.Popen([*prefix, *stage.argv], env=env, stdout=f, stderr=subprocess.STDOUT)
        _, status, usage = os.wait4(p.pid, 0)
    code = os.waitstatus_to_exitcode(status)
    p.returncode = code
    wall = time.perf_counter() - t0
    if code != 0:
        tail = "\n".join(path.read_text().splitlines()[-25:])
        raise RuntimeError(f"stage {stage.name} failed with exit {code}:\n{tail}")
    cpu = usage.ru_utime + usage.ru_stime
    log.info("stage %s: %.0f s wall, %.0f s processor", stage.name, wall, cpu)
    return {"status": "regenerated", "wall_s": wall, "cpu_s": cpu}


def run_plan(
    plan: list[Stage],
    s: ReproduceSettings,
    env: dict[str, str],
    done: dict[str, Any],
    record_path: Path,
) -> None:
    """Run the stages that are not done, each once the stages it reads are, ``s.workers`` at a
    time. Outputs are labelled while no stage runs: once everything the figures read has been
    computed, so that the hashes in their captions are those of the labelled files, and at the
    end."""
    names = {p.name for p in plan}
    figures = [p for p in plan if p.name.startswith("figures")]
    for phase in ([p for p in plan if p not in figures], figures):
        todo = [p for p in phase if done.get(p.name, {}).get("status") != "regenerated"]
        running: dict[Any, Stage] = {}
        with ThreadPoolExecutor(max_workers=max(s.workers, 1)) as pool:
            while todo or running:
                waiting = {p.name for p in todo} | {p.name for p in running.values()}
                for p in list(todo):
                    ready = not any(d in waiting for d in p.after if d in names)
                    if ready and len(running) < max(s.workers, 1):
                        todo.remove(p)
                        running[pool.submit(run_stage, p, s, env)] = p
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for f in finished:
                    done[running.pop(f).name] = f.result()
                    record_path.write_text(json.dumps(done, indent=1))
        _label_outputs(s)
    _label_outputs(s, text=True)


def _load_average() -> list[float] | None:
    try:
        return [round(x, 1) for x in os.getloadavg()]
    except OSError:
        return None


def reproduce(s: ReproduceSettings) -> dict[str, Any]:
    """Run the workflow and write the manifests; returns the reference of the regeneration."""
    cfg = load_settings(s.tier, s.config)
    s.root = Path(s.root)
    prepare_root(s)
    configs = derived_configs(cfg, s.root)
    plan = stages(cfg, s, configs)
    if s.stages:
        unknown = set(s.stages) - {p.name for p in plan}
        if unknown:
            raise ValueError(f"unknown stages: {sorted(unknown)}")
        plan = [p for p in plan if p.name in s.stages]
    env = environment(s)
    record_path = s.root / "stages.json"
    done: dict[str, Any] = (
        json.loads(record_path.read_text()) if s.resume and record_path.exists() else {}
    )
    load = {"start": _load_average()}
    source = mf.git_commit()  # the code the stages run, not what is committed while they run
    t0 = time.perf_counter()
    run_plan(plan, s, env, done, record_path)
    load["end"] = _load_average()
    lock = mf.dependency_lock()
    rep = cfg["reproduce"]
    common = {
        "source": source,
        "isodb_commit": json.loads((s.root / "sources.lock").read_text()).get("isodb_commit"),
        "dependency_lock": lock,
        "platform_signature": mf.platform_signature(lock),
        "hardware": mf.hardware(),
        "cores_used": s.workers,
        "niceness": s.niceness,
        "load_average": load,
        "seeds": {"global": rep["seed"], "PYTHONHASHSEED": 0},
        "settings": cfg,
        "settings_sha256": mf.settings_hash(cfg),
        "stages": done,
        "stage_wall_s": sum(v.get("wall_s", 0.0) for v in done.values()),
        "cpu_s": sum(v.get("cpu_s", 0.0) for v in done.values()),
        "wall_s": time.perf_counter() - t0,
        "not_regenerated": {
            k: v["reason"] for k, v in done.items() if v["status"] == "not_regenerated"
        },
    }
    manifests = mf.write_manifests(s.root, s.tier, common)
    ref = mf.reference(manifests)
    (s.root / REFERENCE.format(tier=s.tier)).write_text(json.dumps(ref, indent=1, default=str))
    log.info(
        "%s: %d output sets, %d files, %.0f s wall",
        TIER_LABEL[s.tier],
        len(manifests),
        sum(len(m["files"]) for m in manifests.values()),
        common["wall_s"],
    )
    return ref


__all__ = [
    "REFERENCE",
    "ReproduceSettings",
    "Stage",
    "derived_configs",
    "environment",
    "load_settings",
    "prepare_root",
    "reproduce",
    "run_plan",
    "run_stage",
    "stages",
]

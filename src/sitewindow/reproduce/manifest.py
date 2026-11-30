"""The reproducibility manifest written beside every output set (manual Section 12): the source
commit, the package version, the dependency lock, the seeds, the settings with their hash, the
hardware, the wall times and, for every file of the set, its raw and canonical hash."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from sitewindow import __version__
from sitewindow.paths import LABEL_KEY, TIER_LABEL
from sitewindow.reproduce.canonical import canonical_hash, file_kind, raw_hash

MANIFEST = "reproducibility_manifest.json"
_COMMENT = {".tex": "% {}", ".bib": "% {}", ".csv": "# {}", ".txt": "# {}", ".md": "> {}\n"}


def dependency_lock() -> dict[str, Any]:
    """Versions of every installed distribution and their joint hash."""
    versions = {
        (d.metadata["Name"] or "").lower().replace("_", "-"): d.version
        for d in importlib.metadata.distributions()
        if d.metadata["Name"]
    }
    versions.pop("sitewindow", None)
    text = "\n".join(f"{k}=={v}" for k, v in sorted(versions.items()))
    return {
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "packages": dict(sorted(versions.items())),
    }


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def hardware() -> dict[str, Any]:
    """Processor, core count, memory and operating system (no host or user name)."""
    memory = _sysctl("hw.memsize")
    if memory is None and hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        memory = str(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    return {
        "machine": platform.machine(),
        "processor": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "logical_cores": os.cpu_count(),
        "memory_GiB": None if memory is None else round(int(memory) / 2**30, 1),
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
    }


def platform_signature(lock: dict[str, Any]) -> str:
    """Identity under which byte-identical figures and samplers are expected."""
    return "-".join(
        [
            platform.system().lower(),
            platform.machine(),
            f"py{sys.version_info.major}.{sys.version_info.minor}",
            lock["sha256"][:12],
        ]
    )


def git_commit(root: Path = Path(".")) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain", "--", "src", "configs", "data/registry")
    return {"commit": run("rev-parse", "HEAD"), "modified_sources": bool(status)}


def settings_hash(settings: Any) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def _labelled_json(data: Any, label: str) -> Any:
    """A JSON document with the label: a key of the object, or of every object of a list."""
    if isinstance(data, dict):
        return {LABEL_KEY: label, **{k: v for k, v in data.items() if k != LABEL_KEY}}
    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        return [_labelled_json(x, label) for x in data]
    return None


def label_file(path: Path, tier: str, text: bool = False) -> bool:
    """Write the tier label into a result file: a key of a JSON document, the schema metadata of
    a table, an array of an archive and, with ``text`` (the last pass, when no later step reads the file), a leading
    comment of a text file. Figures carry the label through their writers. Returns whether the
    file now carries the label."""
    label = TIER_LABEL[tier]
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        labelled = _labelled_json(data, label)
        if labelled is None:
            return False
        if labelled != data:
            path.write_text(json.dumps(labelled, indent=1))
    elif path.suffix == ".parquet":
        table = pq.read_table(path)
        meta = dict(table.schema.metadata or {})
        if meta.get(LABEL_KEY.encode()) != label.encode():
            meta[LABEL_KEY.encode()] = label.encode()
            pq.write_table(table.replace_schema_metadata(meta), path)
    elif path.suffix == ".npz":
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        if str(arrays.get(LABEL_KEY, "")) != label:
            np.savez_compressed(path, **{**arrays, LABEL_KEY: np.array(label)})
    elif text and path.suffix in _COMMENT:
        body = path.read_text()
        if label not in body:
            path.write_text(_COMMENT[path.suffix].format(label) + "\n" + body)
    return carries_label(path, tier)


def carries_label(path: Path, tier: str) -> bool:
    label = TIER_LABEL[tier]
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        items = data if isinstance(data, list) else [data]
        return bool(items) and all(isinstance(x, dict) and x.get(LABEL_KEY) == label for x in items)
    if path.suffix == ".parquet":
        meta = pq.read_schema(path).metadata or {}
        return bool(meta.get(LABEL_KEY.encode()) == label.encode())
    if path.suffix == ".npz":
        with np.load(path) as z:
            return LABEL_KEY in z.files and str(z[LABEL_KEY]) == label
    return label.encode() in path.read_bytes()


def file_records(directory: Path, root: Path, tier: str) -> dict[str, dict[str, Any]]:
    """Hash records of the files of one output set (one directory, not its subdirectories)."""
    roots = (str(root.resolve()), str(root))
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(directory.iterdir()):
        if p.name == MANIFEST or p.name.startswith(".") or not p.is_file():
            continue
        out[p.name] = {
            "kind": file_kind(p),
            "bytes": p.stat().st_size,
            "sha256": raw_hash(p),
            "canonical_sha256": canonical_hash(p, roots),
            "labelled": carries_label(p, tier),
        }
    return out


def output_sets(processed: Path) -> list[Path]:
    """Every directory below ``processed`` that holds result files."""
    dirs = [processed, *[d for d in sorted(processed.rglob("*")) if d.is_dir()]]
    return [
        d
        for d in dirs
        if any(
            p.is_file() and p.name != MANIFEST and not p.name.startswith(".") for p in d.iterdir()
        )
    ]


def write_manifests(root: Path, tier: str, common: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Write the manifest beside every output set; returns set name -> manifest."""
    processed = root / "processed"
    out: dict[str, dict[str, Any]] = {}
    for d in output_sets(processed):
        name = d.relative_to(processed).as_posix()
        name = "." if name in ("", ".") else name
        manifest = {
            "tier": tier,
            LABEL_KEY: TIER_LABEL[tier],
            "output_set": name,
            "package_version": __version__,
            **common,
            "files": file_records(d, root, tier),
        }
        (d / MANIFEST).write_text(json.dumps(manifest, indent=1, default=str))
        out[name] = manifest
    return out


def reference(manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The part of the manifests that a second regeneration must match."""
    first = next(iter(manifests.values()))
    keep = (
        "tier",
        LABEL_KEY,
        "package_version",
        "source",
        "isodb_commit",
        "dependency_lock",
        "platform_signature",
        "hardware",
        "cores_used",
        "seeds",
        "settings",
        "settings_sha256",
        "stages",
        "wall_s",
        "stage_wall_s",
        "cpu_s",
        "load_average",
        "niceness",
        "not_regenerated",
    )
    return {
        **{k: first[k] for k in keep if k in first},
        "sets": {
            name: {
                f: {k: r[k] for k in ("kind", "canonical_sha256", "labelled")}
                for f, r in m["files"].items()
            }
            for name, m in manifests.items()
        },
    }


def compare(ref: dict[str, Any], new: dict[str, Any], figures: bool | None = None) -> list[str]:
    """Differences between two references; empty when the regeneration matches. Figure bytes are
    compared only under the same platform signature unless ``figures`` says otherwise."""
    if figures is None:
        figures = ref.get("platform_signature") == new.get("platform_signature")
    out: list[str] = []
    for key in ("tier", "isodb_commit", "settings_sha256"):
        if ref.get(key) != new.get(key):
            out.append(f"{key}: {ref.get(key)} against {new.get(key)}")
    for name in sorted(set(ref["sets"]) | set(new["sets"])):
        a, b = ref["sets"].get(name, {}), new["sets"].get(name, {})
        for f in sorted(set(a) | set(b)):
            if f not in a:
                out.append(f"{name}/{f}: not in the reference")
            elif f not in b:
                out.append(f"{name}/{f}: not regenerated")
            elif a[f]["kind"] == "figure" and not figures:
                continue
            elif a[f]["canonical_sha256"] != b[f]["canonical_sha256"]:
                out.append(f"{name}/{f}: {a[f]['kind']} differs")
    return out


__all__ = [
    "LABEL_KEY",
    "MANIFEST",
    "carries_label",
    "compare",
    "dependency_lock",
    "file_records",
    "git_commit",
    "hardware",
    "label_file",
    "output_sets",
    "platform_signature",
    "reference",
    "settings_hash",
    "write_manifests",
]

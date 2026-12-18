"""Inputs of the evaluation chain and the digest of their content (manual C7, rerun on landing).

The landing watcher reruns the evaluation chain (``scripts/rerun_after_landing.sh``) whenever an
input of the chain changes: a barrier table, an anchor record or table, a zero-point table, a
Tier-2 or Tier-3 record set, a corpus table, any table under ``data/processed`` that the chain
does not write itself. A count of files misses a landing that rewrites a table in place (the
Tier-1 graphane-pair scan of 2026-12-17 rewrote ``tier1/barriers_full.parquet``), so the watcher
compares a digest of the tables' content.

The digest of a table is taken over its content, not its bytes: a Parquet table over its columns
and rows without the schema metadata, a JSON document over its parsed value with keys sorted, both
without the provenance fields that change on every write (``VOLATILE_FIELDS``: the creation
time, the wall time, the package version), so that a table rewritten with the same records does
not rerun the chain. Files are re-read only when their size or modification time changed
(the cache).

Command line:
    python -m sitewindow.workflows.chain_inputs digest --root data/processed --cache FILE
        prints the digest of the inputs and updates the cache (path -> size, mtime, digest);
    python -m sitewindow.workflows.chain_inputs changes --root data/processed --cache FILE
            (--since MANIFEST | --newer-than FILE)
        prints the inputs that changed against a saved manifest (a copy of the cache), or whose
        modification time is later than that of FILE.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

SUFFIXES = (".parquet", ".json", ".csv")
# Written by the chain itself (scripts/rerun_after_landing.sh), relative to data/processed.
CHAIN_OUTPUTS = (
    "full/calibration_report.json",
    "full/landscape_calibrated.parquet",
    "full/kinetics_*",
    "full/populations*",
    "full/knockon_formulations.json",
    "full/evaluation/*",
    "full/figures/*",
    "full/sensitivity/*",
    "verify/validation_report.json",
)
# Read by no step of the chain.
INERT = (
    "superseded/*",
    "full/regeneration_report.json",
)
VOLATILE_FIELDS = frozenset({"created", "wall_s", "package_version"})


def is_input(rel: str) -> bool:
    """Whether a path relative to the root is an input of the chain."""
    if not rel.endswith(SUFFIXES):
        return False
    return not any(fnmatch.fnmatch(rel, pattern) for pattern in CHAIN_OUTPUTS + INERT)


def input_paths(root: Path) -> list[str]:
    """Inputs of the chain under ``root``, as sorted relative POSIX paths."""
    out = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            rel = Path(dirpath, name).relative_to(root).as_posix()
            if is_input(rel):
                out.append(rel)
    return sorted(out)


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_volatile(v) for k, v in value.items() if k not in VOLATILE_FIELDS}
    if isinstance(value, list):
        return [_strip_volatile(v) for v in value]
    return value


def _parquet_digest(path: Path) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    keep = [name for name in table.column_names if name not in VOLATILE_FIELDS]
    table = table.select(keep).replace_schema_metadata(None)
    sink = io.BytesIO()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue()).hexdigest()


def _json_digest(path: Path) -> str:
    value = _strip_volatile(json.loads(path.read_text()))
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def file_digest(path: Path) -> str:
    """Digest of one table's content; a table that cannot be parsed is digested by its bytes."""
    try:
        if path.suffix == ".parquet":
            return _parquet_digest(path)
        if path.suffix == ".json":
            return _json_digest(path)
    except Exception:  # noqa: BLE001 - a table caught mid-write still has to register a change
        pass
    return "bytes:" + hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root: Path, cache: dict[str, Any] | None = None) -> dict[str, Any]:
    """Map of every input to its size, modification time and content digest."""
    cache = cache or {}
    out: dict[str, Any] = {}
    for rel in input_paths(root):
        path = root / rel
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        old = cache.get(rel)
        if old and old.get("size") == st.st_size and old.get("mtime_ns") == st.st_mtime_ns:
            out[rel] = old
            continue
        out[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "digest": file_digest(path)}
    return out


def digest(entries: dict[str, Any]) -> str:
    """Digest of a manifest: the inputs' paths and content digests."""
    h = hashlib.sha256()
    for rel in sorted(entries):
        h.update(f"{rel}\0{entries[rel]['digest']}\n".encode())
    return h.hexdigest()


def changes(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Inputs added, removed or rewritten with other content between two manifests."""
    out = []
    for rel in sorted(set(old) | set(new)):
        if rel not in new:
            out.append(f"removed {rel}")
        elif rel not in old:
            out.append(f"added {rel}")
        elif old[rel]["digest"] != new[rel]["digest"]:
            out.append(f"changed {rel}")
    return out


def newer_than(entries: dict[str, Any], mtime_ns: int) -> list[str]:
    """Inputs whose modification time is later than ``mtime_ns``."""
    return [rel for rel in sorted(entries) if entries[rel]["mtime_ns"] > mtime_ns]


def _load(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(path: Path, entries: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entries, sort_keys=True))
    tmp.replace(path)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("digest", "changes"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=Path("data/processed"))
        p.add_argument("--cache", type=Path, default=None)
        if name == "changes":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--since", type=Path)
            group.add_argument("--newer-than", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    entries = manifest(args.root, _load(args.cache))
    if args.cache is not None:
        _save(args.cache, entries)
    if args.command == "digest":
        print(digest(entries))
        return 0
    if args.since is not None:
        lines = changes(_load(args.since), entries)
    else:
        lines = newer_than(entries, args.newer_than.stat().st_mtime_ns)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

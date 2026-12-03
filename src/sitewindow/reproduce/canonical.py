"""Canonical content hashes of result files.

Two regenerations of a result agree when their numbers agree; wall times, dates, machine paths and
the container details of a file (key order, compression, writer version) are not results. A file
is therefore hashed in a canonical form: JSON with the volatile keys removed and every float
rounded to a fixed number of significant digits, tables (Parquet and CSV, with the leading comment lines of a CSV as
text) column by column and array archives array by array under the same rounding, and text and captions with the result-file hashes and the configured
roots replaced. A quantity that is zero in exact arithmetic (an offset of one anchor from itself, the
moment of a closed-shell sheet, the force a symmetry forbids) is rounding noise without significant
digits; below the resolution of its unit it is hashed as zero. The byte hashes a workflow manifest
lists under ``files`` are dropped, since every file they name is hashed canonically itself. Figures are hashed as
written (the workflow pins the timestamp their writers embed)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SIGNIFICANT_DIGITS = 6
VOLATILE_KEYS = frozenset(
    {
        "wall_s",
        "wall_s_total",
        "wall_time_s",
        "seconds",
        "elapsed_s",
        "duration_s",
        "timestamp",
        "created",
        "created_utc",
        "generated",
        "date",
        "hostname",
        "hardware",
        "cached",
        "n_cached",
        "sampling_time",
    }
)
ABSOLUTE_RESOLUTION = {"_eV": 1.0e-6, "_eV_A": 1.0e-6, "_muB": 1.0e-4}
# A result-file hash written into text: a full SHA-256 anywhere, or its first eight hexadecimal
# digits where a hash is written (after a file name, "name.parquet 0a1b2c3d", the extension
# possibly behind a LaTeX line-break hint, or after the word "hash"). Eight digits elsewhere (a
# number, a fragment of a DOI) are content and are not masked.
_EXTENSIONS = "parquet|json|yaml|csv|npz|tex|txt|md|bib|svg|pdf|png|lock|extxyz"
_HASH_TOKEN = re.compile(
    r"(?P<pre>(?:\.(?:\\allowbreak\{\})?(?:" + _EXTENSIONS + r")|\bhash) )"
    r"[0-9a-f]{8}(?!\w|\.\d)"
    r"|(?<![\w.])[0-9a-f]{64}(?!\w)"
)


def mask_hashes(text: str) -> str:
    """Replace every result-file hash in ``text`` by ``<hash>``."""
    return _HASH_TOKEN.sub(lambda m: (m.group("pre") or "") + "<hash>", text)


_TEXT = {".tex", ".txt", ".md", ".csv", ".bib", ".yaml", ".svg"}
_FIGURES = {".pdf", ".png"}


def _volatile(key: str) -> bool:
    return key in VOLATILE_KEYS or key.endswith(("_wall_s", "_wall_time_s"))


def round_significant(x: float, digits: int = SIGNIFICANT_DIGITS) -> float | str:
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x == 0.0 or abs(x) < 1e-300:
        return 0.0
    return float(f"{x:.{digits - 1}e}")


def resolution(key: str) -> float:
    """Absolute resolution of a quantity by the unit its name ends with; zero for no unit."""
    return max((r for unit, r in ABSOLUTE_RESOLUTION.items() if key.endswith(unit)), default=0.0)


def _file_hashes(key: str, v: Any) -> bool:
    return (
        key == "files"
        and isinstance(v, dict)
        and all(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) for x in v.values())
    )


def canonical_value(
    v: Any, roots: tuple[str, ...] = (), digits: int = SIGNIFICANT_DIGITS, key: str = ""
) -> Any:
    """The canonical form of a JSON-like value; ``key`` is the name it is stored under."""
    if _file_hashes(key, v):
        return sorted(v)
    if isinstance(v, dict):
        return {
            str(k): canonical_value(x, roots, digits, str(k))
            for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))
            if not _volatile(str(k))
        }
    if isinstance(v, (list, tuple)):
        return [canonical_value(x, roots, digits, key) for x in v]
    if isinstance(v, np.ndarray):
        return [canonical_value(x, roots, digits, key) for x in v.tolist()]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        x = float(v)
        return 0.0 if abs(x) < resolution(key) else round_significant(x, digits)
    if v is None:
        return None
    text = canonical_text(str(v), roots)
    return mask_hashes(text) if key == "caption" else text


def canonical_text(text: str, roots: tuple[str, ...] = ()) -> str:
    for r in roots:
        text = text.replace(r, "$SITEWINDOW_DATA")
    return text


def _table_digest(df: pd.DataFrame, roots: tuple[str, ...], digits: int) -> str:
    h = hashlib.sha256()
    cols = [c for c in sorted(map(str, df.columns)) if not _volatile(c)]
    h.update(json.dumps([cols, len(df)]).encode())
    for c in cols:
        values = df[c].tolist()
        h.update(c.encode())
        h.update(
            json.dumps([canonical_value(x, roots, digits, c) for x in values], default=str).encode()
        )
    return h.hexdigest()


def _csv_table(path: Path) -> tuple[list[str], pd.DataFrame | None]:
    """A comma-separated file as its leading comment lines and its table; no table when it has no
    header."""
    lines = path.read_text().splitlines(keepends=True)
    comments = []
    while lines and lines[0].startswith("#"):
        comments.append(lines.pop(0).rstrip("\n"))
    try:
        return comments, pd.read_csv(io.StringIO("".join(lines)))
    except pd.errors.EmptyDataError:
        return comments, None


def raw_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_kind(path: Path) -> str:
    s = Path(path).suffix.lower()
    if s == ".json":
        return "json"
    if s == ".parquet":
        return "table"
    if s == ".npz":
        return "arrays"
    if s in _FIGURES:
        return "figure"
    return "text" if s in _TEXT else "binary"


def canonical_hash(
    path: Path, roots: tuple[str, ...] = (), digits: int = SIGNIFICANT_DIGITS
) -> str:
    """Canonical content hash of one result file; ``roots`` are the directory spellings that
    stand for the data root inside strings."""
    path = Path(path)
    kind = file_kind(path)
    if kind == "json":
        canon = canonical_value(json.loads(path.read_text()), roots, digits)
        return hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()
    if kind == "table":
        return _table_digest(pd.read_parquet(path), roots, digits)
    if kind == "arrays":
        with np.load(path) as z:
            data = {k: canonical_value(z[k].tolist(), roots, digits, k) for k in sorted(z.files)}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    if path.suffix.lower() == ".csv":
        comments, table = _csv_table(path)
        if table is not None:
            h = hashlib.sha256()
            h.update(json.dumps([mask_hashes(canonical_text(c, roots)) for c in comments]).encode())
            h.update(_table_digest(table, roots, digits).encode())
            return h.hexdigest()
    if kind == "text":
        text = mask_hashes(canonical_text(path.read_text(), roots))
        return hashlib.sha256(text.encode()).hexdigest()
    return raw_hash(path)


__all__ = [
    "ABSOLUTE_RESOLUTION",
    "SIGNIFICANT_DIGITS",
    "VOLATILE_KEYS",
    "canonical_hash",
    "canonical_text",
    "canonical_value",
    "file_kind",
    "mask_hashes",
    "raw_hash",
    "resolution",
    "round_significant",
]

"""The manuscript bibliography generated from the verified reference registry (manual Section
14.3): an entry enters only with a confirmed DOI or with two independent confirmations of its
journal citation recorded in ``data/registry/references.yaml``; the others are listed as excluded."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

REGISTRY = Path("data/registry/references.yaml")


def _verified(entry: dict[str, Any]) -> bool:
    """A confirmed DOI or arXiv identifier (manual Section 18), or two independent confirmations
    of the journal citation (source registry rule)."""
    if entry.get("doi") or entry.get("arxiv"):
        return True
    v = str(entry.get("verification", ""))
    return v.count(";") >= 1 or "multiple" in v.lower()


def _year(citation: str) -> str:
    m = re.search(r"\((\d{4})\)", citation)
    return m.group(1) if m else ""


def _bib_entry(e: dict[str, Any]) -> str:
    from sitewindow.figures.common import tex_text

    key = e["key"]
    cit = tex_text(" ".join(str(e["citation"]).split()).replace("{", "").replace("}", ""))
    fields = [f"  title = {{{{{cit}}}}}"]
    y = _year(cit)
    if y:
        fields.append(f"  year = {{{y}}}")
    if e.get("doi"):
        fields.append(f"  doi = {{{e['doi']}}}")
    if e.get("arxiv"):
        fields.append(f"  eprint = {{{e['arxiv']}}}")
        fields.append("  archiveprefix = {arXiv}")
    fields.append(f"  note = {{verification: {e.get('verification', '')}}}")
    return f"@misc{{{key},\n" + ",\n".join(fields) + "\n}\n"


def generate_bib(out_path: Path | str, registry: Path | str = REGISTRY) -> dict[str, Any]:
    reg = yaml.safe_load(Path(registry).read_text())["references"]
    included, excluded = [], []
    for e in reg:
        (included if _verified(e) else excluded).append(e)
    text = "% Generated from data/registry/references.yaml (verified entries only); do not edit by hand.\n" + "".join(_bib_entry(e) for e in included)
    Path(out_path).write_text(text)
    Path(str(out_path).replace(".bib", "_excluded.txt")).write_text("\n".join(f"{e['key']}: {e.get('verification', '')}" for e in excluded) + ("\n" if excluded else ""))
    return {"included": [e["key"] for e in included], "excluded": [e["key"] for e in excluded], "path": str(out_path)}


__all__ = ["generate_bib"]

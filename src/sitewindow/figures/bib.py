"""The manuscript bibliography generated from the verified reference registry (manual Section
14.3). An entry enters only with a ``record`` block in ``data/registry/references.yaml``: the
bibliographic fields of the publisher record of its DOI (Crossref, DataCite for a data record) or
of its arXiv identifier, stored by ``scripts/verify_references.py`` after that record was found to
agree with the citation. Every other entry is listed as excluded, and a citation of an excluded or
unregistered key is an error of the manuscript check."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

REGISTRY = Path("data/registry/references.yaml")
_ENTRY_TYPES = {"journal-article": "article", "dataset": "misc", "preprint": "misc"}


def verified(entry: dict[str, Any]) -> bool:
    """True when the entry carries the fields of a publisher, data-registry or arXiv record."""
    rec = entry.get("record") or {}
    identifier = entry.get("doi") or entry.get("arxiv")
    return bool(
        identifier and rec.get("source") and rec.get("title") and rec.get("authors") and rec["year"]
    )


def _year(entry: dict[str, Any]) -> str:
    """The year of the issue as cited, else the year of the record (which for some journals is
    the year of first publication online)."""
    m = re.findall(r"\((\d{4})\)", str(entry["citation"]))
    return m[-1] if m else str(entry["record"]["year"])


def _bib_entry(e: dict[str, Any]) -> str:
    from sitewindow.figures.common import tex_text

    rec = e["record"]
    title = tex_text(" ".join(str(e.get("title") or rec["title"]).split()))
    fields = [
        "  author = {" + " and ".join(tex_text(a) for a in rec["authors"]) + "}",
        f"  title = {{{{{title}}}}}",
    ]
    kind = _ENTRY_TYPES.get(str(rec.get("type")), "misc")
    container = tex_text(str(rec.get("container") or ""))
    if kind == "article":
        fields.append(f"  journal = {{{container}}}")
        if rec.get("volume"):
            fields.append(f"  volume = {{{rec['volume']}}}")
        if rec.get("page"):
            fields.append("  pages = {" + str(rec["page"]).replace("-", "--") + "}")
    elif container and container != "arXiv":
        fields.append(f"  howpublished = {{{container}}}")
        if rec.get("page"):
            fields.append("  pages = {" + str(rec["page"]).replace("-", "--") + "}")
    fields.append(f"  year = {{{_year(e)}}}")
    if e.get("doi"):
        fields.append(f"  doi = {{{e['doi']}}}")
    if e.get("arxiv"):
        fields.append(f"  eprint = {{{e['arxiv']}}}")
        fields.append("  archiveprefix = {arXiv}")
    return f"@{kind}{{{e['key']},\n" + ",\n".join(fields) + "\n}\n"


def cited_keys(root: Path | str) -> dict[str, list[str]]:
    """Every key cited in the LaTeX sources below ``root`` with the files citing it."""
    out: dict[str, list[str]] = {}
    for p in sorted(Path(root).rglob("*.tex")):
        if "figures" in p.relative_to(root).parts[:1]:
            continue
        text = re.sub(r"(?<!\\)%.*", "", p.read_text())
        for group in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", text):
            for key in group.split(","):
                out.setdefault(key.strip(), []).append(p.name)
    return out


def unverified_citations(root: Path | str, registry: Path | str = REGISTRY) -> dict[str, list[str]]:
    """Cited keys that are not registered or not verified."""
    ok = {e["key"] for e in yaml.safe_load(Path(registry).read_text())["references"] if verified(e)}
    return {k: v for k, v in cited_keys(root).items() if k not in ok}


def generate_bib(out_path: Path | str, registry: Path | str = REGISTRY) -> dict[str, Any]:
    reg = yaml.safe_load(Path(registry).read_text())["references"]
    included = [e for e in reg if verified(e)]
    excluded = [e for e in reg if not verified(e)]
    text = (
        "% Generated from data/registry/references.yaml (verified entries only); do not edit by hand.\n"
        + "".join(_bib_entry(e) for e in included)
    )
    Path(out_path).write_text(text)
    Path(str(out_path).replace(".bib", "_excluded.txt")).write_text(
        "\n".join(f"{e['key']}: {e.get('verification', '')}" for e in excluded)
        + ("\n" if excluded else "")
    )
    return {
        "included": [e["key"] for e in included],
        "excluded": [e["key"] for e in excluded],
        "path": str(out_path),
    }


__all__ = ["cited_keys", "generate_bib", "unverified_citations", "verified"]

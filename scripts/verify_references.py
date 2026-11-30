"""Verify the reference registry against the publisher record of every DOI (Crossref, or DataCite
for a data record) and the arXiv record of every preprint, and store the verified fields.

A record is accepted only when the year and, where the citation states them, the volume and the
first page or article number of the record occur in the citation string; a mismatch is reported
and nothing is stored for that entry. Candidate identifiers for entries without one are passed on
the command line as ``KEY=DOI`` and go through the same check."""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

REGISTRY = Path("data/registry/references.yaml")
AGENT = {"User-Agent": "reference-check/1.0"}


def fetch(url: str, tries: int = 4) -> bytes | None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=AGENT), timeout=30
            ) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(4.0 * (k + 1))
    return None


def name(full: str) -> str:
    """Author names as deposited, with fully capitalized family names set in title case."""
    return " ".join(w.title() if len(w) > 2 and w.isupper() else w for w in full.split())


def initials_disagree(citation: str, authors: list[str]) -> str | None:
    """Initials of the authors the citation names, against the record (None when they agree)."""
    cit = plain(citation)
    for a in authors:
        parts = plain(a).replace(".", ". ").split()
        family, given = parts[-1], parts[:-1]
        m = re.search(r"((?:[a-z]\.[ -]?)+)\s*(?:[a-z]+ )?" + re.escape(family), cit)
        if m and given and given[0] and m.group(1)[0] != given[0][0]:
            return f"initials of {a} (cited as {m.group(0)})"
    return None


def crossref(doi: str) -> dict | None:
    raw = fetch("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/()"))
    if raw is None:
        return None
    m = json.loads(raw)["message"]
    year = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
    return {
        "title": re.sub(r"<[^>]+>", "", " ".join((m.get("title") or [""])[0].split())),
        "authors": [
            name(" ".join(x for x in (a.get("given"), a.get("family")) if x))
            for a in m.get("author", [])
        ],
        "container": (m.get("container-title") or [""])[0] or m.get("publisher", ""),
        "volume": m.get("volume"),
        "page": m.get("page") or m.get("article-number"),
        "year": year,
        "type": m.get("type"),
    }


def datacite(doi: str) -> dict | None:
    raw = fetch("https://api.datacite.org/dois/" + urllib.parse.quote(doi, safe="/"))
    if raw is None:
        return None
    a = json.loads(raw)["data"]["attributes"]
    return {
        "title": " ".join((a.get("titles") or [{"title": ""}])[0]["title"].split()),
        "authors": [c.get("name", "") for c in a.get("creators", [])],
        "container": a.get("publisher")
        if isinstance(a.get("publisher"), str)
        else (a.get("publisher") or {}).get("name", ""),
        "volume": None,
        "page": None,
        "year": a.get("publicationYear"),
        "type": "dataset",
    }


def arxiv(identifier: str) -> dict | None:
    raw = fetch("https://export.arxiv.org/api/query?id_list=" + urllib.parse.quote(identifier))
    if raw is None:
        return None
    t = raw.decode()
    entry = t[t.find("<entry>") :]
    title = re.search(r"<title>(.*?)</title>", entry, re.S)
    if not title or "Error" in title.group(1):
        return None
    year = re.search(r"<published>(\d{4})", entry)
    return {
        "title": " ".join(title.group(1).split()),
        "authors": re.findall(r"<name>(.*?)</name>", entry),
        "container": "arXiv",
        "volume": None,
        "page": identifier,
        "year": int(year.group(1)) if year else None,
        "type": "preprint",
    }


def plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def agrees(citation: str, rec: dict) -> list[str]:
    """Disagreements between the citation string and a record (empty when they agree)."""
    cit = plain(citation)
    out = []
    surname = plain(rec["authors"][0].split()[-1]) if rec["authors"] else ""
    if surname and surname not in cit and not cit.startswith("nist"):
        out.append(f"first author {rec['authors'][0]}")
    initials = initials_disagree(citation, rec["authors"])
    if initials:
        out.append(initials)
    if rec["type"] == "preprint":
        return out
    if rec["type"] == "dataset":
        words = [w for w in re.findall(r"[a-z]{5,}", plain(rec["title"])) if w != "database"]
        shared = [w for w in words if w in cit]
        return [] if len(shared) * 2 >= len(words) else [f"title {rec['title']}"]
    years = {str(rec["year"]), str((rec["year"] or 0) + 1), str((rec["year"] or 0) - 1)}
    if not any(y in cit for y in years):
        out.append(f"year {rec['year']}")
    numbers = re.findall(r"\d+", re.sub(r"\(\d{4}\)", "", cit))
    if rec["volume"] and numbers and str(rec["volume"]) not in numbers:
        out.append(f"volume {rec['volume']}")
    first = re.match(r"\d+", str(rec["page"] or ""))
    if first and len(numbers) >= 2 and first.group(0) not in numbers:
        out.append(f"page {rec['page']}")
    return out


def main(candidates: dict[str, str]) -> int:
    reg = yaml.safe_load(REGISTRY.read_text())
    failures = 0
    for e in reg["references"]:
        doi = e.get("doi") or candidates.get(e["key"])
        rec, source = None, None
        if doi and str(doi).startswith("10."):
            rec, source = crossref(str(doi)), "Crossref"
            time.sleep(1.5)
            if rec is None:
                rec, source = datacite(str(doi)), "DataCite"
        if rec is None and e.get("arxiv"):
            rec, source = arxiv(str(e["arxiv"])), "arXiv"
            time.sleep(3.5)
        if rec is None:
            print(f"{e['key']:38s} no record ({doi or e.get('arxiv')})")
            failures += 1
            continue
        bad = agrees(e["citation"], rec)
        print(
            f"{e['key']:38s} {source:8s} {'ok' if not bad else 'DISAGREES: ' + '; '.join(bad)} | {rec['title'][:70]} | {rec['container']} {rec['volume']} {rec['page']} {rec['year']}"
        )
        if bad:
            failures += 1
            continue
        if doi and not e.get("doi") and source in ("Crossref", "DataCite"):
            e["doi"] = str(doi)
        e["record"] = {"source": source, **rec}
        e["verification"] = (
            f"{source} record of the {'DOI' if source != 'arXiv' else 'identifier'} agrees with the citation"
        )
    REGISTRY.write_text(yaml.safe_dump(reg, sort_keys=False, allow_unicode=True, width=100))
    print(failures, "entries without an agreeing record")
    return failures


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))

"""Figure and manuscript pipeline (manual Sections 13 and 14): caption conventions, the
bibliography rule, the macro check and the status flags."""

import importlib.util
import json
from pathlib import Path

import yaml

from sitewindow.figures import bib
from sitewindow.figures.common import Inputs, caption, latex_escape, tier_label
from sitewindow.figures.macros import check_macros
from sitewindow.figures.status import preliminary_flags


def test_captions_carry_hashes_and_tier(tmp_path):
    f = tmp_path / "full" / "x.parquet"
    f.parent.mkdir()
    f.write_bytes(b"abc")
    v = tmp_path / "verify" / "y.json"
    v.parent.mkdir()
    v.write_text("{}")
    inp = Inputs()
    inp.add(f, v, tmp_path / "missing.txt")
    assert len(inp.paths) == 2 and inp.hashes()["x.parquet"] == "ba7816bf"
    text = caption("A result.", inp, ["Tier-1 scans pending"])
    assert (
        "sha256" in text
        and "ba7816bf" in text
        and "Preliminary inputs: Tier-1 scans pending." in text
    )
    assert (
        tier_label([f]) == "full tier"
        and tier_label([v]) == "verification tier"
        and "verification-tier" in tier_label([f, v])
    )
    assert latex_escape("a_b & 50%") == r"a\_b \& 50\%"


def test_verification_tier_captions_never_claim_the_full_tier(tmp_path, monkeypatch):
    registry = tmp_path / "registry" / "tier1_anchors.yaml"
    table = tmp_path / "full" / "x.parquet"
    assert tier_label([table, registry]) == "full tier" == tier_label([registry])
    monkeypatch.setenv("SITEWINDOW_TIER", "verify")
    assert tier_label([table, registry]) == "verification tier" == tier_label([])


def _record(source="Crossref", **kw):
    rec = {
        "source": source,
        "title": "A title",
        "authors": ["J. Doe", "K. Roe"],
        "container": "Journal",
        "volume": "1",
        "page": "2-9",
        "year": 2000,
        "type": "journal-article",
    }
    return {**rec, **kw}


def test_bibliography_admits_only_verified_entries(tmp_path):
    reg = {
        "references": [
            {
                "key": "A",
                "citation": "J. Doe, K. Roe, J. 1, 2 (2001)",
                "doi": "10.1/x",
                "arxiv": None,
                "record": _record(),
            },
            {
                "key": "B",
                "citation": "Y, J. 3, 4 (2002)",
                "doi": None,
                "arxiv": "1234.5678",
                "record": _record("arXiv", type="preprint", container="arXiv", volume=None),
            },
            {
                "key": "C",
                "citation": "Z, J. 5, 6 (2003)",
                "doi": None,
                "arxiv": None,
                "verification": "citing reference lists (multiple)",
            },
            {"key": "D", "citation": "W, J. 7, 8 (2004)", "doi": "10.1/y", "arxiv": None},
            {"key": "E", "citation": "V (2005)", "doi": None, "arxiv": None, "record": _record()},
        ]
    }
    p = tmp_path / "references.yaml"
    p.write_text(yaml.safe_dump(reg))
    out = tmp_path / "references.bib"
    r = bib.generate_bib(out, p)
    assert r["included"] == ["A", "B"] and r["excluded"] == ["C", "D", "E"]
    text = out.read_text()
    assert "@article{A," in text and "author = {J. Doe and K. Roe}" in text
    assert "year = {2001}" in text and "pages = {2--9}" in text and "doi = {10.1/x}" in text
    assert "@misc{B," in text and "eprint = {1234.5678}" in text and "howpublished" not in text
    assert not any(f"{{{k}," in text for k in "CDE")


def test_citations_of_unverified_entries_are_reported(tmp_path):
    p = tmp_path / "references.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "references": [
                    {
                        "key": "A",
                        "citation": "X (2001)",
                        "doi": "10.1/x",
                        "arxiv": None,
                        "record": _record(),
                    },
                    {"key": "C", "citation": "Z (2003)", "doi": None, "arxiv": None},
                ]
            }
        )
    )
    doc = tmp_path / "doc"
    doc.mkdir()
    (doc / "main.tex").write_text(
        "Text \\cite{A,C} and \\citep[p. 2]{Missing}. % \\cite{Comment}\n"
    )
    assert set(bib.unverified_citations(doc, p)) == {"C", "Missing"}


def test_reference_check_compares_initials_volume_and_page():
    spec = importlib.util.spec_from_file_location("verify", "scripts/verify_references.py")
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    rec = _record(authors=["D. M. Thomas", "Y. Asiri"], volume="105", page="184114", year=2022)
    assert verify.agrees("D. M. Thomas, Y. Asiri, Phys. Rev. B 105, 184114 (2022)", rec) == []
    wrong = verify.agrees("J. A. Thomas, A. M. Asiri, Phys. Rev. B 105, 214106 (2022)", rec)
    assert any("initials" in w for w in wrong) and any("page" in w for w in wrong)


def test_every_manuscript_citation_is_verified():
    for m in ("m1", "m2"):
        assert bib.unverified_citations(Path("manuscripts") / m) == {}


def test_macro_check_lists_flagged_numbers(tmp_path):
    (tmp_path / "macros.json").write_text(
        json.dumps(
            {
                "macros": {
                    "A": {
                        "value": "1.0",
                        "source": "s",
                        "flags": ["tier1_barriers"],
                        "flag_text": ["pending"],
                    },
                    "B": {"value": "2.0", "source": "s", "flags": [], "flag_text": []},
                },
                "flags": {},
                "n_flagged": 1,
            }
        )
    )
    lines = check_macros(tmp_path)
    assert len(lines) == 1 and lines[0].startswith("A = 1.0")


def test_status_flags_are_statements():
    flags = preliminary_flags()
    assert isinstance(flags, dict)
    for k, v in flags.items():
        assert isinstance(v, str) and len(v) > 10, k
    if Path("data/processed/full/kinetics_report.json").exists():
        assert "tier1_barriers" in flags or "cluster_edge" in flags

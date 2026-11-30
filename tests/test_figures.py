"""Figure and manuscript pipeline (manual Sections 13 and 14): caption conventions, the
bibliography rule, the macro check and the status flags."""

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
    assert "sha256" in text and "ba7816bf" in text and "Preliminary inputs: Tier-1 scans pending." in text
    assert tier_label([f]) == "full tier" and tier_label([v]) == "verification tier" and "verification-tier" in tier_label([f, v])
    assert latex_escape("a_b & 50%") == r"a\_b \& 50\%"


def test_bibliography_admits_only_verified_entries(tmp_path):
    reg = {"references": [
        {"key": "A", "citation": "X, J. 1, 2 (2001)", "doi": "10.1/x", "arxiv": None, "verification": "publisher"},
        {"key": "B", "citation": "Y, J. 3, 4 (2002)", "doi": None, "arxiv": "1234.5678", "verification": "arXiv"},
        {"key": "C", "citation": "Z, J. 5, 6 (2003)", "doi": None, "arxiv": None, "verification": "citing reference lists (multiple)"},
        {"key": "D", "citation": "W, J. 7, 8 (2004)", "doi": None, "arxiv": None, "verification": "journal header in open copy"},
    ]}
    p = tmp_path / "references.yaml"
    p.write_text(yaml.safe_dump(reg))
    out = tmp_path / "references.bib"
    r = bib.generate_bib(out, p)
    assert r["included"] == ["A", "B", "C"] and r["excluded"] == ["D"]
    text = out.read_text()
    assert "@misc{A," in text and "doi = {10.1/x}" in text and "year = {2002}" in text and "D," not in text.split("@misc{C")[0].replace("@misc{A,", "").replace("@misc{B,", "")


def test_macro_check_lists_flagged_numbers(tmp_path):
    (tmp_path / "macros.json").write_text(json.dumps({"macros": {"A": {"value": "1.0", "source": "s", "flags": ["tier1_barriers"], "flag_text": ["pending"]}, "B": {"value": "2.0", "source": "s", "flags": [], "flag_text": []}}, "flags": {}, "n_flagged": 1}))
    lines = check_macros(tmp_path)
    assert len(lines) == 1 and lines[0].startswith("A = 1.0")


def test_status_flags_are_statements():
    flags = preliminary_flags()
    assert isinstance(flags, dict)
    for k, v in flags.items():
        assert isinstance(v, str) and len(v) > 10, k
    if Path("data/processed/full/kinetics_report.json").exists():
        assert "tier1_barriers" in flags or "cluster_edge" in flags

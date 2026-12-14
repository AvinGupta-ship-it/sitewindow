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


def _statement_inputs(theta_opt, mixture_outcome, mixed_outcome, b5_passed, peaks):
    """A stand-in for ``figures.data.Results`` holding only what the generated statements read."""
    from types import SimpleNamespace

    import pandas as pd

    pop = pd.DataFrame(
        {
            "window": ["W4_573", "W4_573", "W1"],
            "p_admissible": [1.0, 1.0, 1.0],
            "p_mixture_bound_holds": [1.0, 1.0, 1.0],
            "D_mixture_q50": [0.002, 0.0, 0.0],
            "D_best_single_class_q50": [0.03, 0.01, 0.0],
        }
    )
    rel = {"q05": 1e-9, "q50": 0.36, "q95": 1.96}
    opt = {
        "theta_optimum": theta_opt,
        "D_dischargeable_at_optimum": {"q05": 0.0, "q50": 0.19 if theta_opt else 0.0, "q95": 0.21},
        "theta_optimum_released": 1.0 if theta_opt is None else 0.25,
        "D_released_at_optimum": rel,
    }
    h6 = {
        "status": "supported" if mixture_outcome == "holds" else "not tested",
        "clauses": {
            "mixture_bound": {
                "outcome": mixture_outcome,
                "n_conditions": 3,
                "n_conditions_both_medians_zero": 1 if mixture_outcome == "holds" else 3,
            },
            "mixed_class": {"outcome": mixed_outcome},
        },
    }
    return SimpleNamespace(
        hypotheses={"H6": h6},
        population_capacity=pop,
        coverage_optimum={"classes": {"basal": {"W4_473": opt}}},
        kinetics_report={
            "coverage_regimes": {
                "basal": {
                    "dilute": {"release_fraction_at_window": {"q50": 0.022}},
                    "saturated": {"release_fraction_at_window": {"q50": 0.047}},
                }
            }
        },
        validation={
            "benchmarks": [
                {
                    "id": "B5",
                    "passed": b5_passed,
                    "predicted": {
                        "isotopes": {
                            "H": {
                                "peak_median_K": peaks,
                                "reference_K": [445.0, 560.0],
                                "p_within_tolerance": [0.19, 0.05],
                            }
                        }
                    },
                }
            ]
        },
    )


def test_generated_statements_follow_the_results():
    """The coverage, H6 and B5 sentences state an undefined optimum, an informative or vacuous
    clause and a peak outside the tolerance as such (manual C7 and Section 14)."""
    from sitewindow.figures.statements import STATEMENTS

    R = _statement_inputs(None, "holds", "not tested", False, [580.0, 768.0])
    assert "no optimum" in STATEMENTS["BasalCoverageStatement"](R)
    assert "largest at saturation" in STATEMENTS["BasalCoverageDiscussion"](R)
    mix = STATEMENTS["HsixMixtureStatement"](R)
    assert "In 1 of the 3" in mix and "in the other 2, all in W4 at 573 K" in mix and "holds" in mix
    assert "mixture-bound clause alone" in STATEMENTS["HsixSynergyStatement"](R)
    assert "lie outside" in STATEMENTS["BfiveStatement"](R) and STATEMENTS["BfiveStatement"](
        R
    ).endswith("fails")

    R = _statement_inputs(0.025, "not tested", "not tested", None, [476.0, 530.0])
    assert "peaks at θ = 0.025" in STATEMENTS["BasalCoverageStatement"](R)
    assert "peaks at low coverage" in STATEMENTS["BasalCoverageDiscussion"](R)
    assert STATEMENTS["HsixMixtureStatement"](R).endswith("is therefore not tested")
    assert STATEMENTS["HsixSynergyStatement"](R).endswith("(H6 not tested)")
    assert "lie within" in STATEMENTS["BfiveStatement"](R) and "undecided" in STATEMENTS[
        "BfiveStatement"
    ](R)


def test_anchor_flag_counts_chemisorption_and_physisorption_anchors(tmp_path, monkeypatch):
    from sitewindow.figures import status

    data = tmp_path / "data"
    (data / "registry").mkdir(parents=True)
    (data / "registry" / "tier1_anchors.yaml").write_text(
        yaml.safe_dump(
            {"anchors": [{"id": i} for i in range(3)], "physisorption_anchors": [{"id": 0}]}
        )
    )
    full = data / "processed" / "full"
    full.mkdir(parents=True)
    (full / "calibration_report.json").write_text(
        json.dumps({"anchors": {"n_anchor_configurations": 2}})
    )
    (data / "processed" / "tier1").mkdir()
    (data / "processed" / "tier1" / "anchors_manifest_tier1.json").write_text(
        json.dumps({"n_physisorption_anchors": 1})
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SITEWINDOW_DATA", str(data))
    monkeypatch.setattr(status, "ROOT", full)
    assert status.preliminary_flags()["anchors"] == (
        "Tier-1 anchors: 2 of 3 chemisorption and 1 of 1 physisorption computed; "
        "the calibration is rerun as they land"
    )

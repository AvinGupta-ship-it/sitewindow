"""Reproducibility workflow (manual Section 12): canonical hashes, tier labels, manifests, the plan
of the verification tier, and the comparison of a regeneration with the stored reference."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sitewindow import paths
from sitewindow.reproduce import manifest as mf
from sitewindow.reproduce import workflow as wf
from sitewindow.reproduce.canonical import canonical_hash, round_significant

REFERENCE = Path("data/registry/reproduction_verify.json")
REGENERATED = Path(os.environ.get("SITEWINDOW_REPRODUCTION", "data/reproduction/verify"))


def test_rounding_keeps_significant_digits_and_marks_non_finite():
    assert round_significant(1.23456789) == 1.23457
    assert round_significant(-1.23456789e-12) == -1.23457e-12
    assert round_significant(float("nan")) == "nan" and round_significant(float("inf")) == "inf"
    assert round_significant(0.0) == 0.0


def test_json_hash_ignores_order_wall_time_and_root_but_not_numbers(tmp_path):
    a, b, c = (tmp_path / f"{x}.json" for x in "abc")
    a.write_text(json.dumps({"x": 1.0000000001, "wall_s": 3.0, "path": "/one/root/f", "n": [1, 2]}))
    b.write_text(json.dumps({"n": [1, 2], "path": "/two/root/f", "x": 1.0, "wall_s": 9.0}))
    c.write_text(json.dumps({"n": [1, 2], "path": "/two/root/f", "x": 1.001, "wall_s": 9.0}))
    ha = canonical_hash(a, ("/one/root",))
    assert ha == canonical_hash(b, ("/two/root",)) != canonical_hash(c, ("/two/root",))


def test_numerical_zeros_and_byte_hashes_of_listed_files_are_not_results(tmp_path):
    a, b, c = (tmp_path / f"{x}.json" for x in "abc")
    base = {"offset_eV": 0.0, "max_force_eV_A": 9.1e-12, "total_muB": 4.0e-6, "rate": 2.0e-25}
    a.write_text(json.dumps({**base, "files": {"t.parquet": "0" * 64}}))
    b.write_text(
        json.dumps(
            {**base, "offset_eV": -5.5e-17, "total_muB": 1e-6, "files": {"t.parquet": "1" * 64}}
        )
    )
    assert canonical_hash(a) == canonical_hash(b)
    for change in ({"rate": 3.0e-25}, {"offset_eV": 2.0e-6}, {"total_muB": 2.0e-4}):
        c.write_text(json.dumps({**base, **change, "files": {"t.parquet": "0" * 64}}))
        assert canonical_hash(c) != canonical_hash(a), change
    c.write_text(json.dumps({**base, "files": {"u.parquet": "0" * 64}}))
    assert canonical_hash(c) != canonical_hash(a)
    a.write_text(
        json.dumps([{"caption": "Rate 1.5; inputs x.json 0a1b2c3d", "config_hash": "0a1b2c3d"}])
    )
    b.write_text(
        json.dumps([{"caption": "Rate 1.5; inputs x.json ffffffff", "config_hash": "0a1b2c3d"}])
    )
    c.write_text(
        json.dumps([{"caption": "Rate 1.5; inputs x.json 0a1b2c3d", "config_hash": "ffffffff"}])
    )
    assert canonical_hash(a) == canonical_hash(b) != canonical_hash(c)
    df = pd.DataFrame({"value_eV": [0.0, 1.0]})
    df.to_parquet(tmp_path / "a.parquet")
    df.assign(value_eV=[1e-13, 1.0]).to_parquet(tmp_path / "b.parquet")
    assert canonical_hash(tmp_path / "a.parquet") == canonical_hash(tmp_path / "b.parquet")


def test_table_hash_ignores_column_order_and_compression(tmp_path):
    df = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"], "wall_s": [1.0, 2.0]})
    df.to_parquet(tmp_path / "a.parquet", compression="snappy")
    df[["b", "a"]].assign(wall_s=7.0).to_parquet(tmp_path / "b.parquet", compression="gzip")
    df.assign(a=[1.0, 2.0]).to_parquet(tmp_path / "c.parquet")
    ha = canonical_hash(tmp_path / "a.parquet")
    assert ha == canonical_hash(tmp_path / "b.parquet")
    assert ha != canonical_hash(tmp_path / "c.parquet")


def test_text_hash_masks_result_hashes(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("value 1.5; inputs x.parquet 0a1b2c3d")
    b.write_text("value 1.5; inputs x.parquet ffffffff")
    assert canonical_hash(a) == canonical_hash(b)


def test_text_hash_keeps_decimals_and_csv_numbers_are_rounded(tmp_path):
    a, b = tmp_path / "a.tex", tmp_path / "b.tex"
    a.write_text("0.12345678 and x.\\allowbreak{}json 0a1b2c3d.")
    b.write_text("0.12345679 and x.\\allowbreak{}json 0a1b2c3d.")
    assert canonical_hash(a) != canonical_hash(b)
    b.write_text("0.12345678 and x.\\allowbreak{}json 01234567.")
    assert canonical_hash(a) == canonical_hash(b)
    # Eight digits that are not written as a hash are content.
    a.write_text("fluence 10000000; doi 10.1038/386377a0")
    b.write_text("fluence 20000000; doi 10.1038/386377a0")
    assert canonical_hash(a) != canonical_hash(b)
    b.write_text("fluence 10000000; doi 10.1038/386377a1")
    assert canonical_hash(a) != canonical_hash(b)
    a, b, c, d = (tmp_path / f"{x}.csv" for x in "abcd")
    a.write_text("# verification tier\nx,name\n0.30000000000000004,u # v\n")
    b.write_text("# verification tier\nx,name\n0.3,u # v\n")
    c.write_text("# verification tier\nx,name\n0.3001,u # v\n")
    d.write_text("# verification tier\nx,name\n0.3,u # w\n")
    assert canonical_hash(a) == canonical_hash(b)
    assert len({canonical_hash(f) for f in (b, c, d)}) == 3
    a.write_text("# verification tier\n")
    b.write_text("")
    assert canonical_hash(a) != canonical_hash(b)


def test_every_kind_of_result_file_can_carry_the_label(tmp_path):
    (tmp_path / "o.json").write_text('{"a": 1}')
    (tmp_path / "l.json").write_text('[{"a": 1}, {"a": 2}]')
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "t.parquet")
    (tmp_path / "t.csv").write_text("a,b\n1,2\n")
    (tmp_path / "m.tex").write_text("\\newcommand{\\A}{1}\n")
    (tmp_path / "r.md").write_text("# Report\n")
    np.savez(tmp_path / "a.npz", x=np.array([1.0, 2.0]))
    for p in sorted(tmp_path.iterdir()):
        assert mf.label_file(p, "verify", text=True), p.name
        before = p.read_bytes()
        assert mf.label_file(p, "verify", text=True) and p.read_bytes() == before
        assert not mf.carries_label(p, "full")
    assert json.loads((tmp_path / "o.json").read_text())["a"] == 1
    assert pd.read_parquet(tmp_path / "t.parquet")["a"].tolist() == [1]
    assert pd.read_csv(tmp_path / "t.csv", comment="#")["b"].tolist() == [2]
    assert np.load(tmp_path / "a.npz")["x"].tolist() == [1.0, 2.0]
    np.savez(tmp_path / "b.npz", x=np.array([1.0 + 1e-12, 2.0]))
    mf.label_file(tmp_path / "b.npz", "verify")
    assert canonical_hash(tmp_path / "a.npz") == canonical_hash(tmp_path / "b.npz")


def test_manifest_is_written_beside_every_output_set_and_compared(tmp_path):
    def regenerate(root: Path, value: float) -> dict:
        d = root / "processed" / "verify" / "evaluation"
        d.mkdir(parents=True)
        (d / "r.json").write_text(json.dumps({"x": value, "wall_s": value}))
        (d / "f.png").write_bytes(str(value).encode())
        mf.label_file(d / "r.json", "verify")
        common = {
            "isodb_commit": "c",
            "settings_sha256": "s",
            "platform_signature": "p",
            "settings": {},
            "seeds": {"global": 0},
            "dependency_lock": {"sha256": "l"},
            "hardware": mf.hardware(),
            "stages": {},
            "wall_s": 1.0,
        }
        return mf.reference(mf.write_manifests(root, "verify", common))

    a = regenerate(tmp_path / "a", 1.0)
    b = regenerate(tmp_path / "b", 1.0)
    c = regenerate(tmp_path / "c", 2.0)
    m = json.loads((tmp_path / "a/processed/verify/evaluation" / mf.MANIFEST).read_text())
    assert m["tier_label"] == "verification tier" and m["files"]["r.json"]["labelled"]
    for key in ("isodb_commit", "dependency_lock", "seeds", "settings_sha256", "package_version"):
        assert key in m
    assert mf.compare(a, b) == []
    assert mf.compare(a, c) == [
        "verify/evaluation/f.png: figure differs",
        "verify/evaluation/r.json: json differs",
    ]
    other = {**c, "platform_signature": "q"}
    assert mf.compare(a, other) == ["verify/evaluation/r.json: json differs"]


def test_hardware_record_names_no_host_or_user():
    text = json.dumps(mf.hardware()).lower()
    for name in (os.environ.get("USER", ""), os.uname().nodename):
        assert not name or name.lower() not in text


def test_verify_plan_covers_every_component_and_reads_nothing_of_the_full_tier(tmp_path):
    cfg = wf.load_settings("verify")
    s = wf.ReproduceSettings(root=tmp_path)
    plan = wf.stages(cfg, s, wf.derived_configs(cfg, tmp_path))
    names = [p.name for p in plan]
    assert names.index("landscape") < names.index("calibrate") < names.index("kinetics")
    assert names.index("kinetics") < names.index("evaluate") < names.index("figures_m1")
    for p in plan:
        assert not any("processed/full" in a for a in p.argv), p.name
        assert "full" not in p.argv, p.name
    env = wf.environment(s)
    assert env["SITEWINDOW_TIER"] == "verify" and env["SITEWINDOW_DATA"] == str(tmp_path)
    assert env["PYTHONHASHSEED"] == "0" and env["OMP_NUM_THREADS"] == "1"


def test_a_stage_without_its_engine_is_recorded_not_regenerated(tmp_path):
    s = wf.ReproduceSettings(root=tmp_path, gpaw=None)
    r = wf.run_stage(wf.Stage("t1", ("tier1", "anchors"), engine="gpaw", optional=True), s, {})
    assert r["status"] == "not_regenerated" and "gpaw" in r["reason"]
    with pytest.raises(RuntimeError):
        wf.run_stage(wf.Stage("x", ("theory-tables",), engine="no_such_engine"), s, {})


def test_stages_run_after_what_they_read_and_the_labels_precede_the_figures(tmp_path, monkeypatch):
    cfg = wf.load_settings("verify")
    s = wf.ReproduceSettings(root=tmp_path, workers=3)
    plan = wf.stages(cfg, s, wf.derived_configs(cfg, tmp_path))
    names = {p.name for p in plan}
    assert all(set(p.after) <= names for p in plan)
    order: list[str] = []
    monkeypatch.setattr(
        wf, "run_stage", lambda p, *_: (order.append(p.name), {"status": "regenerated"})[1]
    )
    monkeypatch.setattr(wf, "_label_outputs", lambda s, text=False: order.append("label"))
    done: dict = {"theory": {"status": "regenerated"}}
    wf.run_plan(plan, s, {}, done, tmp_path / "stages.json")
    assert "theory" not in order and set(done) == names
    for p in plan:
        for d in p.after:
            if d in order:
                assert order.index(d) < order.index(p.name), (d, p.name)
    assert order.index("label") > order.index("validate")
    assert order.index("label") < order.index("figures_m1") and order[-1] == "label"


def test_result_paths_follow_the_tier(monkeypatch):
    monkeypatch.setenv("SITEWINDOW_DATA", "root")
    monkeypatch.setenv("SITEWINDOW_TIER", "verify")
    assert paths.results() == Path("root/processed/verify")
    assert paths.registry() == Path("data/registry")
    monkeypatch.setenv("SITEWINDOW_TIER", "draft")
    with pytest.raises(ValueError):
        paths.results()


@pytest.mark.skipif(not REFERENCE.exists(), reason="no stored reference")
def test_closed_form_outputs_match_the_stored_reference(tmp_path):
    """The stages that need no external data or engine are regenerated and matched on every run."""
    ref = json.loads(REFERENCE.read_text())
    s = wf.ReproduceSettings(root=tmp_path / "verify", niceness=0)
    cfg = wf.load_settings("verify")
    wf.prepare_root(s)
    plan = wf.stages(cfg, s, wf.derived_configs(cfg, s.root))
    env = wf.environment(s)
    for p in plan:
        if p.name in ("theory", "knockon"):
            assert wf.run_stage(p, s, env)["status"] == "regenerated"
    wf._label_outputs(s, text=True)
    records = mf.file_records(s.root / "processed" / "verify", s.root, "verify")
    assert {"theory_window_tables.parquet", "knockon_formulations.json"} <= set(records)
    for name, r in records.items():
        stored = ref["sets"]["verify"][name]
        assert r["labelled"] and r["canonical_sha256"] == stored["canonical_sha256"], name


@pytest.mark.skipif(
    not (REFERENCE.exists() and (REGENERATED / "processed").is_dir()),
    reason="no regenerated verification tier",
)
def test_regenerated_verification_tier_matches_the_stored_reference():
    """The last complete regeneration on disk: the files still have the hashes of their manifests,
    and the manifests match the stored reference."""
    manifests = {}
    processed = REGENERATED / "processed"
    for d in mf.output_sets(processed):
        stored = json.loads((d / mf.MANIFEST).read_text())
        assert stored["files"] == mf.file_records(d, REGENERATED, "verify"), d
        assert all(r["labelled"] for r in stored["files"].values()), d
        manifests[stored["output_set"]] = stored
    ref = json.loads(REFERENCE.read_text())
    assert mf.compare(ref, mf.reference(manifests)) == []


# One file of every kind the comparator hashes, with the parts its rule masks (wall times, data
# roots, result-file hashes, byte hashes of listed files, zeros below the resolution of their unit).
def _write_outputs(d: Path, root: Path, volatile: float) -> None:
    d.mkdir(parents=True)
    (d / "r.json").write_text(
        json.dumps(
            {
                "rates": [{"k": 2.5e-3, "barrier_eV": 0.84}],
                "offset_eV": 1.0e-9 * volatile,
                "name": "basal",
                "path": f"{root}/processed/x.parquet",
                "wall_s": volatile,
                "files": {"t.parquet": f"{int(volatile):064d}"},
                "caption": f"Rate 1.5; n 10000000; inputs t.parquet {int(volatile):08d}",
            }
        )
    )
    pd.DataFrame(
        {"value_eV": [0.84, 1.0e-9 * volatile], "site": ["a", "b"], "wall_s": [volatile, 1.0]}
    ).to_parquet(d / "t.parquet")
    (d / "t.csv").write_text("# verification tier; cutoff 500 eV\nx,name\n0.3,u\n")
    np.savez(d / "a.npz", x=np.array([1.0, 2.0]), n=np.array([3, 4]))
    (d / "f.caption.txt").write_text(
        f"Release 0.08 at 473 K; inputs t.parquet {int(volatile):08d}; root {root}\n"
    )
    (d / "m.tex").write_text(
        f"% verification tier\n\\newcommand{{\\Bt}}{{0.140}}\n"
        f"t.\\allowbreak{{}}parquet {int(volatile):08d}; files with combined hash "
        f"{int(volatile):08d}\n"
    )
    (d / "v.md").write_text("| benchmark | value |\n| B2 | 0.140 |\n")
    (d / "references.bib").write_text("@article{a,\n  doi = {10.1038/386377a0}\n}\n")
    (d / "s.yaml").write_text("cutoff_eV: 500\n")
    (d / "w.svg").write_text('<svg><rect x="1.5" y="2"/></svg>\n')
    (d / "f.pdf").write_bytes(b"%PDF-1.4 figure 1")
    (d / "f.png").write_bytes(b"\x89PNG figure 1")
    (d / "s.extxyz").write_text("1\nlattice\nH 0.0 0.0 1.1\n")


# Every mutation alters one value outside the masked parts, by more than the rounding resolution.
MUTATIONS = {
    "r.json": [("0.84", "0.8401"), ('"basal"', '"edge"'), ("Rate 1.5", "Rate 1.6"),
               ("n 10000000", "n 10000001"), ("0.0025", "0.00025")],
    "t.parquet": [("value_eV", 0, 0.8401), ("site", 1, "c")],
    "t.csv": [("0.3,u", "0.31,u"), ("500 eV", "400 eV")],
    "a.npz": [("x", 1, 2.001), ("n", 0, 5)],
    "f.caption.txt": [("0.08", "0.09"), ("473 K", "573 K")],
    "m.tex": [("0.140", "0.141")],
    "v.md": [("0.140", "0.150")],
    "references.bib": [("386377a0", "386377a1")],
    "s.yaml": [("500", "550")],
    "w.svg": [('x="1.5"', 'x="1.6"')],
    "f.pdf": [("figure 1", "figure 2")],
    "f.png": [("figure 1", "figure 2")],
    "s.extxyz": [("1.1", "1.2")],
}  # fmt: skip


def _mutate(path: Path, change: tuple) -> None:
    if path.suffix == ".parquet":
        col, row, value = change
        df = pd.read_parquet(path)
        df.loc[row, col] = value
        df.to_parquet(path)
    elif path.suffix == ".npz":
        key, i, value = change
        with np.load(path) as z:
            arrays = {k: z[k].copy() for k in z.files}
        arrays[key][i] = value
        np.savez(path, **arrays)
    else:
        old, new = (x.encode() for x in change)
        data = path.read_bytes()
        assert data.count(old) == 1, (path.name, change)
        path.write_bytes(data.replace(old, new))


def _reference(root: Path) -> dict:
    common = {
        "isodb_commit": "c",
        "settings_sha256": "s",
        "platform_signature": "p",
        "settings": {},
        "seeds": {"global": 0},
        "dependency_lock": {"sha256": "l"},
        "hardware": mf.hardware(),
        "stages": {},
        "wall_s": 1.0,
    }
    return mf.reference(mf.write_manifests(root, "verify", common))


def test_comparator_reports_one_altered_value_in_every_kind_of_output(tmp_path):
    """Mutation test of the comparison rule (manual Section 12): an unaltered regeneration that
    differs only in masked parts matches, and one altered value in any file is reported for that
    file and no other."""
    base = tmp_path / "base"
    _write_outputs(base / "processed" / "verify" / "set", base, volatile=1.0)
    ref = _reference(base)
    kinds = {f: r["kind"] for f, r in ref["sets"]["verify/set"].items()}
    assert set(kinds.values()) == {"json", "table", "text", "arrays", "figure", "binary"}
    assert set(kinds) == set(MUTATIONS)
    same = tmp_path / "same"
    _write_outputs(same / "processed" / "verify" / "set", same, volatile=7.0)
    assert mf.compare(ref, _reference(same)) == []
    reported = 0
    for name, changes in MUTATIONS.items():
        for i, change in enumerate(changes):
            root = tmp_path / f"{name}-{i}"
            d = root / "processed" / "verify" / "set"
            _write_outputs(d, root, volatile=7.0)
            _mutate(d / name, change)
            assert mf.compare(ref, _reference(root)) == [
                f"verify/set/{name}: {kinds[name]} differs"
            ], (name, change)
            reported += 1
    assert reported == sum(len(c) for c in MUTATIONS.values())

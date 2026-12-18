"""Content digest of the evaluation chain's inputs, read by the landing watcher."""

from __future__ import annotations

import json
import os
import time

import pandas as pd

from sitewindow.workflows import chain_inputs as ci


def _write_table(path, values, created="2026-12-17T22:04:20"):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "pathway": ["graphane_pair_recomb", "ortho_recomb"],
            "value_eV": values,
            "created": [created, created],
            "package_version": ["0.9.0", "0.9.0"],
        }
    )
    frame.to_parquet(path, index=False)


def _tree(tmp_path):
    root = tmp_path / "processed"
    _write_table(root / "tier1" / "barriers_full.parquet", [4.030, 1.857])
    (root / "tier1" / "anchors").mkdir(parents=True)
    (root / "tier1" / "anchors" / "basal__para.json").write_text(
        json.dumps({"E_bind_eV": -1.379, "wall_s": 11043.0})
    )
    (root / "full").mkdir(parents=True)
    (root / "full" / "kinetics_report.json").write_text(json.dumps({"B5": 435}))
    return root


def _digest(root, cache=None):
    return ci.digest(ci.manifest(root, cache))


def _touch_later(path):
    later = time.time() + 5
    os.utime(path, (later, later))


def test_chain_outputs_and_non_tables_are_not_inputs():
    assert ci.is_input("tier1/barriers_full.parquet")
    assert ci.is_input("tier1/anchors/basal__graphene_5x5__para.json")
    assert ci.is_input("full/aed/material_001.json")
    assert not ci.is_input("full/kinetics_report.json")
    assert not ci.is_input("full/evaluation/hypotheses.json")
    assert not ci.is_input("full/figures/m1/tables/tab4_bounds.csv")
    assert not ci.is_input("full/sensitivity/channel_3.0A/kinetics_draws.parquet")
    assert not ci.is_input("verify/validation_report.json")
    assert not ci.is_input("superseded/tube_construction/barriers_full.parquet")
    assert not ci.is_input("tier1/anchors/notes.txt")


def test_a_table_rewritten_in_place_with_new_values_changes_the_digest(tmp_path):
    root = _tree(tmp_path)
    before = ci.manifest(root)
    _write_table(root / "tier1" / "barriers_full.parquet", [4.377, 1.857], created="2026-12-18")
    _touch_later(root / "tier1" / "barriers_full.parquet")
    after = ci.manifest(root, before)
    assert ci.digest(after) != ci.digest(before)
    assert ci.changes(before, after) == ["changed tier1/barriers_full.parquet"]


def test_a_table_rewritten_with_the_same_records_keeps_the_digest(tmp_path):
    root = _tree(tmp_path)
    before = ci.manifest(root)
    _write_table(root / "tier1" / "barriers_full.parquet", [4.030, 1.857], created="2026-12-19")
    _touch_later(root / "tier1" / "barriers_full.parquet")
    after = ci.manifest(root, before)
    assert (
        after["tier1/barriers_full.parquet"]["mtime_ns"]
        != (before["tier1/barriers_full.parquet"]["mtime_ns"])
    )
    assert ci.digest(after) == ci.digest(before)
    assert ci.changes(before, after) == []


def test_json_provenance_fields_do_not_count_but_values_do(tmp_path):
    root = _tree(tmp_path)
    before = ci.manifest(root)
    anchor = root / "tier1" / "anchors" / "basal__para.json"
    anchor.write_text(json.dumps({"wall_s": 1.0, "E_bind_eV": -1.379}))
    _touch_later(anchor)
    same = ci.manifest(root, before)
    assert ci.digest(same) == ci.digest(before)
    anchor.write_text(json.dumps({"wall_s": 1.0, "E_bind_eV": -1.380}))
    _touch_later(anchor)
    assert ci.changes(same, ci.manifest(root, same)) == ["changed tier1/anchors/basal__para.json"]


def test_a_chain_output_does_not_change_the_digest(tmp_path):
    root = _tree(tmp_path)
    before = _digest(root)
    (root / "full" / "kinetics_report.json").write_text(json.dumps({"B5": 496}))
    (root / "full" / "evaluation").mkdir()
    (root / "full" / "evaluation" / "hypotheses.json").write_text("{}")
    assert _digest(root) == before


def test_a_new_anchor_record_changes_the_digest(tmp_path):
    root = _tree(tmp_path)
    before = ci.manifest(root)
    (root / "tier1" / "anchors" / "basal__meta.json").write_text(json.dumps({"E_bind_eV": -1.1}))
    after = ci.manifest(root, before)
    assert ci.changes(before, after) == ["added tier1/anchors/basal__meta.json"]


def test_a_table_caught_mid_write_still_registers(tmp_path):
    root = _tree(tmp_path)
    before = ci.manifest(root)
    table = root / "tier1" / "barriers_full.parquet"
    table.write_bytes(table.read_bytes()[:40])
    _touch_later(table)
    after = ci.manifest(root, before)
    assert after["tier1/barriers_full.parquet"]["digest"].startswith("bytes:")
    assert ci.digest(after) != ci.digest(before)


def test_newer_than_and_the_command_line(tmp_path, capsys):
    root = _tree(tmp_path)
    cache = tmp_path / "cache.json"
    assert ci.main(["digest", "--root", str(root), "--cache", str(cache)]) == 0
    first = capsys.readouterr().out.strip()
    base = tmp_path / "base.json"
    base.write_text(cache.read_text())
    stamp = tmp_path / "stamp"
    stamp.write_text("")
    _write_table(root / "tier1" / "barriers_full.parquet", [4.377, 1.857])
    _touch_later(root / "tier1" / "barriers_full.parquet")
    ci.main(["digest", "--root", str(root), "--cache", str(cache)])
    assert capsys.readouterr().out.strip() != first
    ci.main(["changes", "--root", str(root), "--cache", str(cache), "--since", str(base)])
    assert capsys.readouterr().out.split("\n")[0] == "changed tier1/barriers_full.parquet"
    ci.main(["changes", "--root", str(root), "--cache", str(cache), "--newer-than", str(stamp)])
    assert capsys.readouterr().out.strip() == "tier1/barriers_full.parquet"

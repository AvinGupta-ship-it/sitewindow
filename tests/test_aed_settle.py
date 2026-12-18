"""Settling the convergence verdicts that a rerun of the corpus inversion changed (C6, H5)."""

import json

import pandas as pd
import pytest

from sitewindow.experimental import aed, aed_settle


def _table(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "material_id",
            "converged",
            "rhat_max",
            "n_draws",
            "convergence_reasons",
            "n_points",
        ],
    )


def test_flipped_materials_are_those_whose_verdict_changed():
    a = _table(
        [
            ("m1", True, 1.006, 16000, "", 10),
            ("m2", False, 1.53, 32000, "chains_in_distinct_modes:n_m", 12),
            ("m3", True, 1.002, 8000, "", 9),
            ("m4", False, 1.2, 32000, "divergent_transitions", 30),
        ]
    )
    b = _table(
        [
            ("m1", False, 1.028, 32000, "divergent_transitions", 10),
            ("m2", True, 1.006, 32000, "", 12),
            ("m3", True, 1.004, 8000, "", 9),
            ("m4", False, 1.3, 32000, "divergent_transitions", 30),
        ]
    )
    f = aed_settle.flipped_materials(a, b)
    assert [r["material_id"] for r in f] == ["m1", "m2"]
    assert f[0]["archived"]["converged"] and not f[0]["regenerated"]["converged"]
    assert f[0]["n_points"] == 10 and f[1]["regenerated"]["rhat_max"] == pytest.approx(1.006)
    assert [aed_settle.diagnosis(r) for r in f] == ["near_threshold", "distinct_modes"]


def test_every_design_spends_four_times_the_longest_registered_fit():
    longest = 4 * max(aed.DRAWS_SCHEDULE)
    for chains, draws in aed_settle.ALLOCATION.values():
        assert chains * draws == aed_settle.SETTLE_DRAWS == 4 * longest
    assert aed_settle.ALLOCATION["distinct_modes"][0] > aed_settle.ALLOCATION["near_threshold"][0]
    assert aed_settle.SETTLE_SEED > len(aed.DRAWS_SCHEDULE)


def test_verdict_keeps_the_registered_threshold_and_settles_outside_the_band():
    assert aed_settle.settle_verdict(1.003) == (True, True)
    assert aed_settle.settle_verdict(1.007) == (True, False)
    assert aed_settle.settle_verdict(1.0099) == (True, False)
    assert aed_settle.settle_verdict(1.0101) == (False, False)
    assert aed_settle.settle_verdict(1.03) == (False, True)
    assert aed.RHAT_TARGET == 1.01


@pytest.mark.slow
def test_settled_report_replaces_only_the_flipped_fits(tmp_path):
    pytest.importorskip("pymc")
    g = aed.energy_grid()
    sets = [
        aed.synthetic_material(
            aed.planted_weights(g, [(e, 1.0)]),
            g,
            temperatures=(77.0, 87.0),
            seed=k,
            name=f"syn{k}",
        )
        for k, e in enumerate((5.0, 7.0))
    ]
    results = tmp_path / "results"
    aed.run_corpus(sets, results, draws=60, tune=60, chains=2, cores=1, stage1_draws=60)
    archived = pd.read_parquet(results / "aed_corpus.parquet")
    regen = archived.copy()
    flip_id = sets[0].material_id
    regen.loc[regen.material_id == flip_id, "converged"] = ~regen.loc[
        regen.material_id == flip_id, "converged"
    ]
    flipped = aed_settle.flipped_materials(archived, regen)
    assert [f["material_id"] for f in flipped] == [flip_id]
    out, work = tmp_path / "settled", tmp_path / "work"
    small = {"near_threshold": (2, 80), "distinct_modes": (4, 40)}
    report = aed_settle.settle_corpus(sets, flipped, results, out, work, allocation=small, tune=60)
    fit = json.loads((out / "aed" / f"{flip_id}.json").read_text())
    att = fit["diagnostics"]["convergence_attempts"][0]
    assert att["draws"] == 80 and att["chains"] == 2 and att["seed"] == aed_settle.SETTLE_SEED
    assert fit["diagnostics"]["converged"] == (fit["diagnostics"]["rhat_max"] < aed.RHAT_TARGET)
    other = sets[1].material_id
    assert (
        json.loads((results / "aed" / f"{other}.json").read_text())["diagnostics"]["n_draws"]
        == pd.read_parquet(out / "aed_corpus.parquet")
        .set_index("material_id")
        .loc[other, "n_draws"]
    )
    rec = json.loads((out / "settle_record.json").read_text())
    assert rec["n_materials"] == 1 and rec["materials"][0]["design"] == "near_threshold"
    assert report["n_materials"] == 2 and report["settle"]["n_materials"] == 1
    assert json.loads((out / "aed_report.json").read_text())["settle"]["rule"]["band"] == [
        1.005,
        1.02,
    ]


def test_h5_is_stated_on_the_settled_run_beside_the_archived_one():
    from sitewindow.evaluate.hypotheses import h5_statement

    def report(n, above):
        return {"strong_sites_converged": {"n_materials": n, "n_above": above}, "strong_sites": {}}

    archived = report(60, 14)
    alone = h5_statement(archived)
    assert alone["run"] == "archived" and alone["status"].startswith("46 of 60")
    settled = {**report(62, 15), "settle": {"n_materials": 17, "n_converged": 9, "n_settled": 16}}
    both = h5_statement(archived, settled)
    assert both["converged_materials"] == 62 and both["status"].startswith("47 of 62")
    assert both["run"].startswith("settled") and both["settle"]["n_settled"] == 16
    assert both["archived_run"]["converged_materials"] == 60
    assert both["archived_run"]["status"].startswith("46 of 60")

"""Lazy access to the cached result files, recording every file a figure or table reads."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from sitewindow import paths
from sitewindow.figures.common import Inputs

FULL = paths.results()
EVAL = FULL / "evaluation"
VERIFY = paths.results("verify")
TIER1 = paths.processed() / "tier1"
REG = Path("data/registry")


class Results:
    def __init__(self) -> None:
        self.inputs = Inputs()

    def _pq(self, p: Path) -> pd.DataFrame:
        self.inputs.add(p)
        return pd.read_parquet(p)

    def _json(self, p: Path) -> dict[str, Any]:
        self.inputs.add(p)
        return paths.without_label(json.loads(p.read_text())) if p.exists() else {}

    def _yaml(self, p: Path) -> Any:
        self.inputs.add(p)
        return yaml.safe_load(p.read_text()) if p.exists() else {}

    @cached_property
    def class_capacity(self) -> pd.DataFrame:
        return self._pq(EVAL / "class_capacity.parquet")

    @cached_property
    def pareto(self) -> pd.DataFrame:
        return self._pq(EVAL / "pareto.parquet")

    @cached_property
    def window_maps(self) -> pd.DataFrame:
        return self._pq(EVAL / "window_maps.parquet")

    @cached_property
    def theory_tables(self) -> pd.DataFrame:
        return self._pq(EVAL / "theory_window_tables.parquet")

    @cached_property
    def regime(self) -> pd.DataFrame:
        return self._pq(EVAL / "regime_diagram.parquet")

    @cached_property
    def heterogeneity(self) -> pd.DataFrame:
        return self._pq(EVAL / "heterogeneity.parquet")

    @cached_property
    def heterogeneity_thresholds(self) -> pd.DataFrame:
        return self._pq(EVAL / "heterogeneity_thresholds.parquet")

    @cached_property
    def population_capacity(self) -> pd.DataFrame:
        return self._pq(EVAL / "population_capacity.parquet")

    @cached_property
    def counterfactual_barriers(self) -> pd.DataFrame:
        return self._pq(EVAL / "counterfactual_barriers.parquet")

    @cached_property
    def counterfactual_molecular(self) -> pd.DataFrame:
        return self._pq(EVAL / "counterfactual_molecular.parquet")

    @cached_property
    def coverage_map(self) -> pd.DataFrame:
        return self._pq(EVAL / "coverage_map.parquet")

    @cached_property
    def coverage_optimum(self) -> dict[str, Any]:
        return self._json(EVAL / "coverage_optimum.json")

    @cached_property
    def evaluation_report(self) -> dict[str, Any]:
        return self._json(EVAL / "evaluation_report.json")

    @cached_property
    def hypotheses(self) -> dict[str, Any]:
        return self._json(EVAL / "hypotheses.json")

    @cached_property
    def sobol(self) -> dict[str, Any]:
        return self._json(EVAL / "sobol.json")

    @cached_property
    def kinetics_report(self) -> dict[str, Any]:
        return self._json(FULL / "kinetics_report.json")

    @cached_property
    def kinetics_release(self) -> pd.DataFrame:
        return self._pq(FULL / "kinetics_release.parquet")

    @cached_property
    def kinetics_tpd(self) -> pd.DataFrame:
        return self._pq(FULL / "kinetics_tpd.parquet")

    @cached_property
    def kinetics_draws(self) -> pd.DataFrame:
        return self._pq(FULL / "kinetics_draws.parquet")

    @cached_property
    def populations(self) -> pd.DataFrame:
        return self._pq(FULL / "populations.parquet")

    @cached_property
    def populations_report(self) -> dict[str, Any]:
        return self._json(FULL / "populations_report.json")

    @cached_property
    def knockon(self) -> dict[str, Any]:
        return self._json(FULL / "knockon_formulations.json")

    @cached_property
    def calibrated(self) -> pd.DataFrame:
        return self._pq(FULL / "landscape_calibrated.parquet")

    @cached_property
    def calibration_report(self) -> dict[str, Any]:
        return self._json(FULL / "calibration_report.json")

    @cached_property
    def anchors(self) -> pd.DataFrame:
        return self._pq(TIER1 / "anchors_tier1.parquet")

    @cached_property
    def convergence(self) -> dict[str, Any]:
        return self._json(TIER1 / "tier1_convergence_basal_5x5.json")

    @cached_property
    def physisorption(self) -> pd.DataFrame:
        return self._pq(FULL / f"physisorption_{paths.result_tier()}.parquet")

    @cached_property
    def aed_corpus(self) -> pd.DataFrame:
        return self._pq(FULL / "aed_corpus.parquet")

    @cached_property
    def aed_distributions(self) -> pd.DataFrame:
        return self._pq(FULL / "aed_distributions.parquet")

    @cached_property
    def aed_report(self) -> dict[str, Any]:
        return self._json(FULL / "aed_report.json")

    @cached_property
    def isosteric(self) -> pd.DataFrame:
        return self._pq(FULL / "isosteric_heats_summary.parquet")

    @cached_property
    def molecular_scale(self) -> dict[str, Any]:
        return self._json(FULL / "molecular_scale.json")

    @cached_property
    def molecular_points(self) -> pd.DataFrame:
        return self._pq(FULL / "molecular_scale_points.parquet")

    @cached_property
    def validation(self) -> dict[str, Any]:
        return self._json(VERIFY / "validation_report.json")

    @cached_property
    def corpus(self) -> pd.DataFrame:
        return self._pq(paths.processed() / "isodb_carbon_h2.parquet")

    @cached_property
    def benchmarks_registry(self) -> dict[str, Any]:
        return self._yaml(REG / "benchmarks.yaml")

    @cached_property
    def windows_registry(self) -> dict[str, Any]:
        return self._yaml(Path("configs/windows.yaml"))

    @cached_property
    def published_values(self) -> list[dict[str, Any]]:
        return self._yaml(REG / "published_values.yaml")

    @cached_property
    def material_metadata(self) -> dict[str, Any]:
        return self._yaml(REG / "material_metadata.yaml")

    @cached_property
    def molecular_selection(self) -> dict[str, Any]:
        return self._yaml(REG / "molecular_channel.yaml")

    @cached_property
    def coverage_registry(self) -> dict[str, Any]:
        return self._yaml(REG / "coverage_model.yaml")

    def aed_material(self, material_id: str) -> dict[str, Any]:
        return self._json(FULL / "aed" / f"{material_id}.json")

    def aed_stage1(self, material_id: str) -> dict[str, Any]:
        return self._json(FULL / "aed_stage1" / f"{material_id}.json")


__all__ = ["EVAL", "FULL", "REG", "TIER1", "VERIFY", "Results"]

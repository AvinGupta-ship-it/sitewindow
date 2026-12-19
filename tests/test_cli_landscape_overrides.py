"""Recipe overrides of ``sitewindow landscape build`` for the anchor-cell and counterpart tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sitewindow.workflows.cli import app


def _captured_recipes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *args: str) -> Any:
    import sitewindow.atomistic.calculators as calculators
    import sitewindow.atomistic.workflows.landscape as landscape

    seen: dict[str, Any] = {}

    def fake_build(spec: Any, calc: Any, cache: Path, out: Path) -> dict[str, Any]:
        seen["recipes"] = spec.recipes
        return {"manifest": {}}

    monkeypatch.setattr(landscape, "build_landscape", fake_build)
    monkeypatch.setattr(calculators, "make_calculator", lambda *a, **k: object())
    result = CliRunner().invoke(
        app,
        [
            "landscape",
            "build",
            "--tier",
            "full",
            "--classes",
            "cnt_armchair,mixed_sw_cnt",
            "--cache",
            str(tmp_path / "cache"),
            "--out",
            str(tmp_path / "out"),
            *args,
        ],
    )
    assert result.exit_code == 0, result.output
    return seen["recipes"]


def test_tube_diameter_and_length_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipes = _captured_recipes(
        monkeypatch, tmp_path, "--cnt-length", "3", "--cnt-diameters", "0.68"
    )
    assert recipes["cnt_armchair"]["diameters_nm"] == [0.68]
    assert recipes["cnt_zigzag"]["diameters_nm"] == [0.68]
    assert recipes["cnt_armchair"]["length"] == 3
    assert recipes["mixed_sw_cnt"]["length"] == 3
    assert "diameters_nm" not in recipes["mixed_sw_cnt"]


def test_tier_configuration_diameters_without_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipes = _captured_recipes(monkeypatch, tmp_path)
    assert recipes["cnt_armchair"]["diameters_nm"] == [0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5]
    assert recipes["cnt_armchair"]["length"] == 6

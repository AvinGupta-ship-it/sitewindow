"""The molecular-channel selection of C1 (entropy model and monolayer areal density) as the
window theory and the evaluation read it from ``data/registry/molecular_channel.yaml``; the
baseline (constant -8 R, 10 molecules per nm^2) applies where the registry file is absent."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from sitewindow.theory.entropy import DEFAULT_MODEL_SET, ConstantEntropy, EntropyModel

SELECTION_PATH = Path("data/registry/molecular_channel.yaml")
BASELINE_AREAL_DENSITY_NM2 = 10.0


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text()) or {}


def load_selection(path: Path | str = SELECTION_PATH) -> dict[str, Any]:
    return dict(_load(str(path)))


def selected_entropy(path: Path | str = SELECTION_PATH) -> EntropyModel:
    name = load_selection(path).get("entropy_model")
    for m in DEFAULT_MODEL_SET:
        if m.name == name:
            return m
    return ConstantEntropy()


def selected_areal_density(path: Path | str = SELECTION_PATH) -> float:
    v = load_selection(path).get("areal_density_nm2")
    return float(v) if v is not None else BASELINE_AREAL_DENSITY_NM2


def model_set_selected_first(path: Path | str = SELECTION_PATH) -> tuple[EntropyModel, ...]:
    sel = selected_entropy(path)
    return (sel, *[m for m in DEFAULT_MODEL_SET if m.name != sel.name])


__all__ = [
    "BASELINE_AREAL_DENSITY_NM2",
    "SELECTION_PATH",
    "load_selection",
    "model_set_selected_first",
    "selected_areal_density",
    "selected_entropy",
]

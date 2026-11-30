"""Locations of the data tree (manual Section 12): every path is relative to the configured
``SITEWINDOW_DATA`` root (default ``data``), and the result set a command reads and writes is the
one of the tier in ``SITEWINDOW_TIER`` (``full`` by default, ``verify`` for the reproduction
workflow), so that the same code produces the publication outputs and the verification-tier
outputs without overwriting either."""

from __future__ import annotations

import os
from pathlib import Path

TIERS = ("verify", "full")
TIER_LABEL = {"verify": "verification tier", "full": "full tier"}


def data_root() -> Path:
    return Path(os.environ.get("SITEWINDOW_DATA", "data"))


def result_tier() -> str:
    """Tier of the result set (``SITEWINDOW_TIER``)."""
    tier = os.environ.get("SITEWINDOW_TIER", "full")
    if tier not in TIERS:
        raise ValueError(f"SITEWINDOW_TIER must be one of {TIERS}, not {tier!r}")
    return tier


def processed() -> Path:
    return data_root() / "processed"


def results(tier: str | None = None) -> Path:
    """Directory of the result set of a tier (default: the configured one)."""
    return processed() / (tier or result_tier())


def registry() -> Path:
    """Registries (inputs): under the data root when it holds them, else the repository's."""
    local = data_root() / "registry"
    return local if local.is_dir() else Path("data/registry")


__all__ = ["TIERS", "TIER_LABEL", "data_root", "processed", "registry", "result_tier", "results"]

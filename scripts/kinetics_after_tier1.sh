#!/bin/zsh
# Rerun the forward desorption model and the validation report once the Tier-1 barrier scans have
# landed (data/processed/tier1/barriers_full.parquet), so that the C4 outputs and benchmarks B2,
# B5, B6 and B12 use the Tier-1 barrier anchors. Called by the Tier-1 queue after
# `sitewindow tier1 barriers`; safe to run by hand at any time.
cd "$(dirname "$0")/.."
PY=${SITEWINDOW_PYTHON:-.venv/bin}
$PY/sitewindow kinetics run -v
$PY/sitewindow validate --tier verify --markdown docs/validation.md

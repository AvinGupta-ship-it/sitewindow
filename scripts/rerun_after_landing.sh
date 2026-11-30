#!/bin/zsh
# Rerun the whole evaluation chain once an anchor or a Tier-1 barrier scan has landed (manual C3,
# C4, C5, C7): recalibrate the landscape, rerun the forward desorption model (which picks up Tier-1
# barriers and zero-point corrections when present), the irradiation populations, the capacity
# evaluation and the validation report. Safe to run by hand at any time; each step is resumable.
cd "$(dirname "$0")/.."
PY=${SITEWINDOW_PYTHON:-.venv/bin}
CORES=${SITEWINDOW_CORES:-2}
set -e
$PY/sitewindow landscape calibrate --tier full --cores $CORES -v
$PY/sitewindow kinetics run -v
$PY/sitewindow defects populations -v
$PY/sitewindow evaluate run -v
$PY/sitewindow validate --tier verify --markdown docs/validation.md

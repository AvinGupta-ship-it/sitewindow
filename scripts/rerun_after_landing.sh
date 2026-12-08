#!/bin/zsh
# Rerun the whole evaluation chain once an anchor or a Tier-1 barrier scan has landed (manual C3,
# C4, C5, C7): recalibrate the landscape, rerun the forward desorption model (which picks up Tier-1
# barriers and zero-point corrections when present), the irradiation populations, the capacity
# evaluation, the validation report and every figure, table and macro of the manuscripts. Safe to run
# by hand at any time; each step is resumable.
cd "$(dirname "$0")/.."
PY=${SITEWINDOW_PYTHON:-.venv/bin}
CORES=${SITEWINDOW_CORES:-2}
# One chain at a time: a second invocation (the queue after the barrier scans, the landing watcher
# after an anchor) waits for the running one so that the outputs are never written concurrently.
LOCK=data/raw/rerun_after_landing.lock
while ! mkdir "$LOCK" 2>/dev/null; do python3 -c "import time; time.sleep(60)"; done
trap 'rmdir "$LOCK"' EXIT
set -e
export PYTHONUNBUFFERED=1
$PY/sitewindow landscape calibrate --tier full --cores $CORES -v
$PY/sitewindow kinetics run -v
# Sensitivity of the validity test of path maxima to the channel radius (manual C4): read by the
# H2 statement of the evaluation and by the kinetics benchmarks of the validation.
$PY/sitewindow kinetics run --channel-radius 3.0 --out data/processed/full/sensitivity/channel_3.0A -v
$PY/sitewindow defects populations -v
$PY/sitewindow evaluate run -v
$PY/sitewindow kinetics run --pairing located_at_both_tiers --out data/processed/full/sensitivity/pairing_located -v
$PY/sitewindow validate --tier verify --markdown docs/validation.md
$PY/sitewindow figures --manuscript 1
$PY/sitewindow figures --manuscript 2
$PY/sitewindow manuscript-check --manuscript 1 > data/raw/manuscript_check_m1.log || true

# Landscape and calibration

Component C3 (manual Section 4; DERIVATIONS Sections 10 and 11).

```bash
sitewindow landscape calibrate --tier full      # landscape_calibrated.parquet, calibration_report.json
sitewindow landscape sensitivity --tier full    # prior-scale and kernel studies
```

The published-value registry enters through a hierarchical meta-analysis that estimates functional, dispersion and study effects. The Tier-1 anchors enter through a class-offset calibration with a discrepancy process: an anchor pairs with the Tier-2 value of its own cell where one exists (`anchor_cells/`). Classes without an anchor are predicted with the full between-class variance and flagged `awaiting_anchors`. The calibration is rerun as anchors land; `scripts/rerun_after_landing.sh` runs the chain that follows.

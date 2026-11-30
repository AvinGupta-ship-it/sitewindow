# Window theory

Component C1 (manual Section 4; equations of [DERIVATIONS](../specs/DERIVATIONS.md) Sections 2, 3 and 5).

| Step | Command or function | Output |
|---|---|---|
| Window tables | `sitewindow theory-tables` | `theory_window_tables.parquet`, `.csv` |
| Occupancy and swing | `sitewindow.theory.window.occupancy`, `swing` | arrays |
| Optimum and threshold energies | `optimum_energy`, `heterogeneity_threshold` | eV per H₂ |
| Deliverable capacity and its bound | `sitewindow.theory.deliverable` | weight percent |
| Absolute scale of the molecular channel | `sitewindow theory-molecular-scale` | `molecular_scale.json`, `molecular_scale_points.parquet` |

The molecular channel carries an entropy model (constant, harmonic oscillator, two-dimensional gas) and an areal site density. The absolute scale is selected against the corpus materials with a registered BET area; the selection is kept in `data/registry/molecular_channel.yaml` and read by the theory and the evaluation alike. A verification-tier regeneration recomputes the comparison but never rewrites the registered selection.

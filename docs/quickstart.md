# Quick start

The window theory needs no data and no external engine. The tables of the standard windows (optimum site energy, window efficiency and the variational bound) take a few seconds:

```bash
sitewindow theory-tables
```

The same quantities from Python:

```python
from sitewindow.theory.window import W1, optimum_energy, swing
from sitewindow.theory.deliverable import bound_wt_percent

eps_star, eta = optimum_energy(W1)  # optimum site energy (eV per H2) and window efficiency
swing(eps_star, W1)  # occupancy swing of a site at the optimum
bound_wt_percent(W1, "molecular")  # bound of the molecular channel for one monolayer
```

A map of the deliverable capacity over release temperature and pressure ratio:

```python
from pathlib import Path
from sitewindow.evaluate.maps import run_maps

run_maps(Path("out"), 24, 24)  # window_maps.parquet and fig_window_maps.svg
```

Other commands that need only the core package:

```bash
sitewindow fetch-isodb                  # clone the NIST ISODB mirror at the pinned commit and harmonize it
sitewindow corpus isosteric             # isosteric heats of every multi-temperature carbon
sitewindow defects knockon-compare      # knock-on cross sections against the published values
sitewindow landscape physisorption      # pair-potential H2 site energies
sitewindow validate                     # benchmark runners against the registered thresholds
```

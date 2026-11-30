# Defect populations

Component C5 (manual Section 4; DERIVATIONS Sections 6 to 8).

```bash
sitewindow knockon                      # static and Debye-smeared cross sections
sitewindow defects knockon-compare      # four smearing formulations against benchmark B9, without fitting
sitewindow defects populations          # populations, amorphization bound, Raman coordinates
```

The populations are sampled over the registered intervals of `data/registry/irradiation_parameters.yaml`. Adopted ranges are marked there as assumptions of the program.

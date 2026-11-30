# Corpus inference

Component C6 (manual Section 4; DERIVATIONS Sections 9 and 12).

```bash
sitewindow fetch-isodb                  # pinned commit of the NIST ISODB mirror
sitewindow corpus isosteric             # Clausius–Clapeyron heats with per-material exclusions
sitewindow corpus aed --cores 2         # adsorption energy distributions, resumable per material
sitewindow corpus aed-recovery          # planted distributions under the temperature designs of the corpus
```

Every excluded isotherm or material is logged with its reason. Chains that do not reach R̂ < 1.01 are reported as such and excluded from the pooled statements.

# Figures and manuscripts

Manual Sections 13 and 14.

```bash
sitewindow figures --manuscript 1           # figures, tables, captions, macros, bibliography
sitewindow figures --manuscript 2
sitewindow manuscript-check --manuscript 1  # flagged numbers, macros without a value, unverified citations
latexmk -pdf -cd manuscripts/m1/main.tex
```

Numbers of the text are macros generated from the result files, with a flag for every preliminary input; sentences that depend on a status (a tube on the sheet proxy, a hypothesis outcome, a pending anchor) are generated as well. Captions carry the hashes of their input files and the tier. The bibliography is generated from the verified entries of `data/registry/references.yaml` only, and `manuscript-check` fails when a cited key is not among them.

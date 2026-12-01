# Verification-tier reproduction

`sitewindow reproduce --tier verify` regenerates every processed table, figure and macro from the raw sources into a fresh data root and writes a manifest beside every output set (manual Section 12, acceptance criterion H5).

```bash
pip install ".[xtb,bayes,uq,eos]"
sitewindow fetch-isodb                       # once; the reproduction links the clone
SITEWINDOW_GPAW="gpaw python --module" sitewindow reproduce --tier verify
```

Raw sources are the NIST ISODB mirror at the commit of `data/sources.lock`, the registries in `data/registry/` and `configs/tiers/verify.yaml`. Every energy of the tier is computed; nothing of the full tier is read.

## Stages

| Stage | Command | Reduced setting |
|---|---|---|
| `isodb` | `fetch-isodb` | none (the full harmonized table) |
| `theory`, `knockon` | `theory-tables`, `defects knockon-compare` | none |
| `isosteric` | `corpus isosteric` | none |
| `physisorption` | `landscape physisorption --tier verify` | reduced geometry set |
| `molecular_scale` | `theory-molecular-scale` | none; the registered selection is compared, never rewritten |
| `atomistic_check`, `landscape` | `verify-atomistic`, `landscape build --tier verify` | four site classes, 9×9 sheets |
| `anchor_cells`, `tier1_anchor` | `landscape build`, `tier1 anchors` | one GPAW anchor in a 4×4 cell at 400 eV, with the Tier-2 value of the same cell |
| `barriers` | `landscape barriers` | constrained scans only, 4×4 cells, force tolerance 0.1 eV/Å |
| `calibrate` | `landscape calibrate` | 250 draws, 2 chains, 10 recovery replicates |
| `aed`, `aed_recovery` | `corpus aed`, `corpus aed-recovery` | 20 materials, 250 draws, 2 chains, one replicate of four designs |
| `kinetics`, `populations`, `evaluate` | `kinetics run`, `defects populations`, `evaluate run` | 60, 40 and 500 samples; 24×24 maps; Saltelli 2¹⁰ |
| `validate` | `validate --tier verify` | none |
| `figures_m1`, `figures_m2` | `figures` | none |

Each stage runs in its own process with one thread, a fixed hash seed and the global seed of the configuration. A stage whose external engine is not installed (GPAW) is recorded under `not_regenerated` in the manifest and the stages after it run without its output.

## Labels

Every output carries the label "verification tier": a key of each JSON document, the schema metadata of each table, a leading comment of each text file, the metadata and a visible stamp of each figure, and the tier statement of each caption. The directory of every file names the tier.

## Manifest

`reproducibility_manifest.json` lies beside every output set with the source commit, the package version, the ISODB commit, the versions of every installed distribution with their joint hash, the seeds, the settings with their hash, the hardware, the wall time of every stage, the stages not regenerated, and for every file its raw hash and its canonical hash. The canonical hash is taken over the content: JSON and tables with wall times removed, floats rounded to six significant digits and the data root replaced, text with result-file hashes masked, figures as written with a pinned timestamp.

## Matching an earlier regeneration

```bash
sitewindow reproduce --tier verify --root data/reproduction/check --check data/registry/reproduction_verify.json
```

exits with status 1 on any difference. Figures are compared byte by byte only under the same platform signature (operating system, machine, Python version and dependency hash). `tests/test_reproduce.py` regenerates the closed-form outputs on every run and matches a complete regeneration on disk against `data/registry/reproduction_verify.json`; the directory is `data/reproduction/verify` or the value of `SITEWINDOW_REPRODUCTION`.

## Recorded regenerations

`data/registry/reproduction_verify.json` is a complete regeneration at commit c3bb629. An independent second one, every stage again from the raw sources, matches it: 0 differences in 241 files of 11 output sets (76 text, 64 JSON, 50 figures, 31 tables, 20 array archives), every file labelled, none skipped.

| | Stored | Second |
|---|---|---|
| Wall time, sum of the stages | 16 551 s (4.6 h) | 16 564 s (4.6 h) |
| Processor time | 15 227 s | 15 235 s |
| Cores, niceness | 1, 10 | 1, 10 |
| Hardware | Apple M4, 10 logical cores, 24 GiB, shared with other computations (load average 13 to 19) | the same |

The longest stages are the barriers (5620 s), the landscape (4855 s), the energy distributions (2485 s), the Tier-1 anchor (2109 s) and the evaluation (680 s). The two-hour target of the manual on a two-core machine is not met: the processor time is 2.1 h over two cores.

Two earlier regenerations agreed in 146 of 241 files. The causes (reassociated arithmetic of the sampler, resumed scans from rounded geometries, timed Fourier plans, an unseeded bootstrap and numerical zeros) are described in manual Section 12.

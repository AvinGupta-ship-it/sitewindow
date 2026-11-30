# Reproducing manuscript 1

The steps in order, with the files each writes; the options of every command are in the [command reference](../cli.md) and the reduced version of the whole chain is the [verification tier](verify.md). Paths are relative to the repository root.

## 1. Environment

```bash
python3.12 -m venv .venv && .venv/bin/pip install ".[xtb,mace,bayes,uq,eos]"
conda env create -f environment.yml      # Tier-1 engine
```

## 2. Corpus (Figure 6, Figure S4)

```bash
sitewindow fetch-isodb
sitewindow corpus isosteric
sitewindow corpus aed --rhat-target 1.01 --cores 2
sitewindow corpus aed-recovery --spans
```

Writes `data/processed/isodb_carbon_h2.parquet` and, under `data/processed/full/`, the isosteric heats, the energy distributions and the recovery tests.

## 3. Landscape and anchors (Figures 2, S1, S2 and S9)

```bash
sitewindow landscape build --tier verify
sitewindow landscape build --tier full
sitewindow landscape physisorption --tier full
mpirun -np 5 gpaw python --module sitewindow.workflows.cli tier1 anchors
mpirun -np 4 gpaw python --module sitewindow.workflows.cli tier1 converge --supercell 5
sitewindow landscape calibrate --tier full --cores 2
```

The anchor set is resumable and each anchor is written as it finishes. The Tier-2 values of the anchors' own cells are computed into `data/processed/full/anchor_cells/`.

## 4. Barriers (inputs of Figures 2, 3, 5 and 7)

```bash
sitewindow landscape barriers --tier verify --method constrained_scan,ci_neb
sitewindow landscape barriers --tier verify --calculator mace --method constrained_scan,ci_neb --out data/processed/verify/tier3
mpirun -np 5 gpaw python --module sitewindow.workflows.cli tier1 barriers
mpirun -np 5 gpaw python --module sitewindow.workflows.cli tier1 zpe
```

The saturated-regime pathways of each tube are computed with `--tube-saturation <class>:<diameter>`; a tube keeps the sheet proxy, and every statement about it says so, until its own pathways have landed in one tier.

## 5. Molecular channel, kinetics, populations, evaluation (Figures 1, 3, 4, 5 and 7, Figures S3, S5 to S8 and S10 to S12)

```bash
sitewindow theory-molecular-scale
sitewindow kinetics run --samples 1000
sitewindow defects populations --samples 300
sitewindow evaluate run --samples 10000
```

`scripts/rerun_after_landing.sh` runs the calibration, these steps, the validation and the figures in order whenever an anchor or a barrier table lands.

## 6. Validation, figures and text

```bash
sitewindow validate --tier verify --markdown docs/validation.md
sitewindow figures --manuscript 1
sitewindow manuscript-check --manuscript 1
latexmk -pdf -cd manuscripts/m1/main.tex manuscripts/m1/si/main_si.tex
```

Figures, tables, captions, number macros, the status sentences and the bibliography are generated into `data/processed/full/figures/m1`, to which `manuscripts/m1/figures` links. `manuscript-check` lists every number with a preliminary input and fails on a macro without a value or a citation of an unverified reference.

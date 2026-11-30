# Installation

## Package

```bash
pip install .                 # core: theory, kinetics, defects, corpus tools
pip install ".[xtb]"          # GFN2-xTB tier (tblite)
pip install ".[mace]"         # universal interatomic potential tier (CPU)
pip install ".[bayes,uq,eos]" # PyMC/ArviZ inference, Sobol sensitivity, CoolProp equation of state
pip install ".[all,dev]"      # everything plus the test and documentation toolchain
```

Python 3.11, 3.12 and 3.13 are supported. The core package needs NumPy, SciPy, pandas, PyArrow, pydantic, PyYAML, Typer, Matplotlib and ASE. Without an optional group the corresponding step raises a clear error or, where a documented fallback exists (the second-virial equation of state in place of CoolProp), uses the fallback and labels it in the provenance.

## Tier-1 environment

The density-functional tier needs GPAW with MPI, installed from conda-forge:

```bash
conda env create -f environment.yml
conda activate sitewindow
mpirun -np 4 gpaw python --module sitewindow.workflows.cli tier1 anchor --supercell 5
```

Where GPAW cannot be installed, `pip install ".[pyscf]"` provides the periodic PySCF fallback.

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `SITEWINDOW_DATA` | root of the data tree; every path is relative to it | `data` |
| `SITEWINDOW_TIER` | tier of the result set that commands read and write (`verify` or `full`) | `full` |
| `SITEWINDOW_GPAW` | command prefix that runs a module under GPAW, used by `sitewindow reproduce` | none |

## Reference hardware

The reference workstation for this program is one Apple Silicon machine:

- Processor: Apple M4, 10 cores (4 performance and 6 efficiency cores), arm64.
- Memory: 24 GB unified memory.
- Operating system: macOS 15.6.1 (Darwin 24.6.0).
- Package environment: Python 3.12.16 in the project virtual environment (`.venv`) with the
  `xtb`, `bayes`, `uq`, `eos` and `dev` extras; tblite 0.8.0 provides the Tier-2 GFN2-xTB engine and
  CoolProp 8.1.0 the Leachman hydrogen equation of state (fugacity above 50 bar, gas density of the
  excess-to-absolute conversion).
- Tier-1 density-functional engine: GPAW 26.7.0 from conda-forge in the `sitewindow` conda
  environment defined by `environment.yml` (Open MPI 5.0.11, OpenMP, libxc 7.1.2, libvdwxc, FFTW,
  ScaLAPACK, ELPA, PAW datasets `gpaw_data` 1.0.1), with D3(BJ) dispersion from `dftd3-python`
  1.7.0. GPAW is the active Tier-1 engine; the PySCF fallback is not installed. The installation
  was verified by LCAO (dzp) calculations of H and H₂ and a plane-wave calculation of a periodic
  graphene cell.

# SiteWindow

SiteWindow evaluates the landscape of hydrogen binding sites in defective, curved and
oxygen-functionalized sp² carbon against the thermodynamic, kinetic and stoichiometric
constraints of a storage cycle. The scientific program, components, data sources, benchmarks and
acceptance criteria are specified in the research manual and the linked specifications.

## Components

| Subpackage | Content |
|---|---|
| `sitewindow.theory` | Langmuir and dissociative occupancy, swing functions, entropy models, optimum and threshold energies, deliverable-capacity functional, variational bound |
| `sitewindow.kinetics` | Polanyi–Wigner kinetics, Redhead relations, pathway networks (basal monomer, ortho, meta and para populations; tube, vacancy, graphane and physisorption), the forward desorption model with posterior propagation of barriers and prefactors, barrier sources with tier and configuration-tier preference and the Tier-1 calibration hook, release fractions, T₉₀ and admissibility per class, TPD spectra |
| `sitewindow.defects` | McKinley–Feshbach knock-on cross sections with Debye-model smearing in four kinematic formulations compared against B9, nanotube angular thresholds, defect rate equations with the divacancy channel and the phenomenological sub-threshold hydrogenation branch, the amorphization bound, Raman coordinates per population, the irradiation-population workflow (E7) |
| `sitewindow.evaluate` | C7: calibrated site tables per class with tier, anchor and saddle flags, window maps (E3), class-resolved deliverable and dischargeable capacity with posterior propagation up to the amorphization bound (E4), the heterogeneity threshold test (E5), population-resolved capacity versus the Raman coordinate and the mixture bound (E7), counterfactuals, negative controls and the regime diagram (E9), Sobol sensitivity with bootstrap intervals, the hypothesis statements H1 to H6 |
| `sitewindow.experimental` | NIST ISODB mirror loader, carbon selection, unit normalization, material sets with admissibility rules, hydrogen equation of state, Clausius–Clapeyron isosteric heats with bootstrap uncertainty, Bayesian adsorption-energy-distribution inversion with the measurement-error model, material metadata registry |
| `sitewindow.atomistic` | structure builders for every site class, site descriptors, calculator adapters (tblite T2, GPAW T1, MACE T3), relaxation and single-point workflows with content-addressed caching, landscape construction, Tier-1 anchors and convergence, sticking and recombination barriers by constrained relaxation and climbing-image NEB, pairwise physisorption potentials |
| `sitewindow.landscape` | site-class catalogue: recipes, enumerated sites, multiplicities, mass changes and hydrogen configurations per tier |
| `sitewindow.schema` | pydantic models of every record type with provenance, uncertainty and physical range checks; flat record tables |
| `sitewindow.io` | Parquet tables carrying the schema version; SHA-256 manifests |
| `sitewindow.validation` | benchmark runners reading thresholds from the registry |
| `sitewindow.figures` | figures, tables, captions with result hashes and tier labels, number macros with preliminary flags, and the bibliography of the two manuscripts, generated from the cached results (manual Sections 13 and 14) |
| `sitewindow.workflows` | command-line interface |

## Where to go

- [Installation](installation.md) and [quick start](quickstart.md): the window tables in under a minute.
- [Guides](guides/theory.md): one page per component, with the commands and the files they write.
- [Outputs](outputs.md): what every result file contains and how to read it.
- [Validation](validation.md): the benchmark registry against the latest results, including the failures.
- [Reproduction](reproduce/verify.md): regenerating every output from the raw sources, and [manuscript 1](reproduce/manuscript_1.md).
- [Known limitations](limitations.md) and the [research manual](research_manual.md), which is the specification.

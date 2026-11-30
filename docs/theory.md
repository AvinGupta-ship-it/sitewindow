# Theory

The equations, their assumptions and their derivations are in [DERIVATIONS](specs/DERIVATIONS.md), whose numbering the code follows.

| DERIVATIONS section | Content | Modules |
|---|---|---|
| [1](specs/DERIVATIONS.md#1-definitions) | definitions | `sitewindow.constants`, `sitewindow.units` |
| [2](specs/DERIVATIONS.md#2-molecular-channel) | molecular channel: occupancy, swing, entropy models, optimum and threshold energies | `sitewindow.theory.window`, `sitewindow.theory.entropy` |
| [3](specs/DERIVATIONS.md#3-atomic-dissociative-channel) | atomic (dissociative) channel | `sitewindow.theory.window` |
| [4](specs/DERIVATIONS.md#4-release-kinetics-and-admissibility) | release kinetics, admissibility, coverage model (4.10) | `sitewindow.kinetics` |
| [5](specs/DERIVATIONS.md#5-mass-accounting-and-the-deliverable-functional) | mass accounting, deliverable functional, variational bound | `sitewindow.theory.deliverable` |
| [6](specs/DERIVATIONS.md#6-electron-knock-on-displacement) | knock-on cross sections and thermal smearing | `sitewindow.defects.knockon`, `sitewindow.defects.thermal` |
| [7](specs/DERIVATIONS.md#7-defect-rate-equations) | defect rate equations and the amorphization bound | `sitewindow.defects.rates` |
| [8](specs/DERIVATIONS.md#8-raman-relations) | Raman relations | `sitewindow.defects.raman` |
| [9](specs/DERIVATIONS.md#9-adsorption-energy-distribution-inversion) | energy-distribution inversion of isotherms | `sitewindow.experimental.aed`, `sitewindow.experimental.corpus` |
| [10](specs/DERIVATIONS.md#10-hierarchical-meta-analysis-of-published-values) | hierarchical meta-analysis of published values | `sitewindow.landscape.meta_analysis` |
| [11](specs/DERIVATIONS.md#11-multi-fidelity-calibration) | multi-fidelity calibration | `sitewindow.landscape.calibration` |
| [12](specs/DERIVATIONS.md#12-fugacity) | fugacity | `sitewindow.theory.window`, `sitewindow.experimental.eos` |

The scientific reasoning, the hypotheses and the acceptance thresholds are in the [research manual](research_manual.md).

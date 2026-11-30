# Workflow examples

One entry per computational experiment of the manual (Section 9).

| Experiment | Commands |
|---|---|
| E1 landscape construction and calibration | `landscape build`, `tier1 anchors`, `landscape calibrate` |
| E2 curvature series | `landscape build --classes cnt_armchair,cnt_zigzag`, `landscape barriers`, `landscape barriers --tube-saturation <class>:<diameter>` |
| E3 window maps and bounds | `theory-tables`, `evaluate run` (stage E3) |
| E4 class-resolved capacity | `kinetics run`, `defects populations`, `evaluate run` |
| E5 physisorption landscape | `landscape physisorption`, `theory-molecular-scale`, `evaluate run` |
| E6 forward desorption | `kinetics run`, then benchmarks B5, B6 and B12 of `validate` |
| E7 irradiation populations | `defects knockon-compare`, `defects populations`, `evaluate run` |
| E8 corpus inference | `fetch-isodb`, `corpus isosteric`, `corpus aed`, `corpus aed-recovery` |
| E9 counterfactuals and regimes | `evaluate run` (stage E9) |

Every command is prefixed by `sitewindow`; the options of each are in the [command reference](../cli.md), and the files they write in [outputs](../outputs.md). `sitewindow reproduce --tier verify` runs all of them in order with the reduced settings ([verification tier](../reproduce/verify.md)).

# Kinetics

Component C4 (manual Section 4; DERIVATIONS Section 4).

```bash
sitewindow kinetics run --samples 1000
```

The forward model reads every barrier table present, prefers T1 over T2 over T3 for each pathway, admits a flagged path maximum only if its path reaches the pathway's product with its maximum inside the recombination channel (manual C4; a record that fails is set aside and its pathway enters from the next tier down), admits a T3 barrier only for a class whose T3 barriers passed the per-class validation against T1 (at least three T1/T3 pairs and leave-one-out 90 % coverage inside the C3 band of 0.85 to 0.95, so at least seven pairs; `barrier_sources.tier3_validation`), and propagates a tier systematic, the saddle uncertainty and the prefactor prior through Polanyi–Wigner networks. It writes `kinetics_report.json` (estimates, admissibility, coverage regimes, tube status, the per-class Tier-3 validation and the withheld Tier-3 records under `tier3_admission`), `kinetics_draws.parquet`, `kinetics_release.parquet` and `kinetics_tpd.parquet`.

Sensitivity runs write to their own directories and change no registered decision:

```bash
sitewindow kinetics run --pairing located_at_both_tiers --out data/processed/full/sensitivity/pairing_located
sitewindow kinetics run --channel-radius 3.0 --out data/processed/full/sensitivity/channel_3.0A
```

The first takes the located-only pairing rule for the class offsets and the measured discrepancy; the second tests the path maxima against a recombination channel of 3.0 Å instead of 2.5 Å, the smallest radius at which the Tier-1 ortho scan passes. Every report also carries the verdict of each path maximum at radii of 2.0, 2.5 and 3.0 Å (`channel_radius_verdicts`), the sheet ortho and para path maxima against the energy of removing one hydrogen atom from the dimer (`detachment_test`, the check of the channel verdict that uses no distance), and the Tier-2 discrepancy measured against Tier 3 beside the registered measurement against Tier 1, with the estimates it would change (`discrepancy_reference_sensitivity`).

Recombination barriers come from scans along the H–H distance of the designated pair, down to the H₂ bond length (`sitewindow landscape barriers --recomb-coordinate pair`, the default; `bond` reproduces the first construction, which held one C–H distance and left the partner free). A record of the first construction is superseded by a pair-distance record of the same pathway, method, engine and settings and is listed under `path_maxima_set_aside` with that reason.

The saturated regime follows the coverage model of DERIVATIONS 4.10: isolated dimers, the interior pair of a hydrogenated domain and the pairs at its edge, weighted by the charging coverage and the domain size. Tubes use their own pathways where `kinetics.saturation.resolve` finds all of them in a single tier, and otherwise the sheet proxy.

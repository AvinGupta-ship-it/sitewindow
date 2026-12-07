# Kinetics

Component C4 (manual Section 4; DERIVATIONS Section 4).

```bash
sitewindow kinetics run --samples 1000
```

The forward model reads every barrier table present, prefers T1 over T2 over T3 for each pathway, admits a flagged path maximum only if its path reaches the pathway's product with its maximum inside the recombination channel (manual C4; a record that fails is set aside and its pathway enters from the next tier down), and propagates a tier systematic, the saddle uncertainty and the prefactor prior through Polanyi–Wigner networks. It writes `kinetics_report.json` (estimates, admissibility, coverage regimes, tube status), `kinetics_draws.parquet`, `kinetics_release.parquet` and `kinetics_tpd.parquet`.

The saturated regime follows the coverage model of DERIVATIONS 4.10: isolated dimers, the interior pair of a hydrogenated domain and the pairs at its edge, weighted by the charging coverage and the domain size. Tubes use their own pathways where `kinetics.saturation.resolve` finds all of them in a single tier, and otherwise the sheet proxy.

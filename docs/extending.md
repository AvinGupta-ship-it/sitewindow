# Extending

**A calculator.** A calculator implements the `Calculator` protocol of `sitewindow.atomistic.calculators.base`: `name`, `tier`, `attach(atoms)`, which attaches an ASE calculator in place, and `settings()`, the serializable settings that determine the result and key the cache. Register it under the entry-point group `sitewindow.calculators` of its own package; `make_calculator("<name>")` then finds it, and every workflow accepts `--calculator <name>`:

```toml
[project.entry-points."sitewindow.calculators"]
mycode = "mypackage.adapter:MyCalculator"
```

**A site class.** Add a `SiteClassDefinition` to `sitewindow.landscape.classes`: the recipes per tier, the enumerated sites with their multiplicities, the mass change and the hydrogen configurations. The landscape, anchor and evaluation workflows enumerate the catalogue.

**A pathway.** Add it to `pathways()` in `sitewindow.atomistic.workflows.barriers` (the configuration, the reacting hydrogens and the constrained coordinate), and reference its barrier key from a network of `sitewindow.kinetics.pathways`.

**A benchmark.** Add its source, metric and threshold to `data/registry/benchmarks.yaml` before any result is computed, document it in the benchmark registry, and write a runner in `sitewindow.validation.runners` that returns the predicted value, the reference and the decision.

**A reference.** Add the entry to `data/registry/references.yaml` and run `scripts/verify_references.py`; only an entry whose publisher record agrees with the citation enters a bibliography.

# Benchmark commands

Thresholds are fixed in `data/registry/benchmarks.yaml` ([registry](specs/BENCHMARK_REGISTRY.md)) and are never relaxed after a result has been seen. Failures are results and stay in the [report](validation.md).

```bash
sitewindow validate --tier verify --markdown docs/validation.md
```

| Benchmark | Inputs, with the command that regenerates them |
|---|---|
| B1 basal chemisorption energy | `tier1 anchor --supercell 5`, `landscape build` |
| B2 sticking barrier of H on graphene | `tier1 barriers`, `landscape barriers` |
| B3 H₂ on coronene | potential registry, evaluated by the runner |
| B4 isosteric heat, B4c energy distributions | `corpus isosteric`, `corpus aed` |
| B5 thermal desorption of H and D from graphite | `kinetics run` |
| B6 hydrogenated nanotubes versus diameter | `kinetics run` |
| B7 77 K uptake against surface area | `fetch-isodb`, material metadata registry |
| B8 Bhatia–Myers optimum | analytic, evaluated by the runner |
| B9 knock-on cross sections | `defects knockon-compare` |
| B10 Raman relations | evaluated by the runner |
| B11 defect energetics in graphene | `tier1 anchors`, `landscape build` |
| B12 graphane formation and reversibility | `kinetics run` |

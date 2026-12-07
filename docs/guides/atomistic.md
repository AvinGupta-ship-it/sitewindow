# Atomistic tiers and barriers

Component C2 (manual Section 4). Three tiers compute the same catalogue of structures: GPAW PBE-D3(BJ) (T1), GFN2-xTB (T2) and MACE-MP-0 (T3).

```bash
sitewindow landscape build --tier verify            # GFN2-xTB landscape of the verify-tier class set
sitewindow landscape physisorption --tier verify    # pair-potential physisorption set
sitewindow landscape barriers --tier verify --method constrained_scan,ci_neb   # barriers along the designated pathways
sitewindow tier2 smearing                           # electronic-temperature study of the Tier-2 protocol
mpirun -np 4 gpaw python --module sitewindow.workflows.cli tier1 anchor --supercell 5   # Tier-1 anchor (conda environment)
mpirun -np 5 gpaw python --module sitewindow.workflows.cli tier1 anchors                # Tier-1 anchor set over the registry, resumable
mpirun -np 4 gpaw python --module sitewindow.workflows.cli tier1 converge --supercell 5 # convergence series
```

Tier-1 runs use the `gpaw python` wrapper under `mpirun`; every rank computes and rank 0 writes. Results are cached per structure, calculator settings and spin state, so interrupted runs resume from the cache.

## Barriers

`sitewindow landscape barriers` computes the sticking, recombination and hop barriers along the designated pathways by constrained scans and climbing-image nudged elastic bands. Every record states whether its saddle was located; a path maximum without a located saddle is recorded as such and carries a wider uncertainty. The forward model reads a path maximum only if its path reaches the pathway's product and, for a recombination, its maximum lies inside the recombination channel (each hydrogen of the pair within 2.5 Å of a carbon or of the other hydrogen); a record that fails is set aside with its reason and listed under `path_maxima_set_aside` in the kinetics report, and its pathway enters from the next tier down.

```bash
sitewindow landscape barriers --tier verify --method constrained_scan,ci_neb
sitewindow landscape barriers --tier verify --calculator mace --out data/processed/verify/tier3
```

## Saturated tubes

The release of a saturated surface is decided by the recombination of a same-side pair of the chair-hydrogenated surface and of the para and ortho pairs at the edge of a hydrogenated domain. The tube classes compute these three pathways on their own chair-hydrogenated tube and exterior tetramer:

```bash
sitewindow landscape barriers --tier verify --calculator mace --method constrained_scan,ci_neb \
  --tube-saturation cnt_armchair:0.54 --out data/processed/verify/tier3/tube_saturation/cnt_armchair_d0.54
```

A tube whose pathways have not landed in one single tier carries the pathways of the flat sheet as a proxy. The proxy status is a registry flag: every figure, table, caption and sentence that reports such a tube at or near saturation states it, and a hypothesis test never cites a proxy as evidence about curvature.

Tier-1 runs use the `gpaw python` wrapper under `mpirun`; every rank computes and rank 0 writes. Results are cached per structure, calculator settings and spin state, so an interrupted run resumes where it stopped.

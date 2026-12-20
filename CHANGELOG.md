# Changelog

All notable changes to this project are documented in this file. The format follows
Keep a Changelog, and the project adheres to Semantic Versioning.

## [Unreleased]

### Added
- Six Tier-1 chemisorption anchors (manual C2) computed after the 22 of the committed evaluation
  chain, with their zero-point corrections: the basal ortho-alternating dimer, trimer and tetramer
  (-1.651, -1.264 and -1.248 eV per hydrogen against the hydrogen atom) and, on the (5,5) tube, the
  exterior ortho pair, the interior monomer and the exterior ten-hydrogen stripe (-2.007, -0.358 and
  -2.199 eV). 32 of the 53 registered anchors are computed; the six enter the calibration with the
  next chain, which is pending.
- Counterpart tables of the Tier-1 anchors that no landscape table holds (manual C3):
  `data/processed/full/anchor_counterparts/` at Tiers 2 and 3, the landscape protocol on the
  six-cell (5,5) tube, built with the new `landscape build --cnt-diameters` and searched last by
  the calibration, so that the interior monomer and exterior stripe anchors of that tube pair and
  no existing pair changes. The three-cell check behind the choice of cell is in
  `data/processed/full/cell_length_check/`.
- Settling of the corpus convergence verdicts that the regeneration changed (`sitewindow.experimental.aed_settle`, `sitewindow corpus aed-settle`, manual C6): one extended fit per material with four times the post-tuning draws of the longest registered fit, four chains of 32 000 draws for borderline R-hat and eight chains of 16 000 draws for chains in distinct modes, the verdict settled outside R-hat 1.005 to 1.02, and a second pass at four times the draws again for a fit that stays inside (`--second-pass-only` runs it alone); H5 is stated on the settled corpus beside the archived run once both passes are complete; they are pending, and H5 rests on the archived run.
- Sensitivity of the per-area bound to the areal density of the monolayer (`per_area_bound`, manual C1), from the commensurate layer to the densest single layer of H2 on graphite (9.4 nm^-2, the second-layer promotion density of the calorimetric phase diagram), with the manuscript macros and references.
- Content digest of the evaluation chain's inputs (`sitewindow.workflows.chain_inputs`, manual
  10.5): every table under `data/processed` that the chain does not write, digested over its records
  without the provenance fields rewritten on every write, so that the landing watcher reruns the
  chain when a table is rewritten in place with new records and not when it is rewritten with the
  same records.
- Physisorption potential sets in the evaluation (manual C2, physisorption potentials; C7):
  `evaluate.potential_sets` states which set feeds each result under the registered treatment
  (H3 pools the three sets, B4 judges the B3-calibrated set, the W1 to W3 capacities and the
  corpus comparisons report every set, the areal density is the C1 selection) and reports the
  molecular channel under each set alone as a labelled sensitivity analysis
  (`potential_set_sensitivity.json`: H3, the W1 to W3 capacities of the basal plane and the pore
  and tube geometries, the pristine control, the B4 site energies and the molecular bound per
  1000 m2/g under each set's own areal density), with H3's statement under each set in
  `hypotheses.json`.
- Tier-1 cross-check of the pair potentials in the validation report (`C2 cross-check`,
  reported): the classical minimum of each set against the optB88-vdW anchors on the identical
  structures, within the anchor's standard uncertainty; it calibrates no parameter.
- Tier-1 physisorption anchors (manual C2, Tier 1 and acceptance (iii)): one optB88-vdW anchor
  for each class of the physisorption set without a chemisorption configuration (slit pore, tube
  interior, the interstitial channel of the hexagonal bundle lattice, the groove of a tube raft),
  H2 relaxed on a rigid carbon substrate in the LCAO dzp basis with the counterpoise correction
  (`atomistic.workflows.tier1_physisorption`; `physisorption_protocol` and
  `physisorption_anchors` in `data/registry/tier1_anchors.yaml`), run by `sitewindow tier1
  anchors` beside the chemisorption anchors and tabulated in `anchors_tier1_physisorption.parquet`
  with the classical minimum of every registered pair potential on the same structure.
- Results of the four Tier-1 physisorption anchors (manual C2): counterpoise-corrected binding
  energies of -9.84, -15.82, -11.87 and -9.14 kJ/mol for the slit, the tube interior, the
  interstitial channel and the groove, with which every class of the registered C2 class table has
  a Tier-1 anchor and C2 acceptance (iii) is met.
- C2 acceptance (iii) in the validation report (`validation.runners.evaluate_anchor_coverage`,
  `tier1.anchor_class_coverage`): the classes of the registered C2 class table with a completed
  Tier-1 anchor and the tier metadata of the Tier-2 and Tier-3 records.
- Full-tier record of the Tier-2 monomer sticking pathway (`data/processed/saddles/full_t2_stick`),
  reproduced from the verification-tier cache without a new evaluation, so that the Tier-2 basal
  and pooled barrier offsets rest on full-tier records.
- Admission of Tier-3 barriers (manual C2, Tier 3; C3; C4, admission of Tier-3 barriers): a
  Tier-3 barrier enters an estimate only for a class that passed the per-class validation
  against Tier 1 (`barrier_sources.tier3_validation`: at least three Tier-1/Tier-3 pairs under
  the registered pairing rule, and leave-one-out 90 % predictive intervals of the Tier-1 minus
  Tier-3 differences covering at least 85 % of them); otherwise its pathway takes its Tier-1 or
  Tier-2 value or the barrier prior of its class. `estimate_barriers` takes the validation
  (`validation`, `admit_unvalidated_tier3`), `tier3_withheld` lists the withheld records with the
  selection each would have made, and the kinetics report carries both under
  `tier3_admission`. The reported Tier-3 tube saturation sets and per-tier graphene limits are
  computed without the validation, as diagnostics.
- Pair distance of the recombination scans (manual C2 and C4, construction of the recombination
  scans): every recombination scan holds the H-H distance of its designated pair (an ASE
  `FixInternals` bond, `barriers.RECOMB_PAIR`, the default of `landscape barriers` and
  `tier1 barriers --recomb-coordinate`) from its initial value down to the H2 bond length, placed
  along straight lines to H2 above the pair, so that neither a hydrogen detaching alone nor one
  recombining with another neighbour lowers it; a pair whose C-H bonds lie in the surface (the
  dangling-bond pair of a monovacancy) leaves along the surface normal
  (`barriers.departure_normal`), where the in-plane direction had placed the product inside the
  lattice; the recombination product is H2 detached from the surface. The first construction,
  one C-H distance with the partner free, stays as `RECOMB_BOND`; its records are kept and
  superseded by a pair-distance record of the same pathway, method, engine and settings
  (`BarrierRecord.superseded_by`). The combination d(H1-H2) - (d(C1-H1) + d(C2-H2))/2 of
  e7da79d is withdrawn: on the Tier-3 cluster its para partner recombined with the ortho
  neighbour. Confirmation records at Tier 3 (verification tier, 9x9 cells):
  `data/processed/verify/tier3/scan_construction`, the cluster para pair and the dangling-bond
  pair of the monovacancy, both ending in H2 of their own pair.
- Tests of the channel verdict (manual C4): the energy of removing one hydrogen atom from the
  sheet ortho and para dimers against their path maxima (`barrier_sources.detachment_test`), the
  verdicts at channel radii of 2.0, 2.5 and 3.0 A (`channel_radius_verdicts`), and the kinetics at
  another radius as a sensitivity analysis (`kinetics run --channel-radius`, written by the chain
  to `full/sensitivity/channel_3.0A` and reported beside the kinetics benchmarks and H2).
- `tier1 barriers --tube-diameters`, so that the second tube diameter runs as its own queue step;
  the registry of the barrier anchors lists the monovacancy dangling-bond pair and both tube
  diameters, the designated Tier-1 pathways of C2.
- Validity test of path maxima (manual C2 and C4): a record entering as a flagged path maximum is a
  barrier of its pathway only if its path reaches the pathway's product and, for a recombination,
  its maximum lies inside the recombination channel (the test the saddle search applies to its
  starts); a record that fails is set aside with its reason, listed under `path_maxima_set_aside`
  in the kinetics report, and read by no estimate, pair, offset or discrepancy, so its pathway
  enters from the next tier down through that tier's calibration
  (`barrier_sources.path_maximum_failure`, `set_aside_path_maxima`, `channel_violation`); a
  designated Tier-1 pathway whose search found no verified saddle and whose Tier-1 path maxima
  fail is settled at Tier 1 without a value (`tier1_settled_without_value`). Of 32 path-maximum
  records 21 are set aside, the Tier-1 ortho scan maximum (outside the channel) among them.
- Zero-point correction of a pathway without a verified saddle (manual C4, DERIVATIONS 4.8): every
  barrier takes the class-level correction of its class, from the verified Tier-1 bond-breaking
  saddles of its class, else of every class, else, where none exists, from the registered estimate,
  the mean C-H stretch of the Tier-1 anchors of its class in the stretch form of the 4.8 baseline
  (`kinetics.workflow.anchor_stretch_zero_point`, `stretch_zero_point`, `PriorSettings.zpe_correlated`).
- The registered calibration footing of the barriers (manual C3 and C4): a barrier class without
  Tier-1 pairs at its tier takes the pooled offset of that tier, with the pooled within-class
  spread per barrier and a between-class term common to the class (method of moments once two
  classes are paired, the 0.5 eV prior scale of the binding calibration until then), so that tube
  and sheet barriers enter B6, H2 and H4 on the Tier-1 scale; a calibrated barrier no longer adds
  the measured discrepancy, and the kinetics report records the calibration
  (`barrier_calibration`).
- The configuration tier of every barrier record (`BarrierRecord.configuration_tier`): an estimate
  from a run in the verification-tier configuration, or calibrated by a pair with such a member,
  is flagged, listed under
  `provisional_inputs.barriers_from_verification_configuration`, makes B5, B6 and B12 provisional
  and H2, H4 and H6 dependent, and carries a manuscript flag.
- `tier1 anchors --zero-point-only`, which computes the C-H stretch corrections of the completed
  anchors without running further anchors.
- The saddle-search budget recorded in manual C2 as the saddle module set it (three starts in a
  fixed order, at most 150 optimization steps each, 100 relaxation steps per displaced endpoint,
  the tier's force tolerance) and the point at which a pathway is declared to have no verified
  saddle, with a test that holds the code to it.
- The barrier value of the registered decisions (manual C2): a verified saddle wherever the saddle
  search finds one, the flagged path maximum only where the search ran and found none; the
  saddle-search tables are barrier roots, and the designated Tier-1 pathways still awaiting their
  search are listed by name (`provisional_inputs.tier1_verified_saddles_pending`) in the kinetics
  and validation reports.
- The zero-point convention of B1, B2, B5, B6 and B12 in the validation report.
- A bound on the pending zero-point correction of the binding energies (-0.02 to +0.08 eV per H,
  `evaluate.zero_point`) across which H1 is evaluated class by class; manuscript flags for the
  pending Tier-1 saddles and the zero-point corrections of the barriers and binding energies.
- `scripts/set_aside_barrier_pathway.py`, which moves one pathway's records out of a barrier table
  with the reason and file hashes.
- Zero-point corrections as registered: the C-H stretch of every Tier-1 anchor against one half
  H2 (`zpe.anchor_stretch_zpe`, `tier1.anchor_zero_point`, run by `tier1 anchors`) applied to the
  site energies per class, and the class-level H correction and D-H shift of the verified Tier-1
  saddles applied to the barriers of both isotopes; while either is pending, the dependent
  hypotheses list it and B5, B6 and B12 are marked provisional.
- One pairing rule for the class offset and the measured tier discrepancy (every pathway computed
  at both tiers), with the located-only rule as a sensitivity analysis (`kinetics run --pairing`,
  `pairing_sensitivity` in the kinetics report, `sensitivity_located_pairing` in the validation
  report).
- Monotone convergence of the curvature series to the flat sheet decided at Tiers 1, 2 and 3 (the
  C2 limiting case), and the extrapolation of each series in 1/d, 1/d^2 and both as a diagnostic of
  the graphene-limit miss; the flat sheet in the unrolled cells of the widest tubes
  (`scripts/tube_sheet_matched_cell.py`).
- Verified first-order saddles of the barrier pathways (`saddle_search`: partitioned
  rational-function optimization on a partial Hessian, one imaginary mode, relaxation into both
  basins), a fixed pair registry of the tube pathways per chirality, and the verdict of a saddle
  search applied to every table of its pathway and tier.
- Graphene limit of the curvature series evaluated as the registered criterion C2(v) at every
  tier (binding energies and the tube saturation pathways, `large_diameter_limit` in the kinetics
  report); first reported as a diagnostic added after registration under a 0.2 eV tolerance.
- Sensitivity of B6 and the saturated tube releases to a discrepancy model with a component shared
  by pathway type, and the class offset over located saddle pairs, in the kinetics report.
- Zero-point shift of deuterium from the verified Tier-1 saddles (`tier1 zpe --method
  saddle_search`), replacing the baseline in the kinetics once computed.
- Binomial diagnostic of the leave-one-anchor-out coverage beside its registered decision.
- Mutation test of the reproduction comparator: one altered value in every kind of output file.
- Saturated-regime pathways of the tube classes (`landscape barriers --tube-saturation`,
  `kinetics/saturation.py`) with the own-or-proxy status of every tube as a registry flag from
  which the evaluation, figures, tables, captions and manuscript sentences are generated.
- Verification of every bibliography entry against its publisher record
  (`scripts/verify_references.py`); the bibliography is generated from the verified fields only.
- `sitewindow reproduce` with canonical hashes, tier labels and a manifest beside every output set,
  and tier-aware result paths (`SITEWINDOW_DATA`, `SITEWINDOW_TIER`).
- Stored reference of the verification tier (`data/registry/reproduction_verify.json`), matched by an
  independent second regeneration in all 241 files.
- Documentation site: installation, quick start, guides, theory, benchmark commands, reproduction,
  extension and generated command reference, with the research manual included.
- Window theory: Langmuir and dissociative occupancy, swing functions, isothermal optimum and
  efficiency, heterogeneity threshold, entropy model set, fugacity fallback (`theory/`).
- Deliverable-capacity functional with mass accounting and the variational bound (`theory/deliverable.py`).
- Polanyi-Wigner kinetics, Redhead relations, linear-ramp desorption, admissibility (`kinetics/`).
- McKinley-Feshbach knock-on cross sections with Debye-model thermal smearing, defect rate
  equations, Raman defect relations (`defects/`).
- NIST ISODB mirror loader, carbon selection rules, unit normalization, harmonized carbon H2 table (`experimental/`).
- Structure builders for graphene supercells, vacancies, Stone-Wales, nanotubes; GFN2-xTB
  calculator adapter; relaxation and binding-energy workflows with content-addressed caching (`atomistic/`).
- Benchmark registry (`data/registry/benchmarks.yaml`) and runners for B8, B9 (endpoints), B10, B1 (tier-2 report).
- Command-line interface: `theory-tables`, `fetch-isodb`, `knockon`, `verify-atomistic`, `validate`.
- Research manual and linked specifications.
- Reference hardware description and active Tier-1 engine in `docs/index.md`; `dftd3-python` in
  `environment.yml` for PBE-D3(BJ) dispersion with GPAW.
- Canonical data schema as pydantic models with provenance and physical range checks, flat
  Parquet tables carrying the schema version, JSON Schema export (`schema/`, `io/`,
  `sitewindow schema export`); typed exception hierarchy (`errors.py`).
- Structure builders for divacancies (5-8-5 and 555-777 starting geometries), nanoribbons with
  zigzag and armchair edges, nanotubes with vacancies and Stone-Wales defects, oxygen groups
  (epoxide, hydroxyl, carbonyl pair, carboxyl), coronene and slit pores; hydrogen placement
  towards vacancy holes and ribbon edges; sublattice colouring and graphane placements.
- Site descriptors: pyramidalization angle (pi-orbital axis vector), coordination, neighbour
  hydrogen count, distance to the defect centre, curvature (`atomistic/descriptors.py`).
- GPAW Tier-1 adapter (PBE-D3(BJ), LCAO and plane-wave modes, scaled k-mesh, dipole-layer
  correction, spin polarization) and MACE Tier-3 adapter; calculator factory by name.
- Site-class catalogue with recipes, sites, multiplicities, mass changes and hydrogen
  configurations for the fifteen chemisorption and four physisorption classes
  (`landscape/classes.py`), extensible through the `sitewindow.site_classes` entry point.
- Landscape workflow writing `landscape_raw_<tier>.parquet`, configuration tables, exclusion
  logs and manifests (`sitewindow landscape build`); verify-tier and full-tier GFN2-xTB landscapes
  executed (`data/processed/verify/`, 17 configurations; `data/processed/full/`, 125 configurations,
  no exclusions; both computed from breathing-optimized tube substrates).
- Tier-1 basal-monomer anchor and convergence-series workflow with Tier-2 pre-relaxation, LCAO
  relaxation and plane-wave single points, D3 reported separately (`sitewindow tier1`); the
  full-protocol 5x5 anchor is executed (`data/processed/tier1/`) and meets benchmark B1; the
  convergence series (6x6 cell, 6x6x1 k-mesh, 600 eV, 20 A vacuum) is executed and meets the B1
  convergence criterion, with the cell-size change at the 0.02 eV bound.
- Pairwise H2-C physisorption potentials (Steele-Buch and Steele-Darkrim-Levesque Lorentz-Berthelot
  sets, B3-calibrated set) with Feynman-Hibbs correction; sheet, pore, tube and bundle site
  energies (`sitewindow landscape physisorption`); parameter registry
  `data/registry/physisorption_potentials.yaml`.
- Barrier workflow (`sitewindow landscape barriers`): constrained relaxation along the reaction
  coordinate on a 0.1 A grid refined to 0.02 A, and climbing-image NEB with seven images and
  resumable bands, for monomer sticking, ortho- and para-dimer recombination, dangling-bond pair
  recombination at the monovacancy and ortho-dimer recombination on armchair nanotubes at two
  diameters; tables `barriers_<tier>.parquet` with reaction profiles and transition structures.
  `relax` accepts ASE constraints. Recombination bands start from the scan geometries, a failed
  self-consistent field is retried with a damped mixer, and calculations that still fail are
  excluded with their reason instead of aborting the run. At Tier 2 the GFN2-xTB self-consistent
  field does not converge at the hydrogen-abstraction saddle of dimer recombination, so Tier-2
  recombination barriers are constrained-scan maxima flagged as unconverged. Every method result
  is checked against its product (the separated H atom for sticking, H2 for recombination): a
  value is a saddle-point energy only when every point or image converged, the path ends in the
  product, the maximum is interior, the scan is continuous and, for sticking, the far end of the
  path reproduces the separated reactants, and the table's `converged` flag is that test; bands
  whose scan did not reach H2 run to an H2 molecule relaxed above the pair (its centre of mass
  held when it would fall back, and the desorbed molecule 6 A above the pair when it dissociates
  at 3 A) from an IDPP start; a band whose final state is not the product is not run, a band with
  an image whose energy did not converge is recorded as a failure without a barrier value, and an
  unconverged band resumes once with a fresh step budget. Runs of scan points that converged to a self-consistent-field solution
  above the ground state of their neighbours are excluded from the path. Sticking pathways take
  their own cell and calculator settings (`barriers.stick` in the tier configuration): 300 K in
  the 10x10 cell at Tier 2, where the far hydrogen reproduces the separated fragments, since
  Fermi smearing at 3000 K displaces it by 0.5 eV in every cell. The schema gains the reference
  state `adsorbed_state` for release barriers (schema version 0.2.0).
- Radial breathing-mode minimization of clean nanotube substrates before their relaxation
  (`relax_tube_radius`), recorded in the landscape and barrier manifests: a wide tube rolled at
  the graphene bond length meets the per-atom force criterion unrelaxed while its hydrogenated
  configurations release the collective strain, which shifted tube binding energies by up to
  0.34 eV in the first full-tier series; at Tier 3 the unrelaxed tubes fail the force criterion
  and the step changes the verify-tier values by at most 0.004 eV.
- Tier-3 (MACE-MP-0 medium) verify-tier landscape and barrier tables under
  `data/processed/verify/tier3/`, computed on the Tier-2 configuration set; the B1 runner reports
  the Tier-3 basal monomer and the B2 runner reports Tier-3 barriers and marks values that are
  path maxima rather than saddle points. The Tier-3 tube recombination bands do not converge
  within twice the step budget and are recorded as flagged path maxima.
- Validation runners for B1 (Tier-1 anchor, Tier-1 convergence series and Tier-3 report), B2 (sticking barrier
  per tier and method), B3 (pair potential on coronene) and B4 (computed basal and pore site
  energies).
- `sitewindow validate --markdown` renders the human-readable validation summary from the
  machine-readable report (`validation/report.py`).
- Forward desorption model (C4): pathway networks (`kinetics/pathways.py`; the basal-plane
  monomer, ortho, meta and para populations with the published transformation and recombination
  steps and reverse steps by detailed balance; tube, vacancy, graphane and physisorption networks),
  the stiff integrator of ramps and holds with peak detection, T90 and complete-release
  temperatures (`kinetics/tpd_forward.py`), barrier sources reading every barrier table with tier
  preference, saddle flags, the Tier-1 class-offset calibration hook and the uncertainty model
  (`kinetics/barrier_sources.py`), posterior propagation of barriers and prefactors with isotope
  rules and the admissibility classification (`kinetics/workflow.py`, `admissibility.py`),
  `sitewindow kinetics run`, the B5, B6 and B12 runners, and `scripts/kinetics_after_tier1.sh`,
  which the Tier-1 queue calls once the Tier-1 barrier scans land.
- Barrier workflow: migration pathways (a hydrogen hopping to a neighbouring carbon along the
  bond-difference coordinate, with the band between the two relaxed configurations and the
  product check on the target carbon) and the C4 pathways `monomer_hop`, `para_to_meta_hop`,
  `meta_to_ortho_hop`, `meta_recomb` and `graphane_pair_recomb` (a same-side pair of chair
  graphane in a 6x6 cell).
- AED inversion: the sampler works in the log-capacities (the capacity-weight product the data
  identify) under the unchanged prior, the smoothness scale is truncated below at 0.05 with an
  acceptance target of 0.95, and `fit_until_converged` refits each material along a draw
  schedule until R-hat falls below 1.01, recording the reasons of the materials that do not
  converge (`sitewindow corpus aed --rhat-target`); the recovery span series
  (`corpus aed-recovery --spans`) fixes the identifiable temperature span of benchmark B4c.
- Benchmark B4c (diagnostic): the corpus median of the low-loading isosteric heat over the
  materials whose data identify the energy scale, qualified by the temperature span found
  identifiable in the synthetic recovery tests and by the posterior predictive check; registered
  beside B4, whose registered statistic and failure stay on record (`evaluate_B4c`).
- Thermal-smearing kinematics of the knock-on cross section in four formulations (the registered
  per-component form, the source's equations 4, 10 and 11, the source's kinematics with the
  per-component variance, the isotropic speed) compared against the B9 endpoints without fitting,
  and the angular displacement threshold of nanotube walls with its diameter dependence
  (`defects/thermal.py`, `sitewindow defects knockon-compare`).
- Defect-population workflow of C5 and experiment E7 (`defects/populations.py`, `sitewindow defects
  populations`): posterior sampling of the irradiation parameters from
  `data/registry/irradiation_parameters.yaml`, rate equations with the divacancy channel, the
  Stone-Wales channel and the phenomenological sub-threshold hydrogenation branch, the amorphization
  bound as an interval, Raman coordinates per population, admissibility against both bounds.
- Zero-point corrections of the Tier-1 barrier pathways from finite-difference hydrogen Hessians
  at the initial and transition structures, with the deuterium shift (`atomistic/workflows/zpe.py`,
  `sitewindow tier1 zpe`); the Tier-1 barrier queue lists its pathways in registry order with the
  graphane same-side pair recombination after the four B2/B5/B6 scans, and
  `scripts/rerun_after_landing.sh` reruns the calibration, the forward desorption model, the
  populations and the evaluation when anchors or barrier scans land.
- Coverage-dependent release pathways (`kinetics/coverage.py`): isolated dimers at low coverage,
  graphane-pair and cluster-edge pathways at saturation with the edge fraction of compact domains
  nucleated at a registered density; the saturated regime of the basal plane in the forward model
  (`coverage_regimes` of the kinetics report, draws as `basal_saturated`) and the regime-aware
  release sampler of the evaluation (W4 charges to saturation); the cluster-edge network and the
  tetramer pathways `cluster_para_recomb` and `cluster_ortho_recomb` of the barrier workflow,
  bracketed between the para dimer and the graphane pair until their records land.
- Molecular-channel absolute scale (`theory/molecular_scale.py`, `sitewindow theory molecular-scale`):
  per-area isotherms of the basal surface for every entropy model and pair-potential set against
  the corpus materials with a registered BET area, with the Gibbs-excess correction, the fitted
  monolayer areal density, the room-temperature out-of-fit misfit and the AX-21 shape reference;
  the selection is written to `data/registry/molecular_channel.yaml`, which the window theory and
  the evaluation read through `theory/selection.py` (baseline where absent).
- Figure, table and manuscript pipeline (`figures/`; `sitewindow figures --manuscript 1|2`,
  `sitewindow manuscript-check`): the seven main and twelve supplementary figures and the six main
  and five supplementary tables of Manuscript 1 and the six theory figures of Manuscript 2, generated
  from the cached results with the conventions of manual Section 13, captions carrying the result
  hashes, the tier label and the preliminary inputs from the status flags, number macros for every
  quantity of the text (flagged when preliminary), the bibliography from the verified reference
  registry, and the LaTeX sources of both manuscripts under `manuscripts/`; the release script
  refuses an archive while a flagged number remains and the rerun chain regenerates the set.
- W4 dischargeable capacity against the charging coverage (`evaluate/coverage_map.py`): the
  optimum coverage and the capacity there with 90 % intervals per class and release temperature,
  reported beside the registered saturation evaluation; the molecular bounds additionally per
  1000 m^2/g of accessible area; the coverage-model constants registered with their status in
  `data/registry/coverage_model.yaml`.
- Capacity evaluation of C7 (`evaluate/`, `sitewindow evaluate run`): calibrated site tables per
  class with the Tier-1 offset to the half-H2 reference and the tier, anchor and saddle flags
  (`sites.py`), window maps and theory tables on the T_r-pressure-ratio grid (`maps.py`),
  class-resolved deliverable, upper-bound and dischargeable capacity with posterior propagation of
  the site energies and of the release fractions from the C4 networks or from a barrier prior for
  classes without a computed pathway (`capacity.py`), the Pareto frontiers against the stability
  margin and the release temperature (`pareto.py`), the heterogeneity threshold test
  (`heterogeneity.py`), population-resolved capacity and the mixture bound (`irradiation.py`),
  barrier and molecular counterfactuals, negative controls and the regime diagram
  (`counterfactual.py`), Sobol sensitivity with bootstrap intervals over 2^10 to 2^14 samples
  (`sobol.py`), the hypothesis statements H1 to H6 in the manual's forms with preliminary flags
  (`hypotheses.py`) and the workflow with the G2 and G3 checks (`workflow.py`).

### Changed
- The README status table, the limitations page and the manual state the anchors read by the
  committed chain (22, previously given as 20 in places), the held-out oxygen coverage of that chain
  (2 of 4) and the zero-point correction of the 28 completed anchors, and describe as pending the
  Tier-1 graphane-pair saddle search (one of three starts ended, without a saddle), the settling of
  the 17 corpus verdicts and the (8,8) tube vacancy anchor, which exceeded the memory of the
  workstation on one rank and is held back.
- Evaluation chain on 22 Tier-1 chemisorption anchors (the basal para and meta dimers added;
  manual C3 and C4 results): the basal class takes its own transfer from four anchors, the
  leave-one-anchor-out coverage of 21 of 22 at both tiers lies above the 0.85 to 0.95 band, so
  C3 criterion (ii) is not met (previously met at 17 of 20), and the class slope extrapolated to
  the graphane configuration gives a binding energy recorded as an extrapolation, the basal
  capacities being unchanged. B5 H2 peaks 436 and 498 K and D2 peaks 444 and 504 K (previously
  435/496 and 442/504 K), B12 T90 1368 K (previously 1367 K), the H2 flat-limit peak 498 K
  (previously 496 K); no benchmark or hypothesis changes status.
- The manual records the potential set on which B4 is decided (the B3-calibrated set, as the registered leave-one-out check of it, each set beside it) and the history of that designation.
- Numerical libraries run single-threaded in every process the command line starts
  (`sitewindow.threads`, manual 10.5): the thread variables of OpenMP, OpenBLAS, MKL, Accelerate,
  BLIS and numexpr are set to one and Accelerate's BLAS and LAPACK are switched at run time, so a
  Tier-1 rank or a chain step uses one core; `SITEWINDOW_LIBRARY_THREADS` sets another count.
- The type checker of the development extras is held below mypy 2.5 (`mypy>=1.9,<2.5`): mypy
  2.5.0 reports numpy expressions returned from annotated functions as `Any` (23 sites in seven
  modules), so the type check is pinned to the checker it is written for until those returns are
  typed explicitly.
- Tier-1 graphane-pair recombination in the evaluation chain (manual C4): the pair enters with
  its path maximum at the product state, 4.377 eV, in place of the full-tier Tier-2 band (4.433
  eV under the previous offset). The basal Tier-2 offset moves to -0.191 eV over four pairs
  (spread 0.198 eV; previously -0.177 and 0.240 eV), the pooled Tier-2 offset to -0.216 eV over
  five pairs, the Tier-2 discrepancy against Tier 1 to 0.270 eV root mean square, 0.181 eV beyond
  the systematic, and the Tier-3 basal offset to +0.390 eV over four pairs, the class still
  failing the Tier-3 validation. B5 H2 peaks 435 and 496 K and D2 peaks 442 and 504 K (previously
  432/504 and 442/510 K), B12 T90 1367 K (previously 1387 K), the H2 flat-limit peak 496 K
  (previously 504 K), H4 flat clause f = 0.091; the located-only B5 peaks, the leave-one-out
  coverage, B6 and every benchmark and hypothesis status unchanged. The same chain gives the first
  sensitivity analysis under each pair-potential set (H3 supported under every set) and the
  `C2 cross-check` row; the para and meta basal anchors are added to the anchor tables.
- Path maximum of a scan that rises to its product (manual C4): a recombination scan that reaches
  its product with no converged point above the product state enters with the reaction energy as
  its path maximum (`barrier_sources.product_state_maximum`), flagged
  `path_maximum_at_product_state`, as the bands already did. The Tier-1 graphane-pair scan (4.030
  eV at 0.82 Å, 4.260 eV refined, product state 4.353 and 4.377 eV) is the only record affected.
- Tier-1 ortho recombination on the pair distance (manual C4): the 5x5 scan maximum of 1.857 eV
  (1.819 eV refined), a path maximum before a 2.41 eV step that reaches the product and passes the
  validity test, supersedes the first-construction record (2.526 eV refined, set aside as atomic
  desorption) and replaces the full-tier Tier-2 saddle as the ortho barrier; its saddle search
  found no verified saddle from three starts. The basal Tier-2 offset moves to -0.177 eV over
  three pairs (previously -0.044 eV), the pooled Tier-2 offset to -0.212 eV over four pairs
  (previously -0.135 eV), and the Tier-2 discrepancy against Tier 1 to 0.278 eV root mean square,
  0.194 eV beyond the systematic; the basal class reaches three Tier-1/Tier-3 pairs and fails the
  Tier-3 validation above the coverage band. B5 H2 peaks 432 and 504 K and D2 peaks 442 and 510 K
  (previously 448/526 and 456/542 K), B12 T90 1387 K, the H2 flat-limit peak 504 K (previously
  526 K); B6, the leave-one-out coverage and every benchmark and hypothesis status unchanged.
- Tier-1 para recombination on the pair distance (manual C4): the 5x5 scan maximum of 1.222 eV
  (1.319 eV refined), a path maximum before a 0.90 eV step that reaches the product and passes the
  validity test, supersedes the first-construction record (1.615 eV refined); its saddle search
  found no verified saddle from three starts. The basal Tier-2 offset moves to -0.044 eV
  (previously +0.103 eV), the pooled Tier-2 offset to -0.135 eV (previously -0.037 eV) and the
  Tier-2 discrepancy against Tier 1 to 0.194 eV root mean square, within the systematic; B5 H2
  peaks 448 and 526 K and D2 peaks 456 and 542 K (previously 516/620 and 534/632 K), B12 T90
  1431 K, the H2 flat-limit peak 526 K (previously 620 K), the cluster-edge network admissible;
  B6, the leave-one-out coverage and every benchmark and hypothesis status unchanged.
- Evaluation chain rerun on the four Tier-1 physisorption anchors: no estimate changes; the anchor
  flag of the captions counts the physisorption anchors beside the chemisorption anchors.
- Evaluation chain rerun on the full-tier Tier-2 sticking record and the configuration
  tie-break of the selection (manual C4): one barrier from the verification-tier configuration,
  the cluster ortho recombination (previously nine); offsets and the Tier-2 discrepancy against
  Tier 1 unchanged; with the 12x12 hop records B5 H2 peaks 516 and 620 K and D2 peaks 534 and
  632 K (previously 516/618 and 532/627 K) and the H2 flat-limit peak 620 K (previously 618 K);
  B6, B12, H4, the leave-one-out coverage and every benchmark and hypothesis status unchanged;
  C2 acceptance (iii) passes in the validation report.
- Configuration tier in the barrier selection (manual C4, configuration tier in the selection):
  the configuration tier of the run is the last key of `barrier_sources._rank`
  (`CONFIGURATION_PREFERENCE`, full tier before verification tier), so that of two records equal
  in product status, tier, saddle status and method the full-tier one is taken instead of the
  one whose table is read first. Over the records of the chain on twenty anchors the three basal
  hops take their 12x12 Tier-2 records (calibrated values 0.0004 to 0.0058 eV higher) and the
  Tier-3 sheet cluster-para entry of the graphene-limit report the 12x12 scan maximum; offsets,
  discrepancies, the Tier-3 validation and every other estimate are unchanged.
- Evaluation chain rerun on two further Tier-1 anchors (the second hydrogen at the
  monovacancy and the Stone-Wales first-neighbour monomer; 20 of 49) and the full-tier Tier-2
  meta set (manual C3 and C4): Tier-2 leave-one-anchor-out coverage 17 of 20 (0.85, on the
  lower edge of the registered band; previously 17 of 18), the two basal anchors joining the
  carbonyl-pair hole carbon outside their intervals; the basal meta recombination takes the
  verified 12x12 saddle (1.401 eV under the basal offset; previously 2.521 eV from the 9x9
  band), which lowers the central H2 peaks to 516 and 618 K (B5 still fails) and the H2
  flat-limit peak to 618 K; the Tier-3 discrepancy against Tier 2 is 0.790 eV over twenty pairs;
  the report at the channel radius of 3.0 A is written under the coverage band, the basal class
  (three pairs, all covered) failing above it. No benchmark or hypothesis status changes.
- Evaluation chain rerun on the Tier-2 verification-tier saddles of the pathways with Tier-1
  records (manual C4): the (10,10) exterior search found no verified saddle, so its full-tier
  climbing image (2.298 eV under the armchair offset) enters as a flagged path maximum, and the
  1.36 nm tube's T90 becomes 700 K [504, 906], the ordering probability 0.63 and its complete
  release 799 K with probability 0.76 below 900 K; B6 still fails. The verified 10x10 sticking
  saddle becomes the Tier-2 member of the sticking pair, so the basal and pooled offsets rest on a
  verification-tier pair and nine barriers carry that flag. The Tier-3 discrepancy against Tier 2
  is 0.818 eV over sixteen pairs. No other estimate, benchmark or hypothesis status changes.
- Anchors beside the Tier-1 barrier steps (manual C2): the remaining 31 Tier-1 anchors run in a
  second Tier-1 queue on the verification pool's cores, claimed one at a time in registry order,
  instead of after the barrier steps; the barrier queue joins them with its five ranks when its
  steps end.
- Coverage band of the Tier-3 admission (manual C4, coverage band of the Tier-3 admission): the
  per-class validation applies acceptance criterion (ii) of C3 as a band, so a class passes only
  when its leave-one-out coverage lies between 0.85 and 0.95 (`TIER3_VALIDATION_MAX_COVERAGE`,
  compared exactly as a fraction) and complete coverage fails; no count of fewer than seven
  pairs lies in the band (`TIER3_VALIDATION_FEWEST_PASSING_PAIRS`, `fewest_passing_pairs`). Each
  class reports the band, the fewest passing pairs and whether its coverage lies below, inside or
  above the band. No estimate changes: no class has more than three Tier-1/Tier-3 pairs.
- Evaluation chain rerun under the admission of Tier-3 barriers (manual C4): 22 Tier-3 records of
  11 pathways are withheld (basal two Tier-1/Tier-3 pairs, monovacancy none) and no estimate or
  decision changes against the chain on the full-tier sheet set. The Tier-3 monovacancy and
  cluster para values that entered the chain on all 18 anchor stretch corrections are removed.
  Long runs that end abnormally are rerun from their checkpoints at most twice (manual 10.5);
  the Tier-1 runs use the shared-memory MPI transport.
- Evaluation chain rerun on the full-tier 12x12 sheet set on the pair distance and the Tier-1
  (5,5) exterior record (manual C4): the Tier-2 ortho and para saddles are verified (2.262 and
  1.297 eV); the cluster and monovacancy pathways have path maxima only (Tier-2 monovacancy 2.659
  eV, the band's highest image at the product, no verified saddle); the Tier-1 (5,5) record is a
  refined path maximum of 2.140 eV with no verified saddle. The ortho barrier enters from the
  verified 12x12 saddle (2.365 eV), the armchair offset is -0.317 eV, and the full-tier Tier-2
  monovacancy and cluster para records displace their Tier-3 records, so no Tier-3 barrier is
  selected. B5 fails (H2 peaks 536 and 628 K), B6 fails (T90 649 and 698 K, ordering 0.65,
  release of the 1.36 nm tube at 797 K with probability 0.86 below 900 K), B12 fails (T90 1476
  K). The monovacancy network becomes inadmissible (T90 783 K) and the cluster-edge network
  undecided (0.87). H2 and H4 stay undetermined; H6 becomes not tested, every condition comparing
  zero with zero. Previous values are kept in the manual as superseded.
- The Tier-2 discrepancy is measured against Tier 1 with whatever Tier-1 pairs exist, the
  registered calibration of C3 (`barrier_sources.DISCREPANCY_REFERENCE`); the measurement against
  Tier 3 when Tier-1 pairs number fewer than three, a decision after registration, is reported as
  a sensitivity analysis (`discrepancy_reference_sensitivity`). Every barrier is calibrated, so no
  estimate changes.
- Evaluation chain rerun on the stretch corrections of all 18 anchors and the pair-distance
  confirmation records (manual C4): hydrogen barrier correction -0.132 eV pooled, the basal class
  unchanged at -0.129 eV. Of 37 path maxima 14 pass and 23 are set aside (the two Tier-3 records
  of the first construction now superseded). B5 fails (H2 peaks 484 and 564 K), B6 fails (T90 783
  and 823 K, ordering 0.64), B12 fails (T90 1470 K), also at the channel radius of 3.0 A (H2 peaks
  536 and 724 K; T90 870 and 908 K, ordering 0.58; T90 1558 K). The monovacancy network is
  computed on its Tier-3 pair-distance record (2.365 eV calibrated, T90 710 K, undecided); the
  cluster-edge network becomes admissible. H2 and H4 stay undetermined (H2 also at 3.0 A, flat
  peak 724 K); H6 is supported on its mixture-bound clause through 15 conditions with a nonzero
  median, its mixed-class clause not tested. Results are the same under the Tier-3 reference of
  the Tier-2 discrepancy. The Tier-2 (32,0) tube saturation set of the first construction is
  added.
- Evaluation chain rerun on the Tier-1 sheet saddle table and the zero-point corrections (manual
  C4): the para search found no verified saddle from three starts, so the para pathway keeps its
  flagged Tier-1 path maximum (1.615 eV) and the ortho pathway enters from Tier 2; the sticking
  saddle is verified (0.142 eV). Every recombination barrier takes the anchor-stretch zero-point
  correction of its class; the chain read the stretch file while it held five of the 18 anchors
  (hydrogen barrier correction -0.129 eV on the basal plane). B5 fails (H2 peaks 484 and 564 K),
  B6 fails (T90 783 and 823 K, ordering 0.64), B12 fails (T90 1470 K); H2 and H4 stay
  undetermined and H6 not tested. The Tier-3 (32,0) tube saturation set is added. These values are
  superseded by the chain on all 18 anchors.
- B5, B6, B12, H2, H4, H6 and the W4 capacities under the validity test of path maxima: the ortho
  barrier enters from Tier 2 (1.718 eV), the basal and pooled Tier-2 offset is +0.084 eV over two
  pairs (from +0.353 eV over three), and the vacancy classes take the barrier prior. B5 fails
  (H2 peaks 520 and 602 K, from 580 and 768 K), B6 fails (T90 810 and 867 K, ordering 0.66,
  complete release of the 1.36 nm tube at 943 K with probability 0.33 below 900 K), B12 fails
  (T90 1513 K), all provisional; H2 and H4 stay undetermined and H6 not tested; no class has a
  positive median dischargeable capacity under W4, and the basal plane's capacity against charging
  coverage at 573 K has a median of 0.23 wt% at a coverage of 0.03. The superseded values stay on
  record in the manual.
- The Tier-2 saturated-regime sets of the (8,0) and (10,0) tubes enter the records (cluster-ortho
  scan maxima reaching the product without a verified saddle; both tubes stay on the sheet proxy).
- B6, H2, H4 and H6 under the registered calibration footing of the barriers: tube T90 902 K at
  0.68 nm against 960 K at 1.36 nm with ordering probability 0.60, complete release of the 1.36 nm
  tube at 975 K with probability 0.23 below 900 K, so B6 fails as before and stays provisional;
  H2 stays undetermined, H4 stays undetermined (largest probability of release above one half on
  a computed pathway 0.10, from 0.13), and H6 changes from supported to not tested, both of its
  clauses comparing zero with zero in every condition. The values on the uncalibrated tube
  barriers stay on record in the manual.
- The Tier-2 tube exterior, graphane-pair and monomer sticking pathways and the Tier-2
  saturated-regime set of the (4,4) tube are rerun in the full-tier configuration against the
  cache of the verification-tier runs (no energy evaluated, identical values); the barrier sources
  read the full-tier records.
- The tube exterior ortho pathway is built at the registered armchair registry (30 degrees to the
  axis). The first Tier-1 (5,5) record, computed for a pair at 90 degrees whose scan did not reach
  the product, is set aside in `data/processed/superseded/tube_construction/tier1` with the armchair
  class offset it set; B6 fails as before that record landed (tube T90 780 against 851 K, ordering
  probability 0.59, complete release of the 1.36 nm tube at 944 K with probability 0.37 below
  900 K).
- H6 depends on the pending zero-point corrections of the barriers and the pending Tier-1 verified
  saddles; H1 is shown not to depend on the pending zero-point correction of the binding energies.
- The class offsets and the measured inter-tier discrepancy follow one rule, the registered one
  (every pathway computed at both tiers); Tier 2 now carries its discrepancy against Tier 1 (four
  pairs with the Tier-1 (5,5) tube exterior barrier, 0.543 eV beyond the systematic) and Tier 3
  against Tier 2 (thirteen pairs, 0.854 eV).
  Kinetics, populations, evaluation, validation report, figures and manuscript macros regenerated
  on it: B5, B6 and B12 fail and are marked provisional (B6 ordering probability 0.66, complete
  release of the 1.36 nm tube below 900 K with probability 0.00), the
  saturated sheet's 473 K release 0.35 wt%, no hypothesis status changes; the located-only rule
  is reported beside them as a sensitivity analysis and changes no decision.
- The tube pathways of the first construction are set aside at Tiers 2 and 3
  (`data/processed/superseded/tube_construction`): a climbing-image band accepted across a scan
  discontinuity without a Hessian or basin test, and a pair registry that changed with the diameter.
  Every tube returns to the sheet proxy until its pathways are recomputed with verified saddles.
- Kinetics, populations, evaluation, validation report, figures and manuscript macros regenerated
  on the sheet's verified Tier-3 saddles and with every tube on the sheet proxy: B6 ordering
  probability 0.58, the saturated sheet's 473 K release 0.32 wt%, the largest P(f > 0.5) of an
  evaluated class 0.17; no benchmark decision or hypothesis status changes.
- Manuscript sentences on the coverage optimum of the basal plane, the mixture-bound and
  mixed-class clauses of H6 and benchmark B5 are generated from the result files
  (`BasalCoverageStatement`, `BasalCoverageDiscussion`, `HsixMixtureStatement`,
  `HsixSynergyStatement`, `BfiveStatement`), so that an undefined optimum, an informative clause
  or a peak outside the tolerance is stated as such.
- Integration of the rate equations: each reversible pair of steps enters the populations as one
  net flux, first-order rates are linear through zero, the ramp is integrated in the temperature
  rise, the analytic Jacobian is supplied and the solver is Radau IIA instead of BDF, whose
  unfiltered error estimate stalled on equilibrated fast hop pairs. Removes a rounding drift of up
  to 1.7e-3 in the release of draws with near-zero hop barriers and the undefined ramps of such
  draws; checked against the exact solution of the linear basal network.
- A tube leaves the sheet proxy only on a complete set of saturated-regime pathways at Tier 2 or
  Tier 1; a complete Tier-3 set is reported beside the decision and never used in it
  (`tier3_tube_pathways_reported_not_deciding`).
- Every barrier carries the measured discrepancy of its tier against the next higher tier as an
  extra independent standard deviation in the release evaluation (`tier_discrepancy`).
- H6 reports a clause whose comparisons all set zero against zero as not tested; its outcome
  follows the registered criterion with that clause not tested, and the first status is kept.
- The canonical hash masks an abbreviated result-file hash only where a hash is written and hashes
  the leading comment lines of a CSV file; the stored verification reference is rehashed.
- The molecular-channel entropy model and monolayer areal density of C1 are selected from the
  per-area isotherm comparison (harmonic oscillator, 6.37 molecules per nm^2, the commensurate
  monolayer) in place of the baseline (constant -8 R, 10 per nm^2); the baseline stays in the
  model set and is reported beside the selection.
- Benchmark B9 is decided under DERIVATIONS 6.2 as corrected to the source's variance convention
  (the Gaussian of the beam-direction velocity carries half of the full Debye mean-square velocity,
  the source's equations 10 and 11, with the moving-target transfer of its equation 4) and passes;
  the form first written (per-component variance) failed the 80 keV criterion by two orders of
  magnitude with no fitted parameter while the source's own form reproduced both endpoints, which
  identifies the first form as a derivation error rather than a threshold choice. The first form
  is kept as 6.2-first, its failure stays on record as validation row B9-first, and the B9
  thresholds are unchanged (registry `derivation` and `decision_log` fields).
- Anchor pairs of the calibration prefer the Tier-2 value computed in the anchor's own cell
  (the anchor-cell table `data/processed/full/anchor_cells/`, built with `landscape build
  --cnt-length`) over the cross-cell match, after the three-cell Stone-Wales tube anchor showed a
  0.75 eV cell-length dependence of that configuration at Tier 2; the pairing is recorded per pair.
- The B9 runner decides the benchmark with the registered smearing formulation and records the
  three alternative formulations, which of them reproduce the 80 keV tail and which the population
  model adopts; DERIVATIONS 6.2 keeps the registered form and adds the variance convention of the
  source as 6.2'.
- The B5 registry entry records the ramp rate of the source spectra (1 K/s) and B6 the thermal
  protocol of the source (a flash anneal to 873 K), both read in open sources named in the entries;
  the manual's C4 section corrects the assignment of the direct and the meta-mediated recombination
  to the para and the ortho dimer following the published mechanism, keeping the first statement
  visible.
- The first stage-2 corpus inversion (softmax parameterization, unconverged chains) and its
  recovery results are kept under names stating the parameterization; `aed/` holds the converged
  rerun.
- Tier-2 protocol: Fermi smearing at an electronic temperature of 3000 K and 12x12 (full) or
  9x9 (verify) graphene cells for every sheet class, after the convergence series showed that
  the Gamma-only sampling of tblite makes chemisorption energies oscillate by up to 1 eV between
  cell sizes that fold the Dirac point onto Gamma and those that do not. Calculator settings are
  read from the tier configuration (`calculator_settings_<engine>`); armchair nanotubes use six unit
  cells and zigzag tubes four. The Tier-2 B1 report reads the landscape table and names the cell
  and the smearing; the verify-tier landscape is recomputed and the full-tier landscape computed under
  the revised protocol.
- The benchmark registry carries the B1 convergence bound (0.02 eV) transcribed from the
  acceptance criteria, so the convergence runner reads its threshold from the registry.
- Verification-tier configuration lists the manual's reduced class set (basal, monovacancy,
  Stone-Wales, three armchair nanotubes) and the reduced Tier-1 anchor settings.
- `environment.yml` installs tblite from conda-forge (`tblite-python`) so that GPAW and tblite
  share one OpenMP runtime in the same process.
- `fetch-isodb` checks out the ISODB commit recorded in `data/sources.lock` instead of the mirror's
  current HEAD, so the corpus is pinned as specified in manual Section 6.2; `--update` moves the pin
  to the current HEAD. The lock file records the mirror URL together with the commit.

### Fixed
- Placement of the refinement points of a pair-distance scan (manual C4, construction of the
  recombination scans): a refinement point on the reactant side of the coarse maximum, at a
  longer H-H distance than the point it starts from, lay outside the lines to H2 and was left at
  that point's geometry, where a relaxation that starts below the force threshold takes no step;
  `barriers.set_pair_coordinate` now moves the pair symmetrically along its axis to any distance
  outside the lines, and the pair evaluator does not evaluate a point placed more than
  `PAIR_PLACEMENT_TOLERANCE_A` from its grid value.
- The full-tier tube barrier pathways were placed on the tier's nominal diameter nearest the
  registered one, which put the 0.68 nm pathway on the (4,4) tube; the registered diameters are
  now passed to the catalogue at every tier.
- Posterior samplers compile with strict arithmetic; the same seed had given different chains with a
  cold and a warm compile cache.
- A cached relaxation returns its positions in full precision, so that a resumed barrier scan
  continues from the geometries of an uninterrupted one.
- GPAW estimates its Fourier-transform plans instead of timing them, so that energies repeat between
  runs and ranks; the Sobol bootstrap is seeded (the library had taken the seed 0 for none).
- The canonical hash of a regeneration treats numerical zeros as zero and no longer compares the byte
  hashes that workflow manifests list; a manifest records the source commit the run started from.
- An engine error that reaches one rank of a parallel run ends every rank with its own exit status
  instead of leaving the others in a collective call; the failed point restarts with the damped
  mixer. A Tier-1 barrier run had hung on a density that one rank rejected as charged.
- A relaxation or single point whose structure loses the point group of its starting geometry is
  retried once without point-group symmetry under the same Hamiltonian and cache key; the Tier-1
  barrier scans had aborted there.
- A barrier path that ends in another product than its pathway's own never replaces a path that
  reaches the product; the Tier-2 scan of the para cluster-edge pair ends in the ortho product.
- The Monte Carlo streams of the evaluation are seeded by a stable hash (they had used the
  per-process randomized string hash), the coverage grid starts at 0.002 and no optimum is reported
  where the median capacity is zero or, unflagged, at the edge of the grid.
- H4 no longer evaluates or cites a tube whose saturation pathways are the sheet's, and the status
  of H5 is generated from the corpus counts instead of being a fixed sentence.
- Two citations of the reference registry: the article number and author initials of Thomas2022
  and the volume and page of Gavardi2009.
- Continuous integration: formatting, static types in a non-editable installation, and tests that
  assumed optional packages.
- The vacancy-adatom recombination of the defect rate equations carried no activation energy, so
  that vacancies were annihilated at their formation rate and the accumulation fell about 250 times
  below the published loss rate; the rate now carries the adatom migration energy (0.4 eV) and
  the accumulation check against the source's loss rate is recorded in the registry.
- Type annotations in `theory` and `kinetics` satisfy mypy strict with current numpy stubs: the
  `EntropyModel` protocol exposes `name` as a read-only property so that frozen dataclass models
  conform, array-returning functions declare their dtype, and `rate_constant` accepts array
  temperatures.

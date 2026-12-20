# M18 · Native rotation symmetry

Replace the DIALS call between [integration](quicken-integrate-rotation-parity.md)
and [scaling](quicken-scale-rotation-plan.md). The first release targets the
default macromolecular rotation workflow, including joint analysis of multiple
sweeps. The initial native command accepts P1 inputs. See the [results and remaining work](quicken-symmetry-parity.md).

```sh
quicken symmetry integrated.expt integrated.refl nproc=4
quicken scale symmetrized.expt symmetrized.refl d_min=auto
```

The deliverable is a Rust command that runs without Python, cctbx or DIALS.
It must determine the Laue group, choose the conventional setting, test screw
axes and write the final space group and indices consistently. A correct
Laue group alone can still leave the wrong space group in the merged MTZ.

## 1. Freeze the reference before porting

Start with the local DIALS checkout at
`efc16a8bdeb5d6ec472ec23b9714373116445625`. Record the actual DIALS,
dxtbx and cctbx revisions, effective PHIL, input hashes, CPU affinity, wall
time and peak RSS for every baseline. Run in separate output directories.

```sh
dials.symmetry integrated.expt integrated.refl nproc=4
```

Use 8BXT (P 6/m) and 9XYK (P 1 2/m 1) first, then 9S04 and multi-sweep
1VQR and 36GK. These are Laue labels from the scaling benchmarks. Capture
the final Hall symbol independently from each output experiment. Start
both implementations from identical integrated files. The
[scaling fixtures](quicken-scale-rotation-parity.md) already encode a
symmetry decision and serve only as downstream controls.

Add a reference exporter and comparator under `tools/parity/`. Save
`dials.symmetry.json`, log, HTML and output pair outside Git. The command
writes JSON **before** absence testing. Instrument the reference to record
intermediate arrays and decisions below, with stable input row numbers.
Keep small regression cases and a reproducible manifest in Git. Repeat
the reference with the default seed to measure any variation.

## 2. Implementation order and checks

Follow `src/dials/command_line/symmetry.py` and
`src/dials/algorithms/symmetry/`. At each stage test the Rust calculation
on captured inputs before connecting it to the preceding stage.

1. **Prove reindexing first.** Add a test-only replay of the reference
   operators and final group. Use the existing experiment and reflection
   readers and writers. Resolve IDs by experiment identifier and preserve
   model sharing. Keep a per-sweep input-to-minimum operator and a common
   minimum-to-best operator. Compose exactly with rational arithmetic.
   Remove input centring absences before primitive conversion and reject
   remaining fractional indices. Follow DIALS' `reindex_experiments` for
   crystal constraints and scan points. Check every HKL, row order, ID
   mapping, static and scan-varying A matrix against DIALS. Test that a
   pure basis change preserves A·h before imposing symmetry constraints.
   Pass the replay output through both scalers before tackling inference.

2. **Find compatible cells and candidate settings.** Port
   `change_of_basis_ops_to_minimum_cell` and the metric subgroup search.
   Match the reference median cell, reduction, lattice rotations, subgroup
   embeddings, best-cell transforms and ordering. Start with relative
   length tolerance 0.05, angle tolerance 2°, lattice max delta 2° and
   best monoclinic beta enabled. Reuse Hall operations in
   `crates/index/src/symmetry.rs` and ASU mapping in `scale_asu.rs`.
   Neither lookup performs the metric search. Put reusable basis and
   lattice code in the index crate. Compare complete candidate lists,
   including distinct embeddings of the same group. Exercise centred,
   nearly orthogonal monoclinic and pseudosymmetric cells on both sides
   of tolerance boundaries. Fail with sweep IDs for incompatible cells.

3. **Prepare the scoring data.** In `crates/quicken/src/symmetry/` keep
   separate views of the full reindexed rows and the analysis subset.
   Respect valid image ranges and DIALS' conditional first-360° selection.
   Reproduce intensity choice, corrections, partial handling at threshold
   0.4, flag and variance filters, outlier rejection and per-sweep anomalous
   merging. Compare retained row IDs at each filter, then HKLs, multiplicities,
   intensities and sigmas. Reject a sweep emptied by filtering. Test a
   sweep longer than one turn and verify later rows survive in the output.

4. **Normalise and select resolution.** Follow the base analysis in
   `__init__.py` for sigma correction on unscaled data, per-dataset
   anisotropic maximum-likelihood normalisation (`ml_aniso`) and automatic
   resolution selection. Capture fit parameters, normalised arrays, bin
   populations, mean signal and CC½ curves, both cutoff estimates and the
   final selection. Match the defaults 4 and 0.6 and the fallback when
   a fit fails. Check any shared scaling routines against these fixtures
   before reuse. Scaling has its own automatic cutoff.

5. **Rank Laue groups.** Port `laue_group.py`. Reproduce unrelated-pair
   sampling with seed 230, the CC uncertainty estimate and expected true
   CC. Compare matched pairs and counts per operation, correlations,
   truncated Cauchy likelihoods, subgroup probabilities, confidence and
   tie order. Test with recorded samples first, then generate them natively.
   Fix sampling order independently of worker count. Include a case where
   intensity evidence rejects the highest metric symmetry. Select the
   winning acentric MX group and reindex both views using step 1.

6. **Resolve systematic absences.** Rebuild the merged table from the
   reindexed analysis subset at the resolution actually retained. Follow
   `absences/run_absences_checks.py`, `screw_axes.py` and
   `laue_groups_info.py` for direct tests at significance 0.95.
   Compare axial rows, present and absent counts, scores, ranked groups,
   warnings and final setting. Cover sparse axes, no applicable test and
   indistinguishable alternatives such as I 2 3 and I 21 3. Preserve
   DIALS' ambiguity warning and choice. Apply the result to all crystals
   and write the full output pair without filtering away weak evidence.

7. **Expose the command.** Wire CLI, PHIL and help alongside scale.
   Support the integrated pair, multiple matched pairs, `nproc`, `seed`,
   automatic or numeric `d_min`, `partiality_threshold`,
   `systematic_absences.check` and output paths. Emit compatible analysis
   JSON including per-sweep operators, a log with the final decision and
   an HTML summary of the scores and absence evidence. Test custom paths
   and disabled absence checks. Reject unsupported options before writing.
   Defer stills, scaled inputs, forced groups, alternative normalisations,
   Fourier and small-molecule tests, and automatic exclusion of incompatible
   cells. Report these limits in help.

## 3. Release gates

- **Same inputs.** Require exact candidate and winning settings, composed
  operators, final Hall symbols, HKLs, identifiers, flags and unaffected
  columns on all five datasets. Compare transformed models numerically.
  Start with absolute tolerance 1e-6 for CC and probabilities and relative
  Frobenius error 1e-7 for A. Calibrate against reference repeats before
  freezing tolerances. Investigate every decision mismatch separately.
  Equivalent alternate settings need an explicit basis comparison and
  remain a compatibility difference.
- **Isolate downstream effects.** For each scaler, compare its run on
  native symmetry output with its run on DIALS symmetry output. Hold
  integration fixed and run both mergers. Apply the
  [rotation scaling parity criteria](quicken-scale-rotation-plan.md#4-parity-bar)
  to resolution, retained reflections and merging statistics. Track existing
  scaler or merger discrepancies separately.
- **Whole pipeline.** Repeat the symmetry comparison on native integration
  outputs, then run import through merge without DIALS on PATH. Verify MTZ
  symmetry and merged intensities in a common ASU. Extend to the
  [15-dataset indexing set](quicken-refine-plan.md#hdrmx-validation-on-2026-12-20)
  where integration succeeds. Record upstream failures separately.
- **Reproducibility and cost.** Compare one and multiple workers for identical
  decisions and row order. Benchmark release builds against the pinned
  reference on the same machine, reporting median of three runs and peak
  RSS by dataset. Profile normalisation, pair matching and I/O before
  parallelising. Publish results and remaining exceptions in
  `docs/quicken-symmetry-parity.md` before switching benchmark scripts.

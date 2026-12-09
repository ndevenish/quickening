# Standalone `quicken scale` implementation plan

Implement joint KB scaling for stills without a reference in Quickening. Verify the output with DIALS merging, then add fixed-reference MTZ scaling. Keep the implementation in a Quickening worktree. The command runs independently of xia2. Saved PAL reduction inputs and DIALS outputs provide the fixtures. See [the DIALS reduction notes](dials-reduction.md) for the existing workflow and parity checks.

## Command and scope

The proposed command accepts one or more paired DIALS experiment and reflection files:

```bash
quicken scale input.expt input.refl \
  output.experiments=scaled.expt \
  output.reflections=scaled.refl
```

The first milestone covers stills, the KB model, summed intensities, and the effective DIALS settings needed for the Helsinki and CcP Fe⁴⁺ Compound 1 replays. Fail clearly on unsupported options. Use existing filtering and cosym outputs as inputs, including the fitted batch models that Helsinki carries into final scaling. Reference scaling follows in packet 8. ΔCC½ filtering and other scaling models are outside this plan.

The [packet 1 parity contract](quicken-scale-parity.md) records the PAL inputs, DIALS settings, replay commands, checkpoint fields and acceptance targets.

## Work packets

Give each model one packet or one subdivision. Commit the code, tests, and verification notes before handing off. The next model should be able to reproduce the check using the recorded command and fixture paths.

| Packet | Deliverable | Completion check |
|---|---|---|
| **1. Capture DIALS baselines** | Record the DIALS version, effective PHIL, commands, input pairs and any retained experiment identifiers after filtering and reindexing. Capture a small completed DIALS case, matched Helsinki and CcP subsets, and full PAL input manifests. Agree on the CLI interface and acceptance budgets. Keep bulk data outside Git. | Run the small case twice. Record which fields are deterministic, numerical tolerances, and the wall-time and RSS targets for the full runs. Record the checkpoint fields and commands needed by packets 2–6 before starting implementation. |
| **2. Prepare observations** | Read one file pair at a time using Quickening’s readers. Implement the supported reflection cuts and summed-intensity corrections. Retain compact fitting columns and an experiment identifier and original row reference for each observation. | Compare row identities, flags, corrected intensities, variances, and resolutions with the DIALS preparation checkpoint. Exercise multiple input pairs and filtered rows. |
| **3. Build symmetry groups** | Map Miller indices to the asymmetric unit and build compact observation-to-group and group-to-observation indices. Keep the mapping stable while active observations change. Report file, crystal, observation and group counts during construction. | Match DIALS group membership by ASU Miller index and original row identity. Test repeated observations, Friedel mates in supported anomalous modes, and groups emptied by filtering. Measure grouping time and RSS on both PAL subsets. |
| **4a. Evaluate the joint KB objective** | Implement the KB model, weighted group intensities, objective, and derivatives. Document parameter conventions and initialization against the DIALS source and fixture. | Compare objective values and gradients at recorded parameter vectors. Check analytic gradients with finite differences and test a synthetic case with known relative scales. |
| **4b. Refine the joint KB model** | Wire the verified objective into refinement. Match the supported DIALS stopping rules and record iteration progress. | Compare the first refinement pass on the small PAL case. Compare fitted predictions while accounting for any global scale ambiguity. |
| **5a. Reject outliers** | Implement the supported DIALS rejection passes in order, using the existing groups and updating masks. | Compare per-pass flags and active observations with DIALS checkpoints. Check groups emptied by rejection. |
| **5b. Fit the error model** | Implement the supported error-model passes and variance updates, reusing the groups as weights change. Complete the joint scaling pass sequence. | Compare fitted error parameters, adjusted variances, and final scaled intensities against the baseline. Report the first mismatching pass if parity fails. |
| **6. Write outputs and verify merging** | Write scaled `.expt` and `.refl` files with experiment IDs, scaling models, flags, inverse scales, scaled intensities, and variances in the format DIALS expects. | Load the files with DIALS and merge them with its existing tooling. Compare experiment and reflection identities, scaled columns, merged intensities and uncertainties, and headline merging statistics. |
| **7. Run full PAL acceptance tests** | Replay Helsinki and CcP. Report elapsed time, counts, and memory during loading, grouping, each fit and error-model pass, and output writing. Capture peak RSS across the whole process and keep the commands and logs. | Both full replays complete within the agreed worker budgets and merge with DIALS. Where a full DIALS baseline is unavailable, use the matched subsets for numerical parity and the full runs for completion and resource checks. |
| **8. Scale against a reference** (MTZ data or PDB model; decided 2026-12-09 to include models, [plan](#packet-8-scaling-against-a-reference)) | Read target intensities from a reference MTZ, or compute them from a PDB model as DIALS does (mmtbx `fmodel`), and fit each crystal against its matched target observations. Reuse observation preparation, symmetry mapping, the KB model, the error model and output writing. | Compare against DIALS using the same reference and input. Include missing target reflections and crystals with insufficient matches. Re-run the joint scaling fixtures. |

## Review follow-ups (2026-12-05)

A review of the branch after packet 5b found the following. Each item is assigned to the
packet it must close before. Do them in this order; strike an item through when it lands.

**Before packet 6 is closed**

1. ~~**Round-3 outlier weights after a failed error fit.**~~ Done: the third joint round
   uses the current error model, the reset default after a failed fit. Pinned by the
   `pipeline` unit test `third_round_uses_default_error_model_after_a_failed_fit`.
2. ~~**Test the chained pipeline.**~~ Done: the pass sequence is
   `quicken::scaling::pipeline`, and `verify_all.sh` ends with `quicken scale` on each
   fixture compared pass by pass against the DIALS captures
   (`compare_scale_pipeline.py`; see the parity doc's end-to-end section).
3. ~~**The Helsinki error-fit inverse-scale gap.**~~ Done: `scale_pal.py capturefits`
   records every DIALS refinement pass. The cause was not the stopping rule: quicken kept
   the warm input `outlier_in_scaling` flags, which DIALS' `prepare_input` clears. With
   that fixed, every fixture agrees to ≤1.2e-12 end to end, so the 1e-5 fitted-value
   budget stands.
4. ~~**Combined partials end to end.**~~ Done: DIALS also drops the absorbed rows, but
   writes the summed values on the representative, keeps every input column and keeps
   the pre-combination `original_index`. quicken now does the same. The synthetic
   `ccp-partials` fixture covers it in `verify_all.sh` (parity doc, "Combined partials").

Packet 6 merge check: done 2026-12-05. `dials.merge` on quicken's outputs
matches DIALS for all fixtures, apart from Helsinki's French-Wilson columns
and shell completeness, which come from crystal-vector ULPs (parity doc, packet 6).
`verify_all.sh` runs it.

**Before packet 7 (full PAL replays)**

5. ~~**Streaming I/O and memory.**~~ Done: each `.expt` is read once, preparation and
   output each read one `.refl` at a time and only the columns they use, and the output
   streams through `refl::TableWriter`. Peak RSS on the largest fixture fell from 381 to
   180 MB (parity doc, "Streaming I/O").
6. ~~**One grouping structure.**~~ Done: `groups::build` runs once and also holds the
   anomalous ids and each dataset's rows presorted by group. The fit table, the
   per-dataset and joint outlier rounds and the error-model input are subsets of it,
   renumbered by `groups::compact`; nothing re-maps Miller indices or hashes ASU indices
   after the first build. The stale `obs_fit` is gone. Outputs are bit-identical to before;
   release wall time fell 18–20% (Helsinki error-fit 0.85 → 0.70 s).
7. **Parallelism and `nproc`.** Deferred to "After parity" (decided 2026-12-05): most of
   the gain needs summation orders DIALS doesn't use, and the profile that should guide it
   comes from the full replays. Before packet 7, only rename `scaling_options.nproc`'s role
   as the DIALS block count so it isn't mistaken for a thread count. The thread count has
   its own top-level `nproc` (quicken's; `dials.ssx_scale` has none), which xia2's
   quicken backend sets from its `nproc`. It is not used yet: quicken scale warns and runs
   on one thread.

Packet 7: done. Helsinki (2026-12-06): the full 72,856-crystal scale matches DIALS with
no hard failure (25.7 min, 28.5 GiB, one core; DIALS 88.7 h), and its merge matches DIALS'
(2026-12-07). CcP (2026-12-07): the full 21,160-crystal cold scale matches DIALS' rows and
flags exactly (4.2 min, 5.0 GiB; DIALS 5.9 h). Its fitted values differ by ~5e-7 (k) and
3.2e-5 (error-model b), beyond the fixture budget for some, but quicken with only the
block count changed differs from itself by the same amount: the 1e-5 budget (item 3) holds
on the fixtures and on warm Helsinki, not on a full cold scale, where rounding sets the
result at that level. The merges inherit it (parity doc, "Packet 7: full CcP (PAL)").

**Cleanups (any time)**

8. ~~**Shared L-BFGS behaviour change.**~~ Done. The review's premise was wrong:
   "not a descent direction" with a passing traditional test (eps 1e-5) is a soft stop
   in scitbx's default `exception_handling_parameters.filter`, so for every
   `scitbx.lbfgs.run` caller, indexing's stills outlier fit included. The original port
   missed it; the scaling change fixed it for all callers, so it stays unconditional.
   Two real differences from scitbx are fixed. A zero starting gradient now runs the
   callback and the convergence tests (`StopReason::ZeroGradient` only if none stops it),
   not a line-search error. The filter's traditional test now uses the last evaluated
   gradient, which after a step at the lower bound is a trial point's. Both are pinned
   by `lbfgs` unit tests.
9. ~~**Parameters versus constants.**~~ Done: `pipeline::Settings` carries an
   `ErrorModelSettings` (min partiality, bins, min I/σ, min multiplicity, min Ih) built from
   the validated `Params`; the constants remain only as the values `validate()` accepts.
   `DEFAULT_ERROR_MODEL` stays a constant: DIALS hard-codes `[1.0, 0.02]` both for unset
   `a`/`b` and for the failed-fit reset in `ErrorModelRegressionRefiner`, with no PHIL
   parameter behind either.
10. ~~**Small fixes.**~~ Done: `Observation::initial_outlier` is now `outlier`, the
    misleading "using fallback [1.0, 0.02]" message is fixed, and the duplicate
    `scale_asu_oracle.npy` is deleted (only `.raw` is read; `gen_scale_asu.py` writes only it).
11. ~~**Docs.**~~ Done: `docs/quicken-scale-parity.md` is cut to the contract, one
    `verify_all.sh` recipe and the current results (1,111 → 473 lines); the E² porting
    spec moved beside its verifiers in `tools/parity/e2spec/README.md`.
12. **Output column layout.** Two independent parts:
    - ~~**Vector chunks.**~~ Done 2026-12-07: vector columns are chunked `(R, 1)`, one
      component per chunk, as DIALS writes them (they were `(R, 3)`, components
      interleaved). All of the size gap was this: on Helsinki the vector columns were
      5.17 GB larger and the scalar ones the same. Full CcP: `scaled.refl` 4.91 → 4.09 GB
      (DIALS' 4.09 GB), every column and attribute identical, output writing unchanged
      (57.8 → 59.3 s, so it is not limited by bytes written). Disk only: the merge reads
      one vector column, `miller_index`, and it was 0.05 GB of the gap.
    - **Contiguous columns.** Each column is still stored in one run per input pair,
      interleaved with the others; DIALS writes each column contiguously. A cold
      20-thread read of the merge columns from Lustre is 2× slower for it on the same
      OST (merge parity doc, packet 8). Fix: spool each column's compressed chunks
      (the writer compresses them itself and writes them with `write_chunk`, so no
      recompression) and copy them into the file column by column at the end. The
      cost is one more write and read of the compressed output (~4 GB for CcP,
      ~24 GB for Helsinki).

## Packet 8: scaling against a reference

Decided 2026-12-09: the packet covers model references (PDB) as well as data (MTZ),
because xia2's targeted CcP jobs give `reference=…/CcP.pdb`. mmCIF references (data
or model) are refused clearly and left for later.

**What DIALS does** (`ScalingAlgorithm` with `scaling_options.reference`, the
`TargetScaler`; [reduction §4](dials-reduction.md)): the reference becomes one extra,
fixed dataset (`create_datastructures_for_reference_file`). Each crystal is fitted alone
against the reference's Ih (`ScalingTargetFixedIH`: no shared Ih, so no Ih derivative),
after dropping its rows whose ASU index the reference lacks or whose reference Ih is 0.
The pass sequence is the joint one (the cold-start round, three fits, three outlier
rounds, two error-model fits), with two differences: each fit is one L-BFGS per crystal,
and the norm-dev outlier test is against the reference,
`(I − g·Ih_ref)/√(σ² + g²·σ²_ref)` (`TargetedOutlierRejection`; E² and the error model
are the joint ones, over the data crystals only). `cut_data.small_scale_cutoff=Auto`
becomes `round(1e-5 / (⟨I_ref⟩/⟨I_sum⟩), 12)`. xia2 does not set
`scaling_options.nproc` here, so DIALS uses one block per fit.

**The reference intensities.** From an MTZ: the first of `I(±)`, `I`, `IMEAN`, `IOBS`,
then `F(±)`, `F`, `FOBS` (as I = F²), merged to non-anomalous if `anomalous=False`, rows
with σ ≤ 0 dropped. From a PDB: mmtbx `fmodel` at the data's mean wavelength and minimum
d: n-Gaussian form factors at that d, Sasaki f′/f″ at the wavelength, F_calc by cctbx's
FFT algorithm, a flat bulk-solvent model (k_sol 0.35, b_sol 46) on mmtbx's solvent mask
(non-zero only at d ≥ 3 Å), then I = |F_model|².

**F_calc must be cctbx's FFT, not exact.** mmtbx's FFT F_calc differs from direct
summation by a median 0.55% in intensity (99th percentile 6%) on the CcP fixture. Fed
to DIALS' scaling instead of the FFT values, direct-summation intensities move the final
k by a median 0.35% (one crystal 62%) and flip 43–165 outlier flags per round. So quicken
ports the FFT path (sampled model density with its exponent table, wing cutoff and
u_base, the FFT, the u_base correction) rather than computing exact structure factors.

**Steps** (each with its check against `tools/parity/scale_reference.py` captures):

- *8a. Baselines* (done 2026-12-09): `scale_reference.py capture` runs DIALS with xia2's
  reference settings and records the reference table, the cutoff, every per-crystal fit,
  every outlier round, the error models and the scaled files. Fixtures, under
  `$QUICKEN_PARITY_ROOT/fixtures/<case>/reference/`: `ccp` against the merged MTZ and its
  `imean`, `f` and `anomalous` reductions and against `2cyp-reset.pdb` (PDB 2CYP, resting
  CcP, re-set to the fixture's axes); `ccp-error-fit` against its merged MTZ and the PDB
  (the error-model fits succeed there); `helsinki` and `helsinki-error-fit` (warm models)
  against their merged MTZs. `scale_reference.py intensities` records mmtbx's F_calc (FFT
  and direct), F_mask, k_mask and the scatterer table.
- *8b. Data references and the targeted pass sequence* (done 2026-12-09). MTZ reader,
  reference table, per-crystal fixed-Ih fits, targeted outlier rounds, the Auto cutoff,
  removal of crystals left with nothing to fit. All seven data captures: reference
  table, cutoff, fit rows, outlier rounds and final flags exact; k/B within 2.5e-7
  ([parity record](quicken-scale-parity.md#packet-8b-scaling-against-a-data-reference)).
- *8c. Model references* (done 2026-12-09). PDB reader (`xray_structure_simple`), the
  element tables (n-Gaussian, Sasaki, van der Waals radii), the complete Miller set, the
  FFT F_calc, the solvent mask and F_mask, F_model. Every part matches mmtbx to
  rounding (the discrete steps exactly); both PDB captures match DIALS with exact flags
  ([parity record](quicken-scale-parity.md#packet-8c-scaling-against-a-model-reference-pdb)).
- *8d. Interface.* `scaling_options.reference`, `reference_model.k_sol/b_sol`;
  `reflection_selection.best_unit_cell`, which xia2 passes, is accepted (without
  resolution cuts it changes nothing in the scaled output); `scaling_options.nproc=Auto`
  is DIALS' block count, 8 for joint scaling as xia2 sets it and 1 against a reference.
  The per-crystal fits are independent, so they run on `nproc` threads with
  bit-identical results (done 2026-12-09). Joint scaling itself is not threaded yet
  (review item 7); it warns when `nproc > 1`.

## Next: `quicken merge`

The [merge plan](quicken-merge-plan.md) has the work packets (decided 2026-12-06, after the
full Helsinki replay showed merging is now the larger cost).

## After parity

Once `quicken scale` matches DIALS on the full replays, departures from
DIALS-exact behaviour become open: they are judged by results (merging statistics,
speed, memory), not parity. The scitbx L-BFGS port (`crates/index/src/lbfgs.rs`) stays
as the parity path. Candidates are a general optimiser crate (e.g. `argmin`) or a
different refinement strategy, a linear-algebra crate (`faer`, `nalgebra`) for any
full-matrix work, and parallel summation orders that drop DIALS' block layout.

Parallelism (item 7) belongs here. Profile the full replays first. Results should
still not depend on the thread count (fixed chunking, fixed reduction order), but they
need not match DIALS. Parts that are already independent and so stay bit-identical:
the per-dataset cold-start rounds, per-group outlier tests and Ih sums, and output
writing per input pair. The parts that need freedom from DIALS:
- the objective and gradient sums, beyond DIALS' 8 blocks;
- an incremental fit table across passes instead of a rebuild;
- a different optimiser (e.g. Gauss–Newton on the block-diagonal per-crystal
  structure) with fewer, cheaper iterations;
- fewer or fused outlier rounds.

## Assignments for smaller models

Start each assignment with the files it can change, one input fixture, the expected result, and one command to verify it. Include the exact DIALS source functions or a recorded checkpoint for behavior the model must reproduce. If a required fixture or checkpoint is missing, resolve that first.

Use experiment identifier and original row identity to compare observations. Use ASU Miller index to compare groups. Require exact agreement for deterministic identities and flags, and apply the recorded tolerances to floating-point results. Stop at the first failing checkpoint. Keep a small case in routine tests and run full PAL replays explicitly.

Luna is a reasonable choice for narrowly specified work such as fixture capture, reader and writer tests, grouping checks, and benchmark replays. Have a stronger model establish the compatibility contract and review the objective, optimizer, and error model. Once those pieces have trusted checkpoints, split their implementation and tests into small assignments too.

The first milestone is a standalone command that scales a small PAL input and produces files DIALS can merge. The second is completion of the full Helsinki and CcP scaling replays within the agreed budgets. Fixed-reference MTZ scaling follows.

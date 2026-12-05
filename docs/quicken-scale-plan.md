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
| **8. Add fixed-reference MTZ scaling** | Read target intensities from a reference MTZ and fit each crystal against its matched target observations. Reuse observation preparation, symmetry mapping, the KB model, and output writing. | Compare against DIALS using the same MTZ and input. Include missing target reflections and crystals with insufficient matches. Re-run the joint scaling fixtures. PDB-derived references are a later milestone. |

## Review follow-ups (2026-12-05)

A review of the branch after packet 5b found the following. Each item is assigned to the
packet it must close before. Do them in this order; strike an item through when it lands.

**Before packet 6 is closed**

1. **Round-3 outlier weights after a failed error fit.** `commands/scale.rs`
   (`round3_policy`) uses inverse-variance weights when the mid error-model fit fails.
   DIALS `perform_error_optimisation` calls `global_Ih_table.update_weights(error_model)`
   regardless of fit success, with the reset default model (a=1, b=0.02), so the weights
   are `1/(var + (0.02·I)²)`. The CcP capture confirms it: `cap5a/outlier-pass-66-input.json`
   matches the basic formula exactly, the earlier multi passes match `1/var`. Fix: always
   `WeightPolicy::ErrorModel(a1, b1)`, and correct the code comment. The small fixtures
   give identical outputs either way, so add a synthetic test that distinguishes them.
2. **Test the chained pipeline.** Every comparator in `tools/parity/verify_all.sh` feeds a
   packet DIALS-captured inputs; none runs `quicken scale` itself, so the glue (weight
   policies, seeds, masks between stages) is unchecked. That is where the final-fit seed
   bug and item 1 lived. Move the pipeline from `commands/scale.rs` into
   `quicken::scaling` (a library function the command calls), and add an end-to-end
   step to `verify_all.sh`: run `quicken scale` on each fixture and compare
   `scaled.refl` against `run-1/scaled.refl`, keyed by `(parity_pair, parity_source_row)`,
   on outlier/scaled flags (exact) and `inverse_scale_factor`,
   `intensity.scale.value/variance` (budgets from the parity doc).
3. **The Helsinki error-fit inverse-scale gap.** End to end, all outlier flags match but
   `inverse_scale_factor` differs by up to 1.8e-4 relative, above the 1e-5 budget for
   fitted predictions (CcP error-fit agrees to ~1e-12). The masks agree, so the gap is in
   the fits, and only pass 1 has a refinery checkpoint (packet 4b). Capture DIALS refinery
   journals for passes 2 and 3 and compare per step, as 4b does for pass 1. If the cause
   is the `rmsd_tolerance=1e-4` stopping step shifting by one, the 1e-5 budget is
   unattainable in general: set the fitted-value budget deliberately (for example,
   compare against the step-to-step change at the stop) and record it in the parity doc.
   Settle this budget before packet 7 rather than chasing more last-bit matches.
4. **Combined partials end to end.** Rows absorbed into a combined partial are dropped
   from the output `.refl`. Check what DIALS writes for them and add a fixture or
   synthetic case that has multi-row `partial_id` groups; the PAL stills fixtures likely
   never exercise this path.

**Before packet 7 (full PAL replays)**

5. **Streaming I/O and memory.** `run()` reads every `.expt`/`.refl` in full and holds all
   tables for the whole run, and `prepare_pairs` then reads every pair again. Packet 2
   intended one pair at a time. Full Helsinki is ~100M rows (about 1,500 per crystal), so
   holding the input tables alone threatens the 64 GiB target. Read each pair once to
   prepare; at output, re-read one pair at a time and gather typed columns directly
   (drop the `Vec<Cell>` intermediate, which doubles a column transiently).
6. **One grouping structure.** Grouping is built four times: `groups::build` once,
   `KbObjective::build` from scratch each fit pass, a scoped map in
   `dataset_outlier_pass`, and `groups::build(anomalous=true)` plus a `HashMap` of sums in
   `error_model_input` each error pass. Packet 3's stable, mask-reusable structure is
   barely used (and its `obs_fit` goes stale after rejection). Build the non-anomalous
   and anomalous groupings once and derive the fit/outlier/error-model views as masks,
   keeping the DIALS block row order where the objective needs it for parity.
7. **Parallelism and `nproc`.** Everything is single-threaded. `scaling_options.nproc` only
   sets DIALS' block layout (which changes summation order and so the numbers), and the
   global `--nproc` is not passed to `scale`. Keep the block count as a parity knob with
   a clear name, wire `--nproc` to real worker threads (objective and outlier passes per
   block), and keep results independent of the thread count.

**Cleanups (any time)**

8. **Shared L-BFGS behaviour change.** `crates/index/src/lbfgs.rs` now treats "search
   direction is not a descent direction" as a soft stop when the traditional test passes,
   for every caller, including indexing's stills outlier fit, which previously got an
   error. That is DIALS `SimpleLBFGS` behaviour: make it a `Settings` flag that only the
   scaling refinery sets. Also, a zero initial gradient is reported as a line-search
   failure; give it its own stop reason.
9. **Parameters versus constants.** The pipeline reads `DEFAULT_*` constants rather than
   `Params`; `validate()` keeps that safe, but read the validated values from `Params`
   so the two can't drift.
10. **Small fixes.** Rename `Observation::initial_outlier` (it holds the current outlier
    mask). The "error model pass 2 failed … using fallback [1.0, 0.02]" message is wrong:
    the final pass keeps the mid-fit seed. Drop one of the duplicate
    `scale_asu_oracle.{npy,raw}` test files.
11. **Docs.** `docs/quicken-scale-parity.md` has grown into a lab notebook with stale states
    ("(re-run needed)", TEMP debug prints, `/tmp/cap5b-*` paths) and repeated facts.
    Reduce it to the contract, commands and current results, move history to git, and list
    the scaling docs in `CLAUDE.md`.

## Assignments for smaller models

Start each assignment with the files it can change, one input fixture, the expected result, and one command to verify it. Include the exact DIALS source functions or a recorded checkpoint for behavior the model must reproduce. If a required fixture or checkpoint is missing, resolve that first.

Use experiment identifier and original row identity to compare observations. Use ASU Miller index to compare groups. Require exact agreement for deterministic identities and flags, and apply the recorded tolerances to floating-point results. Stop at the first failing checkpoint. Keep a small case in routine tests and run full PAL replays explicitly.

Luna is a reasonable choice for narrowly specified work such as fixture capture, reader and writer tests, grouping checks, and benchmark replays. Have a stronger model establish the compatibility contract and review the objective, optimizer, and error model. Once those pieces have trusted checkpoints, split their implementation and tests into small assignments too.

The first milestone is a standalone command that scales a small PAL input and produces files DIALS can merge. The second is completion of the full Helsinki and CcP scaling replays within the agreed budgets. Fixed-reference MTZ scaling follows.

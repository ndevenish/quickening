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

## Assignments for smaller models

Start each assignment with the files it can change, one input fixture, the expected result, and one command to verify it. Include the exact DIALS source functions or a recorded checkpoint for behavior the model must reproduce. If a required fixture or checkpoint is missing, resolve that first.

Use experiment identifier and original row identity to compare observations. Use ASU Miller index to compare groups. Require exact agreement for deterministic identities and flags, and apply the recorded tolerances to floating-point results. Stop at the first failing checkpoint. Keep a small case in routine tests and run full PAL replays explicitly.

Luna is a reasonable choice for narrowly specified work such as fixture capture, reader and writer tests, grouping checks, and benchmark replays. Have a stronger model establish the compatibility contract and review the objective, optimizer, and error model. Once those pieces have trusted checkpoints, split their implementation and tests into small assignments too.

The first milestone is a standalone command that scales a small PAL input and produces files DIALS can merge. The second is completion of the full Helsinki and CcP scaling replays within the agreed budgets. Fixed-reference MTZ scaling follows.

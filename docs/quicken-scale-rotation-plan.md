# `quicken scale` for rotation data: plan

Scale rotation sweeps as `dials.scale` does with automatic model selection, so
quicken can replace that step of the standard pipeline (… → integrate → symmetry →
**scale** → merge). The stills scaler, KB as `xia2.ssx_reduce` runs it, is
[quicken-scale-plan.md](quicken-scale-plan.md), with DIALS' reduction described in
[dials-reduction.md](dials-reduction.md); merging is
[quicken-merge-plan.md](quicken-merge-plan.md). The top-level plan is
[PLAN.md](../PLAN.md) (M17). Rotation integration is
[quicken-integrate-rotation-plan.md](quicken-integrate-rotation-plan.md).

Status (2026-12-18): rotation path implemented, validation and performance work in progress. See the [checkpoint](quicken-scale-rotation-parity.md#checkpoint) and the [x86-64 results](quicken-scale-rotation-parity.md#x86-64).

---

## 1. Scope

```
quicken scale symmetrized.expt symmetrized.refl d_min=auto [nproc=N] [PHIL]
```

- **Input:** `dials.symmetry`'s `symmetrized.expt` and `symmetrized.refl`: integrated
  rotation sweeps, reindexed into the chosen Laue group. The native replacement
  is described in [M18](quicken-symmetry-plan.md).
- **Output:** `scaled.expt` with the automatically selected model per sweep, and `scaled.refl`
  with `inverse_scale_factor`, `inverse_scale_factor_variance`,
  `intensity.scale.{value, variance}`, `original_index` and DIALS' flags. `dials.merge`,
  `dials.export` and `quicken merge` must accept them.
- **Algorithms:** `dials.scale`'s defaults for rotation data, as in §3.
- **Sweeps:** one or more, each with its own model, scaled jointly against
  shared merged intensities (DIALS' multi-dataset scaling).
- **Refused, clearly:** explicit overrides of automatic model selection,
  `reference=`, ΔCC½ filtering, the free set (`use_free_set`), `exclude_images`,
  `scaling_options.target_cycle`-style options beyond the defaults, and a mix of stills
  and rotation experiments.
- **Dispatch:** absent scans and zero oscillation widths keep the stills path (§7).
  For rotation data, use the absolute **total** oscillation range per sweep. Below 1°
  DIALS selects KB, otherwise physical (`scaling_library.py`). A short rotation sweep
  retains rotation preparation and error modelling even when its model is KB.

## 2. Datasets and DIALS baselines

8BXT and 9XYK from `../hdrbench`'s `hdrmx-nxs-subset`, integrated by DIALS (the
[rotation integration plan §2](quicken-integrate-rotation-plan.md#2-datasets-and-dials-baselines)).
9S04 and the multi-sweep 1VQR and 36GK follow in packets 1 and 8. Measured with `../dist`
DIALS on the 72-core aarch64 host, 2026-12-17. The RSS column is the largest single
process.

| | Laue group | `dials.symmetry` | `dials.scale` | `dials.merge` | `quicken merge` on DIALS' `scaled.refl` |
|---|---|---|---|---|---|
| 8BXT | P 6/m | 38 s, 5.0 GB | 86 s, 8.1 GB | 27 s, 3.4 GB | 1.2 s, 0.39 GB |
| 9XYK | P 1 2/m 1 | 42 s, 6.3 GB | 100 s, 10.2 GB | 29 s, 4.3 GB | 2.1 s, 0.37 GB |

`dials.scale` results:

| | Parameters (scale, decay, absorption) | Imid chosen | Error model a, b | Resolution (CC½ = 0.3) |
|---|---|---|---|---|
| 8BXT | 26, 20, 24 | 855.1 | 0.780, 0.0352 | 1.46 Å |
| 9XYK | 26, 20, 24 | see packet 1 | 0.633, 0.0986 | 1.85 Å |

**`quicken merge` already merges rotation data.** On 8BXT its table 1 matches
`dials.merge` exactly, apart from CC½ and the anomalous correlation, which come from a
random half split (merge plan: statistical agreement). On 9XYK, observation and unique
counts agree (1,232,717 into 176,312, 1,568 below the partiality threshold on both), but
Rmerge is 0.333 against 0.334 overall, the R values differ in the third decimal, and one
shell's multiplicity is 7.0 against 7.1. The cause is not known (packet 0).

## 3. What DIALS does

Sources are relative to `dials/src/dials/algorithms/scaling/` in `../dist/modules/dials`.
The 8BXT log illustrates the long-sweep case. Capture the DIALS revision in packet 1.

1. **Prepare** (`scaler_factory.py`, `scaling_utilities.py`, `combine_intensities.py`).
   Track each input row by dataset and original row number, including split partials.
   Reproduce integration flags, profile and sum validity, I/σ > −5 and partiality > 0.25
   cuts. Keep excluded rows for output. Capture masks and corrected intensities at each
   step to verify the order of operations. The prescaling factor uses `lp` and divides
   by positive `qe` (fallback column `dqe`) where present. Scale variances by the square
   of the factor. Correct summed intensity and variance by dividing by partiality and
   partiality squared respectively, leaving profile values free of this correction.
   Compute d and the crystal-frame beam directions for absorption.
2. **Model** (`model/model.py`, `model/components/smooth_scale_components.py`,
   `basis_functions.py`). Select the model as in §1. The physical inverse scale is the
   product of enabled components.
   - *scale:* a smooth function of rotation angle, Gaussian-smoothed between parameters
     every `scale_rot_interval` (auto; 15° on 8BXT, giving 26 parameters);
   - *decay:* a smooth relative B over rotation angle, applied as exp(B / 2d²), every
     `decay_rot_interval` (auto; 20°, 20 parameters), with `decay_restraint = 0.1`;
   - *absorption:* real spherical harmonics up to `lmax = 4` (24 parameters) on the
     incoming and outgoing beam directions in the crystal frame, restrained by
     `abs_surface_weight` (5·10⁵) on each degree.

   Automatic absorption requires a range above 60° and a maximum angle between s1
   and s0 of at least acos(0.999). Omit disabled components and their parameters.

   The full physical model JSON stores these as `configuration_parameters` (`s_norm_fac`,
   `scale_rot_interval`, `d_norm_fac`, `decay_rot_interval`, `lmax`,
   `abs_surface_weight`, `valid_osc_range`, `valid_image_range`, the error model and
   `Imid`), plus each component's parameters and esds.
3. **Select reflections** (`scaler.py`). Single-sweep `auto` samples groups at random.
   Multi-sweep `auto` uses quasi-random selection. On 8BXT DIALS selected 3,854 of 27,471
   groups with multiplicity above 1, from 362,260 preselected reflections.
4. **Refine** (`algorithm.py`, `scaler.py`, `scaling_refiner.py`, `target_function.py`).
   The 8BXT sequence:
   1. L-BFGS (`SimpleLBFGS`) on the sample, then apply the scales to all reflections;
   2. outlier rejection (`outlier_rejection.py`, `standard`, `outlier_zmax = 6`);
   3. intensity combination (`combine_intensities.py`). Test profile only, sum only and
      trial Imid values (8.55, 16.1, 85.5 and 855 on 8BXT). Minimise valid Rmeas at
      full precision, preserving candidate order for ties. CC½ is diagnostic. Capture
      the fallback when no score is valid. 8BXT chose 855. Repeat outlier rejection
      after combination and refresh the active sample.
   4. L-BFGS again, expand the scales and reject outliers.
   5. Fit the basic error model (σ'² = a²(σ² + (bI)²)) and refresh the sample.
   6. Run full-matrix Levenberg–Marquardt. If `fix_initial_parameter()` requests a
      refit, run one more iteration with a quarter of the RMSD tolerance. Capture the
      active parameter map, covariance and esds across that transition.
   7. Expand scales and `inverse_scale_factor_variance`, reject outliers and refit
      the error model without refreshing the sample.
5. **Resolution** (`algorithm.py`, `d_min=auto`). Estimate the CC½ = 0.3 crossing.
   If estimation fails, retain the uncut data. Otherwise use the supplied best cell
   or redetermine it from surviving experiments. Recompute d from Miller indices,
   flag rows below the cutoff as `user_excluded_in_scaling` and rebuild the scaled
   Miller array for reporting. Keep these rows in the output.
   A numeric `d_min` instead cuts before scaling (`prepare_input`): d from the Miller
   indices and the median experiment cell, rows below it flagged
   `user_excluded_in_scaling` and left out of the fit, the outlier rejection and the
   error model. This is xia2's second scale (M20, [xia2 plan §2.3](quicken-xia2-plan.md#23-resolution));
   on 8BXT with `d_min=1.6` every flag matches `dials.scale` and the scales agree to
   1e-13 (2026-12-21).
6. **Output** (`scaler.py`). Preserve the input columns. Store the chosen corrected
   intensity and apply the final error model to its variance. When parameter covariance
   is available, DIALS additionally multiplies this variance by
   `1 + sqrt(inverse_scale_factor_variance) / inverse_scale_factor`. Check the resulting
   `intensity.scale.variance` directly because it affects downstream weights.

DIALS runs all of this in one process. Much of its time is Python over flex arrays
(Ih-table rebuilds, per-reflection basis functions), as for stills
([dials-reduction §7](dials-reduction.md#7-cost)).

## 4. Parity bar

Use statistical equivalence for end-to-end results and deterministic fixtures to
locate numerical differences. Keep three levels of verification.

1. **Components.** At fixed rows and parameter vectors compare smoothing weights,
   harmonic bases, component scales, restraints and analytic derivatives. Check
   derivatives independently by finite differences.
2. **Refinement.** Replay each round with frozen corrected observations, group
   membership, active rows, weights, starting values and fixed parameters. At common
   parameter vectors compare objective, gradient, Jacobian and normal matrix.
   Check covariance, propagated scale variance and the resulting scale field.
   Compare identifiable parameter esds within 1 %. Use
   `|x − reference| ≤ atol + rtol × |reference|` for numerical checkpoints, including
   near-zero coefficients. Record per-quantity tolerances from packet 1 before
   testing the port. Allow different evaluation orders and optimiser trajectories.
3. **Pipeline.** Start from the original symmetrized inputs and check the following.

- **Selection.** Aim for identical selected groups with the same seed, RNG, ordering
  and sampling procedure. Only relax this if profiling demonstrates a material
  end-to-end cost. Record the timing comparison and check sample sizes and coverage
  by rotation block, sphere region and sweep against DIALS' seed-to-seed spread.
- **Scales.** Require identical enabled corrections and parameter counts. On matched
  valid rows with positive reference scales require Pearson correlation above 0.999
  and median absolute relative error at most 1 %. For nearly constant reference
  scales use the relative error check and report the maximum absolute error. Define
  the low-variance threshold from packet 1 before comparing implementations.
- **Choices.** Require the same Imid candidate or an Rmeas difference within measured
  noise, a and b within 2 %, and automatic resolution within 0.02 Å with matching
  cutoff availability. Require outlier Jaccard similarity (intersection over union)
  of at least 99 %, treating two empty sets as identical. Report both set differences.
- **Downstream (deciding check).** Compare both merge programs on both scalers'
  outputs. Require table 1 agreement within measured noise, accounting separately
  for any documented packet 0 discrepancy. Measure selection variation with the
  half split held fixed and half-split variation with scaled data held fixed.
  Report numerical differences on identical inputs separately.
- **Reproducibility.** Require Quicken output independent of `nproc` for a fixed seed.
- **Speed.** Require at least 10× wall-time speedup over single-core `dials.scale`
  with Quicken on one core. Report additional all-core speedup relative to Quicken
  on one core. Measure on the aarch64 and x86-64 AVX2 hosts.
- **Memory.** Aim for peak PSS at most one tenth of DIALS'. Set a firm budget per
  dataset after packet 1 measures comparable peaks (§6). Decided 2026-12-17: below
  about 2 GB, do not trade wall time (one core or many) for memory.

## 5. Work packets

Each packet commits its code, tests, verification notes and reproduction commands.
Start packet 0 first. Packet 1 capture development can proceed alongside it. Resolve
packet 0 before using merge statistics as a gate. Packets 2–4 use packet 1 fixtures.
Packet 5 combines 2–4, then 6–9 run in order. Check memory and thread-count
independence as each stage lands. From packet 2 onward design hot loops for SIMD
(§6.1) and add scalar references alongside the kernels.

### 0. Explain the 9XYK merge difference

Run both mergers on the same DIALS output. Compare row masks, d from static,
scan-varying and best cells, partial combination (78k split partials on 9XYK versus
about 4k on 8BXT), shell assignments, unrounded statistics and display rounding.
Fix Quicken discrepancies or document the cause in the merge parity record.
Require agreement as on 8BXT or a recorded explanation, and run `merge_parity.sh`.

### 1. Baselines and fixtures

Pin the DIALS revision, parameters, commands and input identities. Run symmetry,
scale and merge on 8BXT, 9XYK and 9S04. Add 1VQR and 36GK before packet 8.
Keep large captures outside Git with a versioned manifest and regeneration script.
Commit small fixtures for `cargo test` covering a 9XYK subset, short sweeps and a
two-sweep case with shared groups. Include cases on either side of and exactly at
1° and 60°, plus the small scattering-angle exception.

- Write a `dials.python` capture script for all §4 components and refinement inputs
  and outputs. Include row identities, preparation masks, directions, selection order,
  per-round outliers, Imid candidates and scores, error-model fits, resolution flags,
  final scales, intensities and variances. Verify each round can be replayed in isolation.
- Test repeatability at the default seed. `scaler.py` sets the flex seed to 42 at
  import. Override it after imports before selection and verify that selected groups
  change where subsampling occurs. Record seeds, replicate counts and separate
  noise estimates as in §4. Publish the numerical tolerances and comparison rules.
- Measure single-core wall time and peak PSS using §6. Record the resulting budget
  for each dataset as its baseline becomes available. Establish the stills baseline
  with `verify_all.sh` and save outputs for the §7 byte comparisons.

### 2. Rotation input

Read experiment geometry, identifiers, flags, indices, profile and sum intensities
and variances, partiality, `lp`, `qe`/`dqe`, d, scan coordinates and s1. Implement §3
preparation. Compare row mappings, masks, corrected observations, d and directions
with captures. Test missing optional columns, nonpositive efficiencies, split partials
and rows with only one valid intensity. Account for peak live allocations.

### 3. Automatic models

Implement §1 dispatch, KB reuse for short rotations, physical auto intervals, Gaussian
smoothing and normalisation, decay and surface restraints and DIALS' real harmonic
conventions (`sph_harm_table`). Store local smoother derivatives sparsely and include
harmonic derivatives only when enabled. Pass §4 component checks and match model
choices and parameter counts across fixtures. Measure basis storage against §6.

### 4. Reflection selection

Implement single-sweep random selection first. For multiple sweeps reproduce
quasi-random selection of connected groups followed by random sampling within
and across datasets (`scaler.py`, `reflection_selection.py`). Support imported
selections for replay. Compare group identities and profile selection under §4.

### 5. Joint refinement

Use the existing `scaling::groups` and scitbx L-BFGS port. Implement the restrained
target, full-matrix Levenberg–Marquardt, conditional parameter fixing, covariance
and scale-variance propagation. Use the joint parameter map in §6 from the start.
Pass §4 refinement checks using frozen inputs, independently of packet 6. On the
tiny two-sweep fixture verify off-diagonal normal-matrix blocks and covariance
against DIALS, including the change in active parameters.

### 6. Intensity combination, outliers and error model

Implement the minimum-Rmeas search, standard outlier rejection (zmax = 6), rotation
filtering in `error_model.rs` and sample refreshes in §3. Compare candidate scores,
choices, masks, weights and error-model parameters round by round. Exercise ties,
invalid scores and insufficient data for fitting. Match DIALS' fallback or diagnostic.

### 7. Pipeline and output

Implement §3 end to end, including automatic resolution and its failure case, output
flags, preserved rows, variance propagation and model JSON with esds. Reload
`scaled.expt` in DIALS and evaluate each model on the original suitable observations.
Compare reconstructed scales with stored values and check both variance columns
against captures. Require `dials.export`, `dials.merge` and `quicken merge` to accept
the output. Pass §4 scientific checks on 8BXT, 9XYK and 9S04 and the §7 guard.

### 8. Multiple sweeps

Run the joint pipeline on 1VQR and 36GK against packet 1 captures. Check per-sweep
models, shared intensities, row identities, model reload and §4 scientific parity.
Exercise weakly connected and disconnected sweeps and match DIALS' handling of
removed datasets, underdetermined fits and failures.

### 9. Performance

Profile and tune threading and SIMD under §6. Benchmark scalar and dispatched
kernels on one core, then measure their end-to-end effect separately from threading.
Recheck scientific parity, thread independence
and the stills guard. Publish single-core and parallel results, peak PSS against the
agreed budgets and progress toward the 10× memory reduction on all datasets in
`docs/validation.md`.

## 6. Performance

- **Memory budget.** Read only required columns and stream output through
  `refl::TableWriter`. The [stills estimate](quicken-scale-parity.md) of 251 B per
  observation implies 1,004 MB for four million rows. A full 24-term harmonic table
  alone adds 768 MB in f64 or 384 MB in f32. The §2 RSS measurements cannot establish
  a PSS budget. Track simultaneous live storage for input, groups, basis caches,
  solver workspaces, worker buffers and output against packet 1 measurements.
- **Evaluation.** Build one flat Ih table with sample and active-row masks. Update
  weights and group statistics as membership changes. Cache smoother weights and
  harmonic values for the refinement sample in structure-of-arrays form. Expand
  scales and covariance over bounded chunks, avoiding full-data derivative storage.
- **Joint solve.** Map active parameters across sweeps. Each shared merged intensity
  depends on parameters from all contributing sweeps. Include its derivatives in
  the residual Jacobian (`target_function.py`) and accumulate cross-sweep blocks.
  With S full 70-parameter models the matrix can reach 70S × 70S. Budget for the
  joint solve and covariance, exploit sparse overlap where useful and extract
  per-sweep covariance blocks from the joint result.
- **Parallel reductions.** Partition by fixed logical chunks independent of worker
  count. Combine partial matrices with a fixed reduction tree and bound the number
  of live buffers.
- **Measurement.** Record hardware, affinity, thread limits including BLAS, software
  versions and repeated end-to-end wall times including I/O. Use the same inputs
  and sampling interval for both programs. Sum simultaneous process-tree PSS samples
  before taking the peak. Record per-stage timings, `quicken bench` entries and
  hdrbench CPU and memory measurements.

### 6.1 SIMD-friendly design

Follow the [rotation integration conventions](quicken-integrate-rotation-plan.md#61-simd-friendly-design)
from the first implementation. Use `quicken_accel::multiversion!` for dispatch.
Start with compiler-vectorisable loops over equal-length contiguous slices. Reserve
hand-written intrinsics for measured bottlenecks.

- **Packets 2–3.** Keep correction factors, intensities, variances and basis values
  in separate arrays. Vectorise across observations for prescaling, smoother
  evaluation and harmonic sums. Move model choices outside inner loops. Measure
  the cost of gathers and padding against the memory budget.
- **Packets 5–7.** Benchmark contiguous blocks for residuals, weighted Jacobian
  products, normal-matrix updates, intensity combination and variance propagation.
  Keep irregular group traversal separate where packing costs less than it saves.
  Avoid materialising a dense full-data Jacobian for SIMD.
- **Verification.** Use the same reduction order and explicit `mul_add` sites in
  Quicken's scalar, NEON and AVX2 kernels. Require bitwise agreement with the staged
  scalar reference, including masked rows, partial vectors and chunk boundaries.
  Test several thread counts. DIALS comparisons retain §4 tolerances. AVX2 and
  AVX-512 are verified end to end on x86-64 ([validation](validation.md#rotation-scaling-on-x86-64-2026-12-18)).

## 7. The stills path stays unchanged

The KB path is the default for stills and keeps its outputs. The rotation work extends
modules the KB path uses (`scaling::groups`, `outlier`, `error_model`, `refinery`,
`pipeline`), so the guard is the stills parity harness already in place: `verify_all.sh`
compares `quicken scale` with DIALS pass by pass on the PAL fixtures. It must still pass,
and the stills outputs must stay byte-identical, apart from the `.expt` history timestamp.

## 8. Confirmed decisions

- Use DIALS as the symmetry reference for M17. Start with the 9XYK merge discrepancy.
- Follow automatic model selection for short sweeps and design joint refinement
  from the outset.
- Prioritise performance over exact DIALS arithmetic. Aim for identical seeded
  selection unless profiling demonstrates a material end-to-end cost.
- Require 10× single-core speedup and measure parallel gains separately. Target
  10× lower peak PSS and set firm budgets from comparable baselines.

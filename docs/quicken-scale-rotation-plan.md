# `quicken scale` for rotation data: plan

Scale rotation sweeps as `dials.scale` does with its defaults (the physical model), so
quicken can replace that step of the standard pipeline (… → integrate → symmetry →
**scale** → merge). The stills scaler, KB as `xia2.ssx_reduce` runs it, is
[quicken-scale-plan.md](quicken-scale-plan.md), with DIALS' reduction described in
[dials-reduction.md](dials-reduction.md); merging is
[quicken-merge-plan.md](quicken-merge-plan.md). The top-level plan is
[PLAN.md](../PLAN.md) (M17). Rotation integration is
[quicken-integrate-rotation-plan.md](quicken-integrate-rotation-plan.md).

Status (2026-12-17): plan only.

---

## 1. Scope

```
quicken scale symmetrized.expt symmetrized.refl d_min=auto [nproc=N] [PHIL]
```

- **Input:** `dials.symmetry`'s `symmetrized.expt` and `symmetrized.refl`: integrated
  rotation sweeps, reindexed into the chosen Laue group. The symmetry step stays in DIALS
  (§8).
- **Output:** `scaled.expt` with a `physical` scaling model per sweep, and `scaled.refl`
  with `inverse_scale_factor`, `inverse_scale_factor_variance`,
  `intensity.scale.{value, variance}`, `original_index` and DIALS' flags. `dials.merge`,
  `dials.export` and `quicken merge` must accept them.
- **Algorithms:** `dials.scale`'s defaults for rotation data, as in §3.
- **Sweeps:** one or more, each with its own physical model, scaled jointly against
  shared merged intensities (DIALS' multi-dataset scaling).
- **Refused, clearly:** other models for rotation data (`KB`, `array`, `dose_decay`),
  `reference=`, ΔCC½ filtering, the free set (`use_free_set`), `exclude_images`,
  `scaling_options.target_cycle`-style options beyond the defaults, and a mix of stills
  and rotation experiments.
- **Selection:** experiments with a scan of non-zero oscillation width take this path.
  Stills keep the KB path (§7).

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
The sequence below is from the 8BXT log.

1. **Prepare** (`scaler_factory.py`, `scaling_utilities.py`). Keep reflections with
   I/σ > −5 and partiality > 0.25 (`partiality_cutoff`). Compute d, and the incoming and
   outgoing beam directions in the crystal frame for the absorption term.
2. **Model** (`model/model.py` `PhysicalScalingModel`,
   `model/components/smooth_scale_components.py`, `basis_functions.py`). Per sweep, the
   inverse scale is the product of three components:
   - *scale:* a smooth function of rotation angle, Gaussian-smoothed between parameters
     every `scale_rot_interval` (auto; 15° on 8BXT, giving 26 parameters);
   - *decay:* a smooth relative B over rotation angle, applied as exp(B / 2d²), every
     `decay_rot_interval` (auto; 20°, 20 parameters), with `decay_restraint = 0.1`;
   - *absorption:* real spherical harmonics up to `lmax = 4` (24 parameters) on the
     incoming and outgoing beam directions in the crystal frame, restrained by
     `abs_surface_weight` (5·10⁵) on each degree.
   The model JSON stores these as `configuration_parameters` (`s_norm_fac`,
   `scale_rot_interval`, `d_norm_fac`, `decay_rot_interval`, `lmax`,
   `abs_surface_weight`, `valid_osc_range`, `valid_image_range`, the error model and
   `Imid`), plus each component's parameters and esds.
3. **Select reflections** (`reflection_selection.py`, `auto` → `quasi_random` for these
   cases). A random sample of groups that covers the rotation range and the absorption
   sphere: 3,854 of 27,471 groups with multiplicity above 1 on 8BXT, from 362,260
   preselected reflections.
4. **Refine** (`algorithm.py`, `scaler.py`, `scaling_refiner.py`, `target_function.py`).
   The 8BXT sequence:
   1. L-BFGS (`SimpleLBFGS`) on the sample, then apply the scales to all reflections;
   2. outlier rejection (`outlier_rejection.py`, `standard`, `outlier_zmax = 6`);
   3. intensity combination (`combine_intensities.py`). Profile only, sum only, and
      trial Imid values that mix the two (8.55, 16.1, 85.5 and 855 on 8BXT) are each
      scored by CC½ and Rmeas. The best is kept (Imid = 855 on 8BXT, CC½ 0.99479 against
      0.99474 for profile only);
   4. L-BFGS again, outlier rejection;
   5. error model refinement (`error_model/`, basic: σ'² = a²(σ² + (bI)²));
   6. two full-matrix Levenberg–Marquardt rounds, which give the parameter esds and
      `inverse_scale_factor_variance`;
   7. outlier rejection, then the error model again.
5. **Resolution** (`d_min=auto`). Fit CC½ against resolution, cut at CC½ = 0.3, and
   report the statistics at that cut.
6. **Output.** `scaled.expt` and `scaled.refl` as in §1. The input columns are kept, and
   `intensity.scale.*` is the chosen combination with the error model applied.

DIALS runs all of this in one process. Much of its time is Python over flex arrays
(Ih-table rebuilds, per-reflection basis functions), as for stills
([dials-reduction §7](dials-reduction.md#7-cost)).

## 4. Parity bar

**Statistical equivalence**, as for rotation integration. The reflection selection
(step 3) is random, so DIALS itself varies between seeds. The checks:

- **Model:** the same corrections and parameter counts. `inverse_scale_factor` per
  reflection correlates with DIALS' above 0.999, with a median relative difference of at
  most 1 %.
- **Choices:** the same Imid candidate (or one whose statistics are within the noise);
  error model a and b within 2 %; outlier sets overlapping at least 99 %; `d_min=auto`
  within 0.02 Å.
- **Downstream (the deciding check):** `quicken merge` and `dials.merge` table 1 on
  quicken's output agree with DIALS' within the run-to-run noise of `dials.scale`.
  Packet 1 measures that noise by repeating DIALS with different selection seeds.
- **Deterministic test:** with DIALS' selected groups and Imid imported instead of
  chosen, the refined parameters match DIALS' to 1e-6 relative. This pins the model, the
  target and the refinement without the randomness.
- **Performance (proposed, §8):** as fast as possible, and at least 10× faster than
  `dials.scale` in wall time on the same cores. Measured at 1 thread and all threads, on
  this aarch64 host and an x86-64 AVX2 host.
- **Memory (proposed, §8):** peak PSS at most a tenth of `dials.scale`'s, by reading only
  the columns used and streaming the output, as the stills scaler does.
- **Thread count:** output independent of `nproc`, as `quicken scale` already is.

## 5. Work packets

Each packet commits its code, tests and verification notes, and records the command that
reproduces the check. Packet 0 stands alone; 2–4 depend on 1; 5–7 run in order; 8 and 9
follow 7.

| Packet | Deliverable | Completion check |
|---|---|---|
| **0. The 9XYK merge difference** | Find why `quicken merge` and `dials.merge` differ on 9XYK's DIALS `scaled.refl` (§2), with equal counts. Candidates: how each derives d (scan-varying crystal, or the experiment's static cell), partial combination (9XYK has 78k split partials, 8BXT about 4k), and the binning. Fix it, or record it in the merge parity doc if DIALS is wrong. | 9XYK's table 1 matches DIALS as 8BXT's does, or the difference is explained and recorded. `merge_parity.sh` still passes. |
| **1. Baselines and fixtures** | Run DIALS symmetry → scale → merge on 8BXT, 9XYK and 9S04, and later on 1VQR and 36GK. Write a `dials.python` capture script: the selected groups, parameters after each round, Imid candidates and their scores, error-model parameters, outlier flags, the final scales and their variances. Repeat `dials.scale` with different selection seeds to measure the run-to-run noise. Cut a small fixture (one 9XYK sweep subset) for `cargo test`. Confirm the stills guard: `verify_all.sh` for the KB path. | Captures committed outside Git with their commands. Run-to-run noise recorded for each §4 quantity. |
| **2. Rotation input** | Read `symmetrized.expt` and `.refl` with the rotation columns: profile and summed intensities, partiality, d, φ, s1. Compute the beam directions in the crystal frame (goniometer and scan). Apply the preparation cuts. | Selected rows and the computed directions match DIALS' checkpoint. |
| **3. Physical model** | The scale and decay smoothers (DIALS' Gaussian smoothing and normalisation), the decay restraint, the real spherical-harmonic table (DIALS' `sph_harm_table` conventions) and the surface restraint, with the auto interval rules. Analytic derivatives, stored sparsely: each reflection depends on a few smoothing parameters and all 24 absorption ones. | Component values and gradients match DIALS at recorded parameter vectors; gradients pass finite-difference checks; the auto intervals give DIALS' parameter counts on all datasets. |
| **4. Reflection selection** | `quasi_random` and the other selections `auto` picks for single- and multi-sweep data. Also a way to import DIALS' selection, for the deterministic test. | Selection sizes and coverage per rotation block and sphere region match DIALS' within its own run-to-run spread. |
| **5. Refinement** | The target with restraints over the flat Ih table (reusing `scaling::groups`), L-BFGS through the existing scitbx port, and full-matrix Levenberg–Marquardt with the parameter covariance and `inverse_scale_factor_variance`. | The deterministic test of §4: parameters within 1e-6 relative from DIALS' selection, esds within 1 %. |
| **6. Intensity combination, outliers, error model** | The Imid search and its scoring; `standard` outlier rejection (`zmax = 6`); the rotation filtering of the basic error model (`error_model.rs` refuses everything but stills today). | Same Imid choice; outlier sets and error-model parameters within §4, round by round. |
| **7. Pipeline and output** | The §3 sequence, `d_min=auto`, and the outputs: physical model JSON with esds, `scaled.refl` columns and flags. | `dials.merge`, `dials.export` and `quicken merge` run on the output. The §4 bar on 8BXT, 9XYK and 9S04. |
| **8. Multiple sweeps** | Joint scaling of several sweeps: one model each, shared merged intensities. | The §4 bar on 1VQR and 36GK. |
| **9. Performance** | Profile, then thread and vectorise the evaluation (§6). | The §4 performance and memory targets on all datasets, written up in `docs/validation.md`. |

## 6. Performance

- **Columns only.** Read the columns scaling uses, and stream `scaled.refl` out through
  `refl::TableWriter`, as the stills scaler does. That scaler uses about 251 B per
  observation (full Helsinki: 28.5 GiB against DIALS' ~209 GB;
  [scale parity record](quicken-scale-parity.md)). At that rate these 3–4 M-row sweeps
  need about 1 GB, against `dials.scale`'s 8–10 GB.
- **One flat Ih table.** The existing `scaling::groups` build, done once, with the sample
  and the full set as subsets of it, never rebuilt per round. DIALS rebuilds its tables
  through pandas.
- **Evaluation layout.** One evaluation runs over 10⁵–10⁶ reflections and 70 parameters
  per sweep. Precompute each reflection's smoothing weights and spherical-harmonic
  values once, in structure-of-arrays form, so an evaluation is gathers and products. The
  normal matrix for Levenberg–Marquardt (70 × 70 per sweep) is accumulated per thread and
  combined in a fixed order.
- **SIMD.** The same rules as rotation integration
  ([its §6.1](quicken-integrate-rotation-plan.md#61-simd-friendly-design)): fixed-shape
  reductions so NEON and AVX2 are bit-identical to the scalar reference, padded
  structure-of-arrays, no branches in inner loops. AVX-512 waits for a test machine.
- **Measurement.** Per-round timings (selection, each refinement, outliers, error model,
  output), `quicken bench` entries, and hdrbench's per-step CPU and memory.

## 7. The stills path stays unchanged

The KB path is the default for stills and keeps its outputs. The rotation work extends
modules the KB path uses (`scaling::groups`, `outlier`, `error_model`, `refinery`,
`pipeline`), so the guard is the stills parity harness already in place: `verify_all.sh`
compares `quicken scale` with DIALS pass by pass on the PAL fixtures. It must still pass,
and the stills outputs must stay byte-identical, apart from the `.expt` history timestamp.

## 8. Decisions to confirm

- **Speed target** (§4): at least 10× faster than `dials.scale`, and as fast as possible.
  The stills scaler took the full Helsinki job from DIALS' 5,323 min on 20 CPUs to
  25 min on one core and 4 min on 20 threads.
- **Memory target** (§4): at most a tenth of `dials.scale`'s peak.
- **`dials.symmetry` stays in DIALS** for now: its Laue-group analysis and absence tests
  are a separate port, once scaling works.
- **Equivalence, not ULP parity**, because of the random selection, with the
  deterministic imported-selection test pinning the arithmetic.
- **Packet 0 first**: the 9XYK merge difference is small, but it should be understood
  before merge statistics become the deciding check.

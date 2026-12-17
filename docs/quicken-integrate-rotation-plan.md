# `quicken integrate` for rotation data: plan

Integrate rotation sweeps as `dials.integrate` does with its defaults, so quicken can
replace that step of the standard pipeline (import → find_spots → index → refine →
**integrate** → symmetry → scale → merge). The stills integrator is
[integration.md](integration.md); the top-level plan is [PLAN.md](../PLAN.md) (M16).
Rotation indexing is deferred (PLAN decision 33): the input comes from `dials.refine`.

Status (2026-12-17): plan only.

---

## 1. Scope

```
quicken integrate refined.expt refined.refl [nproc=N] [PHIL]
```

- **Input:** `dials.refine`'s `refined.expt` and `refined.refl`, with a scan-varying
  crystal (`A_at_scan_points`). The reflections carry the strong spots' shoeboxes, which
  the profile model needs.
- **Output:** `integrated.expt` and `integrated.refl` that `dials.symmetry`,
  `dials.scale`, `dials.export` and `dials.merge` accept, with DIALS' columns and flags.
- **Algorithms:** DIALS' defaults only: the `3d` integrator, `gaussian_rs` profile with
  `sigma_m_algorithm = extended`, `glm` background with `constant3d` model, profile
  fitting in reciprocal space on a `regular_grid`, `use_dynamic_mask`, and corrections
  for Lorentz–polarisation, detector efficiency and partiality.
- **First cut:** one sweep, one crystal, one panel, scan-varying crystal only. Refuse
  anything else clearly: a scan-varying beam or detector, several panels, several
  experiments, `scan_range`, `exclude_images`, the absorption corrections, and
  non-default algorithms.
- **Selection:** `command_line/integrate.py`'s `create_integrator` routes rotation
  experiments to the new path. Stills keep the ellipsoid integrator.

## 2. Datasets and DIALS baselines

The `hdrmx-nxs-subset` of `../hdrbench` (`bench.toml`): 8BXT, 9S04 and 9XYK, all NXmx
Eiger. Measured with `../dist` DIALS on the 72-core aarch64 host, `nproc=24`,
2026-12-17:

| | Detector / scan | Predicted | Integrated | σ_b, σ_m (°) | `dials.integrate` wall, peak RSS |
|---|---|---|---|---|---|
| 8BXT | Eiger 16M, 720 × 0.5° | 2.85 M | 2.59 M | 0.0171, 0.0494 | 2:04, 3.0 GB |
| 9XYK | Eiger 9M, 1800 × 0.2° | 3.55 M | 3.34 M | 0.0298, 0.403 | 3:30, 4.3 GB |
| 9S04 | Eiger 16M, 1800 × 0.2° | not yet run | | | |

Where the time goes (CPU seconds summed over the 24 workers; pass 1 builds the reference
profiles, pass 2 integrates everything):

| | Pass 1 read | Pass 1 process | Pass 2 read | Pass 2 extract | Pass 2 process |
|---|---|---|---|---|---|
| 8BXT | 241 | 49 | 232 | 10 | 727 |
| 9XYK | 274 | 27 | 264 | 139 | 2613 |

Pass 2 processing is mostly the transform into the profile frame and the profile fit. DIALS
reads and decodes every image twice.

## 3. What DIALS does

Sources are relative to `dials/src/dials/` in `../dist/modules/dials`.

1. **Reference spots** (`command_line/integrate.py` `process_reference`,
   `filter_reference_pixels`). Keep the indexed strong spots with shoeboxes, and drop
   the pixels that belong to neighbouring spots.
2. **Predict** (`from_predictions_multi`, `algorithms/spot_prediction/`
   `ScanVaryingReflectionPredictor`, `reeke_index_generator.h`,
   `scan_varying_helpers.h`). On each image step, `A` is interpolated linearly between
   scan points, and the Reeke generator lists the candidate hkl. The ray predictor
   solves for φ. `d_min` comes from the detector corners, with `margin = 1` and
   `padding = 1.0`. Then `match_with_reference` pairs the predictions with the
   reference spots.
3. **Profile model** (`algorithms/profile_model/gaussian_rs/calculator.py`).
   `ComputeEsdBeamDivergence` gives σ_b from the reference spots' pixel spread around
   s1. `ComputeEsdReflectingRange` (`extended`) gives σ_m from a 1D simplex
   minimisation over the spots' frame profiles. A minimum of 50 spots overall and 20
   per degree is required.
4. **Initialise** (`integration/integrator.py` `_initialize_rotation`). Compute zeta,
   d, the 3D bounding boxes (`bbox_calculator.h`, n_sigma = 3) and partiality
   (`partiality_calculator.h`). Set `dont_integrate` where |zeta| < 0.05.
5. **Jobs** (`integration/processor.py` `compute_jobs`, `split_reflections`). The frames
   are cut into `nproc` overlapping blocks. A reflection that crosses a block boundary
   is split into partials (`partial_id`). So DIALS' output depends on `nproc`; with
   `nproc=1` there is one block and no split.
6. **Pass 1, reference profiles** (`ProfileModellerExecutor`, `gaussian_rs/modeller.h`,
   `transform/`). For each reflection: overload check, mask (`mask_calculator.h`),
   background, centroid and summation, then the reference spots go into a 3 × 3
   detector grid × (scan in 5° steps) of 11³ profiles (`grid_size = 5`), in the
   Kabsch frame (`coordinate_system.h`). Each grid point is a weighted sum, with
   `threshold = 0.02`.
7. **Pass 2, integration** (`IntegratorExecutor`). Same per-reflection steps for every
   prediction, plus: invalid-pixel flags, `dont_integrate` when less than 75 % of the
   foreground is valid, the robust Poisson GLM background (`background/glm/`,
   `robust_poisson_mean.h`, Huber 1.345, at least 10 pixels), summation
   (`integration/sum/`), and profile fitting in reciprocal space
   (`integration/fit/fitting.h`, `profile.correlation`).
8. **Finalise** (`_finalize_rotation`). The overlaps filters are off by default. Then
   `compute_corrections` (`integration/corrections.h`: `lp`, `qe`), drop the
   unintegrated reflections, and write `integrated.expt` with the `gaussian_rs` profile.

Output columns (9XYK): `background.{mean, sum.value, sum.variance}`, `bbox`, `d`,
`entering`, `flags`, `id`, `imageset_id`, `intensity.{prf, sum}.{value, variance}`, `lp`,
`miller_index`, `num_pixels.{background, background_used, foreground, valid}`, `panel`,
`partial_id`, `partiality`, `profile.correlation`, `qe`, `s1`, `xyzcal.{mm, px}`,
`xyzobs.{mm, px}.{value, variance}`, `zeta`.

## 4. Parity bar

**Statistical equivalence, not ULP parity** (decided 2026-12-17). quicken uses DIALS'
models, but not necessarily its arithmetic order, random draws or job layout. The checks:

- **Models:** σ_b and σ_m within 0.5 % of DIALS. The reference profiles correlate with
  DIALS' above 0.999 at each grid point.
- **Reflection set:** predictions match by (hkl, entering, nearest φ). At least 99.9 %
  of DIALS' integrated reflections are integrated by quicken too, and the reverse.
  Every flag that differs is listed by name.
- **Intensities:** for both summation and profile fitting, the median |ΔI|/σ_DIALS
  ≤ 0.05, and at least 99.5 % of reflections within 1 σ. That is the "minor" verdict
  of hdrbench's `.refl` comparison.
- **Downstream (the deciding check):** `./bench test --replace 'integrate=quicken
  integrate …' --to merge` on each dataset. Space group, CC½, ⟨I/σ⟩, completeness,
  Rpim and resolution all agree with the baseline within the run-to-run noise. Record
  that noise by repeating the DIALS baseline with a different `nproc`.
- **Performance:** wall time and peak RSS at least as good as DIALS on the same cores,
  reported for 1 thread and all threads.

Comparisons use the DIALS run at `nproc=1`, which has no split partials (§3 step 5).
quicken does not split reflections at thread boundaries: its output must not depend on
`nproc`, as already holds for `quicken scale`. With no splits, `partial_id` is the
reflection's own index.

quicken's own SIMD and staged scalar references stay bit-identical to each other, as for
every kernel (CLAUDE.md).

## 5. Work packets

Each packet commits its code, tests and verification notes, and records the command that
reproduces the check. Packets 2–4 depend only on packet 1; 5–9 run in order.

| Packet | Deliverable | Completion check |
|---|---|---|
| **1. Baselines and fixtures** | Run DIALS refine → integrate at `nproc=1` and `nproc=24` on 8BXT and 9XYK, then 9S04. Write a `dials.python` capture script for the checkpoints of §3: predictions, σ_b and σ_m, bounding boxes, masks and shoeboxes for a sample of reflections, background, sums, reference profiles, profile-fitted intensities. Cut a small fixture (about 50 images of 9XYK) small enough for `cargo test`. Record the run-to-run noise of the downstream statistics. Agree the CLI. | Captures and commands committed outside `target/`, bulk data outside Git. Fixture captured twice gives the same checkpoints. |
| **2. Models** | Read and write the scan-varying crystal (`A_at_scan_points`) and `B_covariance` in `quicken-index`'s `Crystal`. Give dx2rs typed access to what the corrections need: detector sensor material, thickness and μ; beam polarisation fraction and normal. Read the `refined.refl` columns, shoeboxes included. | DIALS' `refined.expt` round-trips. The interpolated `A` at every image matches dxtbx's `get_A_at_scan_point` to 1e-12. |
| **3. Prediction** | The scan-varying predictor: Reeke index generation, ray prediction with linear `A` interpolation, `d_min` from the detector, `margin`, `padding`. Then zeta, d and `match_with_reference`. Reuse the rotation geometry of `quicken-sim`'s `predict` where it fits. | Same hkl set as DIALS on the fixture and on 9XYK. `xyzcal.px` within 1e-6 px. Matched reference spots equal. |
| **4. Profile model** | `filter_reference_pixels`, σ_b, and σ_m with the `extended` estimator. The simplex is a small 1D port of scitbx's `simplex_opt`. | σ_b and σ_m within 0.5 % on all three datasets. |
| **5. Boxes, masks and shoeboxes** | 3D bounding boxes, partiality, the foreground/background mask in the Kabsch frame, dynamic mask (trusted range and static mask), overload and invalid-pixel flags, the 75 % valid-foreground rule. Read frames through `quicken-h5io` into per-reflection 3D shoeboxes, streaming over the sweep. Each thread takes a frame range, and reflections are owned whole by the range that holds their first frame. Set the memory bound here. | Bounding boxes identical to DIALS. Mask codes agree on ≥ 99.99 % of pixels in the sampled shoeboxes, and the pixel values are identical. RSS stays bounded on 9XYK. |
| **6. Background, summation, centroids** | The robust Poisson GLM, `constant3d` (IRLS, Huber 1.345, at least 10 pixels), its fallbacks and flags. Summed intensity and variance, `xyzobs.px` centroids and variances, `num_pixels.*`. Pass 1 needs all of these on the reference spots. | `background.mean` within 1e-4 relative and `intensity.sum` within 0.01 σ on 99.9 % of reflections. Centroids within 0.01 px. |
| **7a. Reference profiles** | The coordinate system and forward transform (`map_frames`, `beam_vector_map` with sub-pixel division), the regular grid in x, y and φ (5° steps), the weighted accumulation and normalisation, `threshold = 0.02`, the minimum spot count per profile, and the summary table. Write a staged scalar reference first; the transform is the hot loop. | Correlation with DIALS' profiles > 0.999 per grid point. Same profiles marked as created. |
| **7b. Profile fitting** | Fit in reciprocal space with background: profile choice, the iterative Poisson ML fitter, `intensity.prf`, `profile.correlation`, `integrated_prf` and the failure flags. | §4 intensity bar for `prf` on the fixture and on 8BXT and 9XYK. |
| **8. Corrections and output** | `lp`, `qe`, partiality, the final flags, dropping unintegrated reflections, `integrated.refl` with the §3 columns, and `integrated.expt` with the `gaussian_rs` profile. Log the summary tables DIALS prints (profile model, per-resolution `I/σ`). | `dials.symmetry` → `dials.scale` → `dials.merge` run on the output. hdrbench gives the §4 verdicts on all three datasets. |
| **9. Performance** | Profile and optimise: one decode per frame (the second read of pass 2 is avoidable if the reference profiles come from a first pass over shoeboxes kept for the reference spots only), threading, a SIMD transform and fit bit-identical to the staged references, `quicken bench` entries. | §4 performance bar on all three datasets; the timings are written up in `docs/validation.md`. |

## 6. Decisions to confirm

- **No split partials** (§4). Proposed: quicken integrates each reflection whole,
  independent of `nproc`, and is compared with DIALS at `nproc=1`. The alternative,
  DIALS' block layout, makes the output depend on the thread count.
- **Input from `dials.refine` only.** quicken's rotation indexing and refinement are
  deferred; `quicken integrate` must also accept `refined.refl` from a later quicken
  refiner without changes.
- **One pass or two over the images** (packet 9). DIALS decodes every image twice.
  quicken may keep shoeboxes, or decode once and model the profiles from a sample, if
  §4 still holds.

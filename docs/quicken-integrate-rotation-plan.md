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

- **Input:** `dials.refine`'s `refined.expt` and `refined.refl`, by default with a
  scan-varying crystal (`A_at_scan_points`). The reflections carry the strong spots' shoeboxes, which
  the profile model needs.
- **Output:** `integrated.expt` and `integrated.refl` that `dials.symmetry`,
  `dials.scale`, `dials.export` and `dials.merge` accept, with DIALS' columns and flags.
- **Algorithms:** DIALS' defaults only: the `3d` integrator, `gaussian_rs` profile with
  `sigma_m_algorithm = extended`, `glm` background with `constant3d` model, profile
  fitting in reciprocal space on a `regular_grid`, `use_dynamic_mask`, and corrections
  for Lorentz–polarisation, detector efficiency and partiality.
- **First cut:** one or more sweeps (decided 2026-12-17), each with its own imageset,
  scan and crystal, as `dials.index joint_indexing=False` and `dials.refine` leave them;
  one panel; static or scan-varying crystal, beam and goniometer (decided 2026-12-17). Sweeps are independent: each is predicted,
  streamed and integrated on its own, and their rows are concatenated with the
  experiment ids in the output. Refuse anything else clearly: several crystals on one
  sweep, several panels, `scan_range`,
  `exclude_images`, the absorption corrections, and non-default algorithms.
- **Selection:** `command_line/integrate.py`'s `create_integrator` routes rotation
  experiments to the new path. Stills keep the ellipsoid integrator.

## 2. Datasets and DIALS baselines

The `hdrmx-nxs-subset` of `../hdrbench` (`bench.toml`): 8BXT, 9S04 and 9XYK, all NXmx
Eiger. Measured with `../dist` DIALS on the 72-core aarch64 host, `nproc=24`,
2026-12-17:

| | Detector / scan | Predicted | Integrated | σ_b, σ_m (°) | `dials.integrate` wall, largest process RSS |
|---|---|---|---|---|---|
| 8BXT | Eiger 16M, 720 × 0.5° | 2.85 M | 2.59 M | 0.0171, 0.0494 | 2:04, 3.0 GB |
| 9XYK | Eiger 9M, 1800 × 0.2° | 3.55 M | 3.34 M | 0.0298, 0.403 | 3:30, 4.3 GB |
| 9S04 | Eiger 16M, 1800 × 0.2° | not yet run | | | |

The RSS column is `/usr/bin/time`'s largest single process, not the sum over DIALS' 24
workers. Packet 1 measures the total with hdrbench (`peak_pss_bytes`). DIALS' memory
grows with the dataset: the bench notes give an integrate peak of 85 GB on 9HG3 and
156 GB on 6NKQ, on 24 cores.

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

**The input shoeboxes.** DIALS uses the input table's `shoebox` column (the strong spots'
pixels from `dials.find_spots`, which saves them by default and keeps them through index
and refine) only for the profile model of step 3:

- σ_b is the pixel-weighted spread of the angles between each pixel's beam vector and
  s1 (`ComputeEsdBeamDivergence`);
- σ_m (`extended`) splits each shoebox into per-frame partials
  (`split_partials_with_shoebox`);
- `filter_reference_pixels` sets pixels nearer a neighbouring reflection to background,
  inside those shoeboxes.

Afterwards DIALS deletes the column. Pass 1 rebuilds the reference spots' shoeboxes from
the images. Without the column:

- with no input reflections, σ_b and σ_m must come from
  `profile.gaussian_rs.parameters.{sigma_b, sigma_m}` or from a profile in the `.expt`,
  or DIALS raises;
- with input reflections but no shoeboxes (the normal pipeline case), DIALS fails even
  when σ_b and σ_m are given: `process_reference` reads `reference["shoebox"]`
  unconditionally. This is read from the source and not tested.

`quicken fs` defaults to `output.shoeboxes=False` (PLAN decision 28). A pipeline that
starts with `quicken fs` needs `output.shoeboxes=True`, or a `quicken integrate` that
measures the strong spots from the images itself (§6).

**Every image is read twice.** Passes 1 and 2 run the same task loop
(`integration/processor.py` `Task.__call__`). It calls `imageset.get_corrected_data(i)`
for every frame of the job's range. Pass 1 processes only reflections flagged
`reference_spot`, but still decodes every frame to get them. Measured read time, pass 1
then pass 2: 8BXT 241 and 232 CPU-s, 9XYK 274 and 264. With `nproc > 1`, the frames in
the overlap between neighbouring blocks are read by both jobs, in each pass.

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
- **Performance** (decided 2026-12-17): as fast as possible, and at least 3–4× faster
  than `dials.integrate` in wall time on the same cores. Reported at 1 thread and all
  threads, on this 72-core aarch64 host (NEON) and on an x86-64 AVX2 host. AVX-512 kernels
  are not written until there is a machine to test them on.
- **Memory.** Speed comes first; memory is the second goal and must scale down:
  - *Default:* the fastest mode that fits `memory_limit` (§6.3). The goal is a peak PSS
    far below DIALS' total on the same cores: at most a quarter on all three datasets
    (decided 2026-12-17).
  - *Independent of the sweep:* memory does not grow with the number of images or
    reflections. Integrating the first half of a sweep and the whole sweep peak within
    10 % of each other.
  - *Scales down at run time:* `memory_limit` (default: a fraction of the RAM or of the
    cgroup limit, whichever is smaller) is met by choosing a cheaper mode, never by
    failing. Target floor: 9XYK and 9S04 complete within 2 GB on all threads, at
    reduced speed. Packet 5 confirms the floor from the measured open-reflection memory.
  - *Same output:* every mode and thread count gives bit-identical output.
  - Peak PSS and the chosen mode are reported per stage.

Comparisons use the DIALS run at `nproc=1`, which has no split partials (§3 step 5).
quicken does not split reflections at thread boundaries: its output must not depend on
`nproc`, as already holds for `quicken scale`. With no splits, `partial_id` is the
reflection's own index.

quicken's own SIMD and staged scalar references stay bit-identical to each other, as for
every kernel (CLAUDE.md).

## 5. Work packets

Each packet commits its code, tests and verification notes, and records the command that
reproduces the check. Packets 2–4 depend only on packet 1; 5–8 run in order; 9a–9c and 10 follow 8 in any order.

| Packet | Deliverable | Completion check |
|---|---|---|
| **0. Stills guard** | Before any shared code changes: golden outputs of `quicken index` and `quicken integrate` on stills fixtures (an albion subset and CuNiR), checked by a cargo test (§7). | The test passes on `main` as it is, and fails when a stills output column is perturbed. |
| **1. Baselines and fixtures** | Run DIALS refine → integrate at `nproc=1` and `nproc=24` on 8BXT and 9XYK, then 9S04. Also run `dials.refine beam.force_static=False goniometer.fix=None goniometer.force_static=False` on 8BXT, then integrate: the fixture with a scan-varying beam and goniometer (check both scan-point fields are written). Write a `dials.python` capture script for the checkpoints of §3: predictions, σ_b and σ_m, bounding boxes, masks and shoeboxes for a sample of reflections, background, sums, reference profiles, profile-fitted intensities. Cut a small fixture (about 50 images of 9XYK) small enough for `cargo test`. Record the run-to-run noise of the downstream statistics. Measure the lower bound (§6): quicken decoding each sweep once, at 1 and all threads. Agree the CLI. | Captures and commands committed outside `target/`, bulk data outside Git. Fixture captured twice gives the same checkpoints. |
| **2. Models** | Read and write the scan-varying crystal (`A_at_scan_points`) and `B_covariance` in `quicken-index`'s `Crystal`, and the scan-varying beam (`s0_at_scan_points`) and goniometer (`setting_rotation_at_scan_points`) in dx2rs. Give dx2rs typed access to what the corrections need: detector sensor material, thickness and μ; beam polarisation fraction and normal. Read the `refined.refl` columns, shoeboxes included. | DIALS' `refined.expt` round-trips, the scan-varying beam and goniometer fixture included. The values at every scan point match dxtbx's `get_A_at_scan_point`, `get_s0_at_scan_point` and `get_setting_rotation_at_scan_point` to 1e-12. |
| **3. Prediction** | The scan-varying predictor, DIALS' `for_varying_models(A, s0, S)`: `A`, `s0` and `S` given per image boundary (a static model repeated), Reeke index generation, ray prediction with linear interpolation within each image, `d_min` from the detector, `margin`, `padding`. Then zeta, d and `match_with_reference`. Reuse the rotation geometry of `quicken-sim`'s `predict` where it fits. | Same hkl set as DIALS on the fixture, on 9XYK and on the scan-varying beam and goniometer fixture, and with a static crystal (`force_static`). `xyzcal.px` within 1e-6 px. Matched reference spots equal. |
| **4. Profile model** | `filter_reference_pixels`, σ_b, and σ_m with the `extended` estimator. The simplex is a small 1D port of scitbx's `simplex_opt`. Then the input without shoeboxes (§8): sampled frame windows, and shoeboxes rebuilt with `fs`'s threshold. | σ_b and σ_m within 0.5 % on all three datasets, both from the input shoeboxes and from the rebuilt sample. Rebuilt shoeboxes identical to `dials.find_spots`' on the spots that have both. |
| **5. Boxes, masks and shoeboxes** | 3D bounding boxes, partiality, the foreground/background mask in the Kabsch frame, dynamic mask (trusted range and static mask), overload and invalid-pixel flags, the 75 % valid-foreground rule. Read frames through `quicken-h5io` into per-reflection 3D shoeboxes, streaming over the sweep in frame order (§6): pixels are copied into open shoeboxes and each frame is freed at once. Shoeboxes use §6.1's layout from the start (padded f32 and u8 planes, mask weights). Predictions are generated per frame range ahead of the pass, not as a whole-sweep table. The memory accounting (the up-front estimate from the bounding boxes) is implemented here; the modes that use it come in packet 9b. | Bounding boxes identical to DIALS. Mask codes agree on ≥ 99.99 % of pixels in the sampled shoeboxes, and the pixel values are identical. Peak PSS on 9XYK is within 10 % between its first 900 images and all 1800, and within 10 % of the up-front estimate. |
| **6. Background, summation, centroids** | The robust Poisson GLM, `constant3d` (IRLS, Huber 1.345, at least 10 pixels), its fallbacks and flags: reuse the stills integrator's (`crates/integrate/src/shoebox.rs`) as it is. Summed intensity and variance, `xyzobs.px` centroids and variances, `num_pixels.*`. Pass 1 needs all of these on the reference spots. | `background.mean` within 1e-4 relative and `intensity.sum` within 0.01 σ on 99.9 % of reflections. Centroids within 0.01 px. |
| **7a. Reference profiles** | The coordinate system and forward transform (`map_frames`, `beam_vector_map` with sub-pixel division), the regular grid in x, y and φ (5° steps), the weighted accumulation and normalisation, `threshold = 0.02`, the minimum spot count per profile, and the summary table. The staged scalar reference already has §6.1's shape: sparse clipping table, then dense products, with fixed-shape reductions. | Correlation with DIALS' profiles > 0.999 per grid point. Same profiles marked as created. |
| **7b. Profile fitting** | Fit in reciprocal space with background: profile choice, the iterative Poisson ML fitter, `intensity.prf`, `profile.correlation`, `integrated_prf` and the failure flags. | §4 intensity bar for `prf` on the fixture and on 8BXT and 9XYK. |
| **8. Corrections and output** | `lp`, `qe`, partiality, the final flags, dropping unintegrated reflections, `integrated.refl` with the §3 columns, and `integrated.expt` with the `gaussian_rs` profile. Log the summary tables DIALS prints (profile model, per-resolution `I/σ`). | `dials.symmetry` → `dials.scale` → `dials.merge` run on the output. hdrbench gives the §4 verdicts on all three datasets. |
| **9a. Fused decode** | Block-streamed decode fused with mask bits, f32 widening and the shoebox copy, parallel within a frame, block skipping (§6.2). | Bit-identical to the staged path. Read time, DRAM traffic and peak PSS against the staged path on all three datasets. |
| **9b. Memory modes** | Up-front memory estimate, modes B and C, automatic choice from `memory_limit` (§6.3). | Bit-identical output across modes and thread counts. The §4 memory bar, floor included, with speed and peak PSS per mode. |
| **9c. Kernels** | SIMD kernels for the transform, fit, background and mask (§6.1), bit-identical to their staged references, with `quicken bench` entries. | §4 performance bar on all three datasets, with time above the decode lower bound per stage. Timings written up in `docs/validation.md`. |
| **10. Multiple sweeps** | Acceptance on multi-sweep datasets of the hdrmx-15 set: 1VQR (ADSC SMV, 2 sweeps, small; staged decode path) and 36GK (Eiger HDF5, 2 sweeps, 8.3 M reflections). Download with `./bench download`. Multi-sweep support itself is built into packets 2–8. | The §4 bar on both, downstream statistics included. |

## 6. Performance

DIALS spends its time in three places: decoding every frame twice, re-reading the
overlaps between blocks, and the per-reflection transform and fit (§2). The design goal:
decode each frame once, and spend the rest on the per-reflection arithmetic, in kernels.

- **Lower bound first.** Packet 1 measures quicken decoding each sweep once, at 1 thread
  and at all threads. Every later timing is reported as time above that bound, per stage.
  This follows merge packet 10: bounds first, then optimisation.
- **One decode per frame, in a single streaming pass.** The profile model comes first:
  from the input shoeboxes when present, or else from shoeboxes rebuilt in a few sampled
  frame windows (§8), about 14 % of a decode pass. Then one pass in frame order. Decoded frames fill the open
  shoeboxes, and a reflection is processed as soon as the pass is beyond its last frame.
  Reference profiles are local in φ (a 5° `scan_step` grid), so a reflection only needs
  the profiles of nearby grid points. Those are final once the pass has gone past their
  reference spots. A reflection can be fitted when the profiles around it are final, so
  only about two scan steps of reflections are held at a time, not the whole sweep. That
  is about 90k reflections on 9XYK, rather than 3.3 M. Packet 7a must check how DIALS
  weights neighbouring grid points when it builds and selects profiles; this design
  depends on that locality.
- **No block overlaps.** Threads share frames and work, not frame blocks: frames are
  decoded in parallel, fused into the pixel copy (§6.2), and finished reflections go to a
  work-stealing pool. No frame is read twice, and no reflection is split (§4).
  Reflection cost varies a lot with box size (σ_m is 0.05° on 8BXT, 0.40° on 9XYK), so
  per-reflection work stealing balances better than per-block jobs.
- **Memory.** Everything that scales with the sweep is streamed, and what remains is
  bounded:
  - *Frames:* never materialised in the fused path (§6.2). Only compressed chunks wait
    in a bounded queue (a few MB each), and each thread has a block-sized scratch
    buffer. A decoded-frame pool would cost 64 MB per 16M u32 frame, 3 GB for two
    frames per thread on 24 threads. It exists only in the staged reference path.
  - *Predictions:* generated per frame range just ahead of the pass. 3.5 M predictions
    with DIALS' columns would be several hundred MB as a whole-sweep table.
  - *Shoeboxes:* in pooled arenas (structure of arrays, no allocation per reflection),
    held only for the open reflections and the profile window, and freed as each
    reflection finishes.
  - *Output:* finished rows stream to `integrated.refl` through `refl::TableWriter`,
    with the columns DIALS writes and no shoeboxes.
  - *Reference profiles:* small (9 detector regions × 72 scan steps × 11³ × 8 B, about
    7 MB on 9XYK).
  Peak memory is then set by the window and the thread count, not by the sweep.
- **Geometry.** The panels are flat, so a pixel's lab position and beam vector are
  linear in (x, y). The mask, σ_b and the transform compute them incrementally instead
  of per pixel through the panel model. Prediction runs in parallel over image steps.
- **Kernels.** Hot loops: the forward transform (`map_frames`, `beam_vector_map` with
  sub-pixel division), the ML profile fit over the 11³ grid, the GLM's IRLS loop, and the
  mask. Each starts as a staged scalar reference, and its NEON and AVX2 versions are
  bit-identical to it (CLAUDE.md). AVX-512 is pending a machine to test on. Store pixels and profiles as f32 and accumulate in
  f64, wherever §4 still holds.
- **SIMD-friendly by construction** (below): data layouts and algorithm shapes are chosen
  so the hot loops vectorise, from packet 5 on, not retrofitted in packet 9.
- **GPU later.** The transform and fit are the candidates for M8's backend trait. The
  CPU paths come first.
- **Measurement.** A per-stage timing table like DIALS' (read, extract, process, by pass),
  `quicken bench` entries for each kernel, and hdrbench's per-step CPU, RSS and counters.

### 6.1 SIMD-friendly design

The conventions are spotfinding's ([spotfinding §3.2](spotfinding.md#32-cpu-first-and-always-available)): kernels
dispatched by `quicken_accel::multiversion!`, written so the compiler can vectorise them
(no branches in inner loops, fixed-width lane chunks, slices re-sliced to the loop
length), and hand-written intrinsics only where measured to be needed. Every kernel has
a staged scalar reference that its NEON and AVX2 versions match bit for bit (AVX-512:
pending a test machine; the layouts below already suit its 16 lanes).
For integration that means:

- **Reductions have a fixed shape.** Rust neither reorders float sums nor fuses
  multiply-adds unless told to, so a plain `sum += …` loop never vectorises. Every
  reduction in a hot loop (background sums, intensity and variance, profile
  normalisation, the fit's sums) is written in the scalar reference with 16 interleaved
  accumulators combined in a fixed tree. NEON (4 × f32 per register), AVX2 (8) and
  AVX-512 (16) all reproduce that order, which keeps them bit-identical. Fused
  multiply-adds appear only where the reference writes `mul_add`. This order is not
  DIALS', which §4 allows.
- **Structure of arrays, padded.** A shoebox is separate planes: counts as f32 (exact
  for counts below 2²⁴; larger ones are overloads and masked), background as f32, mask as
  u8. Rows are padded to a multiple of 16 elements and arenas are 64-byte aligned, so
  every row loop runs whole lanes with a zero-weight tail and no remainder loop.
  Per-reflection scalars (bbox, φ, zeta, σ, results) are columns, not structs.
- **Masks are weights, not branches.** Mask codes are tested with byte-wise bit
  operations into 0/1 f32 weight planes once per shoebox. Sums such as "valid
  foreground" become weighted sums, with no branch per pixel.
- **The transform is split into an irregular part and a dense part.** In DIALS'
  `TransformForward`, each pixel's quad is clipped against the 2D grid cells (in the
  local profile frame), and each overlap fraction is pushed through a dense
  frame-to-grid-φ matrix `zfraction`. quicken does this in two stages:
  1. Once per reflection, whatever its number of frames: the clipping produces a sparse
     pixel → cell table, about 4 cells per pixel, as flat arrays of fixed fan-out padded
     with zero fractions. The clipping is branchy; a branchless fixed-vertex clip over
     lanes of pixels is an option to measure in packet 9.
  2. The dense part: `Y[k, cell] = Σ_pix F[pix, cell] · data[k, pix]` for each frame
     `k`, then `profile[kk, cell] = Σ_k zfraction[k, kk] · Y[k, cell]`. These are small
     matrix products over the 121 cells of a grid plane, contiguous in the cell index.
     Data and background go through together, as DIALS' two-input `call` does.
  The summation order changes from DIALS' per-pixel scatter, which §4 allows. Packet 7a
  writes the scalar reference in this shape from the start.
- **The fit and the background loop over contiguous arrays.** The ML profile fit
  iterates weighted reductions over the 11³ = 1,331 grid points (padded to 1,344), so
  the lanes are grid points. The robust GLM for `constant3d` iterates weighted reductions
  over a shoebox's background pixels, so the lanes are pixels. Reflections stop
  iterating at different counts, so the loop runs per reflection, with the lanes inside
  it. Many reflections at once, with masked lanes, is a packet-9 option. The stills
  integrator's GLM stays as it is (§7); a SIMD version is a new kernel beside it.
- **Transcendental functions.** `erf` (frame fractions, partiality), `exp` and `sqrt`
  appear per reflection or per grid point, not per pixel. Where they sit in a vector
  loop, the scalar reference uses the same polynomial approximation as the SIMD
  version, so they stay bit-identical. Its accuracy is tested against libm.
- **Pixel copy and masks follow raster order.** Open reflections are kept sorted by
  their first row. Each decoded frame is walked row by row, copying contiguous row
  segments into shoebox planes with widening u16/u32 → f32 conversion (one vector
  conversion per segment). The foreground ellipsoid test and the per-pixel beam vectors
  are computed along rows from the flat-panel affine form: one start value and one step
  per row, so the lanes are adjacent pixels.
- **Prediction runs on lanes of reflections.** The Reeke generator lists the hkl for an
  image step as arrays. Ray prediction (the φ solution, s1, the panel intersection) then
  runs over them as structure-of-arrays lanes.
- **Same layout for the GPU.** Padded planes, the sparse-then-dense transform and the
  per-grid-point fit are also the shapes a later GPU backend (M8) needs.

### 6.2 Fused decode

Spotfinding already streams the bitshuffle/LZ4 decode into its threshold, instead of
decoding whole frames ([ingest §2](ingest.md#2-streamed-decode)). An Eiger chunk is a
header followed by independently decodable blocks: about half a row of a 16M frame for
u32, one row for u16. `codecs::bslz4` has the block index and `decode_blocks`.
Integration uses the same mechanism:

- **Decode a block, use it, drop it.** Each block is decoded into a per-thread scratch
  buffer that stays in L1/L2. The same pass over that buffer then:
  - widens to f32;
  - sets the mask bits (static mask, trusted range, overloads and the detector's
    invalid-pixel values);
  - copies the row segments that fall inside open shoeboxes into their planes (§6.1).
  The decoded frame never reaches DRAM. Only the compressed input (a few MB a frame) and
  the shoebox pixels do. A materialised 16M frame is 64 MB written and 64 MB read back,
  so this removes most of the DRAM traffic of the read stage, and the frame pool with it.
- **Parallel within a frame.** Blocks of one frame can be decoded on several threads,
  because each block's rows go to disjoint parts of the shoebox planes. Threads then
  need few frames in flight: parallelism comes from blocks as well as from frames, which
  is what keeps the decode-ahead, and so the memory, small.
- **Skip blocks nobody needs.** A block whose rows hold no open shoebox pixel is not
  decoded: masked regions, the beamstop shadow, rows beyond the resolution limit. On
  these datasets most rows hold some shoebox on most frames, so measure the gain before
  relying on it. It matters much more for row strips (§6.3).
- **Fusing further.** The foreground/background mask test can also run during the copy,
  since geometry and predictions are known before the frame arrives. Anything iterative
  (GLM, transform, fit) needs the whole shoebox and stays after it.
- **Bit-identity.** Decoding is exact, so the fused path is bit-identical to the staged
  reference: decode the whole frame, then copy. Tests compare the two. The rebuild of
  strong-spot shoeboxes for an input without them (§8) reuses `fs`'s fused decode and
  threshold kernel.
- **Other formats.** CBF and other non-block formats use the staged path: decode the
  frame into a pooled buffer, then copy. That path is slower and needs more memory.
  Eiger NXmx is the case to make fast.

Packet 9a measures the fused path against the staged one on all three datasets: read
time, DRAM traffic (hdrbench's counters) and peak PSS.

### 6.3 Scaling down at run time

Before any image is read, the predictions give each reflection's exact bounding box. So
the memory of each mode can be computed up front, as DIALS computes its memory report.
quicken uses that estimate to pick a mode, where DIALS uses it to split its jobs. From
fastest to smallest:

| Mode | Image decodes | Held at once | Used when |
|---|---|---|---|
| A. Single streaming pass | 1 (+ ~14 % without input shoeboxes) | open reflections + the profile window (~2 scan steps) | it fits (default) |
| B. Reference pass, then integration pass | 2, the first decoding only rows holding reference spots | open reflections only | the profile window doesn't fit |
| C. As B, with the integration pass in *k* row strips | about 2 (each strip decodes only its own blocks, plus a halo of the tallest box), compressed chunks read *k* + 1 times | open reflections ÷ *k* | open reflections don't fit |

- **Same output in every mode.** A, B and C build the same reference profiles, and each
  reflection is processed by the same arithmetic. In C, a reflection belongs to the
  strip that holds its first row, and the strip halo makes its whole box available.
- **Choosing the mode.** The log reports the estimate and the mode chosen. `mode=` forces
  one, for tests and benchmarks.
- **Thread count.** Per-thread memory is a block scratch buffer and the current
  reflection's working arrays, so the mode does not depend on the thread count. Fewer
  threads are never needed to fit.

Packet 9b implements B and C and checks bit-identical output across A, B, C and thread
counts. It reports the speed and peak PSS of each mode on all three datasets, and the
smallest `memory_limit` that completes.

## 7. The stills path stays unchanged

Rotation integration is new code beside the stills integrator. It is selected by the
experiments' scans (zero oscillation width means stills, PLAN decision 2), and
`quicken integrate` keeps sending stills to the ellipsoid integrator. The code the two
share:

- `quicken-index`'s `Crystal` gains optional scan points, which stills never set;
- dx2rs gains typed read access to detector and beam fields;
- `crates/integrate/src/shoebox.rs`'s GLM background and summation are reused (packet 6);
- `.refl` writing gains the rotation columns.

Rule: no stills output may change, apart from the timestamp in the `.expt` history.
Packet 0 makes this a cargo test before anything shared is touched. If the rotation work
needs a shared routine to change, for example a SIMD version of the GLM, the stills
golden outputs must stay byte-identical, or the change is a separate, recorded decision.

## 8. Decisions

Confirmed 2026-12-17, with the §4 targets and multiple sweeps (§1):

- **No split partials** (§4). quicken integrates each reflection whole,
  independent of `nproc`, and is compared with DIALS at `nproc=1`. DIALS' block layout
  would make the output depend on the thread count.
- **Input from `dials.refine` only.** quicken's rotation indexing and refinement are
  deferred; `quicken integrate` must also accept `refined.refl` from a later quicken
  refiner without changes.
- **Input shoeboxes optional** (§3). Use them for σ_b and σ_m when present,
  as DIALS does. When they are absent, rebuild them from the images instead of failing
  as DIALS does, so a `quicken fs` run at its default `output.shoeboxes=False` can be
  integrated. What the rebuild needs:
  - σ_b uses every valid pixel in the box (`mask != 0`). The input's `bbox` column and
    the images are enough.
  - σ_m sums the `Valid | Foreground` pixels on each frame, and that foreground is the
    spotfinder's strong-pixel mask. Rerun `fs`'s threshold (exact DIALS parity, the
    input's spotfinding parameters, by default DIALS' defaults) over each reference
    spot's box plus the kernel margin. That gives the shoebox `dials.find_spots` would
    have saved.
  - The extra read is only a sample of frame windows: for example ten windows of 5°
    spread over the sweep, about 14 % of a 360° sweep's frames, holding about 6,000 of
    9XYK's 43,000 reference spots. The model uses the reference spots wholly inside the
    windows.
  Packet 4 checks that the sampled σ_b and σ_m stay within the §4 bar of DIALS' values
  from all spots, on all three datasets. It also checks the rebuilt shoeboxes against
  the saved ones where both exist. That path is then judged by §4 like the rest.
- **One decode per frame** (§6). The single streaming pass as the default
  (mode A), with the two-pass and row-strip modes (B, C, §6.3) chosen automatically when
  memory is short. It is a departure from DIALS' two full passes, allowed by the §4 bar,
  and it depends on the locality check in packet 7a. If that check fails, mode B becomes
  the default.
- **Fused decode** (§6.2), for Eiger NXmx; other formats keep the staged
  decode-then-copy path.

- **Scan-varying beam and goniometer** (in the first cut). DIALS uses scan-varying
  models only in its predictor (`algorithms/spot_prediction/reflection_predictor.py`):
  - It predicts with varying models when the crystal or the beam has one scan point per
    image boundary (number of images + 1).
  - The beam (`s0`) and the goniometer setting rotation (`S`) then vary alongside `A`,
    through `for_varying_models(A, s0, S)`, and models without scan points are repeated
    as static.
  - The predictor has no path for a varying detector, so neither does quicken.
  - Everything after prediction (bounding boxes, masks, the profile frame, σ_b and σ_m,
    corrections) uses the static beam and goniometer. quicken does the same.

  Packets 1–3 carry it.

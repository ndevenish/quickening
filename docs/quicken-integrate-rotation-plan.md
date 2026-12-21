# `quicken integrate` for rotation data: plan

Integrate rotation sweeps as `dials.integrate` does with its defaults, so quicken can
replace that step of the standard pipeline (import → find_spots → index → refine →
**integrate** → symmetry → scale → merge). The stills integrator is
[integration.md](integration.md); the top-level plan is [PLAN.md](../PLAN.md) (M16).
The reference input comes from `dials.refine` (PLAN decision 33).

Status (2026-12-19) — implemented and accepted against DIALS on 1VQR, 8BXT, 9XYK and
9S04 (§4 bar, frozen tolerances). x86-64 kernel benchmarks and 12-worker full-sweep
runs, from a build before the §6.4 changes, are recorded in
[validation](validation.md#rotation-integration-simd-on-x86-64-2026-12-19). Open:
x86-64 timings of the current arithmetic, single-thread full sweeps there, a check that
`lz4-sys` decodes faster than `lz4_flex` there too (PLAN.md, key dependencies), the
per-frame join on unconfined many-core runs (§6), and the rest of change 5 of §6.4 (an f32/SIMD foreground mask and
a cheap test for far corners, to be investigated separately). The other §6.4 speedups
and the cancellation-free corner geometry are done (8–16% less CPU, then 3–10% more).
See the
[verification record](quicken-integrate-rotation-parity.md). Run for example

```sh
QUICKEN_MEMORY_LIMIT=16GiB quicken integrate refined.expt refined.refl nproc=4
```

Integration is native for every sweep and never runs DIALS or Python.
Rust predicts the sweeps, matches references and
estimates the Gaussian profile widths. Prediction enumerates crossings
by the symmetric difference of Ewald-sphere intervals along integer
lattice rods, one frame at a time per worker. A temporary file in TMPDIR
holds ordered predictions (88 bytes per ray plus the profile and sparse
reference flags). After estimating the widths, Rust replays the rays in
batches of 65,536 to estimate simultaneous box volume, and rejects an
oversized sweep before decoding any image. Integration then runs the schedule
of §6.3. By default each sweep uses a single pass when the memory estimate
fits, two passes below that, and row strips below the two-pass minimum.
Explicit `QUICKEN_ROTATION_SCHEDULE=auto`
also allows a mixed pass below the single-pass threshold. It applies
DIALS' corrections and writes `integrated.refl` and `integrated.expt`. Output
rows are ordered by prediction ordinal (`partial_id`), and boxes are
never split, so the output does not depend on the thread count. After
each sweep it logs DIALS' summary tables: the profile model, and
statistics per image, per resolution bin and overall over every
prediction, including the rows it drops.

Speed and default memory meet §4 on all three datasets at 24 threads (3.4–7.7×
faster unconfined, 4.9–12.7× on 24 confined cores; 13–22% of DIALS' peak PSS),
measured on aarch64 only
([timings](validation.md#rotation-integration-timings-against-dials-2026-12-19)).
With a 2 GiB limit, 9S04 and 9XYK integrate in row strips at 1.27 and 1.55–1.82 GB
peak on 24 and 72 threads, using the calibrated input reserve
([record](quicken-integrate-rotation-parity.md#input-reserve-calibration-2026-12-19)).
Confined to their cores, strips keep scaling past 24 threads (9S04 at 2 GiB: 52 s
on 24 cores, 49 s on 43); unconfined runs on this host lose about 40% to cold cores
([record](validation.md#strip-pass-scaling-confined-and-unconfined-2026-12-20)).
Still open: single-thread full-sweep timings on x86-64.

Static sweeps go through the same predictor with their models repeated
at every image boundary (§8). An interim DIALS backend for them, added
without being agreed, was removed on 2026-12-19. Predictions and
intensities on static fixtures of 50, 51 and 1800 images meet the §4 bar
against DIALS ([verification record](quicken-integrate-rotation-parity.md#static-sweeps)).
The two-sweep 1VQR (ADSC SMV) output matches DIALS row for row, which
checks SMV input, multi-sweep identifiers and ordering, the `simple`
background DIALS chooses for CCDs and its `qe` column rule
([record](quicken-integrate-rotation-parity.md#two-sweep-1vqr)). The full
9S04 sweep matches DIALS in every row and table cell
([record](quicken-integrate-rotation-parity.md#full-9s04-sweep)). Downstream, scaling and merging quicken's output gives merged CCs of
0.9998 (1VQR) and 0.99999 (9S04) against DIALS'; 36GK is blocked on
non-NXmx input and out of scope (§8) ([record](quicken-integrate-rotation-parity.md#downstream-checks-packet-8)).
The §4 tolerances are frozen. Against DIALS `nproc=1` on 1VQR, 8BXT, 9XYK
and 9S04, quicken passes every reflection-level and downstream check; its
merged intensities agree to CC 1.000000
([record](quicken-integrate-rotation-parity.md#acceptance-against-dials-nproc1)).

Mode B was built before A, against the plan's order, because DIALS runs
two passes and that let each stage be checked against DIALS' own output;
packet 1b was skipped and run afterwards ([parity record](quicken-integrate-rotation-parity.md#single-pass-readiness-replay-packet-1b-preliminary)).
Its numbers led to the mixed schedule (§6.3), which replaced the
two-pass driver.

Packet 9c is partly done. The rotation background GLM sums Huber scores
in 8 fixed lanes, multiversioned through `quicken_accel` with a staged
scalar reference; since the relaxed agreement (§6.4, change 1) it uses
that only when the background is not small integer counts, and otherwise
iterates over a histogram. The forward transform skips zero weights, and
since change 2 accumulates in f32. Centroids reuse a per-thread point buffer. Full 9XYK takes
37.6 s on 72 cores ([timings](validation.md#rotation-integration-kernels-on-full-9xyk-2026-12-19)).
The profile fit's ML iteration sums gathered grid points in 8 fixed
lanes, and `mask_plane` tests each row of pixel corners in a
multiversioned loop with the same bits; both have staged scalar
references. `quicken bench` times the four kernels against their staged
references on synthetic 9XYK-like boxes (`rotation.kernels`) and stops
on any differing bit. Quiet-machine kernel timings and stage timings on
8BXT and 9S04 are in [validation.md](validation.md#rotation-integration-timings-against-dials-2026-12-19);
[x86-64 timings](validation.md#rotation-integration-simd-on-x86-64-2026-12-19)
cover the four kernels and full-sweep integration, from a build before §6.4. Sparse
bitshuffle/LZ4 frames use fused decode with block skipping. Strip mode C processes whole boxes and spools the
results by prediction index. The [verification record](quicken-integrate-rotation-parity.md)
tracks memory and performance against the targets below.

### Current memory policy

Both `memory_limit=` and `QUICKEN_MEMORY_LIMIT` accept integer bytes or
units such as `MB`, `GB`, `MiB` and `GiB`. Both are ceilings. The smallest
applicable value wins, including these additional inputs where available.

- 80% of Linux MemAvailable and 80% of the remaining headroom at each
  cgroup ancestor under the standard v1 memory or v2 mount.
- Slurm memory per node and per CPU times CPUs per task (one by default),
  and HTCondor's numeric RequestMemory from _CONDOR_JOB_AD, in MiB.
- The inherited Linux address-space limit. This also counts virtual
  mappings and can be stricter than resident memory.

Startup logs each limit and its source, the binding ceiling, input reserve,
requested and selected prediction workers and the available schedule.
The input check reserves 256 MiB, a per-row charge for the input table
(its decoded columns, the shoebox bounds and the reference entries), a
64 MiB shoebox window and 16 MiB per prediction worker. The reference
shoeboxes are never all in memory: the table is read without them, and
the profile-width estimate decodes the pixels of the selected references
one window of about 2 M pixels at a time, in table order
(`refl::ShoeboxReader`). During integration only the 256 MiB stays charged.
Native integration estimates open planes, profiles, indices, output and
scratch as described in §6.3. The native ceiling is an estimate. It does
not enforce a process RSS cap.

**The 2 GB floor.** With a 2 GB limit every hdrmx rotation dataset
integrates, in row strips where needed
([record](quicken-integrate-rotation-parity.md#streamed-reference-shoeboxes-2026-12-21)).
The largest single sweeps there have about 4.7 M predictions (9HG3,
9S04), and 6NKQ has 6.5 M over seven sweeps. What still grows with the
dataset at 2 GB is 37 bytes per prediction of the current sweep (strip
planning indices) and 21 bytes per prediction of earlier sweeps (the
summary report's rows). With about 1.25 GB left for these on an Eiger
16M, the next breakpoint is roughly 35 M predictions in one sweep, or
about 60 M in total over many smaller sweeps. These are preflight
estimates, not measurements. Well before that, dense data needs many
strips, each a further pass over the images, so time grows first.

**Future batch submission tool.** Consider `quicken memestimate` or a
`screen` report that gives an imageset-based estimate and accepts
`max=` for the largest available allocation. With refined inputs it could
reuse the prediction and box preflight, print the fastest feasible schedule
and the minimum allocation, and stop before integration. An imageset-only
estimate would need to state its assumptions about spot density and mosaicity.

---

## 1. Scope

```
quicken integrate refined.expt refined.refl [nproc=N] [PHIL]
```

- **Input:** `dials.refine`'s `refined.expt` and `refined.refl`, by default with a
  scan-varying crystal (`A_at_scan_points`). Require the strong spots' `shoebox` column.
  If missing, stop before prediction and explain how to regenerate the input (§3).
- **Output:** `integrated.expt` and `integrated.refl` that `dials.symmetry`,
  `dials.scale`, `dials.export` and `dials.merge` accept, with DIALS' columns and flags.
- **Algorithms:** DIALS' defaults only: the `3d` integrator, `gaussian_rs` profile with
  `sigma_m_algorithm = extended`, DIALS' `Auto` background (`glm`, `constant3d`, when
  every panel is a PAD with gain exactly 1; otherwise `simple`, `constant3d`, with no
  outlier rejection, as for CCDs such as 1VQR's), profile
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
| 9S04 | Eiger 16M, 1800 × 0.2° | 4.64 M | 4.28 M | 0.0214, 0.107 | 7:44 (2026-12-19), 22.2 GB PSS over all workers |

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
2. **Predict** (`from_predictions_multi`, `algorithms/spot_prediction/reflection_predictor.py`).
   Dispatch to the static or varying predictor (§8). For varying models, the Reeke
   generator lists candidate hkl at each image step and the ray predictor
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
- with input reflections but no shoeboxes, the CLI explicitly rejects the input
  before integration (`command_line/integrate.py`).

For pipelines starting with `quicken fs`, set `output.shoeboxes=True` (default False,
PLAN decision 28) and preserve the column through indexing and refinement.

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
- **Reflection set:** match one-to-one within (experiment identifier, hkl, entering)
  by nearest unwrapped φ. Fix a maximum angular separation per fixture in packet 1.
  Report unmatched and ambiguous rows on both sides. Require ≥99.9 % recovery in
  each direction for integrated rows overall and separately for `integrated_sum`
  and `integrated_prf`. List differences by flag and experiment.
- **Intensities:** on each method's matched successful rows, require median
  |ΔI|/σ_DIALS ≤ 0.05 and ≥99.5 % within 1 σ. Compare both variances, `lp`, `qe`,
  partiality and zeta. Report signed normalised residuals, variance ratios and
  outliers overall and by resolution and DIALS intensity. Flag nonfinite values
  and nonpositive variances on successful rows.
- **Downstream (deciding check):** run `./bench test --replace 'integrate=quicken
  integrate …' --to merge` per dataset. Require the same space group and compare
  merged intensities on common indices, CC½, ⟨I/σ⟩, completeness, Rpim and resolution.
  Repeat DIALS at fixed `nproc=1` to measure reproducibility. Report the change from
  1 to 24 workers separately, including split partials. Before testing quicken, record
  numerical tolerances for these metrics and the column and residual checks above,
  with bin edges, minimum sample sizes and the rationale for each tolerance.
- **Frozen tolerances** (decided 2026-12-19). They were written after the first quicken
  downstream runs (packet 8), not before as planned. Their scale comes from DIALS
  against itself: a repeated `nproc=1` run is byte-identical (1VQR), so the only
  reference variation is DIALS' change from 1 to 24 workers. That was measured on all
  four datasets (parity record, "Acceptance against DIALS nproc=1"). quicken is compared
  with DIALS `nproc=1` on the same `refined.expt`/`refined.refl`. A check fails if a
  quicken difference exceeds the tolerance, even if DIALS' 1 → 24 change also does.
  - *Models:* σ_b and σ_m within 0.5 %. Reference profiles: correlation > 0.999 at each
    created grid point, and the same created set.
  - *Reflection set:* match within ±1 image width in φ (the `--degrees` of
    `tools/rotation/compare.py`). ≥ 99.9 % recovery each way for integrated rows,
    `integrated_sum` and `integrated_prf`. Ambiguous rows (several candidates within the
    window) are reported, not judged.
  - *Intensities,* overall: median |ΔI|/σ_DIALS ≤ 0.05 and ≥ 99.5 % within 1 σ, for sum
    and prf separately. Median variance ratio within 1 ± 10⁻³. Rationale: the plan's
    original bar. DIALS' own 1 → 24 change has a median of 0–0.04 σ on rows it matches
    (9XYK highest).
  - *Intensities, binned:* DIALS' 20 equal-volume d*² bins (`resolution_edges` of
    `rotation_report.rs`) and DIALS I/σ bins with edges 1, 3, 10 and 30. Each bin with
    ≥ 100 matched rows needs median |ΔI|/σ ≤ 0.05 and ≥ 99 % within 1 σ. Smaller bins are
    reported only: below 100 rows one outlier moves the fraction by > 1 %.
  - *Geometry columns:* `lp`, `qe` and `zeta` within 10⁻⁶ relative (they are pure
    geometry; varying models reach 10⁻¹⁵). `partiality` within 10⁻³ absolute on ≥ 99.9 %
    of rows, so that static sweeps with chord prediction pass. `background.mean` within
    10⁻⁴ relative on ≥ 99.9 % of rows.
  - *Downstream,* `dials.symmetry` → `dials.scale d_min=auto` → `dials.merge`:
    | Metric | Tolerance | DIALS 1 → 24 (largest) |
    |---|---|---|
    | Space group | identical | identical |
    | Merged IMEAN on common indices | CC ≥ 0.9999, median \|ΔI\|/σ ≤ 0.01 | CC 0.99913, 0.039 σ (9XYK) |
    | CC½ overall | ±0.002 | 0.001 |
    | CC½ outer shell | ±0.02 | 0.012 (9XYK) |
    | ⟨I/σ⟩ overall | ±0.1 | 0.1 (9S04) |
    | Completeness, overall and outer | ±0.2 points | 0.2 (9S04) |
    | Rpim overall | ±0.002 | 0.001 |
    | Rpim outer, n_unique | ±3 % and ±0.5 %, only when d_min is equal | 3.0 %, 0.57 % (9XYK) |
    | d_min (`d_min=auto`) | ±0.01 Å (one cutoff step) | 0.01 Å (8BXT) |

    The merged-intensity tolerance is ten times tighter than DIALS' own worst change:
    with the same inputs and models quicken should track DIALS `nproc=1` far more closely
    than another job layout does. The others sit just above the reported precision and
    DIALS' change, because the scaler's random half-dataset CC½ and its automatic
    resolution cutoff jump on any input change. Outer-shell Rpim and n_unique follow the
    cutoff: when d_min differs by a step they describe different shells and are not
    judged.
- **Performance** (decided 2026-12-17): as fast as possible, and at least 3–4× faster
  than `dials.integrate` in wall time on the same cores. Reported at 1 thread and all
  threads, on this 72-core aarch64 host (NEON) and on an x86-64 AVX2 host.
- **Memory.** Speed comes first; memory is the second goal and must scale down:
  - *Default:* the fastest mode that fits `memory_limit` (§6.3). The goal is a peak PSS
    far below DIALS' total on the same cores: at most a quarter on all three datasets
    (decided 2026-12-17).
  - *Bounded working memory:* bound the live integration window and queues independently
    of sweep length. Report input and model storage separately and include them in
    total peak PSS. Target ≤10 % difference in peak PSS between half and full sweeps.
  - *Runtime limit:* default to a fraction of the smaller of host RAM and the cgroup
    limit. Select the fastest feasible mode (§6.3). Target 9XYK and 9S04 within 2 GB
    on all threads. Report the minimum feasible estimate if no mode fits.
  - *Same output:* require identical row order, identifiers, flags and bit patterns
    of decoded column and profile values across modes and thread counts. Exclude
    timestamps and physical file layout from this rotation check.
  - Peak PSS and the chosen mode are reported per stage.

Comparisons use the DIALS run at `nproc=1`, which has no split partials (§3 step 5).
quicken does not split reflections at thread boundaries: its output must not depend on
`nproc`, as already holds for `quicken scale`. Assign `partial_id` from the global
zero-based prediction ordinal before filtering (§6). Dropped rows leave gaps.

quicken's own SIMD and staged scalar references stay bit-identical to each other, as for
every kernel (CLAUDE.md).

## 5. Work packets

Each packet commits its code, tests and verification notes, and records the command that
reproduces the check. Packet 0 precedes shared changes. After 1, run 1b and 2
independently. Packet 3 needs 2 and packet 4 needs matched references from 3.
Packet 5 needs 1b and 4. Run 5 through 8 in order, then 9a–9c in any order.
Packet 10 checks the combined result.

| Packet | Deliverable | Completion check |
|---|---|---|
| **0. Stills guard** | Before any shared code changes: golden outputs of `quicken index` and `quicken integrate` on stills fixtures (an albion subset and CuNiR), checked by a cargo test (§7). | The test passes on `main` as it is, and fails when a stills output column is perturbed. |
| **1. Baselines and fixtures** | Run DIALS refine → integrate at `nproc=1` and `nproc=24` on 8BXT and 9XYK, then 9S04. Also run `dials.refine beam.force_static=False goniometer.fix=None goniometer.force_static=False` on 8BXT, then integrate: the fixture with a scan-varying beam and goniometer (check both scan-point fields are written). Write a `dials.python` capture script for the checkpoints of §3: predictions, σ_b and σ_m, bounding boxes, masks and shoeboxes for a sample of reflections, background, sums, reference profiles, profile-fitted intensities. Cut a small fixture (about 50 images of 9XYK) small enough for `cargo test`. Capture failures, variances, corrections and sampler assignments. Include static sweeps of 50, 51 and more images. Record both baseline comparisons and freeze §4 tolerances. Measure the decode reference (§6): quicken decoding each sweep once, at 1 and all threads. Agree the CLI. | Captures and commands committed outside `target/`, bulk data outside Git. Fixture captured twice gives the same checkpoints. |
| **1b. Streaming feasibility** | Replay captured boxes and sampler assignments without decoding. Establish profile readiness and peak live bytes (§6), including sparse profiles and sweep ends. Microbenchmark the transform and fit on representative captured shoeboxes and record stage budgets. | Reproduce full-sweep profile assignments, show no late contributions after finalisation and report the measured window, memory and projected cost per dataset. Resolve any unbounded dependency before packet 5. |
| **2. Models** | Read and write the scan-varying crystal (`A_at_scan_points`) and `B_covariance` in `quicken-index`'s `Crystal`, and the scan-varying beam (`s0_at_scan_points`) and goniometer (`setting_rotation_at_scan_points`) in dx2rs. Give dx2rs typed access to what the corrections need: detector sensor material, thickness and μ; beam polarisation fraction and normal. Read the `refined.refl` columns, shoeboxes included. | DIALS' `refined.expt` round-trips, the scan-varying beam and goniometer fixture included. The values at every scan point match dxtbx's `get_A_at_scan_point`, `get_s0_at_scan_point` and `get_setting_rotation_at_scan_point` to 1e-12. |
| **3. Prediction** | Implement §8 dispatch or demonstrate equivalence for each branch. For varying models use `A`, `s0` and `S` given per image boundary (a static model repeated), Reeke index generation, ray prediction with linear interpolation within each image, `d_min` from the detector, `margin`, `padding`. Then zeta, d and `match_with_reference`. Reuse the rotation geometry of `quicken-sim`'s `predict` where it fits. | Same hkl set as DIALS on the fixture, on 9XYK and on the scan-varying beam and goniometer fixture, and, by the §4 reflection-set bar (§8), on static fixtures of 50 and 51 images plus a full static sweep. `xyzcal.px` within 1e-6 px for varying models; for static ones within 0.01 px where \|ζ\| ≥ 0.05 and every DIALS prediction found. Matched reference spots equal. |
| **4. Profile model** | Filter neighbouring pixels, estimate σ_b from pixel spread and compute σ_m with the extended estimator and a 1D port of scitbx's `simplex_opt`. | Both estimates within 0.5 % on all three datasets. Test the missing-shoebox diagnostic. |
| **5. Boxes, masks and shoeboxes** | 3D bounding boxes, partiality, the foreground/background mask in the Kabsch frame, dynamic mask (trusted range and static mask), overload and invalid-pixel flags, the 75 % valid-foreground rule. Read frames through `quicken-h5io` into per-reflection 3D shoeboxes, streaming over the sweep in frame order (§6): pixels are copied into open shoeboxes and each frame is freed at once. Shoeboxes use packed f32 and u8 planes (§6.3). Predictions are generated per frame range ahead of the pass, not as a whole-sweep table. Implement the up-front box memory estimate and build mode A's bounded queues and lifetime tracking. Benchmark A at each packet from here through 8. | Bounding boxes identical to DIALS. Mask codes agree on ≥ 99.99 % of pixels in the sampled shoeboxes, and the pixel values are identical. Peak PSS on 9XYK is within 10 % between its first 900 images and all 1800, and within 10 % of the up-front estimate. |
| **6. Background, summation, centroids** | The robust Poisson GLM, `constant3d` (IRLS, Huber 1.345, at least 10 pixels), its fallbacks and flags: reuse the stills integrator's (`crates/integrate/src/shoebox.rs`) as it is. Summed intensity and variance, `xyzobs.px` centroids and variances, `num_pixels.*`. Pass 1 needs all of these on the reference spots. | `background.mean` within 1e-4 relative and `intensity.sum` within 0.01 σ on 99.9 % of reflections. Centroids within 0.01 px. |
| **7a. Reference profiles** | The coordinate system and forward transform (`map_frames`, `beam_vector_map` with sub-pixel division), the regular grid in x, y and φ (5° steps), the weighted accumulation and normalisation, `threshold = 0.02`, the minimum spot count per profile, and the summary table. Finalise individual profiles using 1b's readiness rule and deterministic accumulation (§6). The staged scalar reference already has §6.1's shape: sparse clipping table, then dense products, with fixed-shape reductions. | Correlation with DIALS' profiles > 0.999 per grid point. Same profiles marked as created. |
| **7b. Profile fitting** | Fit in reciprocal space with background: profile choice, the iterative Poisson ML fitter, `intensity.prf`, `profile.correlation`, `integrated_prf` and the failure flags. Schedule fits as profiles become ready in A. Exercise B with the same kernels and a pass barrier. | §4 intensity bar for `prf` on the fixture and on 8BXT and 9XYK. Identical profiles and fits for A and B across thread counts. |
| **8. Corrections and output** | `lp`, `qe`, partiality, the final flags, dropping unintegrated reflections, `integrated.refl` with the §3 columns, and `integrated.expt` with the `gaussian_rs` profile. Implement bounded ordered output (§6). Check identifiers, ordering and filtering across sweeps on 1VQR and 36GK (§5 packet 10). Log the summary tables DIALS prints (profile model, per-resolution `I/σ`). | `dials.symmetry` → `dials.scale` → `dials.merge` run on the output. hdrbench gives the §4 scientific verdicts on all three datasets. Both multi-sweep outputs pass scientific and downstream checks before optimisation. |
| **9a. Fused decode** | Block-streamed decode fused with mask bits, f32 widening and the shoebox copy, parallel within a frame, block skipping (§6.2). | Bit-identical to the staged path. Read time, DRAM traffic and peak PSS against the staged path on all three datasets. |
| **9b. Memory modes** | Validate the estimate, add strip scheduling C, automatic choice from `memory_limit` (§6.3). | Bit-identical output across modes and thread counts. The §4 memory bar, floor included, with speed and peak PSS per mode. |
| **9c. Kernels** | SIMD kernels for the transform, fit, background and mask (§6.1), bit-identical to their staged references, with `quicken bench` entries. | Report stage timings against budgets and the decode reference on all three datasets. Timings written up in `docs/validation.md`. |
| **10. Combined acceptance** | Repeat §4 checks with all optimisations enabled on the three single sweeps and multi-sweep datasets of the hdrmx-15 set: 1VQR (ADSC SMV, 2 sweeps, small; staged decode path) and 36GK (Eiger HDF5, 2 sweeps, 8.3 M reflections). Download with `./bench download` before packet 8. Multi-sweep support itself is built into packets 2–8. | The §4 bar on all five (36GK later ruled out of scope, §8), downstream statistics included. |

## 6. Performance

DIALS spends its time in three places: decoding every frame twice, re-reading the
overlaps between blocks, and the per-reflection transform and fit (§2). The design goal:
decode each frame once, and spend the rest on the per-reflection arithmetic, in kernels.

- **Timing budgets.** At 24 workers the §2 baselines give 3× and 4× wall-time
  budgets of 41.3 and 31.0 s for 8BXT, and 70.0 and 52.5 s for 9XYK. Derive the
  other budgets from matched host and thread counts. Measure a full decode for
  context. Fusing and skipping blocks can beat that time. Track end-to-end wall
  time, overlapping stages and throughput from the first mode A prototype.
- **Single-pass scheduling (A).** Estimate σ_b and σ_m from input shoeboxes. Decode
  each image once, fill open boxes and process each complete box immediately.
  Packet 1b traces `nearest_n` for profile contributions and `nearest` for fitting.
  For each grid point, find the last possible contributing box end, including
  lookahead for predictions still to come. Finalise only once all contributions
  have been accepted or rejected and any sparse-profile dependencies are resolved.
  Fit each waiting reflection as soon as its selected profile is final. Release
  profiles after their last consumer. Check the estimate of two 5° steps (~90k
  reflections on 9XYK) against replay, including long boxes and scan boundaries.
  If locality fails, quantify the dependency and revisit A in packet 1b.
- **Determinism.** Order predictions by input experiment, image step and a stable
  within-step order (hkl, entering, φ, deterministic generation order for ties).
  Assign ordinals before parallel scheduling. Reduce contributions to each profile
  in ordinal order using fixed logical batches. Bound outstanding batches and
  apply backpressure while allowing the earliest pending work to finish. Stress
  with shuffled worker completion, rejected contributions and delayed long boxes.
- **No block overlaps.** Threads share frames and work, not frame blocks: frames are
  decoded in parallel, fused into the pixel copy (§6.2), and finished reflections go to a
  work-stealing pool. No frame is read twice, and no reflection is split (§4).
  Reflection cost varies a lot with box size (σ_m is 0.05° on 8BXT, 0.40° on 9XYK), so
  per-reflection work stealing balances better than per-block jobs.
- **Memory.** The integration working set is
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
  - *Output:* emit surviving rows in ordinal order. Strip mode writes one
    fixed-size result slot per surviving prediction to an unlinked temporary
    file. After counting survivors, scan the slots alongside the original rays
    and append batches of 8,192 rows to `refl::TableWriter`. Modes A/B sort
    rows in memory and use the same writer. Experiment offsets include all
    predictions, including the ones discarded before output.
  - *Reference profiles:* a full grid costs about 7 MB on 9XYK (9 detector regions
    × 72 scan steps × 11³ × 8 B). Charge retained grids to the selected mode.
- **Geometry.** Increment only uncorrected flat-panel positions along a row. Apply
  the panel's pixel-to-mm strategy including parallax where configured, then
  normalise the lab vector and scale by inverse wavelength for s1. Check σ_b,
  masks and transform geometry against DIALS at the centre, edges and corners,
  with and without parallax. Prediction runs in parallel over image steps.
- **Kernels.** Hot loops: the forward transform (`map_frames`, `beam_vector_map` with
  sub-pixel division), the ML profile fit over the 11³ grid, the GLM's IRLS loop, and the
  mask. Each has a staged scalar reference. Its NEON version and the x86-64 paths,
  dispatched at runtime to AVX2 and AVX-512, match it bit for bit (CLAUDE.md). Store
  pixels and profiles as f32. The transform accumulates in f32 and other kernels may
  reorder sums, use reciprocals or fuse multiply-adds, within the relaxed agreement of
  §6.4 (decided 2026-12-19).
- **SIMD-friendly by construction** (below): data layouts and algorithm shapes are chosen
  so the hot loops vectorise, from packet 5 on, not retrofitted in packet 9.
- **GPU later.** The transform and fit are the candidates for M8's backend trait. The
  CPU paths come first.
- **Measurement.** A per-stage timing table like DIALS' (read, extract, process, by pass),
  `quicken bench` entries for each kernel, and hdrbench's per-step CPU, RSS and counters.
- **Relaxed agreement with DIALS** (decided 2026-12-19): see §6.4.
- **Future: a frame pipeline without per-frame joins** (recorded 2026-12-19, not
  scheduled). The frame loop is one rayon join per frame: copy then measure the
  completed boxes, deliver them to the sink, and open and decode the next frame. Cores
  wait at each join, so on 9S04's frame loop they sit idle about 5% of the time on 8
  cores, 19% on 24 and 27% on 72, and the speedup over one thread falls from 6.6× on 8
  cores to 14.7× on 32 ([scaling record](validation.md#rotation-integration-scaling-with-core-count-2026-12-19)).
  Two cheap overlaps both made things worse:
  - Measuring a frame's boxes during the next frame: 32 → 47–50 s.
  - Measuring each box on the worker that copied its last frame: 47 s.

  Late measurement read cold data, and joins stole long measurement jobs. The fix is a
  dataflow pipeline: decode, copy and measure as stages joined by bounded queues, with
  workers taking the next ready job rather than waiting for a frame to finish. Results
  stay in prediction order, so output stays identical across thread counts. It still
  has to keep a completed box's pixels hot in cache and respect the memory ledger.
  Expected gain: up to 5% on 8 cores, around 20–25% of wall time on 24–72 cores. It
  matters mainly on large nodes, so take it when wall time on big machines matters
  more than CPU time.

Rotation integration selects its SIMD level once for the decoder and compute
workers and logs the choice. AVX-512 is the automatic choice on recognized
Intel Ice Lake and newer AVX-512 models and on AMD Zen 4 or newer, when the
CPU and OS expose the full feature set. Other x86-64 hosts use the AVX2 or
scalar path their hardware supports. `QUICKEN_SIMD` can override the policy
up to the detected hardware limit. The policy for newer CPUs is provisional
pending [full-sweep benchmarks](validation.md#rotation-integration-simd-on-x86-64-2026-12-19).

### 6.1 SIMD-friendly design

The conventions are spotfinding's ([spotfinding §3.2](spotfinding.md#32-cpu-first-and-always-available)): kernels
dispatched by `quicken_accel::multiversion!`, written so the compiler can vectorise them
(no branches in inner loops, fixed-width lane chunks, slices re-sliced to the loop
length), and hand-written intrinsics only where measured to be needed. Every kernel has
a staged scalar reference. The profile fit and the background's per-pixel
reduction (its fallback from the histogram, §6.4 change 1) use eight fixed f64 lanes, with two AVX2 vectors or one AVX-512 vector and the same final
combination tree as the reference.
For integration that means:

- **Reductions have a fixed shape.** Benchmark candidate accumulator counts
  (including 16) and combination trees for background, summation, normalisation
  and fit reductions. Measure f64 register pressure and spills on NEON and AVX2.
  Fix one order per kernel across scalar and SIMD builds before acceptance.
  Use fused multiply-adds only where the scalar reference writes `mul_add`.
- **Proposed SIMD layout.** The current scalar path uses packed rows
  (§6.3). Recheck memory charges before adding padding. A shoebox is separate planes: counts as f32 (exact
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
     with zero fractions. Route excess entries through an exact overflow path in the same cell order. Test large projected pixels against unrestricted clipping. The clipping is branchy; a branchless fixed-vertex clip over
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
  conversion per segment). Vectorise the foreground test and corrected beam-vector
  calculation across adjacent pixels using §6's geometry.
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
  reference: decode the whole frame, then copy. Tests compare the two.
- **Other formats.** CBF and other non-block formats use the staged path: decode the
  frame into a pooled buffer, then copy. That path is slower and needs more memory.
  Eiger NXmx is the case to make fast.

Packet 9a measures the fused path against the staged one on all three datasets: read
time, DRAM traffic (hdrbench's counters) and peak PSS.

### 6.3 Scaling down at run time

Modes A, B and C share one streaming implementation. Preflight selects the
schedule for each sweep. A mixed run plans which boxes to defer, then
uses the ledger to handle any additional pressure at run time.

| Mode | Image decodes | Held at once | Used when |
|---|---|---|---|
| A. Single streaming pass | 1 | open boxes and reflections waiting for profiles | default and `auto` when the limit covers the single-pass peak, or requested with `single` |
| A/B. Mixed | 1, then a second pass decoding only frames with deferred or evicted boxes | open boxes, as many waiting reflections as fit, the profiles | `auto` between the two-pass minimum and the single-pass peak |
| B. Reference pass, then integration pass | 2, the first skipping frames without reference boxes | open boxes for each pass and the profile grid | default below the single-pass peak, or forced with `two` |
| C. As B, with integration in row strips | reference pass plus one traversal per strip, with block skipping and halos where supported | larger of reference-pass and busiest strip peaks | below the two-pass minimum or forced with `strips` |

- **The schedule** (`rotation_schedule.rs`). The first pass always measures
  reference boxes. A profile is final once its last candidate reference box
  closes; the spool says exactly which boxes those are before any image is
  decoded. Measured reflections wait for their profile and are fitted, in
  parallel, when it becomes final. Preflight excludes deferred boxes
  before opening them. When a box must open and the ledger is full,
  reflections whose profiles are final are fitted at once, then waiting
  reflections are evicted, latest-final profile first. A second pass
  measures and fits the deferred and evicted boxes. Profiles receive the
  same spots in the same order whatever the mix, so the output is
  bit-identical across limits, policies and thread counts.
- **Planning mixed runs.** The replay tracks open planes until each box
  closes and the fit input until its profile is ready. Candidates for
  deferral exclude references and must wait at least as long as they
  collect pixels. First try to keep all candidates touching a frame in
  pass one. Each successful group saves that frame in pass two. Where
  the replay still exceeds the budget, defer candidates from recent
  opening frames, longest wait first within each frame. The second pass
  skips empty ranges including the first frame following each active run.
- **Row strips** (`rotation_strips.rs`). Replay predictions sorted by
  detector row, breaking ties by prediction index. Charge the entire packed
  shoebox to each frame in its half-open scan interval. Start a new strip
  before any frame would exceed the plane budget. Rows can split between
  strips, while each box keeps all its pixels including those across strip
  boundaries. The first traversal models all references in the original
  order. The following traversals integrate every box once, including
  references, with final profiles. This avoids queues of waiting pixels.
  The budget must accommodate the reference pass and the largest single
  box. Strip mode limits measurement batches to 16 MiB or one larger box,
  reserves twice that for scratch and 16 bytes per detector pixel for
  image buffers and routing. Temporary disk space includes 88 bytes per
  prediction for rays and 168 more per strip-mode prediction for results,
  plus the reference flags. Indices still scale with prediction count.
- **Pixel storage.** Admission charges the whole box in order. Workers
  allocate packed counts and repeat the geometric mask on the first
  parallel frame push. In the first pass a measured reflection keeps the
  smaller of its pixels (9 bytes per voxel) and two transformed 11³ f64
  grids (21,296 bytes). In the latter case the worker transforms during
  measurement and recomputes the grid mask at fit time. The second pass
  transforms and fits immediately. Both paths use the same arithmetic.
- **Accounting** (`rotation_ledger.rs`). One ledger, sized to the limit
  minus what is held outside the schedule (input reserve, row tables,
  decoded frames, measurement scratch, allocator reserve and earlier
  sweeps' rows), takes charges
  for open-box planes, waiting reflections and profiles, and keeps each
  one's peak. Charges fit whole or fail without effect.
- **Thresholds.** Before decoding, the preflight replays each sweep's spool
  and logs what sits outside the schedule, the two-pass minimum (every box
  open at once, plus the profiles), the single-pass peak (an upper bound:
  reflections excluded by the valid-foreground rule do not wait) and the
  regime the limit gives. For strip runs it reports the strip count and
  peak open planes instead. It rejects an oversized reference pass or
  single box before reading images.
- **Limits.** The ledger counts live storage. Preflight also reserves
  one quarter of peak open plane bytes for memory retained by worker
  allocators. This estimate is based on 9XYK. It cannot guarantee a
  hard RSS limit, and quicken sets no address-space limit.
  While any sweep runs in strips, a background thread calls glibc
  `malloc_trim` every 200 ms through output writing. Workers free boxes
  in their own arenas, which otherwise retain several times the live heap
  ([measurements](quicken-integrate-rotation-parity.md#row-strips-on-full-9xyk)).
- **Selection.** With the environment variable unset, choose single
  when the bound fits, two down to the two-pass floor and strips below it.
  Explicit `auto` chooses mixed in the intermediate range. Explicit
  `two` and `single` enforce the two-pass floor. `single` can still
  evict under pressure. `strips` always uses the disk-backed schedule. Compare the
  [measurements](quicken-integrate-rotation-parity.md#scheduling-and-simd-on-9xyk).

The current decoder counts open shoebox rows per frame at scheduling
time. On little-endian hosts it routes row slices directly to compressed
blocks when the frame has at most eight rows per block on average and
at most one row per 128 detector pixels. This bounds routing overhead.
It supports default block sizes and explicit sizes from 1 to 64 KiB.
Dense frames and other formats retain staged parallel decode-ahead.
The sparse path reads the whole compressed chunk and checks its block
layout. Only requested blocks undergo LZ4 decompression, so corruption
inside unused payloads can go undetected. The frame reserve still covers
the staged path.

### 6.4 Relaxed agreement with DIALS

Decided 2026-12-19. After the bit-identical CPU work, quicken trades its near-exact
agreement with DIALS `nproc=1` (prf median about 1e-8σ; summed intensities identical) for
speed. Differences from DIALS may grow to roughly 1e-6σ in median, with maxima near 1e-4σ,
still orders of magnitude inside the §4 frozen tolerances, which remain the bar. What does
not change:

- Every SIMD or optimised kernel is still bit-identical to its staged scalar reference
  (CLAUDE.md). The references are rewritten with the kernels.
- Output stays byte-identical across thread counts and memory modes.
- Each change is re-accepted against DIALS `nproc=1` with `tools/rotation/acceptance.sh` on
  1VQR, 8BXT, 9XYK and 9S04, and the record goes in the
  [parity record](quicken-integrate-rotation-parity.md).

What is lost is near-exact agreement as a regression detector: small bugs can hide below
about 1e-6σ. Unit tests that use DIALS' order as an oracle loosen to match (the transform's
from 1e-13, the clipping fractions' from 1e-10, to about 1e-6).

The changes, with estimated CPU savings on 9S04 (shares from the 24-core profile after the
bit-identical cuts):

1. **GLM background over a histogram.** Background pixels are small non-negative integer
   counts, so each IRLS iteration sums ψ over the distinct values, weighted by their
   counts, instead of over every pixel. The fit and its steps are about 9% of CPU; saving
   6–7%. Pixels that are not small integers keep the per-pixel lanes.
2. **f32 transform accumulation.** The forward transform (per-frame accumulation 8–10%, row
   clipping 14–18%) accumulates and clips in f32, using 4-lane f32 vectors. Saving
   7–10%. The profile fit stays in f64: f32 there could change iteration counts and fit
   failures.
   Follow-ups that f32 enables, adopted 2026-12-19. AVX2 (8 f32 lanes) and AVX-512 (16)
   are major targets, so a change is kept when it should pay there, even if the 4-lane
   NEON host gains little; x86 gains are unmeasured until the x86 timings.
   - **2a. Frame-innermost accumulation.** The per-frame planes are stored with each
     cell's frames contiguous, so adding a pixel's value to a cell vectorises across
     frames. Each cell's sum still adds pixels in raster order, so the kernel stays
     bit-identical to its staged reference.
   - **2b. Pixel corners in f32.** Not adopted (2026-12-19): a corner's grid
     coordinate comes from `ds = s1_pixel − s1`, the small difference of two vectors of
     length 1/λ, so f32 keeps only 4–5 significant digits of it and moves corners by
     about 1e-4 of a cell, far more error than the other changes, for about 1% of CPU.
     **Done after the reformulation below (2026-12-20):** the f32 corners are within
     3e-6 cells of the f64 ones; prf median against DIALS moved from 6.9e-8 to 1.5e-7σ
     on 9S04. CPU is unchanged on NEON; kept for AVX2 and AVX-512.
   - Not adopted: clipping several pixels at once in SIMD. The clipping is branchy and
     its polygons vary in size; the gain is uncertain.
3. **Reciprocals in place of divisions** in the profile fit (one division per grid point per
   iteration) and in profile accumulation. The fit is about 12% of CPU; saving 3–5%. The
   convergence test can flip a rare marginal fit, so the acceptance run checks flags.
4. **Vectorised sums in summation and the centroid**, in fixed lanes in place of DIALS'
   serial f32 order. **Tried and dropped (2026-12-19).** Lane-summed f32 moved summed
   intensities from exact agreement with DIALS `nproc=1` to a median of 4.1e-5σ on 9S04
   (worst bin 7.3e-5σ), well beyond the about 1e-6σ this decision assumed, because f32
   rounding of a large sum is large in σ units for strong spots. Without compaction the
   centroid also did its f64 work for every voxel twice, not only for the points, so
   9S04 CPU rose 4.9% and 8BXT 2% on NEON. Summation stays in DIALS' serial order.
5. **Faster foreground mask** (`corner_row`, about 7% before the reformulation below;
   saving 4–5%): the mask in f32 with SIMD, and corners far from the boundary decided by
   a cheap test. **Not adopted; to be investigated separately.** Its first step, the
   cancellation-free corner test, is done (below). Unlike the others it
   changes which pixels are foreground, not only rounding: a few edge pixels per box can
   switch class, moving counts and intensities by more than rounding. An investigation
   must measure how many pixels and reflections change against DIALS before it is
   decided.

   **Done: corner geometry without cancellation** (recorded and implemented
   2026-12-20), for this investigation and 2b together. The mask (`b·radius − s1`) and
   the transform's corners (`ds = s1_pixel − s1`) both subtract two vectors of length
   1/λ to get one about σ_b/λ long, losing about four digits; that is what makes f32
   inaccurate here. An exact rewrite avoids it:
   - Write the corner's lab position as `c + d`: `c` is where `s1` meets the detector
     (computed once per box in f64), and `d = Δx·fast + Δy·slow` is the corner's offset
     in mm, built from small offsets directly.
   - `e1` and `e2` are perpendicular to `s1`, which is parallel to `c`. So
     `e1·ds = L·(e1·c + e1·d)/|c + d|`, where `e1·c` is zero up to rounding and kept as an
     f64 per-box constant, `e1·d` keeps full relative precision, and `|c + d|` is
     well-conditioned. The same holds for `e2`, and for the mask's distance test.
   - The parallax correction needs the difference of two unit rays. Rewrite it the same
     way, with `|c + d| − |c| = (2c·d + d·d)/(|c + d| + |c|)`.

   Outcome: the transform's corners now use this in f32 (2b), and the mask's corner test
   uses it in f64. The f64 mask gives byte-identical output on 9S04, 8BXT and 9XYK, so
   no pixel changed class there, and it is cheaper than the direct form: CPU fell 10.5%
   on 8BXT, 3.8% on 9S04 and 2.6% on 9XYK. What remains of change 5 to investigate is the
   mask in f32 with SIMD and the cheap pre-test for far corners; pixels near the
   boundary can flip class there, which the investigation must measure.
6. **Fused multiply-add in the references.** Kernels and staged references may use FMA
   where the reference fixes its placement, so NEON and AVX2 still agree bit for bit. A
   few percent, spread across kernels.

Together 1–4 and 6 were estimated at 20–25% of CPU on 9S04; measured results are in the
[parity record](quicken-integrate-rotation-parity.md). A later GPU backend (M8)
benefits too: f32 references with FMA are much easier for a GPU to match exactly.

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
- **Refined input.** Use `dials.refine` as the reference and accept the same
  experiment and reflection formats from `quicken refine`.
- **Input shoeboxes required** (§3). Reconstruction from images is deferred beyond
  this plan. Test missing input explicitly.
- **Single-pass first** (§6). Verify locality in packet 1b and build A from packet 5.
  B and C are alternative schedules for the same streaming implementation.
  Superseded 2026-12-18 by the mixed schedule (§6.3): A and B are its two
  ends, switched per box at run time within one memory ledger.
- **Fused decode** (§6.2), for Eiger NXmx; other formats keep the staged
  decode-then-copy path.

- **Prediction dispatch** (packets 1–3). Follow DIALS'
  `algorithms/spot_prediction/reflection_predictor.py`.
  - Use varying prediction when the crystal or beam has one scan point per image
    boundary and static prediction is not forced. With only the crystal varying,
    call the equivalent of `for_ub` on its scan-point matrices.
  - Otherwise DIALS predicts statically (including a varying goniometer alone), with
    `ScanStaticReflectionPredictor.for_ub` through 50 images and
    `for_ub_old_index_generator` above 50. quicken does not port these (decided
    2026-12-19): it runs the varying predictor with the static `A`, `s0` and `S`
    repeated at every image boundary, ignoring goniometer scan points as DIALS
    does here. The varying predictor interpolates the reciprocal-lattice vector
    linearly across an image (a chord), where DIALS' static predictor solves the
    rotation exactly, so `xyzcal` differs slightly. Index generation covers every
    crossing in each image, whichever generator DIALS uses. Static input is
    uncommon (`dials.refine`'s default `scan_varying=Auto` ends scan-varying on
    scans) but can be any length. Judge static fixtures of 50 and 51 images and a
    full static sweep by the §4 reflection-set bar, listing hkl differences, rather
    than requiring DIALS' exact hkl set above 50 images.
  - **No DIALS backend** (decided 2026-12-19). `quicken integrate` never executes
    DIALS or Python; every sweep, static or varying, is integrated natively.
  - For varying prediction with beam or goniometer scan points, the beam (`s0`) and the goniometer setting rotation (`S`) then vary alongside `A`,
    through `for_varying_models(A, s0, S)`, and models without scan points are repeated
    as static.
  - The predictor has no path for a varying detector, so neither does quicken.
  - Everything after prediction (bounding boxes, masks, the profile frame, σ_b and σ_m,
    corrections) uses the static beam and goniometer. quicken does the same.
- **36GK is out of scope** (decided 2026-12-19). Its Eiger master file is not
  NXmx (DIALS reads it with `FormatHDF5EigerNearlyNexus`), and quicken
  reads NXmx only. Packets 8 and 10 use 1VQR as the multi-sweep dataset.
- **Lane-summed background fit stays** (decided 2026-12-19). Its 8-lane
  sums can flip DIALS' convergence on near-empty backgrounds (2 of 120,983
  boxes on the 9XYK fixture, both dropped by DIALS too;
  [record](quicken-integrate-rotation-parity.md#summary-tables)). The
  speed is worth it. Watch flag differences in the full-sweep comparisons;
  if this causes any, refit only the failed box in DIALS' order.
- **Relaxed agreement with DIALS** (decided 2026-12-19, §6.4). Changes 1–4 and 6 are
  adopted (4 was then dropped after its trial: slower and less accurate than assumed); the §4 tolerances stay the bar, and near-bit agreement with DIALS `nproc=1` is
  given up. Change 5 (an f32/SIMD foreground mask and a far-corner pre-test) is a
  recorded option, to be investigated separately because it can change pixel classes;
  its cancellation-free corner test is done (2026-12-20) and changed no pixel.
- **Strip speed is deferred** (decided 2026-12-18). Strip mode meets the
  2 GB target on full 9XYK but runs about 8× slower than two passes
  ([measurements](quicken-integrate-rotation-parity.md#row-strips-on-full-9xyk)).
  Calibrating the outside-schedule reserve, profiling the fixed per-pass
  cost and any detector-module alignment wait until the end of the plan.

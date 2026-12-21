# Rotation integration verification

## Guard for stills

Run from the workspace in a DIALS environment. Point ALBION_REF at the original
Albion imported.expt and strong.refl pair.

```sh
source ../dist/dials
export DIALS_DATA=$PWD/target/rotation/data
export ALBION_REF=$HOME/data/quicken_ref/albion_ssx
dials.data get cunir_serial_processed cunir_serial
cargo test --release -p quicken --test stills_guard -- --ignored
```

The test runs index and integrate on the first 350 Albion images and all five
CuNiR images. It checks the experiment bytes with paths, random UUIDs and
history timestamps and build versions normalized, verifies unique identifiers
against the reflection table and hashes decoded HDF5 datasets. A deliberate
change to the first summed intensity must change the digest. Both the original
binary and the rotation build passed on aarch64. The guard covers 51 Albion
crystals in two batches and five CuNiR crystals.

## DIALS fixtures

The following commands use hdrbench's local data layout. Run in an activated
DIALS environment with h5py and hdf5plugin. Full baselines use
`bash tools/rotation/baseline.sh` and write to target/rotation under each
dataset name. The small fixture uses a separate directory.

```sh
root=$PWD
mkdir -p target/rotation/fixture
cd target/rotation/fixture
dials.import "$HOME"/9XYK/data/*master.h5 image_range=1,50
dials.find_spots imported.expt nproc=8
dials.index imported.expt strong.refl
dials.refine indexed.expt indexed.refl
python "$root/tools/rotation/capture.py"
python "$root/tools/rotation/replay.py" assignments.tsv
cd "$root"
ROTATION_FIXTURE=$PWD/target/rotation/fixture cargo test -p quicken --bin quicken prediction_fixture -- --ignored --nocapture
```

The capture script instruments the single-sweep DIALS 3D integrator at
nproc=1. Its predictions.refl contains the initialized table. The script
retains sampled post-fit shoeboxes, unfiltered rows, grid profiles and the
candidate profile assignments. Off-panel or padded out-of-scan centres have
profile -1. Each assignments.tsv row holds the six box bounds, nearest
profile, then all candidate contributions for reference spots.

The 50-image capture had 120,983 predictions and 111,895 integrated rows.
Replaying candidate contributions, including rejected ones, gave at most
110,883 simultaneous boxes and a longest lifetime of 50 images. Padded
storage at 13 bytes per pixel gave 21,087,129,856 bytes for a single pass
and 11,538,924,592 for two passes. These are box estimates only. Replay
assumes a profile can be finalized after its last direct contributor.
Sparse profile dependencies and the full-sweep memory target remain open.

To exercise all three varying models, run the following in the full 8BXT
baseline directory.

```sh
mkdir -p varying
cd varying
dials.refine ../indexed.expt ../indexed.refl beam.force_static=False goniometer.fix=None goniometer.force_static=False
python - <<'PY'
from dials.array_family import flex
from dxtbx.model.experiment_list import ExperimentListFactory
e = ExperimentListFactory.from_json_file("refined.expt", check_format=False)
flex.reflection_table.from_predictions_multi(e, margin=1, padding=1.).as_file("predictions.refl")
PY
```

Run the prediction test again with ROTATION_FIXTURE pointing to the
varying directory. Each of the crystal, beam and goniometer had 721
boundary values.

## Native prediction and profile estimates

On the 50-image 9XYK fixture the image-by-image integer rod search matched
120,983 predictions, with a maximum xyzcal.px difference below 1e-11.
On 8BXT with varying beam and setting rotation it matched 2,850,209,
with a maximum difference below 2e-11. Both tests key by frame, Miller
index and entering flag. The direct simplex calculation gave 0.028966709°
and 0.533191153° for the two 9XYK fixture widths.

For a full sweep, running with a deliberately low ceiling exercises the
predictor and model prepass without proceeding to image integration.

```sh
cargo build -p quicken
root=$PWD
for id in 8BXT 9XYK; do
    (cd target/rotation/$id && QUICKEN_MEMORY_LIMIT=6GiB "$root"/target/debug/quicken integrate refined.expt refined.refl nproc=8)
done
```

| Full sweep | Predictions | σ_b (°) | σ_m (°) | Estimated peak (bytes) |
|---|---:|---:|---:|---:|
| 8BXT | 2,850,276 | 0.017075863 | 0.049362976 | 7,966,166,019 |
| 9XYK | 3,545,191 | 0.029799803 | 0.402939523 | 19,759,213,225 |

DIALS on full 8BXT produced 2,585,086 integrated rows in 21m23s at
nproc=1 and 2,587,141 in 2m01s at nproc=24. These are reference runs
on a shared host. No speedup or process-group PSS claim follows from them.

## End-to-end checks

From the workspace with DIALS active, after creating the 50-image fixture
and building quicken, run

```sh
root=$PWD
cd target/rotation/fixture
mkdir -p candidate
cd candidate
QUICKEN_MEMORY_LIMIT=16GiB "$root"/target/debug/quicken integrate ../refined.expt ../refined.refl nproc=4
python "$root"/tools/rotation/compare.py .. . --degrees 0.001
dials.symmetry integrated.expt integrated.refl nproc=4
dials.scale symmetrized.expt symmetrized.refl d_min=auto
dials.merge scaled.expt scaled.refl
```

The angular window of 0.001° is at most 0.005 of a frame here. The
comparison uses unwrapped angles and assigns the closest available pair
first. This is a fixture check. The full acceptance study with frozen
downstream tolerances, resolution bins and multi-sweep benchmarks is open.

On 9XYK all 111,895 integrated rows matched with equal flags. Twenty
rows per side had multiple candidates within the window. All 110,470
summation and 93,510 profile successes agreed within one DIALS σ. The
median absolute residuals were zero and 5.23e-11 σ. Decoded columns were
bit-identical at nproc=1 and 4. DIALS symmetry selected P 1 2 1 and
scaling and merging wrote merged.mtz.

For the 9S04 check import the first 50 images of PYCR1-H9_1_master.h5,
index with joint_indexing=False and run dials.integrate nproc=1 for
the reference. All 140,960 rows matched without ambiguity or flag
differences. All 139,248 sum and 117,692 profile successes agreed within
one σ. The median absolute residuals were zero and 6.63e-7 σ.

A mixed test used two slices of the refined 9XYK fixture, images 1–10
and 31–40, with static crystal on the second. The output contained
36,903 and 36,749 rows, both identifiers, imageset ids equal to experiment
ids and strictly increasing global partial ids. A 5 GiB limit rejected the
second sweep's estimate before either sweep's integration pass. At 16 GiB
both completed. Run `cargo test -p quicken --test rotation_integration`
for the missing-shoebox, scheduler and explicit ceiling checks.

On the first 50 images of 8BXT (a2_2.nxs, joint_indexing=False) all
192,539 integrated rows matched with equal flags. Eighteen per side had
multiple candidates within the window. All 189,937 summation and 178,488
profile successes agreed within one σ. The median absolute residuals
were zero and 1.93e-12 σ.

## Rotation box geometry

Run the geometry comparison after the single-sweep checkpoint capture.

```sh
ROTATION_FIXTURE=$PWD/target/rotation/fixture cargo test -p quicken --bin quicken box_fixture -- --ignored --nocapture
```

The first 50 images of 9XYK matched all 120,983 bounding boxes in
unfiltered.refl. Absolute errors stayed below 1e-12 for zeta and 1e-10
for partiality. The foreground and background bits matched on all
1,596,925 pixels in sample-*.refl. This check isolates the geometry by
using DIALS' captured rays and widths. It excludes validity, overload
and background-used flags.

The native preflight gave the same 12,393,672,074-byte estimate as the
DIALS box replay for the 50-image fixture. With a 2 GiB ceiling it
rejected the sweep before executing Python. The mixed two-sweep
fixture completed with 16 GiB. Run the bounded replay unit test with
`cargo test -p quicken --bin quicken preflight_handles`.

## Staged rotation pixels

Run the pixel check after capturing the 50-image fixture.

```sh
ROTATION_FIXTURE=$PWD/target/rotation/9xyk cargo test --offline -p quicken \
  --bin quicken pixel_fixture -- --ignored --nocapture
```

All 144 sampled boxes matched DIALS on all four pixel counts and on
1,596,925 detector values and mask codes including validity and GLM use.
For the 132 DIALS summation successes, the sums passed 0.01 sigma and
centroid positions were identical. Centroid variances passed 1e-5
absolute error. Background means, background sums and both sum
variances passed 1e-4 relative error. This tests native extraction
with captured rays and boxes. Production fitting still uses DIALS.

## Streamed rotation summation

Run the whole-sweep check after capturing the 50-image fixture.

```sh
ROTATION_FIXTURE=$PWD/target/rotation/9xyk cargo test --offline --release \
  -p quicken --bin quicken stream_fixture -- --ignored --nocapture
```

The test predicts all 120,983 rays natively, spools them and streams the
detector images once through the budgeted window. It uses DIALS' profile
widths, so box geometry is independent of width estimation. Every one of
DIALS' 111,895 integrated rows matched a native box on hkl, entering and
bounding box. All four pixel counts and the summation flag agreed on
every row. For all 110,470 summation successes, the sums were within
0.01 sigma, background means within 1e-4 relative and centroids
identical. Partiality differed by at most 5.2e-14.

Ten keys occur twice. A reflection predicted on both sides of a frame
boundary in the padding before or after the scan clamps to the same
edge box, as in DIALS. The test pairs these by nearest partiality.

On 72 cores the pass took 3.2 s (6.2 s on 8 threads), and the open
planes peaked at 4,438,047,920 bytes (5 bytes per padded voxel). The
GLM background fit dominates. Measuring completed boxes in byte-capped
batches, largest first, and decoding the next frame while the current
one is measured brought the 72-core time down from 28.6 s with serial
measurement. DIALS took 85.1 s for the whole integration at nproc=1.
The pass is not yet called by `quicken integrate`, which still uses the
DIALS backend for fitting.

### Full 9XYK sweep

```sh
ROTATION_FIXTURE=$PWD/target/rotation/9XYK/24 cargo test --offline --release \
  -p quicken --bin quicken stream_fixture -- --ignored --nocapture
```

The comparison uses DIALS' nproc=24 run. Its integration pass split
77,838 reflections that crossed job boundaries into z pieces. The test
counts a DIALS row whose box has native xy bounds and lies inside the
native z range as a block-split piece. Any other row without a native
box fails the test. Against the nproc=1 run (below) there are none.

Both predicted 3,545,191 reflections. Of DIALS' 3,339,373 integrated
rows, 93,618 were block-split pieces and none was unmatched. All other
rows matched pixel counts and summation flags. For all 3,195,567
summation successes, the sums were within 0.01 sigma, background means
within 1e-4 relative and centroids identical. Partiality differed by at
most 1.9e-12.

The open planes peaked at 4,810,629,680 bytes, 8% above the 50-image
wedge, so the window does not grow with sweep length. The test process
peaked at 9.0 GB resident, including its comparison tables. The pass
took 102.8 s on 72 cores. DIALS' complete nproc=24 integration, with
profile fitting, took 205 s wall time.

## Reference profiles

`stream_fixture` also models reference profiles natively (packet 7a). It
matches references to predictions as `quicken integrate` does, applies
DIALS' `check1` to each streamed reference measurement (partiality above
0.99, summation success, box inside the image, no invalid foreground)
and transforms the spot into the 11³ Kabsch grid with parallax-corrected
pixel corners. When the fixture has profiles.npz it compares each grid
profile with DIALS'.

On the 50-image 9XYK fixture, 840 of the 1,458 matched references were
modelled. All 18 profiles (3 × 3 × 2 scan steps; the scan is a hair over
5°) had DIALS' exact reflection counts. The worst correlation was
0.9999999999999993 and the largest point difference 2.6e-15. On the full
sweep, 42,445 of 43,226 references created all 648 profiles. DIALS'
nproc=24 run did not capture profiles, so there is no comparison there.
Modelling still runs serially as boxes close, adding about 10 s to the
full-sweep pass.

## Profile fitting

`stream_fixture` fits profiles natively (packet 7b) in a second
streamed pass (mode B), after the first pass has measured every box and
modelled the references. Every reflection without `dont_integrate`
(including |zeta| < 0.05) is fitted in reciprocal space against its
nearest finalised profile, with DIALS' grid mask and Poisson fitter. Any
condition on which DIALS throws leaves the reflection unfitted.

On the 50-image 9XYK fixture, 93,510 reflections were fitted. The
`integrated_prf` flag agreed on every DIALS row, and for every fit the
intensity residual was at most 1.7e-11 sigma (median 6.2e-14). Variances
and correlations agreed to 5e-13.

### Full sweep against nproc=1

```sh
ROTATION_FIXTURE=$PWD/target/rotation/9XYK/1 cargo test --offline --release \
  -p quicken --bin quicken stream_fixture -- --ignored --nocapture
```

DIALS at nproc=1 integrated 3,286,824 rows. Every row matched a native
box with no block-split pieces. All 3,236,019 summation successes and
the pixel counts, flags and centroids agreed as on the fixture. All
3,268,925 profile fits agreed: no `integrated_prf` flag differed, the
largest intensity residual was 3.4e-10 sigma and variances and
correlations agreed to 1.5e-11.

Against nproc=24, whose modelling pass splits 603 references at job
boundaries so they fail the partiality cut, the median residual was
5.6e-4 sigma with 16 of 3,227,859 fits beyond 1 sigma.

On 72 cores the measuring and modelling pass took 68 s and the fitting
pass 64 s. DIALS took 49 min 37 s wall time at nproc=1 (7.16 GB peak
RSS) and 205 s at nproc=24. Both native passes decode every image;
the single-pass schedule (mode A) needs the profile readiness rule of
packet 1b.

## Native command output

`quicken integrate` integrates sweeps natively (packet 8) and runs
without a DIALS installation. This section checks scan-varying sweeps;
static ones are under [Static sweeps](#static-sweeps). Reproduce in an empty directory,
then compare in a DIALS environment with h5py. `columns.py` is a
throwaway check that matches rows on hkl, entering and bounding box and
prints the worst difference per column. `compare.py` covers rows,
flags, both intensities, lp, qe, partiality and zeta.

```sh
QUICKEN_MEMORY_LIMIT=64GiB quicken integrate $FIXTURE/refined.expt $FIXTURE/refined.refl
python tools/rotation/compare.py $FIXTURE . --degrees 0.5
```

The output has DIALS' 32 columns. On the 50-image 9XYK fixture both
tables have 111,895 rows. Every row matched with identical flags, pixel
counts, bounding boxes, sums, background values and pixel centroids.
Profile intensities agreed to 5.7e-6 absolute (5.2e-11 sigma median),
and lp, qe, d, s1, zeta and partiality to 1e-13. The run took 3.2 s wall
time with a 4.4 GB peak RSS. dials.symmetry, dials.scale and dials.merge
completed on the output.

On the full 1800-image sweep against DIALS at nproc=1, both tables have
3,286,824 rows and every column agreed in the same way, with profile
intensities within 7.5e-8 absolute. This run used the natively
estimated profile widths. It took 1 min 24 s wall time with a 7.1 GB
peak RSS on 72 cores: 19 s for the reference pass and 62 s for the
integration pass. The reference pass decodes every frame but measures
few boxes, so each frame's decode is split across the pool. Decoding
on one thread had made that pass 33 s, with identical output. DIALS took 49 min 37 s at
nproc=1 (7.2 GB) and 3 min 25 s at nproc=24.

## Single-pass readiness replay (packet 1b, preliminary)

`tools/rotation/replay_mode_a.py` replays mode A's profile readiness
from DIALS' full-sweep output without decoding images. A profile is
final once every reference whose `nearest_n` includes it has closed; a
reflection waits from closing until its nearest profile is final.

```sh
python tools/rotation/replay_mode_a.py target/rotation/9XYK/1
```

On 9XYK (360°, 72 steps of 25 frames, 648 profiles, 43,093
references), profiles became final a median of 76 frames (max 110)
after their own step ended. The `nearest_n` neighbour in the next step
accounts for 25 frames. The rest comes from each profile's longest
candidate reference: reference boxes have a median length of 16 frames
but reach 181. Reflections waited a median of 79 frames, and up to
213,060 waited at once. Holding their shoeboxes (mean 10,671 voxels at
9 bytes) would peak at 20 GB, beside 2.35 GB of open boxes, against
mode B's measured 4.8 GB of planes and 7.1 GB RSS. Holding the
transformed f64 grids instead (21 KB each: data and background, the
mask being recomputable) would need about 4.5 GB. The replay omits
unintegrated rays and approximates the sampler, so treat these as
estimates.

## Mixed schedule

The schedule of plan §6.3 was run on the 50-image fixture at limits from
7 to 20 GiB and with each policy, and on the full 9XYK sweep as below.
Every output was bit-identical, column by column, to the committed
two-pass output, which matches DIALS as recorded above. Compare with a
throwaway h5py script that checks every column with `np.array_equal`.

```sh
QUICKEN_ROTATION_SCHEDULE=auto QUICKEN_MEMORY_LIMIT=14GiB quicken integrate refined.expt refined.refl
```

On the full sweep (72 cores) the preflight put 5.15 GB outside the
schedule and gave a two-pass minimum of 9.97 GB and a single-pass upper
bound of 31.49 GB.

| Policy, limit | Passes | Deferred, evicted | Wall | Peak RSS | Ledger peak |
|---|---|---|---|---|---|
| `two` (default), 64 GiB | 17.8 s + 61.2 s | 3,501,965, 0 | 85 s | 7.1 GB | 4.8 GB |
| `auto`, 64 GiB (single) | 77.6 s | 0, 0 | 85 s | 29.5 GB | 24.9 GB |
| `auto`, 14 GiB (mixed) | 56.8 s + 42.8 s | 1,815,333, 2,101 | 107 s | 13.0 GB | 9.9 GB |

The single pass's actual peak, 24.9 GB in the ledger plus 5.15 GB
outside, stayed under its 31.49 GB bound. Its pass measures and fits
every box, as two-pass's integration pass does, but takes 78 s against
62 s, so it saves only the 18 s reference pass less that difference.
The mixed run decodes every frame twice, because deferred boxes are
spread over the whole sweep, and pays the single pass's extra cost on
the boxes it measures first, so it is slower than either end.

### Profiling the single pass on 9XYK

On the same 72 workers at 64 GiB, before changing the code, `perf record`
and `/usr/bin/time -v` gave 19.4 + 63.1 s for `two` and 78.7 s for
`single`. Neither had major faults. Minor faults rose from 533,231 to
868,729, but system CPU time was similar (110 and 109 s). A cycles sample
during single pass attributed 2.26% to glibc `_int_malloc`, compared with
0.77% over the full two-pass run. These are shares across all workers.
Preloading jemalloc on the unchanged single-pass executable brought the
pass to 69.9 s despite 2,277,585 minor faults.

Temporary wall timers in `stream_sweep` gave the following breakdown
in separate runs. The push and frame completion columns overlap the next
frame's open and decode. Emission is included in push.

| Pass | Total | Serial admission and box creation | Window push | Of which emit | Frame completion (ready fits) |
|---|---:|---:|---:|---:|---:|
| Reference | 20.7 s | 0.52 s | 12.78 s | 3.72 s | 0.42 s |
| Integration | 63.2 s | 18.68 s | 41.90 s | 0.49 s | <0.01 s |
| Single | 79.9 s | 26.86 s | 41.31 s | 3.24 s | 9.61 s |

Serial opening alone accounted for 8.18 s of the 16.7 s difference.
The integration pass fits within push. Single pass queues reflections
and fits separately, with 623 frame completions taking at least 1 ms
and the longest taking 327 ms. The 9.61 s includes fitting work shared
by both schedules, so it cannot all be counted as overhead.

Keeping admission and charging serial and allocating volumes on the
first parallel push gave 56.1 s for single and 16.1 + 42.3 s for two.
Peak RSS reached 33.0 and 10.35 GB respectively. Compacting rows with
`Vec::truncate` had retained the padded capacity throughout the wait,
although the ledger charged only the packed length.

Packed rows reduced the single pass to 54.4 s at 28.2 GB RSS and two
passes to 15.7 + 41.4 s at 8.19 GB. Transforming during measurement
whenever the two grids fit in the pixel budget then gave 48.7 s at
12.58 GB versus 19.7 + 40.7 s at 8.21 GB. Peak waiting storage fell
from 20.42 to 4.66 GB. This changes both allocator traffic and cache
locality, so the timing does not isolate a cache penalty.

With preflight and admission using the smaller representation, the
two-pass minimum is 8.54 GB and the single-pass bound is 13.45 GB.
Final full-sweep runs used the release build, 72 workers, the same
`refined.expt` and `refined.refl`, and no profiler or allocator override.
These are individual runs. In particular, reference pass times varied.

| Policy, limit | Passes | Deferred, evicted | Wall | Peak RSS | Ledger peak |
|---|---|---|---|---|---|
| `two`, 64 GiB | 21.1 + 40.6 s | 3,501,965, 0 | 67.39 s | 8.29 GB | 3.37 GB |
| `single`, 64 GiB | 48.2 s | 0, 0 | 53.87 s | 12.63 GB | 7.96 GB |
| `auto`, 10 GiB | 41.9 + 28.7 s | 501,177, 0 | 76.55 s | 11.05 GB | 5.24 GB |

Single pass saved 20% wall time against the updated two-pass path.
Its pass still took 7.6 s longer than integration alone. At 10 GiB
the mixed run stayed within the 5.59 GB ledger but RSS reached 10.29 GiB,
above the requested limit. The ledger tracks charged storage and does
not cap process RSS. Allow headroom for allocator and other overhead.

Against the original `two` run, every variant above, including each
intermediate optimisation, matched all 32 HDF5 datasets (names, shapes,
dtypes and decoded bytes, comparing variable-length values by content).
The final outputs had 3,286,824 rows. Experiment JSON matched after
excluding the integration history line containing the build and time.

### Scheduling and SIMD on 9XYK

A second `perf record -F 99` comparison on the packed, early-transform
build gave 48.2 s for single and 18.4 + 40.6 s for two. Shares of sampled
cycles over the full command were similar for the numerical kernels.

| Function | Single | Two |
|---|---:|---:|
| GLM background | 27.22% | 26.32% |
| Forward transform | 22.48% | 21.43% |
| Panel pixel conversion | 7.89% | 8.19% |
| FitGrid::fit | 2.27% | 2.35% |
| glibc _int_malloc | 2.83% | 0.92% |

Both schedules use the same packed pixels, forward transform and fit
arithmetic. Try SIMD on independent pixel operations and transform cells
first. For the Poisson iteration, vectorise residuals while retaining the
scalar accumulation order for parity. The geometric clipping part of
the transform is irregular. Single pass offers batches sharing a
reference profile, while two-pass integration can fit immediately with
the grid still hot. Fit time is a small fraction of sampled cycles.
These are scalar profiles, not measurements of SIMD speedups.

Temporary timers measured 2.21 s opening, 43.17 s pushing (including
2.88 s emitting) and 1.37 s fitting ready batches in single pass.
Integration alone took 1.73 s opening and 36.85 s pushing (0.39 s
emitting, fits included). Preloading jemalloc gave 39.1 s versus
20.9 + 31.5 s. Both benefited, so we retained the system allocator.

With direct placement into ordered measurement slots, moving the
predicted mask into the window and extracting only completed boxes,
the single pass took 40.8 s versus 20.5 + 35.6 s. End-to-end times
were 48.45 and 62.49 s. Each run matched the two-pass reference.

At 10 GiB the old admission rule still peaked at 10.29 GiB RSS.
Preflight now reserves a quarter of peak plane bytes (0.85 GB here)
for allocator overhead. The thresholds are 9.39 GB for two passes
and 14.30 GB for single. Deferring by opening frame and wait alone
decoded 1,736 frames again at 10 GiB and 876 at 12 GiB. The final
planner first tries to admit all candidates touching each frame.

Final release runs on the full sweep (72 workers, system allocator)
used `/usr/bin/time -v`. Default means `QUICKEN_ROTATION_SCHEDULE` unset.
Times are individual observations. The two-pass ledger never came
close to its limit, including at 10 GiB.

| Policy, limit | Passes | Second-pass frames | Wall | Peak RSS |
|---|---|---:|---:|---:|
| Default, 64 GiB | 40.4 s | 0 | 46.16 s | 11.56 GiB |
| Default, 10 GiB | 18.9 + 36.0 s | 1,800 | 61.20 s | 7.79 GiB |
| `auto`, 12 GiB | 40.4 + 6.3 s | 489 | 53.17 s | 11.13 GiB |
| `auto`, 10 GiB | 38.8 + 21.0 s | 1,413 | 66.43 s | 9.32 GiB |

Mixed scheduling deferred 278,373 boxes at 12 GiB and 1,647,719 at
10 GiB with zero evictions. At 10 GiB, skipping more frames meant
deferring more boxes, and two passes were faster. The default chooses
single when the bound fits and two otherwise. Explicit `auto` retains
the mixed option. At 8 GiB preflight rejected the sweep before decoding
and reported a minimum of 9,387,972,713 bytes. The allocator allowance
is empirical and does not bound process RSS on other workloads.

Forcing `single` at 10 GiB exercised eviction. It evicted 1,757,945
boxes, decoded 1,763 frames again and took 75.46 s at 9.80 GiB peak
RSS. Every completed variant above matched the original two-pass
reference on all 32 decoded datasets. Experiment JSON matched apart
from the timestamp and build history line.

### Forward transform and sparse block decoding

On AArch64 the optimised rotation GLM and forward scatter emitted NEON
instructions. The forward grid accumulates along contiguous e3 columns
and returns to plane order before fitting. On the 50-frame 9XYK fixture
the scalar transform with staged decode and the new two-pass path agreed
byte for byte on all 32 decoded reflection datasets.

For the three 50-frame fixtures, use `QUICKEN_ROTATION_SCHEDULE=two`,
`QUICKEN_MEMORY_LIMIT=16GiB` and `quicken integrate -v refined.expt
refined.refl nproc=8`. The debug log gives block counts for each sparse
frame. The second pass used staged decoding on all three fixtures.

| Fixture | Reference frames using sparse decode | Blocks decoded on sparse frames | Reflections written |
| --- | ---: | ---: | ---: |
| 8BXT | 50 | 121,673 / 441,750 | 192,539 |
| 9XYK | 50 | 42,416 / 124,200 | 111,895 |
| 9S04 | 0 | staged | 140,960 |

An initial row-count cutoff alone skipped only 0.32% of blocks on
48 second-pass frames of 8BXT. Adding a cutoff of four shoebox rows
per block also excluded 41 reference frames of 9XYK. Eight retained
all 50 while keeping the dense 8BXT pass staged. All 32 datasets on
each fixture matched across these cutoff changes. The initial runs
matched the saved DIALS baselines with zero unmatched rows and zero
flag differences using `tools/rotation/compare.py --degrees 0.5`.
These are parity checks with the integration crate optimised in a
development build. Release throughput and peak PSS still need measuring.

### Row strips on full 9XYK

Release build, 72 requested workers (49 after the prediction reserve),
`memory_limit=2GB`, the full 1,800-frame `refined.expt` and
`refined.refl`, PSS sampled every 0.5 s from `smaps_rollup`. Preflight
reserved 1.60 GB outside the schedule, leaving 0.39–0.43 GB of planes,
so the planner chose 8 or 9 strips between runs. Every run below
matched all 32 datasets of a `two` run from the commit before strips
(653739e) at 64 GiB, which took 46.3 s at 8.36 GB. The new build's `two`
run matched as well (45.3 s, 7.23 GB).

| Allocator handling | Peak PSS | Wall |
|---|---:|---:|
| glibc default, fresh frame buffers | 2.77 GB | 296 s |
| glibc default, reused frame buffers | 3.87, 4.03 GB | 373, 371 s |
| `MALLOC_MMAP_THRESHOLD_=262144` | 2.40 GB | 373 s |
| jemalloc preloaded | 2.45 GB | 360 s |
| `MALLOC_ARENA_MAX=8` | 1.66 GB | 390 s |
| `MALLOC_ARENA_MAX=2` | 0.94 GB | 554 s |
| `malloc_trim` every 32 decoded frames | 1.94, 2.10 GB | 382, 377 s |
| `malloc_trim` every 200 ms (adopted) | 1.18 GB | 381 s |

PSS rose through the strips and never fell between them. `mallinfo2` at
each trim showed 0.33–0.41 GB in use, matching the planned planes, against
2.0–3.2 GB of arena space, mostly free. A trim took 1–15 ms. Trimming per
frame count let pages fault back between calls. The first and second
rows differ by more than buffer reuse, since the strip count also changed,
so the reuse is kept for its own reason (fewer allocations per frame),
not as a measured saving.

Strips take about eight times as long as `two` because each strip
decodes the whole sweep. The 1.60 GB outside reserve includes a
provisional 1 GiB input overhead, while PSS before the first strip was
about 0.2 GB. Calibrating that reserve would allow fewer, larger strips.

### Input reserve calibration (2026-12-19)

RSS sampled every 50 ms through `nproc=24` runs (single pass, 64 GiB limit)
gives these peaks before integration starts:

| Dataset | Shoebox bytes in `refined.refl` | RSS at start | Peak while reading and predicting |
|---|---:|---:|---:|
| 1VQR | 18 MB | 0.19 GB | 0.19 GB |
| 8BXT | 28 MB | 0.21 GB | 0.22 GB |
| 9XYK | 33 MB | 0.12 GB | 0.14 GB |
| 9S04 | 575 MB | 0.18 GB | 1.18 GB |

On 9S04, RSS falls to 0.35 GB within 0.3 s of the first frame. The table is
dropped before integration begins. Preflight now reserves 256 MiB plus twice
the shoebox bytes for reading (1.42 GB on 9S04). It charges 256 MiB plus one
copy of the shoebox bytes to the schedule during integration (0.84 GB on
9S04, 0.30 GB on 9XYK). Before, it charged 1 GiB plus three copies to both
(2.80 GB and 1.17 GB). With a 2 GiB limit, output identical to the single pass:

| Dataset, threads | Strips | Wall | Peak RSS |
|---|---:|---:|---:|
| 9S04, 24 (cores 0–23) | 1 | 102.2 s | 1.27 GB |
| 9S04, 72 requested (43 workers fit) | 1 | 147.4 s | 1.27 GB |
| 9XYK, 24 (cores 0–23) | 3 | 102.4 s | 1.55 GB |
| 9XYK, 72 | 3 | 107.1 s | 1.82 GB |

Two later changes speed strips up. Both leave output identical. The
reference pass adds a frame's spots to the profiles together, in emission
order, as the single pass does. Block routing is widened only when there is
more than one strip, so a single strip decodes frames densely. On 24
cores, 9S04 now takes 64.8 s (reference pass 28.4 → 13.4 s, strip 63.7 →
41.0 s) and 9XYK 98.7 s, at the same peaks.

The reserve described here was replaced on 2026-12-21: see
[streamed reference shoeboxes](#streamed-reference-shoeboxes-2026-12-21).

9S04 used to need 2.81 GB to start, and 9XYK took 7 strips in 212 s.
Strips use 40–43 workers' worth of CPU on 72 threads, and much of it is
system time (394 s on 9S04): the strip pass does not scale past about 24
threads.


### Streamed reference shoeboxes (2026-12-21)

The reserve above still scaled with the input's shoebox pixels, and 6NKQ
(seven sweeps, 378,009 strong spots, 139 M shoebox pixels, 1.27 GB decoded)
needed 2.82 GB before any schedule. Only the profile-width estimate reads
those pixels, and only for the references it selects (on 6NKQ about 73% of
the pixels, 7–20 M per sweep). Since ef84df2 `quicken integrate` reads the
table without the `shoebox` column. `refl::ShoeboxReader` keeps each row's
bounding box and panel, and `References::estimate` asks it for the selected
rows in table order. It decodes them a window of about 2 M pixels at a time
(whole bitshuffle/LZ4 chunks, in parallel, keeping the last chunk for the
next window), and each window's spots are measured in parallel. Their results
are combined in selection order as before, so the sums are unchanged. The
preflight reserves 256 MiB, 498 bytes per input row and a 64 MiB window while
reading (0.52 GB on 6NKQ, 0.34 GB on 6DKM), and charges only the 256 MiB
during integration.

hdrbench on ws448 (Xeon W-2275, 14 cores, `taskset -c 0-13`, images
prewarmed), all 14 hdrmx rotation datasets but 36GK, with no limit and with
`memory_limit=2GB` (report `quicken-integrate-mem-20261221` on the
HDRMX-profile-dials `reports` branch). All 28 `integrated.refl` files are
identical, dataset by dataset, to the 4b357d4 runs of 2026-12-20, and so are
6NKQ's σ_b and σ_m.

| Dataset | No limit | 2 GB | Schedule at 2 GB | 2 GB at 4b357d4 |
|---|---|---|---|---|
| 5SP6 | 48.6 s, 5.67 GB | 56.6 s, 1.50 GB | strips (2) | 57.6 s, 1.38 GB |
| 9XYK | 85.6 s, 8.81 GB | 106.0 s, 1.49 GB | strips (4) | 108.3 s, 1.47 GB |
| 9HG3 | 206.3 s, 10.67 GB | 255.9 s, 1.59 GB | strips (5) | 255.0 s, 1.51 GB |
| 9S04 | 64.4 s, 4.50 GB | 84.8 s, 0.77 GB | strips (1) | 83.4 s, 1.19 GB |
| 3OUT | 71.2 s, 6.77 GB | 85.5 s, 0.73 GB | strips (1+1+1+1) | 86.8 s, 1.17 GB |
| 6NKQ | 641.2 s, 16.39 GB | 774.2 s, 1.84 GB | strips (4+4+5+6+9+5+6) | failed (needed 2.82 GB) |

Times are wall, memory the step's peak PSS. Summed over the 14, 2 GB takes
1.23× the unlimited time. At 2 GB the other eight datasets changed by at
most 0.6 s and 0.18 GB. The datasets with large input shoeboxes now peak
lower at 2 GB (9S04 and 3OUT above). Those where integration was tight peak slightly higher
(5SP6, 9HG3), because integration is no longer charged for the input.
Unlimited times are unchanged within noise except 6NKQ (547 → 641 s). Its
extra time is all in sweeps 3 and 4, whose frame loops waited on image reads
(copy and measure times unchanged, CPU 6,938 → 6,793 s). The changed code
runs before any frame is decoded, and the time outside the frame passes was
7–8 s in both runs.

The next 2 GB breakpoint is about 35 M predictions in one sweep, or 60 M over
many (plan, [current memory policy](quicken-integrate-rotation-plan.md#current-memory-policy)).
6NKQ shows what comes first: dense sweeps need many strips, each a further
pass over the images, and 6NKQ at 2 GB read 303 GB of images against 49 GB
unlimited.

### Lane-summed background fit (packet 9c)

The rotation background GLM now sums Huber scores into 8 fixed lanes
(`shoebox.rs`, staged reference `poisson_step_reference`). The forward
transform skips zero weights, which leaves the bits unchanged. Both changes
were checked against DIALS with `compare.py --degrees 0.5` on 2026-12-19:

| Fixture | Rows matched | Flag diffs | Sum | prf median abs | prf within 1σ |
|---|---:|---:|---|---:|---:|
| 9XYK 50 images | all, 0 unmatched | 0 | identical | 5.2e-11 | 1.0 |
| 8BXT 50 images | all, 0 unmatched | 0 | identical | 1.9e-12 | 1.0 |
| 9S04 50 images | all, 0 unmatched | 0 | identical | 6.6e-7 | 1.0 |

The lp, qe and zeta columns agree to 1.3e-15. 9S04's partiality
difference of 1.2e-3 predates this change; its earlier record is the
same to 13 digits. On full 9XYK (72 cores, single pass) the counts are
unchanged from the two-pass reference: 3,286,824 integrated, 3,236,019
summed, 3,268,925 profile-fitted. Wall time fell from 44.3 s to 40.1 s
(11.4 GB peak PSS). The first attempt hung because `poisson_cdf` summed
one term per count. A background fit that ran away to a huge mean then
stalled inside a single call. `poisson_cdf` now switches to the
incomplete gamma above 1024 terms.

## Static sweeps

Static sweeps use the varying predictor with their models repeated at
each image boundary (plan §8). Build the DIALS fixtures in an activated
DIALS environment with `bash tools/rotation/static.sh`. It refines 9XYK
images 1–50, 1–51 and all 1800 with `scan_varying=False` and integrates at
nproc=1 into target/rotation/static. Write DIALS' prediction table and
compare predictions per frame:

```sh
for n in 50 51 full; do
    d=target/rotation/static/$n
    python - "$d" <<'PY'
import sys
from dials.array_family import flex
from dxtbx.model.experiment_list import ExperimentListFactory
d = sys.argv[1]
el = ExperimentListFactory.from_json_file(d + "/refined.expt", check_format=False)
flex.reflection_table.from_predictions_multi(el, padding=1.0).as_file(d + "/predictions.refl")
PY
    ROTATION_FIXTURE=$PWD/$d cargo test --release -p quicken --bin quicken prediction_fixture -- --ignored --nocapture
done
```

DIALS uses `for_ub` (Reeke over the scan) for 50 images and
`for_ub_old_index_generator` for 51 and 1800. quicken's per-image
enumeration found every DIALS prediction on all three: 121,025, 122,537
and 3,533,193. The full sweep had 11 more, each within 2 px of a panel
edge (about 1e-4 mm from it), so none reached the output. The varying
predictor interpolates linearly across an image while DIALS solves the
rotation exactly. Where |ζ| ≥ 0.05, `xyzcal.px` agreed within 0.0039 px
on all three. Nearer the rotation axis φ is ill-conditioned: the largest
difference was 0.25 frames at ζ ≈ 1e-4, a reflection DIALS does not
integrate. The scan-varying 9XYK fixture still agreed within 1e-11 px.

Integration with `QUICKEN_MEMORY_LIMIT=64GiB`, compared with
`compare.py --degrees 0.001`:

| Fixture | Integrated, DIALS / quicken | Unmatched, DIALS / quicken | Flag diffs | Sum within 1σ | prf median abs | prf within 1σ |
|---|---:|---:|---:|---:|---:|---:|
| 50 images | 111,913 / 111,913 | 1 / 1 | 0 | all 110,495 | 1.6e-4 σ | 0.99999 |
| 51 images | 113,347 / 113,349 | 0 / 2 | 3 | all 111,874 | 1.8e-4 σ | 1.0 |
| 1800 images | 3,274,333 / 3,274,338 | 9 / 14 | 38 | 3,221,857 of 3,221,862 | 1.5e-4 σ | 0.9999997 |

On the full sweep 3,221,862 of DIALS' 3,221,865 summed rows and
3,256,527 of 3,256,536 fitted rows matched, a recovery of 99.9997 %.
quicken took 37 s on 72 cores at 11.7 GB peak RSS; DIALS took 51 min 51 s
at nproc=1 (7.3 GB).

σ_b and σ_m agreed with DIALS to the six digits it prints. lp, qe and ζ
agreed to 2.7e-6 and partiality to 1.1e-3. The unit test
`static_prediction_ignores_goniometer_scan_points` checks that a static
crystal and beam ignore goniometer scan points, as in DIALS.

## Summary tables

`quicken integrate` logs DIALS' four integration tables after each
sweep (`algorithms/integration/report.py`): the profile model, and the
statistics per image, per resolution bin and overall. Like DIALS, they
count every prediction, the dropped rows included. Dropped rows carry
DIALS' flags: near the spindle only `dont_integrate`, otherwise
`dont_integrate` where measurement refused the box, with the pixel and
failure flags. Resolution bins follow cctbx's equal-volume binning over
the predicted d* range (relative padding 1e-6). Compare every cell with
a throwaway parser of both logs.

On the 50-image 9XYK fixture, at nproc=4, all 18 profile rows, 50 image
rows and 20 resolution rows agreed with DIALS to the printed digits, as
did 18 of the 19 overall rows. Single-pass and strip schedules printed
the same tables and wrote bit-identical `integrated.refl`. The output
still matched DIALS as in [Native command output](#native-command-output).

The exception is "number failed in background modelling": 2,598
against DIALS' 2,596. Both extra rows are boxes DIALS also drops, so
the output is unaffected. DIALS' fit converged to a background mean
near 1e-33 on them. With the 8-lane sums of packet 9c, quicken's fit
reports failure. With DIALS' summation order it matches DIALS' 2,596.
The fit is ill-conditioned as the mean approaches zero, so reordering
the sums can tip a box over the convergence limit. A box like this
whose foreground was valid would be integrated by DIALS and dropped by
quicken.

## Two-sweep 1VQR

1VQR is two ADSC Q315 sweeps of 90 SMV images each (gain 2.4). Build
the reference in `target/rotation/1VQR`: import both templates, then
`dials.find_spots nproc=4`, `dials.index joint_indexing=False`,
`dials.refine`, and `dials.integrate nproc=1` in `1/`. The hdrbench
download unpacks a nested `allimgs.tbz` into `data/data/jcsg/...`,
duplicating every image; with both trees DIALS imports four sweeps, so
move the nested tree aside first.

```sh
cd target/rotation/1VQR/quicken
quicken integrate ../refined.expt ../refined.refl nproc=8
python tools/rotation/compare.py ../1 . --degrees 0.001
```

DIALS' default background algorithm is `Auto`. It picks `glm` only if
every panel is a PAD with a gain of exactly 1; otherwise it picks
`simple` (`constant3d` with no outlier rejection), whose
`background.mean` is the mean of the data over the pixels used and
which adds `background.mse` and `background.dispersion` as f32 values.
With GLM on this CCD, quicken's background means were 0.1–0.4 % high,
the stopping point of DIALS' 1e-3 tolerance on log μ. Since the change
quicken picks the same way and logs the choice.
DIALS writes `qe` only if the last experiment's first panel has μ > 0
(`compute_corrections` reads its loop variable after the loop). The
1VQR detector has μ = 0, so neither writes it.

After both fixes (2026-12-19), both writers gave 229,001 rows (153,757
and 75,244 per sweep), the same identifiers, 0 flag differences and 0
unmatched rows. Summed intensities and variances were identical, and
the 224,093 fitted intensities differed by a median of 7e-13σ.
`background.mean`, `.mse` and `.dispersion` were identical. lp and ζ
agreed to 6e-16 and partiality to 3e-11. quicken took 9.2 s on 8
threads at 484 MB peak RSS; DIALS took 2 min 31 s at nproc=1. A run
at `QUICKEN_MEMORY_LIMIT=1320MiB` used row strips and wrote 33
bit-identical datasets and the same tables. On the single-sweep
30-image CCD fixture (`target/rotation/1vqr-small`, captured with
`tools/rotation/capture.py`), the box, pixel and stream checks passed,
with fitted intensities within a median of 1.4e-13σ.

The image, resolution and overall tables agreed with DIALS in every
cell for both sweeps (220 image and resolution rows). The profile
table's `# reflections` did not: DIALS printed exactly twice quicken's
count for every profile of both sweeps. With nproc=1 and two imagesets,
DIALS' two jobs return the same modeller object, and
`integrator.py` accumulates it into itself. Validity depends only on
whether a profile received data, and profiles are normalised, so fits
are unchanged. quicken prints the true counts. A single-sweep run
matches DIALS' counts.

## Full 9S04 sweep

The reference is DIALS `dials.integrate nproc=1` on the refined
experiment from hdrbench's 9S04 baseline, in
`target/rotation/9S04/1`. DIALS took 52 min 60 s at 5.9 GB peak RSS.

The first run showed 72 profiles with one or two more reference spots
than DIALS counted. quicken modelled references that DIALS flags
`dont_integrate`: near the spindle (|ζ| < 0.05, 9 references here) or
refused by measurement. DIALS never sums those rows, so they fail its
`integrated_sum` test for modelling. Fitted intensities in the
affected frame ranges moved by up to 0.087σ. quicken now skips them
(2026-12-19).

After the fix, both gave 4,266,844 rows, with 0 flag differences, 0
unmatched rows and 12 ambiguous hkl pairs on each side, which matched
equally. All 4,204,369 summed intensities and variances were
identical. The 4,243,560 fitted intensities differed by a median of
8.6e-12σ and at most 2.3e-8σ. `background.mean` was identical, lp, qe
and ζ agreed to 1e-14 and partiality to 8e-11. Every cell of the
profile (657 rows), image (1,800), resolution and overall tables
matched DIALS, apart from two overall totals that DIALS prints in
`%g` form (`4.59958e+06`). quicken took 1 min 4 s on 72 cores at
6.6 GB peak RSS.

## Downstream checks (packet 8)

hdrbench ad-hoc test (2026-12-19), replacing integrate and running
through merge over each dataset's DIALS baseline (local build, nproc=24):

```sh
./bench test --name quicken-integrate --to merge \
  --replace 'integrate=<quicken> integrate refined.expt refined.refl nproc={nproc}' \
  --build local --build-setup 'source <dials>' --nproc 24 '' 1VQR 9S04 36GK
```

The empty first argument makes the test ad hoc; otherwise hdrbench reads
the first dataset as a test name. The baselines integrate at nproc=24,
where DIALS splits boxes at job boundaries into extra partial rows, so
the row counts differ by those pieces (1VQR 230,224 → 229,001; 9S04
4,281,814 → 4,266,844). The nproc=1 comparisons above are the parity
record; this check judges the downstream statistics.

| Dataset | integrate wall (24 threads) | merged IMEAN CC | cc½ | cc½ outer | completeness / I/σ |
|---|---|---|---|---|---|
| 1VQR | 22.4 s → 6.3 s, 8.3 → 0.66 GB† | 0.999808 | 0.980 → 0.981 | 0.282 → 0.280 | 94.8 → 94.7 % |
| 9S04 | 463.5 s → 120.9 s, 22.2 → 7.0 GB | 0.999994 | — | 0.253 → 0.251 | I/σ 14.6 → 14.5 |

Memory is hdrbench's per-step figure (DIALS PSS summed over its
workers for 9S04; † the largest single process for 1VQR). hdrbench
rated every downstream step "minor". 36GK did not run: its
master file has an `NXentry` without `definition = NXmx` (DIALS reads
it with `FormatHDF5EigerNearlyNexus`), and quicken's ingest accepts
NXmx only.

## Acceptance against DIALS nproc=1

`tools/rotation/acceptance.sh` (2026-12-19) runs the checks behind the frozen
tolerances of plan §4. For each dataset it takes the latest complete hdrbench
baseline. It integrates the baseline's `refined.expt`/`refined.refl` with DIALS
at `nproc=1`; 1VQR is run twice. It then runs two hdrbench tests through merge:
`dials-integrate-nproc1`, which copies the `nproc=1` output in place of
`integrate`, and `quicken-integrate` (quicken built from b0229a3).

```sh
QUICKEN=<quicken> tools/rotation/acceptance.sh dials tests
```

Both DIALS `nproc=1` runs on 1VQR are byte-identical, so DIALS has no
run-to-run variation at a fixed job layout. Its only variation is the change
from 1 to 24 workers, which the `dials-integrate-nproc1` test records against
the `nproc=24` baseline.

Reflection-level checks of quicken against DIALS `nproc=1`
(`tools/rotation/compare.py`, window one image width). The binned checks
judged all 20 resolution bins and all 5 I/σ bins on every dataset:

| Dataset | Window | Unmatched | Ambiguous | Flag diffs | sum, prf matched | prf median, worst bin | lp, qe, ζ | partiality |
|---|---|---|---|---|---|---|---|---|
| 1VQR | 1.0° | 0, 0 | 0, 0 | 0 | 226,186, 224,093 (all) | 7.3e-13σ, 4.8e-12σ | ≤ 6e-16 | 2.5e-11 |
| 8BXT | 0.5° | 0, 0 | 80, 80 | 0 | 2,544,237, 2,570,897 (all) | 6.8e-12σ, 1.2e-11σ | ≤ 1.3e-15 | 7.2e-13 |
| 9XYK | 0.2° | 0, 0 | 180, 180 | 0 | 3,236,019, 3,268,925 (all) | 1.5e-12σ, 3.6e-12σ | ≤ 1.7e-15 | 1.9e-12 |
| 9S04 | 0.2° | 0, 0 | 32, 32 | 0 | 4,204,369, 4,243,560 (all) | 8.6e-12σ, 4.4e-11σ | ≤ 1.2e-14 | 7.7e-11 |

Summed intensities and `background.mean` are identical on every dataset
(9XYK `background.mean` within 7.5e-9 absolute). The variance ratio median is
1 to 5e-14. On 8BXT, hdrbench's own matcher reports 8 flag differences, all
`integrated_prf`. compare.py, which leaves ambiguous rows out, finds none.

Downstream, against DIALS `nproc=1`, through hdrbench's comparer
(`compare_dials.py` on the two test runs' work directories):

| Dataset | merged IMEAN CC | median, max \|ΔI\|/σ | unique |
|---|---|---|---|
| 1VQR | 1.000000 | 0, 5.6e-6 | 63,841 → 63,842 |
| 8BXT | 1.000000 | 0, 4.8e-7 | 103,443 → 103,453 |
| 9XYK | 1.000000 | 0, 7.5e-8 | 172,757 → 172,755 |
| 9S04 | 1.000000 | 3.3e-7, 3.5e-5 | 312,358 → 312,356 |

`dials.merge` statistics, as DIALS `nproc=24` (baseline) / `nproc=1` / quicken.
The space groups are identical in all three runs (I2/m, P6₁, P2₁, P2₁2₁2 as
`P 21 2 21`).

| Dataset | CC½ | CC½ outer | ⟨I/σ⟩ | completeness (outer) | Rpim (outer) | d_min | n_unique |
|---|---|---|---|---|---|---|---|
| 1VQR | 0.980 / 0.981 / 0.981 | 0.282 / 0.292 / 0.280 | 22.6 all | 94.8 / 94.7 / 94.7 (62.4 / 62.4 / 62.5) | 0.055 / 0.056 / 0.056 (0.873 / 0.877 / 0.870) | 2.16 all | 62,501 / 62,577 / 62,691 |
| 8BXT | 0.998 all | 0.286 / 0.287 / 0.279 | 7.4 all | 100 all | 0.072 / 0.071 / 0.072 (1.228 / 1.178 / 1.226) | 1.46 / 1.47 / 1.46 | 103,238 / 102,156 / 103,453 |
| 9XYK | 0.981 / 0.982 / 0.982 | 0.276 / 0.288 / 0.286 | 4.7 all | 100 all | 0.135 / 0.134 / 0.134 (0.940 / 0.912 / 0.919) | 1.92 all | 157,835 / 156,928 / 157,343 |
| 9S04 | 0.999 all | 0.253 / 0.250 / 0.251 | 14.6 / 14.5 / 14.5 | 98.9 all (87.9 / 87.7 / 87.8) | 0.020 all (1.464 / 1.474 / 1.475) | 1.42 all | 312,126 / 312,358 / 312,356 |

Every quicken difference from `nproc=1` is within the frozen tolerances. The
largest are CC½ outer on 1VQR (−0.012 of ±0.02) and 8BXT (−0.008). Both are
noise in the random half-dataset split: the merged intensities agree to
CC 1.000000, and DIALS' own 1 → 24 change on 1VQR (−0.010) and 9XYK
(−0.012) is as large. On 8BXT, `d_min=auto` cut quicken's data at 1.46 Å
against 1.47 Å for `nproc=1` (the `nproc=24` baseline also chose 1.46 Å). The
outer-shell Rpim and n_unique therefore describe different shells and are
not judged, as the tolerances specify.

DIALS' 1 → 24 change against the baseline, which sets the scale: merged
IMEAN CC 0.999808 (1VQR), 0.999987 (8BXT), 0.999127 (9XYK), 0.999994 (9S04),
with median |ΔI|/σ of 0.021, 0.010, 0.039 and 0.008. On 9XYK the split
partials also change 31 Miller indices in the matched set. The scaler's cutoff
moves from 1.85 to 1.86 Å, so scaled.mtz has 3,552 fewer unique reflections.

quicken integrate at 24 threads in these runs, as hdrbench measured it with
the b0229a3 build: 1VQR 5.8 s / 0.64 GB, 8BXT 46.4 s / 2.45 GB, 9XYK
104.3 s / 11.2 GB, 9S04 119.9 s / 7.03 GB. Later speed work is recorded in
`docs/validation.md`.

## Transform order and f32 waiting grids

Three changes after the acceptance runs (2026-12-19) move the profile-fit
bits away from DIALS' arithmetic.

1. The forward transform now has plan §6.1's shape. A per-pixel clipping
   table is projected onto each frame's e1/e2 plane, then spread over e3.
   DIALS scatters each pixel straight into the grid, so the sums now run in
   a different order. The staged reference spreads every e3 lane; the kernel
   skips zero lanes and gives the same bits. A test keeps DIALS' per-pixel
   order as an oracle: the grids agree to 10⁻¹³ of their largest value.
2. Pixels are clipped once per row of cells, with crossing points placed
   exactly on the cell lines and areas taken about a local vertex. DIALS
   clips every cell by four edges, with areas about the origin. Over 20,000
   random quads, the fractions agree with DIALS' `quad_to_grid` within
   10⁻¹⁰. DIALS' own areas lose about 10⁻¹² on small pixels far from the
   grid origin.
3. Reflections waiting for their profile keep their transformed grids as
   f32 (plan §6: store as f32, accumulate in f64), 10.6 KB instead of
   21.3 KB. Every fit reads the grid through the same narrowing, so the
   result does not depend on the wait or the schedule. On 9S04 this cut the
   peak of waiting bytes from 3.10 to 1.77 GB.

Against DIALS `nproc=1` with `compare.py` after these changes, sums,
flags and geometry columns are unchanged. prf moves as follows:

| Data | prf median \|ΔI\|/σ (before) | worst bin median | max |
|---|---|---|---|
| 9S04 full | 1.4e-8 (8.6e-12) | 1.8e-7 | — |
| 1VQR full | 7.1e-8 (7.3e-13) | 2.1e-7 | — |
| 9XYK fixture | 1.2e-8 (6.2e-14) | — | 1.2e-6 |
| 1VQR-small fixture | 8.3e-8 | — | 3.9e-6 |

All of these are within the frozen tolerances by five or more orders of
magnitude. Output is still byte-identical across thread counts (9S04 at 24
and 72 threads).

## Relaxed agreement: acceptance (2026-12-20)

Plan §6.4 changes 1, 2, 2a, 3 and 6 (histogram GLM background, f32 transform
accumulation and clipping, frame-innermost accumulation, one division per fit term,
fused multiply-adds), built from 438ea61. Change 4 was dropped after its trial and 2b
and 5 were not adopted (§6.4). The hdrbench `quicken-integrate` test was rerun
through merge on each dataset and compared with the existing
`dials-integrate-nproc1` runs of the first acceptance, whose inputs are unchanged.

Reflection level (`tools/rotation/compare.py`, same windows as before). All rows
match both ways, with no flag differences. Summed intensities and
`background.mean` are identical to DIALS on every dataset; on 9XYK the background
means now match exactly, where they differed by up to 7.5e-9 before (change 1).
Geometry columns are unchanged.

| Dataset | prf median \|ΔI\|/σ (before §6.4) | worst resolution bin | worst I/σ bin | within 1σ |
|---|---|---|---|---|
| 1VQR | 2.5e-7 (7.1e-8) | 5.0e-7 | 1.2e-6 | 1.000000 |
| 8BXT | 4.9e-8 | 1.6e-7 | 1.2e-6 | 1.000000 |
| 9XYK | 5.1e-8 | 9.0e-8 | 8.2e-7 | 1.000000 |
| 9S04 | 6.9e-8 (1.4e-8) | 9.2e-7 | 1.5e-6 | 1.000000 |

The largest prf difference is 6e-5σ (9S04), against the about 1e-4σ the decision
allowed for. Downstream (`compare_dials.py`), merged IMEAN against DIALS `nproc=1`:

| Dataset | CC | median, max \|ΔI\|/σ | unique |
|---|---|---|---|
| 1VQR | 1.000000 | 1.1e-6, 1.2e-4 | 63,841 → 63,842 |
| 8BXT | 1.000000 | 4.0e-8, 1.6e-5 | 103,443 → 103,453 |
| 9XYK | 1.000000 | 5.3e-8, 3.9e-5 | 172,757 → 172,755 |
| 9S04 | 1.000000 | 7.3e-4, 9.3 | 312,358 → 312,354 |

On 9S04 the scaler's outlier rejection now flips 7 reflections (34 scaling flag
differences, 15 before), which moves the scale model and so every merged intensity
slightly: a median of 7.3e-4σ, against the 0.01σ tolerance and DIALS' own 1 → 24
change of 0.008σ. The `dials.merge` statistics are those of the first acceptance on
every dataset (9S04 n_unique 312,354 instead of 312,356), so every frozen
tolerance still holds. Timings are in `docs/validation.md`.

### Corner geometry without cancellation (2026-12-20)

Plan §6.4's reformulated corner geometry (6aa02d9: transform corners in f32;
75a7f2e: the mask's corner test, still f64), checked with `compare.py` against the
same DIALS `nproc=1` runs, from runs on 24 confined cores. Flags and summed intensities
are unchanged on all four datasets, with no flag differences and all rows matched: the
mask's reformulation gave byte-identical output on 8BXT, 9XYK and 9S04, so no pixel
changed class. Only the prf columns moved:

| Dataset | prf median \|ΔI\|/σ (before) | worst resolution bin | worst I/σ bin | within 1σ |
|---|---|---|---|---|
| 1VQR | 2.8e-7 (2.5e-7) | 6.0e-7 | 1.4e-6 | 1.000000 |
| 8BXT | 1.2e-7 (4.9e-8) | 2.8e-7 | 1.4e-6 | 1.000000 |
| 9XYK | 1.2e-7 (5.1e-8) | 2.1e-7 | 1.0e-6 | 1.000000 |
| 9S04 | 1.5e-7 (6.9e-8) | 1.1e-6 | 1.7e-6 | 1.000000 |

The f32 corners are within 3e-6 cells of exact, where the direct form in f32 was off
by about 1e-4; the medians rose because the f32 corners replace f64 ones. Downstream
scaling and merging were not rerun: at these sizes against the 0.01σ tolerance the
first acceptance's margins hold.

The x86-64 SIMD kernels from origin/main, merged and ported to the §6.4 arithmetic in
4573f18, have not yet run their bit-identity tests on an x86 host.

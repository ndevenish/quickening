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

`quicken integrate` integrates scan-varying sweeps natively (packet 8)
and runs without a DIALS installation. Reproduce in an empty directory,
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

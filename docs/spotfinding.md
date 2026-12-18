# Spotfinding: threshold algorithms, kernels, acceleration and `screen`

Detailed design for `quicken find_spots` and `quicken screen`. The top-level plan is
[PLAN.md](../PLAN.md); how images reach these kernels is [ingest.md](ingest.md); how the
results are validated is [validation.md](validation.md).

---

## 1. Threshold algorithms

`threshold.algorithm` (DIALS' PHIL name) selects the threshold:

| Algorithm | Source | Validated by |
|---|---|---|
| `dispersion_extended` (default for `fs`) | DIALS | Parity with `dials.find_spots` |
| `dispersion` | DIALS | Parity with `dials.find_spots` |
| `poisson_local` (default for `screen`) | quicken: `I ≥ m + k·√(g·m)` over a box mean, plus a minimum count. This is DIALS' extended step 3 alone: one box sum, no Σ², no erosion | Usefulness metrics ([validation §3](validation.md#3-usefulness-metrics)) |

`poisson_local` exactly (`quicken-spotfinder`, `PoissonLocal`): a pixel is strong when it
is usable, its `(2·kx+1)×(2·ky+1)` window (default 7×7, at most 11×11) holds at least
`min_local` (2) summed pixels, `v ≥ min_count` (3; see below), and `d = v·n − S ≥ 0 ∧ d² ≥ k²·g·S·n`, which is `v ≥ m +
k·√(g·m)` with `m = S/n` the window mean *including the pixel itself*. `n` and `S` are
integer window sums over usable pixels below 2²⁴; the final comparison is one fixed f64
expression shared by the reference and the fused kernels. Defaults `k = 3`, `g = 1`
are starting points to tune against the usefulness metrics. **`min_count = 3`
(2026-11-27, was 2):** at a background of ~0.1 counts/px the window test admits every
pixel ≥ 2 (`m + 3√m ≈ 1`), and chance clusters of such pixels gave ~50 spurious
3-pixel spots per empty 16M frame on the grid scans (none recurring between frames), so
the ≥ 30-spot proxy called nearly every frame a hit. With 3 the proxy's precision rose
from 0.21/0.18 to 0.50/0.58 at recall ≥ 0.97, and the albion results were unchanged
([validation §3](validation.md#3-usefulness-metrics)).

In `quicken find_spots`, select it with
`spotfinder.threshold.algorithm=poisson_local` and tune it in
`spotfinder.threshold.poisson_local`. It uses the usual find-spots labelling,
filtering, and reflection/optional shoebox output. It evaluates the threshold in
corrected pixel units after applying the experiment's panel gain and pedestal,
with trusted-range checks on raw pixels. Its optional threshold gain is a noise
multiplier in those corrected units (default 1). The NeXus frame reader feeds
stored pixels directly into the row-streamed threshold. Compressed input is
decoded a block at a time. The threshold retains a ring of summed-area rows
and joins strong pixels to their left and above as it emits them. The
labeller returns the ordered pixel lists used for measurement and shoeboxes.

With gain or pedestal correction, `dispersion_extended` streams decoded
pixels through dispersion, erosion and the final background-mean test.
Each stage retains only the cumulative rows its window needs. The final
mean ring stores counts and sums. The arithmetic follows the corrected
scalar reference's floating-point prefix and subtraction order, and
strong pixels go directly to the component labeller used by Poisson.

More quicken algorithms may be added on the same terms. Each algorithm has a staged scalar
reference (§3.1). The DIALS algorithms are as follows.
Parameters and defaults follow `dials/extensions/dispersion*_threshold_ext.py`:
`gain = None`, `kernel_size = 3,3` (user-adjustable in `fs`), `sigma_background = 6`,
`sigma_strong = 3`, `min_local = 2`, `global_threshold = 0`.

**Gain:** DIALS' gain path (`local.h`) tests `m·y − x² > g·x·(m−1 + σ_b·√(2(m−1)))` and
`I ≥ m̄ + σ_s·√(g·m̄)`. At g = 1 these rearrange exactly to the no-gain tests, but they
round differently in floating point, so the DIALS algorithms' reference evaluates a set
`gain` (even 1) with DIALS' gain formulas and `gain = None` with the no-gain ones
(`quicken-spotfinder` `Dispersion`), as exact parity requires (PLAN §10 decision 27). On
the reference frames the two give identical masks at g = 1. `poisson_local` and `screen`
treat `gain = 1` as no gain (decision 21).

**Reference implementation** (`quicken-spotfinder` `dispersion` and `reference`):
window count, Σ and Σ² are exact integers (wrapping `i64` summed-area tables, exact per
window); the tests convert them to `f64` and evaluate DIALS' expressions in DIALS' order
of operations, so they reproduce DIALS' `double` summed-area tables exactly while those
stay below 2⁵³. The erosion is a box check (no background pixel within Chebyshev distance
`min(kernel_size) − 1`), equivalent to DIALS' two-pass Chebyshev transform. PHIL
`kernel_size = a b` is `(slow, fast)`: DIALS reads `kernel_size[1]` as the x half-size.
**Parity (2026-11-27):** strong-pixel masks identical to DIALS' on 4 thaumatin and 10
albion frames for six parameter variants (both algorithms; gain None, 1 and 1.7;
kernel 2×4 and 4×2; `min_local` 0 and 5; global threshold 2), checked by
`crates/quicken/tests/threshold_parity.rs` against `tools/parity/threshold_masks.py`.
**FMA:** DIALS' arm64 build (clang, `-ffp-contract=on`) fuses multiply-adds in these
tests (e.g. `mean + σ_s·√mean`); x86-64 builds without FMA do not, so DIALS itself can
flip a borderline pixel between platforms. The reference is unfused (DIALS on x86-64, the
production platform); a flip from fusion is an explained difference. None has been seen.

Steps:

1. **Correct and mask.** Apply `(raw − pedestal) / gain` using the experiment's scalar
   panel gain and pedestal, as in dxtbx' `get_corrected_data`
   (pedestal first, then gain division, in double); **abort with a clear error** for a
   2-D+ (per-pixel) gain or pedestal map — rare, to be supported later. Then combine the
   static mask (detector rectangles, pixel_mask, user mask) with the per-image
   trusted-range mask; the trusted-range test is against **raw** (uncorrected) values,
   bounds inclusive. Later: resolution and ice-ring masks from geometry, and dynamic
   shadowing.
2. **Threshold.** When panel corrections are active, both dispersion algorithms use
   double-precision summed-area tables in DIALS' accumulation order. The strong-pixel
   values enter measurement and shoeboxes as floats. For identity corrections, every box
   sum is a sliding window: keep per-column sums over a ring buffer of rows, add the
   incoming row and subtract the outgoing one, then take a horizontal running sum.
   With integer counts this equals an integer SAT exactly, using O(width × rows)
   memory instead of whole-image u64 tables. Column updates are lane-parallel (SIMD), and
   one GPU thread per column walking down a tile maps directly onto SIMT.
   **Widths:** pixels stay in their stored type ([ingest §4](ingest.md#4-pixel-type-and-bit-depth)).
   As in DIALS (`local.h`, `BIG = 1 << 24`), pixels ≥ 2²⁴ are left out of the window
   sums like masked pixels. So with the default kernel the 7×7 Σ is < 2³⁰ (`u32`), Σ² is
   < 2⁵⁴ (`u64`), and the 11×11 mean's Σ is < 2³¹ (`u32`). These widths hold up to
   `kernel_size = 5`; larger user kernels take a wider, slower path chosen at setup,
   off the fast path. In the fused DIALS thresholds (`cpu::dispersion::narrow_sums`),
   Σ is `i32` when the widest window (the mean window for `dispersion_extended`) has
   ≤ 127 pixels and the trusted range starts at ≥ −2²⁴, so every partial sum fits;
   otherwise `i64`. Σ² is `i64`.
   `dispersion_extended` (`dials/algorithms/image/threshold/local.h`) is three windowed
   steps:
   1. masked count, Σ, Σ² over the 7×7 kernel (`kernel_size=3,3`) → dispersion test →
      `cv_mask`;
   2. erosion: Chebyshev distance to the nearest background pixel ≥ `min(kernel_size)`
      = 3, i.e. "the 5×5 box is all `cv_mask`" (no background within radius 2), another
      box count. Masked pixels and pixels outside the image count as non-background;
   3. masked mean over the widened 11×11 kernel (`kernel+2`) excluding the eroded pixels,
      then `I ≥ m + σ_s·√(g·m)`.

   A row band therefore needs ±10 rows of context (3 + 2 + 5) for the default kernel. Integer sums and
   multiplication-based comparisons are the reference. DIALS accumulates in double,
   which can flip borderline pixels on very high-count frames. Such flips are explained
   differences, to be shown by a test, and there is no double-SAT replica (decided). Any
   other divergence from DIALS must be explained by a test, not left as tolerance.
   Where DIALS has a bug (e.g. in the erosion), quicken doesn't reproduce it bug for bug
   if a correct version is simpler or faster; that is then an explained difference.
3. **Label:**
   - **Serial:** 2D connected components per image. Images are fully independent, so they
     parallelise trivially and **never merge** across images.
   - **Rotation:** 2D per image, then a 3D merge across consecutive frames, matching
     `PixelListLabeller` (6-connected union–find over all strong pixels, spots numbered
     by their first pixel in `(z, y, x)` order). Merging is an ordered reduction over
     image blocks, and the only stage that needs neighbouring images: `merge::Merger`
     holds only the spots open on the last image, joins each new 2D spot to those it
     overlaps, and closes the rest; closed spots are measured as they close and sorted
     by first pixel at the end. `reference::label_3d` is the direct port of DIALS'
     labeller; a randomised test requires the merge to give the same spots. Size
     filters apply to the 3D pixel count, the peak–centroid distance is 3D, and
     `id` is the sweep's experiment (one sweep per run).
4. **Filter:** `min_spot_size` (`Auto` → 3 if the first panel's type is `SENSOR_PAD`,
   as for Eiger and Pilatus, else 6), `max_spot_size` = 1000, `max_separation` = 2 px
   (peak–centroid distance), and `max_strong_pixel_fraction` = 0.25 (an image with more
   strong pixels is an error). Later: automatic ice-ring masking. These filters
   mainly reject rings; `screen` measures rings directly instead (§4).
5. **Measure:** `bbox`, `xyzobs.px.value/variance`, `intensity.sum.value/variance`,
   `n_signal`, `panel`, `flags` (strong), `id`. The reference (`quicken-spotfinder`
   `measure`) mirrors DIALS' arithmetic so the columns match bit for bit: a DIALS shoebox
   holds `float` data with only the spot's pixels valid, so the pixel sum (intensity,
   whose variance is its absolute value) and Σv² accumulate in `f32` in raster order;
   Σv·(x+0.5) accumulates exactly in `f64`; the centroid is that over the sum plus the
   bbox origin; `xyzobs.px.variance` is `mean_sq_error` = unbiased variance / Σv + 1/12
   (z: 1/12), with Σv(x−x̄)² accumulated in `f64` about the rounded mean. The peak for
   `max_separation` is the highest pixel, and among tied pixels the one nearest the
   centroid (first in raster order on equal distance; DIALS measures that distance to
   the whole shoebox's centroid, `centroid_all`, which is the same because non-spot
   pixels are 0). Spots are ordered by their first pixel, which is DIALS' file order.
   Rotation spots are measured the same way over their 3D shoebox, in `(z, y, x)`
   raster order, with z coordinates `k + 0.5` from the first image. **Parity (2026-11-27):** all 258
   spots on 10 albion frames identical to `dials.find_spots`' `strong.refl` in every
   column and in order (`crates/quicken/tests/spot_parity.rs`); for whole-dataset
   results see [validation §2](validation.md#2-parity-harness).
   **FMA, again:** `scitbx`'s `sum_sq` (`result += a[i]*a[i]` in `float`) is fused on
   DIALS' arm64 build. Once a pixel exceeds 4096, v² is not exact in `f32` and the fused
   sum differs, which changes `xyzobs.px.variance` in about the 8th significant digit.
   The reference stays unfused (DIALS on x86-64); this is an explained difference
   (PLAN §10 decision 27). No `xyzobs.mm.*` (`dials.find_spots` doesn't write it
   either). Shoeboxes are optional and off by default (`output.shoeboxes = False`, PLAN
   §10 decision 28: they dominate output size). With `output.shoeboxes=True` they are
   DIALS' spotfinding shoeboxes (`PixelListShoeboxCreator`): the spot's bounding box,
   its pixel values with mask Valid | Foreground (5), zero elsewhere, zero background;
   after measuring the spot, corrected values above the trusted maximum lose the
   Valid bit and set the reflection's overloaded flag. The `n_signal` column counts
   the remaining valid foreground pixels.
   single-panel detectors only. `dials.ssx_integrate`'s default (ellipsoid) integrator
   needs them: it estimates the beam divergence from the strong spots' shoeboxes.
   `spotfinder.filter.d_min`/`d_max` are pixel masks before thresholding, as DIALS'
   `ResolutionMaskGenerator`: the resolution at each pixel centre (parallax-corrected),
   masked at or beyond `d_min` and at or below `d_max`. Checked 2026-11-29 on 100
   albion images with `d_min=2.5 d_max=20`: the same 3030 spots as `dials.find_spots`.
   Repeat `spotfinder.filter.resolution_range = 4.40 4.50` with different bounds to
   mask several inclusive d-spacing bands in Å. The resolution mask is combined with
   the NeXus pixel mask, panel mask rectangles, the imageset's attached DIALS mask,
   and any mask passed via `spotfinder.lookup.mask`.

---

## 2. Hit-finding outputs

**Definition (decided):** a *hit* is an image that can be indexed. With spotfinding only,
the proxy is **strong-spot count ≥ 30** by default (configurable, e.g.
`hits.min_spots=30`). Count spots after the standard filters (size, peak-centroid
distance) and, once implemented, within the resolution and ice-ring limits, because those
are the spots an indexer would actually use. A later improvement is to check the proxy
against real indexing: run `dials.ssx_index` on all images of a reference collection and
measure how well spot count predicts indexability. Possibly add a quick indexability test
inside quicken.

Per image: `n_spots`, `n_spots_no_ice` (later), `total_intensity`, an estimated
resolution limit (min-d over the strong spots for now), and `is_hit`.
Output options (PHIL, like `screen`'s `output.table`):

- `output.hits=hits.json|.csv|.parquet`: per-image table `image` (1-based),
  `n_spots`, `total_intensity`, `d_min` (Å, smallest d of the spot centroids; NaN
  without spots), `is_hit` (0/1). Written in image order as images finish (images are
  processed in ordered chunks), so partial results survive a crash; Parquet in row
  groups. Rotation data: a spot counts on the image holding its centroid, and both
  tables are written at the end, once the 3D spots are complete.
- `output.spots=spots.parquet|.csv|.json` (optional): the spots as a flat table with the
  `.refl` column names and values, vectors split (`xyzobs.px.value.x`, …,
  `bbox.x0` … `bbox.z1`), plus `image` (of the centroid), for fast inspection outside DIALS. It
  supplements `-o strong.refl` and doesn't replace it.
- `-o strong.refl` (= `output.reflections`) and `output.experiments`. Later:
  `hits_only` to restrict experiments and reflections to hits. **Original image indices
  are kept** (decided), so outputs are sparse and trace back to the raw data. This is the
  input for `dials.ssx_index`.
- Progress (images done) every 5 s, and a summary (spots, images/s, hits) on stderr.

---

## 3. Kernel structure and acceleration

### 3.1 Kernel structure: staged references, fused production kernels

- **Staged scalar references** (CPU, always built): one simple stage per step (correct/
  mask, each threshold step, label, measure), materialising whole-image intermediates.
  These are the specification. The DIALS algorithms' references are checked against
  DIALS; quicken's own algorithms' references are checked against the usefulness
  metrics ([validation §3](validation.md#3-usefulness-metrics)).
- **Fused production kernels** (CPU SIMD and GPU): one band-streaming pass per image that
  decodes, thresholds, labels and accumulates spot moments while the data is in cache or
  on the device. Each fused kernel must match its staged reference bit for bit, so
  every fast path is validated against both its reference and, through it, against
  DIALS where that applies.
- How much to fuse (e.g. whether decompression joins the CPU pass, or the threshold and
  labelling stay separate on GPU) is decided by benchmarks in M7/M8, not up front. The
  `SpotfindBackend` seam (§3.3) allows either. The block-streamed `codecs` API
  ([ingest §2](ingest.md#2-streamed-decode)) keeps decode fusion available.
- **GPU: send compressed bytes, decode on the device (planned default for M8).**
  fast-feedback-service decodes on the CPU and copies the 72 MB decoded frame
  (`spotfinder.cc` ~L817–840). Over PCIe 4 (~25 GB/s) that is ~3 ms per frame, capping it near
  350 Hz before any compute. Sending the compressed chunk (15–70× smaller) plus its
  block-offset index lets one workgroup decode each bitshuffle block straight into the
  threshold tile.

### 3.2 CPU, first and always available

- Parallelism across images via rayon, plus parallel decompression
  ([ingest §1](ingest.md#1-pipeline)). When there are too few images to fill the
  threads, `fs` also splits each image: `ImageSource::decode_into_parts` decodes runs
  of bitshuffle/LZ4 blocks in parallel, and `cpu::dispersion::dispersion_rows`
  thresholds row bands, each streaming `halo` extra rows of context per side (`ky`, or
  `ky + r + my` = 10 rows for `dispersion_extended` by default), so a band's strong
  pixels are exactly the whole image's in those rows and the bands concatenate in
  raster order. Bands per image: `2 × threads / images` in a scheduling block, at
  least `max(64, 4·halo)` rows each. `screen` does not split images yet: its kernel
  labels while it streams, so bands would need their labels merged.
- SIMD with runtime dispatch: the hot kernels are bitshuffle, LZ4 decode, the
  sliding-window box sums, the dispersion compare and mask/threshold packing.
  - First tool: `quicken_accel::multiversion!`. It compiles each kernel once for the
    baseline target, once for x86-64-v3 (AVX2, FMA, BMI2) and once for x86-64-v4
    (AVX-512 F, BW, CD, DQ, VL), as real functions with the
    same parameters (a closure would hide that `&mut` slices don't alias, and the loops
    would not vectorise), and picks at each call from `quicken_accel::level()`. In-house
    rather than the `multiversion` crate, so that `QUICKEN_SIMD` can force every level in
    tests. On aarch64 the baseline already has NEON. x86-64 takes AVX-512 whenever the
    CPU has F/BW/CD/DQ/VL, with no per-generation exception (decided 2026-12-18): even
    on Cascade Lake, which lowers its clock for 512-bit code, `screen` runs 28% faster
    on all 28 threads than at AVX2, and scaling loses about 1%
    ([validation §4](validation.md#4-benchmarks)). If a stage ever loses clearly there,
    the cutoff would be that one generation (Skylake-SP to Cooper Lake: AVX-512 without
    VBMI2), not a model table. Write kernels in
    autovectorisation-friendly form (column-sum updates, no branches in inner loops,
    fixed-width lane chunks, every slice re-sliced to the loop length so there are no
    bounds checks), and mark closures they call `#[inline(always)]`: code that is not
    inlined into the dispatched copy runs as the baseline.
  - Hand-written `std::arch` intrinsics only where autovectorisation measurably falls short.
    Bitshuffle needed it: the aarch64 unshuffle is NEON (`codecs::bitshuffle::neon`,
    16 groups of 8 elements per step) and the x86-64 ones AVX2 (`codecs::bitshuffle::avx2`,
    32 groups per step: a 16 × 16 byte transpose per 128-bit lane, then `vpmovmskb` per
    element bit) and AVX-512 (`codecs::bitshuffle::avx512`, 8 groups per step: each
    8-byte bit row loaded as a mask register sets its bit in a byte plane with one
    masked byte add, then the planes interleave into elements), all for 2-, 4- and
    8-byte elements and bit-identical to the scalar reference. Shuffling (writing
    reflection tables) has AVX2 and AVX-512 kernels for 1-, 2-, 4- and 8-byte elements:
    byte planes from in-lane `pshufb` and unpacks, then `vpmovmskb`/`vpmovb2m` per bit.
    Every hand-written AVX2 kernel has an AVX-512 counterpart: also the CBF
    byte-offset decoder ([formats](formats.md#cbf-decode-performance)), the corrected
    `dispersion_extended` background test (`cpu::corrected_extended`, f64 × 8 with
    mask compares) and the two indexing kernels ([indexing](indexing.md)).
    `fs`' row-streamed `poisson_local` (`cpu::poisson_components`) has AVX2 (f64 × 4)
    and AVX-512 (f64 × 8) window tests for pixels with unclipped windows, in the
    scalar test's order. They read the interleaved summed-area rows as they are
    (16-byte entries, `u64` count so there is no padding; an explicit zero pad word
    slowed the prefix loop 18%): in-lane unpacks split counts from sums, the values
    are permuted to the unpacked lane order and the strong mask back. A block whose
    pixels all fail `min_count` is skipped after one 256-bit compare, and the
    512-bit block test is a separate function, so rows without candidates run no
    512-bit code: run every row (even just its constant broadcasts), it held the
    W-2275 at 3.54 instead of 3.86 GHz and slowed a near-empty frame by 5%, since
    the per-pixel decode and prefix loop dominates there. Splitting by candidate
    count per row or per block was tried and dropped (counting cost more than it
    saved; per-block thresholds made no difference).
    On one block (one core, W-2275) unshuffle takes 10.8 µs scalar, 1.5–1.65 µs AVX2
    and 1.06 µs AVX-512; shuffle 9.8–12, 1.1–1.7 and 0.8–1.1 µs
    (`cargo bench -p quicken-codecs --bench codecs -- shuffle/`).
  - Some algorithm choices differ by architecture, each measured where it is used and
    bit-identical (both variants compiled and tested everywhere):
    - window sums: x86-64 sums each window directly for widths 5–13 (`sum_window`,
      `W − 1` independent adds a pixel, vectorised); aarch64 keeps doubling
      (`poisson_local`) and running sums (`dispersion`);
    - `dispersion`'s strong test: x86-64 avoids both square roots
      (`strong_row_root_free`: the full window's `√(2(n−1))` as a constant, `b > σ√q` as
      `b² > σ²q` outside a 2⁻⁴⁰ margin, the few pixels left undecided by the direct
      test); `vsqrtpd` is slow there, the NEON `fsqrt` is not.
    - `dispersion_extended`'s non-background flags: x86-64 at AVX2 looks `√(2(n−1))` up
      in a per-image table (`Moments::set_roots`) instead of taking a root per pixel. (In
      `dispersion`'s strong test the lookup stops the loop vectorising, so that keeps the
      full window's constant root.) At AVX-512 the direct test vectorises whole (8-lane
      `vsqrtpd`, and DQ converts the `i64` sums), so it takes the root per pixel: 5.7 →
      3.5 µs a row on Cascade Lake. The strong test stays root-free there (5.6 against
      7.0 µs a row direct).
    - ingest: x86-64 takes runs of 16 pixels that all lie inside the classifier's
      interval as their own values without testing the special values (none lies
      inside the interval); the check must be branch-free to vectorise.
  - The fused `poisson_local` kernel never calls the value map per pixel: a
    `Classifier` (`quicken-spotfinder` `values`) describes usable stored values as an
    interval plus up to four special values (sentinels, wrapped negatives), found
    and verified against the map at setup; other maps fall back to the call. Each row
    then goes through separate passes (ingest, column update, doubling window sums,
    branchless f64 strong test) that auto-vectorise, and the labeller visits only
    strong pixels.
  - The fused DIALS thresholds (`cpu::dispersion`) stream rows the same way, with
    `dispersion_extended`'s three windowed stages a few rows apart (moments, erosion as
    byte ANDs, the mean window), so an image needs ~20 rows of buffers rather than
    whole-image intermediates. They return the strong pixels as a raster-ordered list,
    which `reference::label_3d` labels directly (one image is the 2D case), so `fs`
    never builds a full-image mask. Measurements: [validation §4](validation.md#4-benchmarks).
  - `quicken -v` logs the SIMD level at startup, and `quicken bench` records it, so
    benchmarks are reproducible. `QUICKEN_SIMD=scalar|neon|avx2|avx512` lowers the level (never
    above what the CPU has), for testing each path against the scalar reference;
    `scalar` is the baseline build without hand-written intrinsics.
- Every SIMD kernel has a scalar reference, and property tests require bit-identical
  results.

### 3.3 GPU, not in the initial pass, behind a backend trait

Targets (decided): **macOS (Metal), Linux (CUDA or another API), Windows if possible.**
Phase 1 only has to keep the seam clean:

```rust
trait SpotfindBackend {
    fn process_batch(&mut self, images: &[ImageBuf], out: &mut [ImageSpots]) -> Result<()>;
}
```

- `cpu`: default, always available, and the reference implementation.
- **`wgpu` (recommended first GPU backend):** one WGSL compute implementation that runs on
  Metal (macOS), Vulkan (Linux, including NVIDIA/AMD/Intel) and DX12 (Windows). That covers
  all three targets with one codebase, so it's the natural default. Check early:
  - storage-buffer limits for 16M+ images and batches;
  - the lack of guaranteed 64-bit atomics (keep the window sums in `u32` or
    split them);
  - availability of subgroup operations;
  - the performance gap against CUDA on the same NVIDIA card.
- **`cuda` (optional, later):** via `cudarc`. Port or reuse the kernels from
  `fast-feedback-service` (`spotfinder/kernels`, connected components; its
  `docs/rust-rewrite.md` sketches the boundary). Worth adding only if `wgpu` on NVIDIA falls
  measurably short, or if nvCOMP-style LZ4 beats our own per-block decode in WGSL.
- Backend choice happens at runtime (`--backend cpu|gpu|auto`) with cargo features
  controlling what's compiled in. GPU results must match the CPU backend (integer
  arithmetic makes exact parity achievable).

Keep the trait's unit a **batch of images**, so GPU transfers amortise. The CPU backend
just iterates.

---

## 4. `quicken screen` (rapid feedback)

Purpose: **rapid feedback**. Say which frames have diffraction and how they look, at
the rate the data arrives. Exact agreement with DIALS is not required. SIMD- and GPU-shaped
approximations are fine as long as they give useful results
([validation §3](validation.md#3-usefulness-metrics)).

- **Fixed 7×7 kernel** (`kernel_size = 3,3`), possibly a compile-time constant: it has
  been very robust, and fixing it lets the kernels specialise.
- **2D only, per frame**, for serial and rotation data alike. Screening the sub-frames of a
  rotation sweep separately doesn't make sense, so there is no 3D merge.
- Same pipeline as `fs`: direct chunk reads → decode → threshold → label. The default
  threshold is `poisson_local`, fused with the labelling. `algorithm=dispersion` or
  `dispersion_extended` (parameters in `spotfinder.threshold.dispersion`, as in `fs`;
  setting the other algorithm's scope is an error, since a bare `sigma_strong=` means
  `poisson_local.sigma_strong`) runs the shared integer dispersion threshold, then labels its strong-pixel
  list (`label::label_pixel_list`, visiting only strong pixels). That labelling is not
  fused: it costs well under 1% of the 90–135 ms threshold, so fusing would save nothing
  measurable. The strong pixels and the connected components are exactly `fs`' (same
  per-frame spot counts on 40 frames of a 2026-11-26 Rayonix MX225HS run with the
  separation filter off). With it on, `screen` accepts slightly fewer spots (11 of 7017) because
  its filter breaks peak ties by raster order, not DIALS' nearest-to-centroid rule.
- **Masks:** the input's NeXus `pixel_mask` and panel mask rectangles, an `.expt`
  imageset's `mask` and `spotfinder.lookup.mask` (DIALS mask pickles,
  [formats §5](formats.md#5-dials-external-masks-pickled-flexbool)), all ANDed, as DIALS.
- **Tile skip:** if a tile's maximum can't pass its threshold, skip it. Sparse serial
  frames are mostly skipped.
- **Spots as moments, not pixel lists:** union-find per band, accumulating per spot
  `n, Σv, Σvx, Σvy, Σvx², Σvxy, Σvy², peak, bbox` (v = pixel values, not background
  subtracted). They give the centroids and the filters; spot sizes come from the image
  around each spot (below).

**Per-frame quantities** (columns of the table):

- Spot counts: `n_spots`, counts in resolution shells, `d_min` from the spots.
- **Spot size:** FWHM = 2.355·σ from the second moments, with the 1/12 px² pixel-box
  variance removed. Report the median per frame. Also report half-flux radius
  (model-free: the radius holding half the background-subtracted flux in a 3σ aperture,
  from 4×4 sub-pixel samples, pixel box removed), ellipticity, and **radial vs
  tangential** FWHM relative to the beam (radial ↔ energy spread or split crystals, tangential ↔ mosaicity or crystal motion
  during exposure).
  Spots are 2–4 px on Eiger, so FWHM is coarse.
- **Rings** (`quicken-screen` `rings`): everything is binned by radius about the
  header beam centre (2 px bins). Two detectors, merged within 3 bins:
  - *Background profile:* the mean pixel value per radial bin and per 22.5° sector,
    from every 4th row. Each sector's peaks are found against its own pooled-mean
    baseline (bins 4–14 away), with Poisson significance (a median baseline reads
    sparse frames, mostly empty bins, as zero). A ring is a radius whose ±16 px window
    has a peak in ≥ 60% of the sectors with data, a combined z ≥ 13, and a median
    sector excess at least a tenth of the brightest (a few bright sectors are Bragg
    spots, not a ring). This sees continuous rings, which the local threshold
    suppresses (a ring wider than the window raises its own local mean).
  - *Spots:* centroids of the spots of at least `min_spot_size` (ring arcs fail the
    peak–centroid filter). The centre is first searched on a 2 px grid within
    `beam_centre.max_offset` (the radial histogram with the most significant peak), so
    offset rings stay sharp; a ring is a 3-bin spot count with z ≥ 7 over its baseline,
    ≥ 10 spots, and azimuthal coverage ≥ 30% of the possible φ bins (and ≥ 8 of 64).
  - `ice_score`: the fraction of the strong ice Ih lines (3.897, 3.669, 3.441, 2.671,
    2.249 Å) on the detector that have a ring within DIALS' ice-ring half-width (0.002
    in 1/d²) or 3 bins.
  - Water-ring intensity in the background profile as a "sample in beam" signal: not
    yet (`background`, the mean counts per pixel, stands in).
- **Background and detector:** background (beam off, empty jet, shutter; done as the
  mean of the ring profile's sampled pixels), number of saturated/overloaded pixels
  (to do: it needs a count in the fused kernel), total intensity (done).
- **Hot pixels (dataset, done):** the fused kernel can record each frame's strong
  pixels (`Scratch::strong_pixels`, off by default), and `screen` counts per pixel the
  frames on which it is strong. Pixels strong on ≥ `hot_pixels.fraction` (0.5) of the
  frames are logged (with the counts at 10/25/50/75/99%) and optionally written as a
  DIALS mask pickle (`output.hot_pixel_mask`, [formats §5](formats.md#5-dials-external-masks-pickled-flexbool))
  and as a copy of the master `.nxs` with them ORed into `pixel_mask` as bit 3,
  over-responding (`output.masked_nxs`), which dials.import and quicken both apply.
  The copy is a byte copy with relative external links made absolute (a VDS with
  relative source files is refused outside the input's directory). Bragg spots recur at
  a pixel on a few percent of frames at most, even with preferred orientation
  ([validation §3](validation.md#3-usefulness-metrics)),
  so a high fraction separates them. A mask from the frames it is applied to is not
  independent of them; that is fine for a detector defect, not for a feature of
  the sample.

**Beam-centre offset** (per frame where rings allow, and per dataset with an
uncertainty; `quicken-screen` `rings` and `beam`):

1. **Ring fit (per frame, `beam_dx`, `beam_dy`):** an offset (dx, dy) shows as r(φ) ≈
   R + dx·cos φ + dy·sin φ. All rings' points are fitted at once as concentric
   circles (Gauss–Newton for the centre, one radius per ring, 3·MAD rejection): each
   profile ring gives one point per sector (its peak radius there), each spot ring its
   spots within 4 px. Reported only within `max_offset` (16 px), with a standard
   error ≤ 0.5 px and an RMS residual ≤ 1.5 px: arcs and bright sectors that do not
   lie on circles give none. Later, an ellipse fit could also give detector tilt.
2. **Virtual powder (dataset):** the filtered spots of all frames (a 200 000-point
   uniform sample) go through the spot-ring detector and the circle fit.
3. **Point symmetry (dataset):** accumulated spot density is symmetric under 180°
   rotation about the true centre (Friedel symmetry + random orientations). Maximise
   `Σ D(2c − p) / Σ M(2c − p)` over the spots `p` (D: blurred density, M: blurred
   usable-pixel mask; a 1 px search with σ = 2 px, then ¼ px with σ = 1 px); a maximum
   on the edge of the search is no estimate. Pairing Friedel mates within one still
   doesn't work: an exact h, −h pair can't both be in diffraction on the same still.
   Two kinds of spot are left out, since each pulls `c` onto itself and does so in
   both halves alike (so the even/odd uncertainty can't show it): spots in recurrent
   2×2 cells (the recurrence rule below, applied per spot: a fixed feature such as
   direct-beam leakage, however small a fraction of all spots), and spots within
   `max_offset` + 6 px of the header centre, which reflect onto themselves for some
   candidate. Without them, one cell 11 px from the header holding 0.8% of the spots
   drew the estimate onto it, at ± 0.25 px (validation §3, beam centre).

4. **Median of the per-frame ring fits (dataset):** the median of step 1's offsets,
   with the standard error of the median from the MAD. Free, but limited to
   `max_offset` like step 1.
5. **Average background (dataset, `quicken-screen` `background`):** solvent and water
   rings are in nearly every frame whatever the crystals do, so this needs neither hits
   nor random orientations. During screening, `beam_centre.background_frames` (200)
   evenly spaced frames are summed per pixel, in even and odd halves, leaving out
   values ≥ 65536 (spots, overloads) and, at the end, the hot pixels (12 bytes per
   pixel). The profile-ring detector of step 1 finds the average's rings within
   `beam_centre.background_search` (64 px) of the header centre, rings inside 8% of the
   detector's smaller side (and 40 px) are dropped (beam-stop shadow, the edge of the
   central scatter), the circle fit gives a centre, and the profile is re-binned about
   it and refitted in an 8 px window until it settles (σ ≤ 0.5 px, RMS ≤ 2 px). The
   three fits (all, each half) run in parallel; about 1 s at the end for a 1440² frame.
   The uncertainty is the larger of the fit's standard error and half the even/odd
   distance. **2026-11-27, PAL runs 0000023 and 0000150** (1440², a thin 4.5 Å solvent
   ring on a broad off-centre central scatter): 0000150's header centre is 25 px off,
   so no frame fits within 16 px; the background gives (719.32, 723.01) ± 0.12, and on
   0000023 (header corrected) (719.69, 723.14) ± 0.29 against the per-frame median
   (719.85, 723.10) ± 0.02. Both spot-based estimates on 0000150 were wrong
   ((741.0, 739.3), (739.6, 719.9)); on 0000023 they refuse (46% recurrent spots, 51%
   with the hot pixels masked). A first version searched for the centre maximising
   the radial profile's sharpness; the central scatter and detector edges outweighed
   the thin ring and it failed on both runs.

Each estimate's log line gives the `fast_slow_beam_centre=` to rerun with. The
spot-based dataset estimates (2, 3) are logged with an uncertainty (half the distance between the
even- and odd-frame estimates). They need the spot density to be point-symmetric
about the centre, so they are not attempted when over 30% of the spots recur at the
same 2×2-pixel cell (≥ 5 spots and > 20× the cell's 8 px-annulus mean; preferred
orientation or fixed-pattern pixels). `geometry.fast_slow_beam_centre` overrides the
header centre, to measure recovery of a known shift.

**Rotation data** (decided 2026-12-11). One crystal, but over a sweep each reflection's
two Ewald crossings, and its Friedel mate 180° on, fall at mirror positions about lines
through the beam centre, so the accumulated spots are point-symmetric without random
orientations. Point symmetry runs on rotation data, with two differences:

- Each reflection counts once (`SweepDedup`): a spot within 2 px of one on the previous
  image continues it, and the run gives one point at the **mean** of its positions.
  Without this every spot "recurs" over its rocking width; the first image's position
  would bias the centre, as a spot drifts by about λ²/(2d²) rad per radian of rotation,
  the same way across the detector to first order (~0.2–0.5 px).
- Only sweeps of at least 20° (summed over a pool's files): on quicken sim sweeps the
  estimate is exact from 30° and 8 px off at 10° (validation §3, beam centre).

The virtual powder is not used on rotation data: one crystal's many close d-spacings
make no clean rings, and on 8BXT it was 7.6 px off with σ 0.07.

**Pooling and the recommended centre** (decided 2026-11-28; `quicken screen`
`commands/beam_centre.rs`):

- **Pools.** The centre belongs to the beam and detector set-up, not the file, so with
  several inputs (`beam_centre.pool`, on) the files sharing image and pixel size,
  axes, distance (within 0.5 mm) and wavelength (within 0.1%) are estimated together
  as well as one by one. The header centre may differ (PAL 0000150's is 25 px off).
  Each file's per-frame ring fits, background sum (`BackgroundSum::absorb`) and spots
  (a second 200 000-point reservoir, frames numbered across the files) go into its
  pool, as absolute pixel positions. The pool's estimates are relative to its first
  file's header centre, with that file's ring binning and mask, and with the hot
  pixels of all the files. A detector move changes the distance, and so the pool:
  PAL runs 23 (118 mm) and 150 (120 mm) are not pooled.
- **Cell fit.** With `cell.candidate` and a decisive result, the best cell's fitted
  offset (from each file's header centre) is one more estimate, without an
  uncertainty. In a pool it counts only if the files' header centres agree.
- **Consensus**, per file and per pool: the largest group of estimates that agree
  (within 3σ combined + 0.5 px, each σ at least 0.25 px since the even/odd splits miss
  systematic errors; unknown σ is 1 px), with ties going to the more robust method
  (average background, ring-fit median, cell fit, virtual powder, point symmetry). Its
  centre is the inverse-variance mean, or with three or more members the per-axis
  median. Confidence: `agreed` (≥ 2 methods), `single` (only one estimate) or
  `conflict` (no two agree: the most robust method's). Not an inverse-variance mean
  of everything: on PAL 0000150 the wrong spot-based estimates claimed the smallest σ.
- **Recommendation**, per file: its pool's consensus, unless the file's own (not a
  conflict) disagrees with it. Then the file keeps its own and the warning
  `beam_moved` is given. A one-file pool's is the file's own. The top-level
  `recommended` is set only when every file has the same centre. Warnings:
  `beam_moved`, `conflict`, and `header_off` (the header centre over max(3 px, 3σ)
  from the recommendation).
- **`output.beam_centre`** (JSON; schema `quicken-screen-beam_centre.v1.schema.json`,
  types in `commands/beam_centre_file.rs`): `recommended`, `warnings`, per-file
  `files[]` (`header_centre_px`, `estimates[]` with `method`, `centre_px`,
  `offset_px`, `sigma_px`, `n`, `rings_d`; `consensus`; `recommended`) and `pools[]`.
  The log ends with `Beam centre: (x, y) ± σ (confidence: methods); to use it:
  fast_slow_beam_centre=x,y` (per file when they differ).
- **PAL, 2026-11-28.** 0000023 + 0000150: two pools. 23 agreed at (719.56, 723.17)
  with all four methods. 150 got (719.32, 723.00) from the background alone
  (`single`), with `header_off` (25.9 px). TDO 0000283 + 0000293 (one pool, 9040
  frames): all five methods agree, the cell fit included, at (717.75, 723.81) ± 0.19.
  The pooled virtual powder sat 0.6 px off in y, and the median keeps it from pulling
  the centre.

**Outputs and selection** (implemented in M4; parameters are PHIL, like every other
command):

```
quicken screen data.nxs table=screen.parquet \
    select="n_spots >= 30 && d_min < 3" selected=frames.txt
quicken screen screen.parquet select="..." selected=frames.txt   # no reprocessing
```

- The table (`output.table`) is Arrow, written as Parquet in row groups of 1024 frames as
  they complete; `.csv` and `.json` also work. Columns so far: `image` (the DIALS image
  number, 1-based), `n_spots` (after the size and peak–centroid filters), `n_strong`
  (pixels), `strong_fraction`, `total_intensity` (summed counts of the filtered spots),
  `d_min` (Å, smallest d among the filtered spots' centroids; NaN without spots), and
  the medians over spots of `fwhm_med`, `fwhm_radial_med`, `fwhm_tangential_med`
  (px, relative to the beam centre), `ellipticity_med` (1 − σ_minor/σ_major) and
  `hfr_med` (px), then `background` (mean counts per usable pixel), `n_rings`,
  `ice_score`, `beam_dx` and `beam_dy` (px; NaN without a ring fit). Sizes
  come from adaptive Gaussian-weighted moments of the background-subtracted frame
  around each filtered spot (`quicken-screen` `shape`), not from the strong pixels,
  whose moments the threshold truncates ([validation §3](validation.md#3-usefulness-metrics)).
- `select`: a small hand-written expression language over the table's columns:
  numbers, arithmetic, comparisons, `&& || !` (also `and or not`), and the functions
  `abs`, `sqrt`, `isnan`. Unknown column names get an error that lists the available
  ones. With a table (`.parquet`/`.csv`) as the input, only the selection runs.
- `output.selected`: the selected image numbers as inclusive ranges, one per line
  (`12`, `15-20`). Later: a sparse `.expt` that keeps original indices (as
  `hits_only`) and goes straight into `dials.ssx_index`.
- `output.nxs` (M4d, needs `select`): a NeXus file of the selected frames, the input
  unchanged except that `/entry/data/data` is a VDS over only those frames, so it is
  small, standalone and readable by any NeXus tool (the sparse `.expt` above would serve
  DIALS without writing HDF5). The `quicken-nxsubset` crate writes it; it knows only
  HDF5 and NeXus (no dx2rs), and `screen` only calls it with the input path and the
  0-based frames.
  - **Copy, then edit in place (decided 2026-11-27):** the output must be in the
    input's folder, so a byte copy of the `.nxs` keeps its relative external links
    (`_meta.h5`, `data_00000N.h5`) valid; it refuses to overwrite the input or any file
    the input links to. Each replaced dataset is unlinked and recreated under the same
    name with its type and attributes (and the image VDS's fill value). Every hard-linked
    name of it (`/entry/data/omega` is also `…/transformations/omega`) is found by a
    walk of the file's hard links and relinked. HDF5 does not reclaim the unlinked space
    (a few KB); a master file holding image data inline is refused. None of the
    reference files hold object references, so they are not handled.
  - **Mapped to the real sources:** when the input's `data` is a VDS whose sources are
    external links in the master (Diamond), or itself an external link, the new VDS
    points at the underlying files by their relative names (HDF5 resolves those against
    the master's folder, whatever the working directory), never VDS on VDS. Each run of
    selected frames consecutive in one source dataset is one block mapping; a run
    crossing a data-file boundary splits there.
  - **Per-image arrays subset to the same frames:** every dataset of length N (the frame
    count) in an `NXtransformations` or `NXdata` group (omega, `omega_end`, grid
    `sam_x/y/z`). Any other dataset of length N is an error (fixed vectors in
    `NXdetector_module` excepted) rather than a guess. Numeric types only.
  - **Rotation input is refused** (before screening): a subset of a sweep has omega
    gaps and is not a valid rotation `ImageSequence`.
  - **Image numbers change** (frame 47 may become image 3), unlike `hits_only`
    (PLAN §10.4). `NXdata/original_image` holds each frame's 1-based image number in
    the input (attribute `original_file`); a subset of a subset keeps the first file's
    numbers.
  - Validated with `tools/parity/check_subset.py` on albion and the grid scans
    ([validation §2](validation.md#2-parity-harness)).
- `output.print_table` (`*all selected`; `None` turns it off): after screening, the
  table is printed to stdout
  (comfy-table, Unicode box, no lines between rows) under a legend of each column's
  meaning and units, right-aligned to the table. Related columns sit under a group
  header ("Strong": `n_px`, `%`; "Spot shape": `fwhm`, `fwhm_rad`, `fwhm_tan`, `ellip`,
  `hfr`; "Rings": `n`, `ice`, `dx`, `dy`);
  comfy-table has no spans, so the group row is drawn over its output. Headers are short
  (the legend gives the full name for `select`), and a `sel` column marks frames that
  pass `select`. `selected` prints only those frames (no `sel` column) and needs
  `select`. With a table as input, it prints that table.
- `output.images=DIR` (slow; `images.*` settings): an annotated PNG (or JPEG) per
  frame, `<input stem>_<image:06>.png`, drawn in the worker threads
  (`quicken-screen` `render`). The frame is in inverted grey (0 white, `images.max_value`
  black; default the frame's 99.9th percentile, at least 4), masked pixels pale blue,
  `images.binning` takes the maximum per bin. Drawn over it: a green box around each
  filtered spot (bbox + 2 px + line width), the header beam centre (blue +), the
  centre fitted to this frame's rings (magenta ×, arrow from the header centre),
  `images.resolution_rings` resolution rings (blue, evenly spaced in 1/d² to the
  farthest corner, d rounded, traced through the panel geometry) and the rings found
  (orange, dashed, about the fitted centre when there is one), each labelled with d.
  `images.which=selected` draws only frames passing `select`.
- `output.overlays=FILE` (JSON Lines; schema in
  [formats §6](formats.md#6-quickens-own-json-outputs-and-their-schemas)): the same
  overlays for an external viewer. A `dataset` record (`$schema`, source,
  `image_size`, `beam_centre`, `resolution_rings` as 360-point polylines), then one `frame` record per frame in image order: `image`,
  `image_file` (if drawn), `spots` (`bbox` `[x0, x1, y0, y1]`, upper bounds
  exclusive, and `centroid`), `rings` (`centre`, `radius`, `d`, `z`, `coverage`,
  `from_profile`, `from_spots`) and `beam_centre_fit` (`centre`, `dx`, `dy`, `sigma`,
  `rms`, `n`, or null). Coordinates are full-resolution pixels (fast, slow), pixel
  `i` spanning `[i, i + 1)`, rounded to 0.01 px. With both outputs off, the worker
  collects nothing extra: 1000 frames of a 1440² run at the same rate and with an
  identical table as before (2026-11-27).
- **Several input files** (`quicken screen a.nxs b.nxs …`): each is screened in turn,
  with its own models, masks and beam centre, into one set of outputs. The table gains a
  first column `file` (the input's 1-based position on the command line, logged as
  `File N: path` at the start), which `select` can use; with one input it is absent.
  `output.selected` writes a `path:` line before each file's ranges (files with no
  selected images are left out); from a table with a `file` column, the files are named
  `file N:`. `output.overlays` writes a `dataset` record before each file's frames, and
  every record carries `file`. Hot pixels are pooled (decided 2026-11-27): one count
  over all the files, so a pixel is hot if strong on `hot_pixels.fraction` of all the
  frames screened, and `output.hot_pixel_mask` is one mask for them all. The files'
  detectors must then be the same size, checked from the models before any screening
  (`hot_pixels.fraction=None` screens different sizes together). The dataset
  beam-centre estimates are made per file and per pool of files sharing a detector and
  beam (see *Pooling* above). A file's average-background estimate leaves out the hot
  pixels counted so far (this file and those before it), and a pool's leaves out all
  of them. **No NeXus file is
  written:** `output.nxs` and `output.masked_nxs` copy one input, so they are refused
  rather than guessing which. A file given twice is refused, and so are two inputs with
  the same name with `output.images` (the PNGs are named after the input).
- Live progress on stderr: a progress bar (indicatif, cleared when done) when stderr is a terminal,
  otherwise a log line every 2 s, with frames/s and the running count and fraction of
  frames passing `select`.

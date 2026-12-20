# Validation and benchmarking

How quicken is checked against DIALS and against usefulness metrics. The top-level plan is
[PLAN.md](../PLAN.md). See §10, decision 27 for the default parity rule.
The [static refinement checks](quicken-refine-plan.md#native-static-benchmark-on-hdrmx)
require exact flags, assignments and row order and allow floating-point
roundoff in models and predictions. The same section records the five
HDRMX runs and the 10× end-to-end target per dataset. Native rotation indexing
and default (`scan_varying=Auto`) refinement are checked on 15 HDRMX datasets in
[HDRMX validation](quicken-refine-plan.md#hdrmx-validation-on-2026-12-20).

---

## 1. Reference datasets

`DIALS_DATA=/Users/nickd/dials/data/dials_data`, fetched with `dials.data get <name>`:

| Dataset | Use |
|---|---|
| `thaumatin_i03_rotation` | Rotation, Eiger2 XE 16M, 100 images. Primary rotation parity set. Downloaded (304 MB: `thau_2_1.nxs`, `_000001.h5`, `_meta.h5`). |
| `thaumatin_i03_grid_scans` | Two orthogonal grid scans (`thau_3_113.nxs`, 420 images, omega 0°; `thau_3_114.nxs`, 810 images, omega 90°) sharing two data files. Hit/miss classification. Complete and hash-checked (2026-11-27; Zenodo serves ~200 KB/s per connection, so the 3.6 GB of data files were fetched as parallel resumable ranges). One crystal at a fixed orientation, so spots recur at the same pixels between frames. `dials.import` gives each scan one shared goniometer and a scan per image, as in PLAN §4.2. |
| `image_examples/SACLA-MPCCD-*-nexus.h5` | Serial, multi-panel Nexus. Format/import coverage. |
| `image_examples/dectris_eiger_master.h5` | Not NXmx: DIALS reads it with `FormatHDF5EigerNearlyNexus`, and `quicken import` rejects it. Out of scope unless a non-NXmx Eiger format is added. |
| `/Users/nickd/dials/data/i24_albion_ssx` | **Primary serial set.** A real I24 SSX collection (`albion_3055.nxs` + `albion_3055_00000N.h5` + `albion_3055_meta.h5`, 1600 frames). Serial parity, hit-rate checks and the throughput benchmark. |
| `lysozyme_ssx_25keV` | Secondary serial set, if needed. Confirm it is Eiger Nexus first. |

---

## 2. Parity harness

DIALS reference outputs live in `$QUICKEN_REF_DIR` (default
`/Users/nickd/dials/data/quicken_ref`), made by `tools/parity/make_references.sh`. Small
ones are also committed as test fixtures (`crates/*/tests/data`); tests that need the
large ones skip when the directory is absent.

`tools/parity/`: run `dials.import` + `dials.find_spots` (via
`source /Users/nickd/dials/dist/dials`) and quicken on the same input, then diff:

- `.expt`: structural JSON diff with float tolerance.
- Images: `image_hashes.py` records a SHA-256 per frame of dxtbx's `get_raw_data` values
  (little-endian `i32`) plus summary counts; `crates/dx2rs/tests/image_parity.rs` hashes
  quicken's values the same way. References: all 100 thaumatin frames (the test checks 5,
  or all with `QUICKEN_ALL_FRAMES=1`), 15 albion frames, and the two VDS/source
  dtype-mismatch fixtures (`vds_mismatch/`).
- Threshold masks (M5): `threshold_masks.py` records DIALS' strong-pixel masks
  (`DispersionThresholdStrategy` / `DispersionExtendedThresholdStrategy` on
  `get_corrected_data` with `get_mask`, as `dials.find_spots` calls them) for six
  parameter variants; `crates/quicken/tests/threshold_parity.rs` requires identical
  masks from the staged references. **2026-11-27:** identical on thaumatin frames 0, 1,
  50, 99 and albion frames 0, 1, 100, 250, 500, 750, 999, 1000, 1200, 1599.
- Spots (M5): `strong_spots.py` dumps a `dials.find_spots` `strong.refl` per image
  (floats as exact reprs); `crates/quicken/tests/spot_parity.rs` requires the staged
  references to give the same spots, in order, with identical columns. **2026-11-27:**
  albion (`quicken_ref/albion_ssx/strong.refl`, default parameters), the 10 frames above:
  258 spots identical.
- `quicken fs` end to end (M5): `compare_refl.py` reads quicken's and DIALS'
  `strong.refl` through DIALS' decoder and requires the same columns, types and values,
  row for row. **2026-11-27**, default parameters, the `.expt` files from
  `make_references.sh` as input:
  - albion: all 44012 spots on 1600 images identical (and the identifier maps);
    `dials.ssx_index` on quicken's file indexes the same 268 images as on DIALS'.
  - grid scans 113/114 (16M): 27581 and 36630 spots identical except
    `xyzobs.px.variance` on 2 and 1 spots, each with a pixel above 4096: the arm64 FMA
    difference in `sum_sq` (spotfinding §1 step 5), with the larger variance on DIALS'
    side as the fused sum predicts.

  - thaumatin rotation (M6, 3D merge): all 8928 spots on 100 images identical.
    `crates/quicken/tests/rotation_parity.rs` checks the first 12 images (1280 spots
    with `dispersion_extended`, 1161 with `dispersion`, many over several images)
    against `dials.find_spots scan_range=1,12` through quicken's own `.refl` reader.

  These comparisons were rerun after the fused kernels (M7): unchanged. Speed: §4.
- `.refl`: match spots per image by centroid, then compare all columns.
- `screen output.nxs` subsets (M4d): `check_subset.py INPUT SUBSET` compares dxtbx's
  beam, detector, goniometer and scan at the selected frames, and raw pixels (every
  `--every`-th frame and both sides of every gap; `--every 0`: models only). **2026-11-27:**
  albion, 694 frames in 3 mappings and 19 frames in 13 mappings (all 19 compared),
  identical; grid scans `thau_3_113`/`114` (16 and 24 frames; models only, the data files
  are partial), identical, and `dials.import` gives one scan per selected image as on the
  input. Screening the 19-frame subset reproduces the input's table rows exactly.

**Inside xia2.ssx.** xia2's `quicken-backend` branch (in `dist/modules/xia2`, not yet
a PR) adds `spotfinding.backend=quicken`, `indexing.backend=quicken` and
`quicken.executable`: xia2.ssx then runs `quicken find_spots … output.shoeboxes=True`
and `quicken index … output.summary=…` in each batch directory in place of its
in-process DIALS calls, and the rest of the workflow (geometry refinement, integration,
reduction) is unchanged. A unit test there checks the arguments and error handling.
**2026-11-29**, albion with `unit_cell=51.07,51.07,51.07,90,90,90 space_group=I23`:

| Run | Hits | Indexed images (spots) | Integrated | Wall |
|---|---|---|---|---|
| DIALS backends | 698 | 209 (3142) | 3 crystals, 701 refl | 651 s |
| quicken backends | 698 | 203 (3020) | 4 crystals, 771 refl | 60 s |
| DIALS, DIALS' refined geometry | 698 | 209 (3142) | 3 crystals, 701 refl | 262 s (processing) |
| quicken, DIALS' refined geometry | 698 | 209 (3142) | 3 crystals, 701 refl | 34 s (processing) |

The first two differ because each refines its own reference geometry from its own
indexing (173/2576 against 173/2573 indexed in the first geometry batch); given the same
geometry the results are identical. Few crystals integrate because of xia2.ssx's
defaults on these data (`min_spot_size=3`, `max_spot_size=20`: about 15 spots per
indexed image): 206 of the 209 indexed crystals stop at "Too few reflections to
perform refinement" (xia2's minimum is 7) in the ellipsoid integrator, with either
backend. Outside xia2, at `dials.ssx_index` defaults, the
quicken front end gives 246 integrated crystals as DIALS does
([indexing §5](indexing.md#5-validation)).

**Integration backend (2026-11-29).** The branch also has `integration.backend=quicken`
(`quicken integrate` in each batch directory; [integration](integration.md)). albion
with DIALS' refined geometry as above, and `spotfinding.max_spot_size=1000` so that the
crystals have enough spots to integrate:

| Run | Indexed images | Integrated | Wall (whole xia2.ssx) |
|---|---|---|---|
| DIALS backends | 487 | 462 crystals, 83821 refl | 528 s |
| DIALS spots and indexing, quicken integration | 487 | 462 crystals, 83844 refl | 486 s |
| quicken backends | 487 | 462 crystals, 83826 refl | 49 s |

On the DIALS run's own `indexed.expt`/`indexed.refl`, `quicken integrate` gives the same
462 crystals (and the same 25 failures). 460 are identical to DIALS' output, in
intensities, centroids, bboxes and flags. For the other two (images 599 and 718),
`dials.ssx_integrate` run on each crystal alone gives quicken's result. In the xia2 run
its FAST-MCD, drawing from the random state its pool worker had reached, found a
different optimum ([integration §3](integration.md#3-differences-from-dials)). The
merging statistics of all three runs are degenerate (completeness 3–5% at multiplicity
140–230, from data reduction on these data) and are not a useful comparison.

**Reduction backends (2026-12-07, input path 2026-12-10).** The branch has
`scaling.backend=quicken` and `merging.backend=quicken` (bec53ce0; also in xia2's
`merges` octopus, f8961743); the faster input path below is 53e6cca4, on the branch
only. `symmetry.backend=quicken` also exists but needs a `quicken cosym`, which quicken
doesn't have yet. For scaling, xia2 hands quicken the file pairs dials.scale would load:
a pair used whole (the reindexed batches of a final scale) as it is, and a pair of which
only some crystals and rows are used selected and written as its own pair, on `nproc`
processes. It runs `quicken scale` on them with the settings it gives `dials.scale`,
written as PHIL files, so quicken refuses any it doesn't implement, and passes `nproc=`,
quicken scale's thread count. The targeted workflow (`reference=`) does the same per
batch. For merging, it runs `quicken merge` with the settings it gives `dials.merge`;
without `merge_by` grouping quicken reads the scaled files themselves (it applies the
filter, best-cell `d` and `d_min` that xia2's group tables would hold). It reads table 1
from quicken's JSON and merges again at the suggested limit, as with `dials.merge`. CcP
(`proc/reduce/nproc20-experimental-v1/CcP_Fe4_Compound_1-a728feb4`, 21,160 crystals,
19.9 M observations, `nproc=20`, PAL; outputs in `scratch/nickd/xia2-quicken-ccp/`):

| Run | Scaling stage (quicken in it) | Merging stage | Whole `xia2.ssx_reduce` | Peak RSS | Limit |
|---|---|---|---|---|---|
| DIALS backends | 5 h 54 min | 19 min | 6 h 13 min | | 1.59 Å |
| quicken scaling | 18.1 min (4.5 min) | 14.8 min | 36 min | 17.5 GiB | 1.59 Å |
| quicken scaling and merging | 16.5 min (4.5 min) | 1.5 min (`quicken merge` 5 s) | 18.2 min | 15.8 GiB | 1.59 Å |
| the same, 53e6cca4 and threaded quicken (`fast-inputs/`) | 88.5 s (71 s) | 17.8 s (`quicken merge` 7.5 s) | **2 min 20 s** | 4.8 GiB | 1.59 Å |

- The scaled output of every quicken run is identical, in every value, to the
  standalone replay of scale packet 7 on the same job. Its differences from DIALS' scale,
  and those of its merges from DIALS' merges, are therefore the rounding-level ones
  recorded there ([scale parity](quicken-scale-parity.md), "Packet 7: full CcP"). Since
  53e6cca4 its row keys also equal DIALS' (`original_index` per experiment, as
  dials.scale numbers it; xia2's old concatenated input renumbered them).
- `merged.mtz` and `merged_full.mtz` of the last run equal the previous run's (group
  tables) in every column, and table 1 is identical.
- On that one scale, `quicken merge` in xia2 and in-process `dials.merge` agree:
  119/119 checks at the full range and 119/119 at the 1.59 Å cut. Only the
  split-dependent statistics differ, as in
  [merge parity](quicken-merge-parity.md#packet-8-full-size-acceptance-2026-12-06).
- Where the time went before 53e6cca4 (measured again on the 305 slices, 2026-12-10):
  xia2 read and prefiltered the batch files in one process (1.5 min), concatenated them
  (renumbering and extending: 18 s), then called `reset_ids()` on the result, which
  builds and applies a mask over the whole `id` column once per experiment: 21,160 ×
  19.9M rows, about 560 s, quadratic in the size of the data. It then wrote one 3.7 GB
  input (30 s), and after scaling read `scaled.refl` again to write the group table
  (65 s). The concatenation was there only because the backend took over
  `scale_on_batches` after its in-process load for `dials.scale`; quicken scale
  always took several input pairs. What remains of xia2's own time is the input writing (~16 s) and the median
  cell, read from the 57 MB `scaled.expt` in Python (10 s).
- Helsinki's final scale (`Helsinki-fbb0cc06`, the 72 reindexed pairs, 118.8 M rows)
  through `scale_on_batches`: 222 s, 219 s of it quicken's; nothing is rewritten, and the
  output equals the standalone threaded run's. A whole Helsinki job is still dominated
  by DIALS cosym (2 h 54 min in the production run).
- Targeted CcP (`…-811dd884`, `reference=CcP.pdb`, both backends quicken): 52 s, and the
  batch's scale equals the standalone run on xia2's input.

The harness runs in CI wherever DIALS is available. The `fast-feedback-service` `baseline/`
implementations are a second reference for the exact threshold semantics.

---

## 3. Usefulness metrics

For `screen` and non-DIALS algorithms:

- **Hit classification:** the ground truth is `dials.ssx_index` run on every image of
  albion and the grid scans. Report ROC/AUC per candidate score, and agreement with the
  DIALS ≥ 30-spot proxy (this also tests the proxy itself,
  [spotfinding §2](spotfinding.md#2-hit-finding-outputs)).

  Measured by `tools/parity/screen_roc.py`, run by `screen_refs.sh` (truth from `dials.ssx_index` without a
  cell, in `quicken_ref/albion_ssx/`). **albion, 2026-11-27**, `poisson_local` defaults
  (7×7, k = 3, min_count = 2): 268 of 1600 images indexed. With `min_count = 3` (the
  default since the grid-scan results below) the AUCs are unchanged except `n_strong`
  0.859, and the proxy agrees with DIALS' on 100% of images.

  | Score | AUC |
  |---|---|
  | quicken `n_strong` | 0.847 |
  | DIALS `n_spots` (`dispersion_extended`) | 0.833 |
  | quicken `n_spots` | 0.819 |
  | quicken `total_intensity` | 0.817 |

  The ≥ 30-spot proxy: quicken recall 0.918 and precision 0.354, DIALS 0.918 and 0.355.
  They agree on 99.94% of images, and the per-image spot counts have Spearman ρ = 0.93.
  The proxy's low precision is the proxy's, not the threshold's: 448 images with ≥ 30
  spots did not index. Grid-scan ROC is pending their image data.

  Spot size (M4b, adaptive-moment FWHM) classifies better than spot counts: AUC 0.901
  (`fwhm_med`), 0.908 (`fwhm_radial_med`), 0.915 (`fwhm_tangential_med`), 0.896
  (`hfr_med`), ellipticity 0.727; `background` 0.847. Among the 694 images with ≥ 30
  spots, where `n_spots` has no power (AUC 0.504), `fwhm_tangential_med` still has AUC
  0.813. `n_spots >= 30 && fwhm_tangential_med >= 4.5` selects 493 images at recall
  0.858 and precision 0.467.

  **albion is a preferred-orientation sample** (found 2026-11-27). The indexed P1
  cell (44.0, 44.2, 44.3 Å, 109.4°) is a primitive body-centred cubic cell, and the
  pairwise misorientations of the indexed crystals cluster at 0°, 90°, 120° and 180°,
  i.e. cubic symmetry operations. So spots repeat at the same pixels from frame to
  frame: 92% of DIALS' strong spots lie on pixels that hold ≥ 5 spots over the
  dataset, and 99% of quicken's on hits and on misses alike share a 2 px cell with
  another frame's. They are Bragg spots, not hot pixels: a hot-pixel mask learned from
  recurring small spots (tried: 200 sampled frames, ≥ 2% recurrence) raised the
  `n_spots` AUC to 0.866 but cut the FWHM AUCs to ≈ 0.84 by removing real spots, and
  was dropped. The frames with a high background (0.03–0.05 counts/px against 0.007)
  also carry strong azimuthally patchy features at r ≈ 1930 and 2172 px (d 1.59 and
  1.43 Å; up to 170× the background in some sectors, ~1.2× in others); `screen` finds
  rings on 294 frames, none on the low-background ones. Why large spots index better
  here is still open.

  **PAL run 15** (`ue_261126_SFX`, 10 000 stills, 1440 × 1440 u16, unfiltered chunks,
  2026-11-27): median 558 spots per frame, background ≈ 1300 counts/px. Strong on
  ≥ 10/25/50/75/99% of frames: 25 327/19 240/11 785/8 536/572 pixels; 99% of the ≥ 50%
  set touch another, along the detector edges and a vertical stripe from the top edge
  to the beam centre (a beamstop-arm shadow edge?). They are intensity steps, not
  isolated hot pixels. Masking them halves `n_strong` (frame 1: 17 688 → 10 269) but
  hardly moves `n_spots` (median 558 → 575; the filter already rejected those
  components), and a second pass flags 4 347 more, the next layer in from the same
  edges.

  **Grid scans, 2026-11-27** (`quicken_ref/grid_scan_{113,114}/`: `dials.find_spots`
  and `dials.ssx_index` with defaults, `nproc=8`; `screen` defaults with
  `min_count = 3`): 88 of 420 and 147 of 810 images indexed.

  | Score | AUC 113 | AUC 114 |
  |---|---|---|
  | quicken `n_spots` | 0.889 | 0.979 |
  | DIALS `n_spots` | 0.892 | 0.978 |
  | quicken `total_intensity` | 0.874 | 0.964 |
  | quicken `fwhm_tangential_med` (reversed) | 0.860 | 0.918 |

  ≥ 30-spot proxy: quicken recall 0.989/0.973, precision 0.500/0.579; DIALS 0.932/0.905
  and 0.547/0.707; agreement 94%/93%, Spearman ρ 0.86/0.82. With `min_count = 2` quicken
  found ~50 noise spots on empty frames (background ~0.1 counts/px; median 50–53 on
  misses against DIALS' 7–8), so the proxy called 99% of frames hits (precision
  0.21/0.18) while the ranking AUCs were barely lower (0.876/0.944); hence the new
  default (spotfinding §1). **Spot size points the other way here:** hits have *smaller*
  spots (FWHM AUC 0.08–0.14 unreversed), where on albion larger spots index better, so
  spot size is not a fixed-direction hit score.
- **Spot recall and precision** against DIALS `dispersion_extended`, matching spots by
  centroid within 1.5 px, plus a rank correlation of per-frame spot counts.
- **Beam centre:** truth is the centre after `dials.refine` on the reference sets. Shift
  the header centre by known amounts (0–20 px, `geometry.fast_slow_beam_centre`) and
  measure how much `screen` recovers. Synthetic (`quicken-screen` `rings` and `beam`
  tests, 2026-11-27): a continuous ring (σ 1.5 px, 3 counts on 2, Poisson) with a
  (5, −3) px offset is recovered to 0.1 px; two ice rings 17 px apart with a (−8, 6)
  offset to 0.1 px; two spotty rings (40 spots each among 800 random) with (−3, 4) to
  0.2 px; and over 300 frames of 60 spots, virtual powder and point symmetry recover
  (6, −5) to 0.01 px. No false rings on flat Poisson frames or on 1500 random spots.
  On the reference sets it is not yet measurable: albion's rings are patchy arcs in
  the detector corners that give no ring fit (a +8, −5 px shift was not recovered
  before the fit-quality limits were added), its preferred orientation rules out the
  dataset estimates (96% recurring spots), and `thaumatin_i03_rotation` is one
  crystal. The grid scans are one crystal too (38–45% of spots recur; `screen` declines
  a dataset estimate), so a serial set with ice or random orientations is still needed.
  **2026-12-11, dials_data `lysozyme_ssx_25keV`** (Eiger2 9M CdTe, 420 mm, 25 keV, 1000
  stills, 820 with ≥ 30 spots, no rings): reference centre from `dials.refine` (detector
  free) of the 32 crystals `dials.ssx_index` indexes with the header geometry:
  (+2.63, +0.45) px from the header (1595, 1692); with it 50 frames index, RMSD X 3 → ~1 px.
  `screen`'s point symmetry gave (+3.50, −11.00) ± 0.25 px: fast within 0.9 px, **slow
  11.5 px off** (0 frames index there), with an uncertainty that hides it. The cause:
  one 2×2 cell at (1596, 1680) held 949 of the 116,534 spots (0.8%; a fixed feature near
  the beam on almost every frame), and its spots reflect onto themselves when the
  candidate centre sits on them, in both halves alike. Fixed by leaving out recurrent
  cells and spots near the header centre (spotfinding §4): `quicken screen` now gives
  (+2.75, +0.00) ± 0.25 px, 0.47 px from the reference (about 2σ: the even/odd σ is
  still optimistic, as it can't see systematic error); `quicken-screen`'s
  `point_symmetry_ignores_a_fixed_cluster_near_the_beam` covers it. The ring,
  background and virtual-powder estimates rightly declined (no rings).
  `dials.search_beam_position` gave nothing usable: it refuses a still sequence (one
  imageset, one reflection table per experiment), its default method finds no solution
  on single frames (20/20), and `midpoint`/`maximum`/`inversion` on pooled spots give
  (+33, +212), (−59, −11), (+76, −61) px. Only 5% of the hits index even with the
  refined geometry, so this set is a weak reference for anything beyond the centre.
  **Rotation (2026-12-11).** quicken sim CuNiR (2BW4) on an Eiger2 4M at 150 mm, 0.5°
  images, true centre (1009, 1106), header set to (1003, 1110) so (+6, −4) is right:
  point symmetry gives exactly (+6.00, −4.00) for 30°, 90°, 180° and 360° sweeps, and
  (+14.5, −3.5) ± 8.6 at 10° (now declined below 20°). Virtual powder gave (+5.73, −4.02)
  at 180° and (+5.95, −3.89) at 360°, none below. Real: 8BXT (DLS i04 Eiger 16M, 360°,
  header off by (−0.17, −0.17) from `dials.refine` in the HDRMX baseline), header set
  (−6, +4) from it so (+5.83, −4.17) is right: point symmetry (+6.00, −3.75) ± 0.18,
  0.45 px off; virtual powder (+12.12, +0.26) ± 0.07, 7.6 px off, and the consensus took
  it on the conflict (smaller σ). So rotation data uses point symmetry only (spotfinding
  §4). Real header offsets, unshifted (HDRMX, with Eiger filewriter data now read):
  9S04 (MAX IV Eiger 16M, 360°) refined (−4.92, −0.21), point symmetry (−5.25, −0.25)
  ± 0.12, 0.33 px off; 9XYK (NSLS-II Eiger 9M, 360°) refined (+0.46, +0.11), point
  symmetry (+0.50, +0.00), 0.12 px off. On 9S04 the average background took accumulated
  Bragg spots for 19 "rings" (RMS 38 px, ± 5.8 px): it should not run, or should mask
  spots, on rotation data. 36GK (+2.30, +5.19) is a pre-NXmx Eiger file quicken does
  not read (ingest §3). Open: the consensus preferring the smaller σ on a conflict,
  which trusts the even/odd σ against systematic error.
- **FWHM:** synthetic Gaussian spots with known σ, Poisson noise and random sub-pixel centres.
  Measure bias curves, especially for σ < 1 px. Measured (`quicken-screen` `shape` tests, 2026-11-27):
  strong-pixel moments are truncated by the threshold (FWHM −22% at σ = 1 px, −43% at
  2, −74% at 3), so `screen` uses adaptive Gaussian-weighted moments on the
  background-subtracted frame: within 0.6% for σ = 0.7–2 px (−2.4% at σ = 3), and within
  0.3% for σ = 1–2 with a 1 count/px background and Poisson noise. About a quarter of
  σ = 0.7 spots do not converge, and sub-pixel spots (σ ≤ 0.5) are out of reach. The
  half-flux radius (against FWHM/2): +6.3% at σ = 0.7, +2.9% at 1, +1.0% at 1.5, +0.2%
  at 2, −3.3% at 3 (the FWHM's own bias there); within 3% for σ = 1–2 with noise.
- **Rings:** synthetic frames with ring fragments + Bragg spots + noise (above). Real
  ice and calibrant data are still to be found: `dials_data`'s powder sets
  (`aluminium_standard`, MRC) are not Nexus. On albion, a z ≥ 8 profile threshold gave
  13 rings on ~800 blank frames (z ≤ 12.5), so it is 13.

---

### PAL Rayonix find-spots threshold comparison

On 2026-11-30, replayed batch 01 (1,000 images each) of four production
`quicken-v1` jobs. Both thresholds used the same imported experiment,
panel gain 0.6 and pedestal 10, external and resolution masks, 3–20 pixel
spot-size filter, `label_3d`, and shoebox output. Each pair used the same
`quicken index` binary and production arguments (minimum 10 spots, up to
three lattices, and the job's known cell and space group). Both stages used
20 threads. Poisson used the default threshold parameters.

| Job workdir | Indexed, dispersion | Indexed, Poisson | Both | Dispersion only | Poisson only |
|---|---:|---:|---:|---:|---:|
| `0000635-28fb0913` | 143 | 195 | 117 | 26 | 78 |
| `0000678-96b5af51` | 35 | 11 | 1 | 34 | 10 |
| `0000702-1b36722d` | 106 | 111 | 86 | 20 | 25 |
| `0000731-795a67aa` | 290 | 318 | 249 | 41 | 69 |
| Total | 574 | 635 | 453 | 121 | 182 |

Poisson found fewer spots (700,917 vs 870,462), but yielded more indexed
lattices (774 vs 700) and reflections (93,367 vs 80,213) in aggregate. All
4,000 images passed the 10-spot cutoff with either method. The weak run 678
lost most of its indexed images with Poisson.

For the 453 jointly indexed images, comparing first lattices, the median
paired Poisson-minus-dispersion change was +11 indexed reflections,
+0.003 px in X RMSD, −0.022 px in Y RMSD, and −0.0015° in ΔΨ RMSD.
At least one lattice pair agreed within 1° on 438 of the 453 images
after accounting for the known cell's metric symmetry. The median
first-lattice misorientation was 0.048°. These are indexing outcomes and
fit diagnostics. The experiment ended at indexing.

Wall time per input image across the four paired runs:

| Stage | Dispersion extended | Poisson local |
|---|---:|---:|
| Find spots | 31.5 ms | 22.6 ms |
| Index | 41.6 ms | 48.5 ms |
| Combined | 73.0 ms | 71.1 ms |

Each method ran once per batch on the same shared host, alternating the
order across batches. The timings include command setup and output writing.
The large indexing time increase on run 678 accounts for the pooled indexing
slowdown.

#### Fused Poisson reader, threshold and labeller

Replayed the same 1,000-image batches from runs 635 and 731 twice, with
20 threads, alternating scalar/fused order. Both datasets store 1440 × 1440
uncompressed 16-bit frames. Each comparison matched all reflection-table
attributes and stored dataset chunks byte for byte, including shoeboxes.
Unit tests also exercised the reader on bitshuffle/LZ4-compressed 16-bit
and 32-bit fixtures with partial blocks and raw tails.

| Run | Repeat | Scalar wall | Fused wall | Scalar peak RSS | Fused peak RSS |
|---|---:|---:|---:|---:|---:|
| 635 | 1 | 32.36 s | 5.22 s | 1,023 MiB | 213 MiB |
| 635 | 2 | 16.51 s | 4.39 s | 1,610 MiB | 214 MiB |
| 731 | 1 | 15.01 s | 23.88 s | 1,609 MiB | 195 MiB |
| 731 | 2 | 14.86 s | 3.94 s | 1,613 MiB | 192 MiB |

The first command to read each run took longer, consistent with shared
storage and cache warm-up. On the second repeats the fused path was
3.8× faster on both runs. Across all four comparisons, combined wall
time was 78.7 s for scalar and 37.4 s for fused. This measures find-spots
through reflection writing. Compressed-input throughput remains unmeasured.

#### Where PAL Poisson indexing spends its time

Replayed batch 01 of runs 635 and 678 with fused Poisson spotfinding
and the same 20-thread indexing settings as above. Per-image indexing
summaries agreed with the earlier replay apart from generated identifiers.
The reflection handoff was measured by timing the strong-reflection
write and its subsequent read in the indexing process.

| Run | Strong table write | Strong table read | Original indexing wall | Indexed images |
|---|---:|---:|---:|---:|
| 635 | 0.246 s | 0.209 s | 29.07 s | 195 |
| 678 | 0.223 s | 0.235 s | 98.05 s | 11 |

Worker elapsed times add up across parallel attempts. Basis search
accounted for about 95% of each batch's worker time. These basis and
refinement totals include attempts at additional lattices.

| Run | Worker time | FFT basis | Grid basis | Candidate selection | Candidate and joint refinement |
|---|---:|---:|---:|---:|---:|
| 635 | 544.7 s | 199.8 s | 317.4 s | 21.2 s | 6.1 s |
| 678 | 461.9 s | 198.2 s | 239.9 s | 23.2 s | 0.5 s |

Run 678's first eight frames each had roughly 7,100–7,200 spots. They
consumed 86.9 worker-seconds and all failed. Although run 678 used less
total worker time than run 635, work on its early frames formed a long
tail. Failed method attempts accounted for 358.5 worker-seconds on run
635 and 457.8 on run 678. The grid fallback also delivered 122 of the
195 indexed images on run 635 and 10 of the 11 on run 678.

Dispatching frames by descending spot count and letting workers pull one
frame at a time brought run 678's indexing wall time from 98.05 s to
20.65 s, and run 635's from 29.07 s to 28.56 s. The replays used the
same strong-reflection files. Per-image summaries matched exactly after
excluding generated identifiers, and indexed reflection dataset chunks
matched byte for byte. These are single replays on the shared host.

#### AVX2 real-space grid scoring

Replayed the same two 1,000-image batches at 20 threads with load-balanced
scheduling, alternating the scalar and AVX2 run order. Both versions
read the same strong-reflection files. Each batch's per-image summaries
matched apart from generated identifiers, and the indexed reflection
dataset chunks matched byte for byte.

| Run | Scalar indexing wall | AVX2 indexing wall | Scalar grid basis worker time | AVX2 grid basis worker time |
|---|---:|---:|---:|---:|
| 635 | 29.20 s | 13.36 s | 331.9 s | 29.1 s |
| 678 | 21.82 s | 11.24 s | 235.7 s | 21.7 s |

The wall timer covers parallel indexing. Grid basis times sum elapsed
worker time across calls, including repeated searches for further
lattices. These are single paired replays on the shared PAL host.
FFT basis search accounted for about 79–80% of the remaining summed
attempt time.

#### FFT basis search buffer and peak selection improvements

Replayed the same two 1,000-image batches at 20 threads, twice per build
with the run order reversed on the second pair. Both builds used
load-balanced scheduling and AVX2 grid scoring. All four comparisons
matched the indexed reflection dataset chunks byte for byte and matched
the per-image summaries apart from generated identifiers.

| Run | Original indexing wall | Optimized indexing wall | Original FFT basis worker time | Optimized FFT basis worker time |
|---|---:|---:|---:|---:|
| 635 | 12.56–13.34 s | 7.13–8.62 s | 195.8–207.5 s | 87.3–107.4 s |
| 678 | 10.50–11.65 s | 5.76–6.75 s | 166.1–185.5 s | 72.4–85.7 s |

The wall timer covers parallel indexing. FFT basis time sums elapsed
worker time across attempts. The mean indexing wall time fell by 39%
on run 635 and 44% on run 678. The replays used the shared PAL host.

#### Batched directional FFT projections

Replayed the same two 1,000-image batches at 20 threads, twice per build
with reversed run order. Repeated the comparison with both builds pinned
to the same 20 PAL CPUs. Every comparison matched the indexed reflection
dataset chunks byte for byte and matched the per-image summaries apart
from generated identifiers.

| Run | CPU affinity | Single-direction indexing wall | Four-direction indexing wall |
|---|---|---:|---:|
| 635 | Default | 7.67–7.74 s | 7.07–7.85 s |
| 678 | Default | 5.97–6.55 s | 5.93–6.16 s |
| 635 | Pinned | 9.67–9.80 s | 8.33–10.08 s |
| 678 | Pinned | 5.73–6.67 s | 5.60–6.71 s |

A standalone synthetic loop with 128 or 512 reflections sped up projection
and extrema calculation by about 5×. On the shared-host indexing replays,
the mean wall time fell by 1–5% across the four settings, with individual
pairs moving in both directions.

#### Integration after Poisson and dispersion spotfinding

Replayed the saved indexed tables for batch 01 of PAL runs 635 and 678
with the same production ellipsoid `simple6` integration settings and
20 threads. Each batch contains 1,000 raw images. Two replays per threshold
used opposite orders. Both repeats produced identical reflection dataset
chunks. The profiler also matched the uninstrumented binary byte for
byte on the run 635 Poisson input.

| Run | Threshold | Input images | Output images | Crystals out / in | Summation-integrated reflections | Pool ms/raw image | Pool ms/input image | Command wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 635 | Dispersion extended | 143 | 123 | 154 / 184 | 604,982 | 4.79 | 33.5 | 6.57 s |
| 635 | Poisson local | 195 | 184 | 237 / 256 | 806,019 | 6.21 | 31.8 | 8.18 s |
| 678 | Dispersion extended | 35 | 13 | 14 / 38 | 144,105 | 3.03 | 86.6 | 3.57 s |
| 678 | Poisson local | 11 | 6 | 6 / 11 | 40,537 | 1.56 | 141.4 | 1.80 s |

Output images have at least one summation-integrated reflection. Reflection
counts use the summation success flags, since output tables also carry
failed predictions. The pool timer includes image reads and integration.
The command timer also includes setup and output. Timing values are
means over the two replays.

| Run | Threshold | Read and decode | Preprocess | Ellipsoid refinement | Prediction | Final integration |
|---|---|---:|---:|---:|---:|---:|
| 635 | Dispersion extended | 3.18 s | 37.34 s | 1.98 s | 11.64 s | 28.44 s |
| 635 | Poisson local | 1.50 s | 50.57 s | 2.59 s | 17.39 s | 39.19 s |
| 678 | Dispersion extended | 9.89 s | 0.91 s | 0.04 s | 1.30 s | 21.02 s |
| 678 | Poisson local | 1.04 s | 0.28 s | 0.01 s | 0.44 s | 4.35 s |

The phase times sum elapsed time across workers and can exceed batch
wall time. Shared-storage effects and the different input frames make
the read times unsuitable for attributing a speed difference to the threshold.

Run 635 integrated 116 images in common. Matching refined crystal
orientations within 1° modulo the known cell's metric symmetry gave
128 matched crystals on 110 images. Relative to dispersion, Poisson's
median paired change was +0.39 in per-crystal mean I/σ and −551
summation-integrated reflections. Poisson produced more total
summation-integrated reflections by keeping more crystals. Run 678
retained only one common integrated image, so this comparison does not
establish intensity quality there. The replays ended before scaling and
merging.

#### Plain dispersion comparison

Replayed the same two 1,000-image batches with
`spotfinder.threshold.algorithm=dispersion`, the original production masks,
detector corrections, geometry, spot filter, indexer and integration
parameters, and 20 threads. Extended dispersion and Poisson integration
results are given above.

| Run | Spots found | Indexed images | Integrated images | Summation-integrated reflections |
|---|---:|---:|---:|---:|
| 635 | 198,567 | 191 | 179 | 758,029 |
| 678 | 205,065 | 13 | 4 | 31,710 |

The first plain dispersion spotfinding timings were 23.8 and 31.3 s for
runs 635 and 678. Later repeats took 20.1 and 14.0 s, respectively.
Extended dispersion replayed on the same build between those passes,
taking 17.0 and 17.2 s. Times cover the spotfinding pool on the shared
host. The two runs give mixed timing results and the replays do not
establish a general speed advantage for plain dispersion.

#### Fused gain- and pedestal-corrected extended dispersion

Replayed batch 01 of PAL runs 635 and 678 at 20 threads, twice per build
with opposite run orders. Both inputs used gain 0.6 and pedestal 10.
Every pair matched all reflection-table attributes and stored HDF5
dataset chunks, including the shoeboxes.

| Run | Repeat | Whole-frame wall | Fused wall | Whole-frame peak RSS | Fused peak RSS |
|---|---:|---:|---:|---:|---:|
| 635 | 1 | 22.81 s | 5.44 s | 1,816 MiB | 324 MiB |
| 635 | 2 | 18.09 s | 5.50 s | 1,892 MiB | 322 MiB |
| 678 | 1 | 18.05 s | 4.88 s | 1,847 MiB | 254 MiB |
| 678 | 2 | 18.08 s | 4.67 s | 1,866 MiB | 255 MiB |

Total command time fell from 77.0 s to 20.5 s, a 3.8× speedup
across four 1,000-image replays on the shared host. This compares the
same `dispersion_extended` threshold, with decoding, masking, spot
measurement and writing enabled. The PAL frames were uncompressed.
Both paths used double precision in corrected threshold calculations.

#### Raw integer moments prototype

Compared release builds of the fused f64 path at `a262bf9` and the
`experimental-integer-moments` build on `corrected-integer-prototype`
(kernel commit `bd8b5dd`). Both used batch 01, gain 0.6, pedestal 10
and 20 threads on the same PAL host. Each build ran twice per batch after
warm-up, alternating both the build order within each pair and the run
order between repeats. Wall time includes writing the reflection table
and shoeboxes. Peak RSS is from GNU `time`.

| Run | Repeat | Fused f64 wall | Integer wall | Fused f64 peak RSS | Integer peak RSS |
|---|---:|---:|---:|---:|---:|
| 635 | 1 | 5.14 s | 5.19 s | 324 MiB | 310 MiB |
| 635 | 2 | 4.81 s | 5.17 s | 324 MiB | 314 MiB |
| 678 | 1 | 4.44 s | 5.15 s | 254 MiB | 251 MiB |
| 678 | 2 | 4.16 s | 4.71 s | 255 MiB | 251 MiB |

Across the four replays the f64 build took 18.55 s and the integer
build took 20.22 s. A separate dual-kernel run compared the ordered
strong pixels and their component membership before the spot filters.
The saved shoebox data and masks differed on all 1,000 frames of each run.

| Run | Frames with strong-pixel differences | Strong pixels removed | Strong pixels added | Fused f64 reflections | Integer reflections |
|---|---:|---:|---:|---:|---:|
| 635 | 1,000 / 1,000 | 0 | 8,113,623 | 277,588 | 223,651 |
| 678 | 1,000 / 1,000 | 15,288 | 3,201,901 | 180,372 | 155,500 |

The prototype accumulates raw sums and squares in 64-bit row buffers.
Cumulative rows wrap modulo 2⁶⁴, with a trusted-range and window-area
check to ensure each extracted signed sum and unsigned square sum fits.
It applies gain and pedestal to the extracted moments before the f64
tests. The synthetic zero-sum test demonstrates one way this changes
classification: a window whose raw mean equals the pedestal has an exact
corrected sum of zero, while the f64 prefixes can round it below zero.
The background test checks that sign before erosion. The production implementation retains f64 moments.

#### Exact f64 kernel follow-ups

Replayed PAL batches 635/01 and 678/01 with gain 0.6, pedestal 10,
20 threads and shoebox writing enabled. Each comparison used two replays
per batch in alternating order, with the `a262bf9` kernel and a candidate
in one release probe binary (final crate built with `-C lto=off`).
Wall time includes reading and writing. The timed reflection-table
attributes and stored HDF5 chunks matched, and separate dual-kernel
replays matched the ordered strong pixels and component membership on
all 2,000 frames for each candidate.

| Candidate | Fused f64 wall, four replays | Candidate wall, four replays | Wall change |
|---|---:|---:|---:|
| Byte erosion | 17.45 s | 18.19 s | +4.3% |
| Decode and moment-write fusion | 17.85 s | 17.99 s | +0.8% |
| AVX2 dispersion windows | 17.99 s | 16.80 s | -6.6% |
| AVX2 dispersion windows, repeat | 18.55 s | 16.70 s | -10.0% |
| Split moment layout with scalar SIMD override | 17.87 s | 18.86 s | +5.6% |
| AVX2 dispersion and final strong tests | 18.09 s | 16.71 s | -7.6% |
| AVX2 dispersion windows with original scalar fallback | 17.63 s | 18.08 s | +2.6% |
| AVX2 dispersion windows with original scalar fallback, repeat | 17.99 s | 17.32 s | -3.7% |

Byte erosion replaced prefix counts with separable byte ANDs for small
radii. Fused decode updated the moment prefixes in the pixel ingest loop.
Neither improved wall time across the two runs. AVX2 parallelized four
dispersion windows in the row interior while retaining the f64 operation
grouping and scalar edge tests. The final strong-pixel test evaluates
relatively few windows, and giving it a separate AVX2 pass did not improve
on vectorizing dispersion alone. Splitting the moment layout regressed
the forced-scalar replay. The version with separate dispatch matched
ordered strong pixels for both PAL batches with SIMD forced off.
The AVX2-dispatched version with the original scalar fallback returned
mixed timings, from a 2.6% slowdown to a 3.7% speedup.

| Run | Replay | Fused f64 wall | AVX2 with fallback wall | Fused f64 peak RSS | AVX2 with fallback peak RSS |
|---|---:|---:|---:|---:|---:|
| 635 | 1 | 4.56 s | 4.84 s | 325 MiB | 320 MiB |
| 635 | 2 | 4.43 s | 4.47 s | 325 MiB | 322 MiB |
| 678 | 1 | 4.36 s | 4.50 s | 254 MiB | 254 MiB |
| 678 | 2 | 4.28 s | 4.27 s | 255 MiB | 253 MiB |

#### Dispersion-only AVX2 release replay

Applied the dispersion-only prototype in `93c452f`. It uses the split
moment buffers in the corrected extended-dispersion path, including for
the scalar fallback. The final strong-pixel comparison remains scalar.

Compared separate standard release builds of `a262bf9` and `93c452f`
with the same PAL batches and settings as above. Reflection-table
attributes and stored HDF5 chunks, including shoeboxes, matched in all
four pairs. Total command wall time was 18.68 s for the baseline
and 15.83 s for dispersion-only AVX2.

| Run | Replay | Baseline wall | AVX2 wall | Baseline peak RSS | AVX2 peak RSS |
|---|---:|---:|---:|---:|---:|
| 635 | 1 | 5.45 s | 4.13 s | 324 MiB | 320 MiB |
| 635 | 2 | 4.53 s | 4.13 s | 324 MiB | 320 MiB |
| 678 | 1 | 4.41 s | 3.73 s | 254 MiB | 251 MiB |
| 678 | 2 | 4.28 s | 3.83 s | 255 MiB | 252 MiB |

## 4. Benchmarks

`quicken bench` (M4c) is the cross-machine benchmark. It is part of the one binary, so
any build can run it:

```
quicken bench                                # synthetic Eiger2 16M u16 frames
quicken bench data.nxs "threads=1 8 32"      # real data, chosen thread counts
quicken bench a.json b.json c.json           # compare results side by side
```

- **Kernels**, on one thread over single frames: `read_raw`, `decode` (plus
  `decode.block_index` and `decode.unshuffle_only`; LZ4 ≈ decode − unshuffle), the fused
  `poisson_local` threshold + label, each staged reference stage (`reference=False`
  skips them), and `filter`. Each timed frame also checks that the fused kernel equals
  the reference, and stops on a difference.
- **Rotation kernels** (`rotation.kernels`), on one thread: the rotation integrator's
  `mask_plane`, GLM background, forward transform and profile fit, each with its staged
  scalar reference, over `rotation.boxes` deterministic synthetic shoeboxes on a
  9XYK-like sweep (Eiger 9M with parallax at 200 mm, 0.2° images). Each timing is one
  pass over every box (`rotation.repeats` passes); a box whose output bits differ from
  the reference stops the run. Results go to `rotation` in the JSON, and `compare`
  lists them with the frame kernels.
- **Pipeline:** the `screen` pipeline at several thread counts, as frames/s, with
  per-frame CPU time in read, decode, kernel and post.
- **Results JSON** (default `quicken-bench-<host>-<UTC>.json`): machine (CPU model,
  detected SIMD features, cores, memory, OS), build (git commit, rustc, target, profile,
  HDF5), backend and SIMD level, data, kernels, pipeline. `schema` is bumped on
  incompatible changes; JSON Schema in [formats §6](formats.md#6-quickens-own-json-outputs-and-their-schemas). GPU backends will add their device and driver here.
- Synthetic frames (`synthetic.size`, `.pixel_type`, `.spots`) are generated in memory
  and encoded with bitshuffle/LZ4, so machines without the data can run it. `read_raw`
  is then a memory copy.

Baseline, scalar code, M3 Pro, 2026-11-27: synthetic 16M u16, decode 31 ms (22 ms of it
the bit transpose), fused threshold + label 114 ms; pipeline 54 frames/s on 12 threads.
albion (9M u32): decode 34 ms, fused 63 ms; 83 frames/s on 12 threads.

M7, first pass (M3 Pro, 2026-11-27; aarch64 only, x86 deferred until we run there):
NEON unshuffle, a `Classifier` instead of a per-pixel map call, row passes with doubling
window sums, byte-flag labelling (docs/spotfinding.md §3.2). albion: decode 14.7 ms
(bit transpose 6.8), fused 22 ms, `screen` post-processing (shapes, rings) 6.3 ms;
pipeline 181 frames/s on 12 threads. Synthetic 16M u16: decode 14 ms, fused 45 ms;
123 frames/s. Tried and dropped: inlining the row passes into one loop (kernel 2×
slower: worse vectorisation) and a per-16-pixel candidate pre-check before the f64
strong test (albion 22 → 28 ms, synthetic 45 → 72 ms). Next: LZ4 (≈ 8 ms), `u16`
window counts, the f64 strong test (largest pass), fusing ingest with the column
update, and the post-processing.

M7, `fs` (M3 Pro, 2026-11-27): fused `dispersion` and `dispersion_extended`
(`cpu::dispersion`, docs/spotfinding.md §3.2), bit-identical to the staged references
(unit tests; `bench` checks every timed frame). One thread, thaumatin 16M u16 frame:
decode 21 ms, fused `dispersion` 91 ms, `dispersion_extended` 134 ms (staged
reference 295 ms; first fused version 359 ms), labelling 0.1 ms, measurement 0.04 ms.
What mattered: re-slicing every row pass's inputs to one length (bounds checks had
kept the strong tests scalar: 40 → 19 ms), running-sum horizontal windows (doubling
over three arrays, two of them `i64`, is memory-bound here: 115 → 23 ms), one fused
add/subtract pass per column update, the erosion as byte ANDs instead of counts
(32 → 6 ms), and evaluating stage C's test only on core pixels. Tried and dropped:
per-row contributions computed once into a ring (more traffic than recomputing), and
a table for `√(2(n−1))` (no gain once vectorised).

`quicken fs`, 12 threads, default parameters, before → after the fused kernels:
thaumatin rotation 7 → 50 images/s, 5 GB → 670 MB peak (one thread: 3 → 7 images/s);
albion 40 → 92 images/s, 610 MB; grid scan 114 16 → 59 images/s, 5.8 GB → 670 MB.
`dials.find_spots` (`nproc=8`): thaumatin ~3 images/s, albion ~7.

`i32` Σv in the fused DIALS thresholds where the window allows (spotfinding §1 step 2;
M3 Pro, 2026-11-27): on a 4148 × 256 band, `dispersion` 5.4 → 4.5 ms and
`dispersion_extended` 7.3 → 5.8 ms, from the column slides (Σv² slide 5.0 → 2.8 µs a
row); the running-sum windows are unchanged (serial chains, not bandwidth). `quicken
fs`, 12 threads: thaumatin 50 → 66 images/s, albion 92 → 108, grid scan 113 59 → 69,
outputs unchanged against DIALS. Tried and dropped: root-free strong tests (compare
squares with a 2⁻⁴⁰ margin, the exact test only near the threshold; strong test 6.6 →
10.5 µs a row): the NEON `fsqrt.2d` is cheap, the extra multiplies are not.

Single images split across threads (row bands and parallel decode, spotfinding
§3.2; M3 Pro, 12 threads, 2026-11-27), thaumatin sub-sweeps (`dials.import
image_range=1,n`), images/s before → after, `dispersion_extended` / `dispersion`:
1 image 8 → 45 / 10 → 57; 4 images 30 → 56 / 37 → 62; 12 and 100 images unchanged
(one band). Outputs identical to the unsplit runs and, for the full sweep, to DIALS.

`criterion` micro-benchmarks (M7), for kernel development, on synthetic data (the
`quicken-spotfinder` `synthetic` frames `quicken bench` also uses):

```
cargo bench -p quicken-codecs --bench codecs [-- <filter>]
cargo bench -p quicken-spotfinder --bench kernels [-- <filter>]
```

- `codecs`: the unshuffle and shuffle of one bitshuffle block at each SIMD level
  (`scalar`, `neon`, `avx2`, `avx512`), the CBF byte-offset decoder, and LZ4 alone, the block index and the whole
  decode of a 4148 × 256 band, for u16 and u32.
- `kernels`: each fused row pass on one 4148-pixel row (cache-resident, as inside the
  fused kernels): `ingest` (classifier and map), the `poisson_local` and `dispersion`
  column updates, windows and strong tests, the erosion's `and_along`, then the
  labeller and the whole fused kernels on a 4148 × 256 band. The row passes are
  reached through `cpu::passes` (hidden, not a stable API).

Baseline (M3 Pro, 2026-11-27), u16: unshuffle 6.8 µs scalar / 1.3 µs NEON per 8 KiB
block; band decode 1.0 ms (LZ4 0.63). Per row: ingest 2.0 µs (map 5.1), `poisson_local`
column update pair 2.4, each window 1.6, strong test 3.8; `dispersion` strong test 6.7,
Σv² slide pair 5.0, Σv² window 4.6 (`i64` Σv; the `dispersion` passes run at both
widths). Band: labelling 0.19 ms, fused `poisson_local` 3.4 ms, `dispersion` 5.4,
`dispersion_extended` 7.3 (before `i32` Σv, below). u32 is within a few per cent,
except decode (1.8 ms).

M7, x86-64 (2026-11-28): Xeon E5-2697 v4 (Broadwell, AVX2, no AVX-512; 2 × 18 cores,
72 threads), RHEL7. Runtime dispatch to x86-64-v3 (`quicken_accel::multiversion!`),
the AVX2 unshuffle, and two x86-only choices (direct window sums, the root-free
`dispersion` strong test; spotfinding §3.2). `quicken bench` synthetic 16M u16, before
(SSE2 baseline build) → after: decode 62 → 27 ms; fused `poisson_local` 105 → 70 ms,
`dispersion` 197 → 127, `dispersion_extended` 222 → 155; `screen` pipeline 5.6 → 10.7
frames/s on one thread, 139 → 267 on 72. Recompiling everything for x86-64-v3
(`-C target-cpu`) alone gave 164: the gains past that are the unshuffle and the
algorithm changes. Criterion, per 8 KiB block: unshuffle 11.1 µs scalar → 1.9 AVX2
(u32 2.4); band decode 3.7 → 1.2 ms, now mostly LZ4 (0.7). Per row: windows 6–10 →
1.3–4.6 µs. `fs` and `screen` outputs identical at `QUICKEN_SIMD=scalar` and `avx2`
(PAL run 200, 1000 frames). Tried and dropped: one fused add/subtract pass for the
`poisson_local` column sums (3%, not worth a second path); the root-free test for
`dispersion_extended`'s non-background flags (no gain). Measuring here: pin criterion
to one core (`taskset`) and compare whole fused kernels over alternating runs; single
row passes vary by up to 30% between processes.

Second x86 pass, guided by `perf` (same machine, 2026-11-28): ingest runs of in-interval
pixels skip the special values (3.7 → 1.5 µs a row), and a root table for the
non-background flags (8.6 → 6.4 µs a row). Pinned to one core, `quicken bench`:
`poisson_local` 70 → 54 ms, `dispersion` 127 → 120, `dispersion_extended` 155 → 138;
pipeline 280 frames/s on 72 threads. Outputs unchanged (PAL run 200, both levels).
Tried and dropped: the root table in `dispersion`'s strong test (the loop no longer
vectorised: 17 → 27 µs a row). Remaining profile (one thread, synthetic 16M u16) is
flat: the dispersion windows, strong test, ingest and slides at 7–11% each; the
windows are fully vectorised (W − 1 adds a value); unshuffle 4%, LZ4 3%.

AVX-512 (2026-12-18), Xeon W-2275 (Cascade Lake, 14 cores, 28 threads; AVX-512
F/BW/CD/DQ/VL, frequency drops for 512-bit code). `quicken bench`, synthetic 16M u16,
one thread pinned, at `QUICKEN_SIMD` scalar / `avx2` / `avx512`: decode 58.1 / 17.7 /
17.1 ms (unshuffle 49.3 / 9.8 / 7.6), fused `poisson_local` 52.7 / 41.3 / 26.7,
`dispersion` 148.6 / 100.7 / 60.6, `dispersion_extended` 135.0 / 87.7 / 83.6 (before
the direct non-background roots at AVX-512, spotfinding §3.2); pipeline 9.0 / 16.3 /
21.6 frames/s. All threads, two alternating runs each: AVX2 205 and 249 frames/s on
14 and 28 threads, AVX-512 261 and 319, so the frequency drop does not cancel the
gain and AVX-512 stays the default. Criterion per row (u16, `i32` Σv), AVX2 → AVX-512:
strong test 12.8 → 5.6 µs, Σv² slide pair 2.7 → 1.7, non-background 5.7 → 5.7 (3.5
with direct roots), windows unchanged (2.9, 1.7). `fs` (28 threads) on 9RP2 (CBF, 1800
images) and 8BXT (Eiger, 720 images): `strong.refl` byte-identical at scalar, AVX2 and
AVX-512; 2.69 → 2.24 s and 8.49 → 6.83 s from AVX2 to AVX-512. `index` on
`cunir_serial_processed` with a cell (both `fft1d` and the real-space fallback):
identical `indexed.refl` and models at all three levels.

`fs` `poisson_local` kernels (2026-12-18, same W-2275; spotfinding §3.2). Criterion
`fused/*/poisson_components` (4148 × 256 band, u16, one core pinned, alternated with
a build of the previous commit), previous / scalar / AVX2 / AVX-512: sparse synthetic
frame (background 0–2) 3.37 / 3.37 / 3.02 / 3.10 ms; `_bg10` (10 counts added, every
window tested) 11.8 / 10.4 / 4.65 / 4.12 ms; u32 within a few per cent. `fs`
(28 threads), `algorithm=poisson_local`, scalar → AVX2 → AVX-512: 9RP2 (CBF, 1800
images) 8.0 → 6.8 → 6.8 s, 48013 spots; `thaumatin_i03_rotation` 2.7 → 2.4 → 2.5 s,
8629 spots. Every `.refl` column identical at all three levels (the files differ
only in HDF5 object timestamps, as two runs at one level do).

### CBF byte-offset decoding on HDRMX

On a Xeon W-2275, the AVX2 decoder at `589622f` matched the scalar decoder
pixel for pixel on frames 41–56 of each dataset below (sweep 1 for 6NKQ).
A separate check against dxtbx used the [numbered frame parity
harness](formats.md#numbered-rotation-images) with both automatic dispatch
and `QUICKEN_SIMD=scalar`.

The table shows median milliseconds per frame for an isolated, single-threaded
Rust decoder test (`rustc -O`). Each payload was already in memory. Both
decoders first touched their output buffers, then ran twice in opposite
orders. The timings exclude header parsing, file reads and spot finding.

| HDRMX | Scalar | AVX2 | Speedup |
|---|---:|---:|---:|
| 5K7M | 4.021 | 1.611 | 2.50× |
| 5SP6 | 4.024 | 1.669 | 2.41× |
| 6NKQ | 4.017 | 1.646 | 2.44× |
| 7PD5 | 4.015 | 1.617 | 2.48× |
| 9CN2 | 3.974 | 1.609 | 2.47× |
| 9HG3 | 4.013 | 1.617 | 2.48× |
| 9PBX | 11.596 | 5.805 | 2.00× |
| 9RP2 | 1.585 | 0.507 | 3.13× |

Escapes (2026-12-18): decoding the deltas before an escape from the vector
scan, instead of through the scalar loop, takes the criterion frame with an
escape every 31 bytes from 4.26 ms to 1.73 ms (W-2275, AVX2 and AVX-512
alike); frames without escapes are unchanged at 1.45–1.49 ms. AVX-512 is no
faster than AVX2 here: the loop is bound by the carry chain and the escape
test, not the vector width.

The production loop scans one 16-byte block per iteration. A separate
experiment compared this with unrolling two or four blocks, checking for
escapes across the wider input. Each variant wrote to the same pre-touched
buffer, rotating the order between frames and checking the pixels against
the scalar result after every decode. Across three runs on eight datasets,
the median change in elapsed time relative to the single block was +0.8%
for two blocks and +1.4% for four. Neither justified a larger loop.

### Rotation scaling checkpoint (2026-12-17)

On the 72-core aarch64 host with the same symmetrized pairs, the release
build through 4ef5201 plus the lookup and normal update changes in 4db2a8d
gave these results before the grouped Wilson optimisation. Wall times
include I/O. DIALS was measured once and Quicken twice, pinned to CPU 2
or CPUs 0–71. Other jobs were active. PSS is the larger peak in decimal MB.

| Sweep | DIALS s | Quicken 1 core s | Quicken 72 cores s | Speedup 1 core | Additional parallel speedup | PSS 1 / 72 cores MB |
|---|---:|---:|---:|---:|---:|---:|
| 8BXT | 101.63 | 14.52, 14.51 | 7.05, 7.53 | 7.0× | 2.0× | 898 / 1254 |
| 9XYK | 117.34 | 19.01, 19.12 | 9.14, 9.29 | 6.2× | 2.1× | 1088 / 1532 |
| 9S04 | 175.14 | 26.43, 26.30 | 12.32, 13.04 | 6.6× | 2.1× | 1327 / 1583 |

The 10× speed goal remains open. Only 9S04 on one core met the PSS target.
After the optimisations through f18b691 (fused Imid scoring, tabulated
absorption sums, NEON bitshuffle for 8-byte elements, batched input reads
and stored lookup cells), with the same harness and host:

| Sweep | DIALS s | Quicken 1 core s | Quicken 72 cores s | Speedup 1 core | PSS 1 / 72 cores MB | Target MB |
|---|---:|---:|---:|---:|---:|---:|
| 1VQR | 48.31 | 1.70, 1.71 | 1.15, 1.25 | 28× | 219 / 346 | 113 |
| 8BXT | 101.63 | 8.80, 8.92 | 5.02, 5.05 | 11.5× | 854 / 1292 | 812 |
| 9XYK | 117.34 | 11.75, 12.13 | 6.68, 6.64 | 9.8× | 1088 / 1655 | 1024 |
| 9S04 | 175.14 | 16.38, 16.90 | 8.68, 8.45 | 10.5× | 1207 / 1955 | 1329 |
| 36GK | 292.45 | 30.06, 30.91 | 15.48, 15.11 | 9.6× | 2383 / 3086 | 2262 |

The harness samples PSS on the pinned core, which costs Quicken 9–13% of
its wall time: unsampled single-core runs took 8.0, 10.7, 14.8 and 27.3 s
on 8BXT, 9XYK, 9S04 and 36GK. jemalloc and mimalloc were no faster than
glibc.

See [rotation parity](quicken-scale-rotation-parity.md) for input hashes,
commands and limitations. Substitute the release binary and its scale
subcommand for dials.scale in the benchmark command and append nproc=1
or nproc=72, changing taskset accordingly.

### Rotation scaling on x86-64 (2026-12-18)

Xeon W-2275 (Cascade Lake, 14 cores, 28 threads, AVX2 and AVX-512 F/BW/CD/DQ/VL),
release build at ecd4fb9, inputs from this host's hdrbench runs ([rotation
parity](quicken-scale-rotation-parity.md#x86-64)). Each run is one
`quicken scale … d_min=auto nproc=N`, pinned to CPU 2 or CPUs 0–27, wall time
from `/usr/bin/time` including I/O, at each `QUICKEN_SIMD` level. DIALS is the
hdrbench `dials.scale` step on the same host (one process, 97–100% of one core).
RSS is the single-core peak resident set.

| Sweep | DIALS s | scalar s | AVX2 s | AVX-512 s | AVX2 / AVX-512, 28 threads s | AVX2 speedup | RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1VQR | 36.73 | 2.72 | 2.09 | 2.08 | 0.71 / 0.71 | 17.6× | 251 |
| 8BXT | 96.44 | 12.48 | 9.73 | 9.86 | 4.48 / 4.44 | 9.9× | 880 |
| 9XYK | 118.32 | 16.23 | 12.59 | 12.72 | 5.80 / 5.76 | 9.4× | 1076 |
| 9S04 | 174.10 | 23.01 | 18.34 | 18.22 | 7.90 / 8.16 | 9.5× | 1287 |
| 36GK | 325.86 | 45.18 | 34.82 | 35.16 | 15.39 / 15.56 | 9.4× | 2406 |

Every AVX2 and AVX-512 output, on one thread and on 28, was byte-identical to
the scalar one in every HDF5 dataset, and its experiment JSON identical apart
from the history entry. Repeat single-core runs vary by about 3% (8BXT AVX2:
9.45–9.77 s).

What changed on x86, by 8BXT single-core AVX2 time (12.78 s at 75b7a5e):

- bitshuffle for 8-byte elements and shuffling had no x86 kernels, so every
  `f64` column read and every column written ran the scalar transpose (23% of
  the time). AVX2 and AVX-512 kernels for all element sizes
  ([spotfinding §3.2](spotfinding.md#32-cpu-first-and-always-available)):
  12.78 → 10.34 s (writing 4.5 → 2.3 s, preparation 1.4 → 1.0 s);
- the per-row variance quadratic form under `multiversion!`: expansion with
  variances 1.9 → 1.45 s;
- for sweeps on the shared harmonic table, the harmonic block of uᵀCu from each
  table cell's C_HH product (about 250 instead of 900 multiply-adds a row):
  1.45 → 1.05 s. Variances change at the 1e-14 level.

AVX-512 runs fewer cycles than AVX2 (8BXT: 39.4 against 40.3 G user cycles,
70.3 against 73.5 G instructions) but at a lower clock (Cascade Lake drops
frequency for 512-bit instructions), so it ends level or slightly slower. The
AVX-512 bitshuffle kernels are faster in isolation (above); the auto-vectorised
`multiversion!` copies gain nothing here. Newer cores without the frequency
penalty should favour AVX-512.

Tried and dropped: separate arrays and vectorised z-scores in the outlier
rejection (`reject_group`); the per-group allocations cost more than the
vector maths saved (each rejection round 0.27 → 0.37 s).

Remaining single-core profile (8BXT, AVX2) is flat: outlier rejection 7%,
the variance expansion 5%, copying in table reads and writes 6%, the group
index sort 6%, the gathers of scaled intensities 5%, LZ4 4%, bitshuffle 3%.
The 10× goal is not yet met on 8BXT, 9XYK, 9S04 and 36GK here (9.4–9.9×).

### Rotation integration kernels on full 9XYK (2026-12-19)

Full 1800-image 9XYK sweep, `quicken integrate nproc=72
memory_limit=64GiB` (single pass) on the 72-core aarch64 host. Wall time
and peak PSS were measured by `/proc` polling. Every row's output is
identical to the two-pass reference except for the background fit's
last bits ([parity](quicken-integrate-rotation-parity.md#lane-summed-background-fit-packet-9c)).

| Build | Wall | Integration pass |
|---|---:|---:|
| 653739e (before packet 9c) | 46–48 s | — |
| sparse transform, generic push, centroid | 44.3 s | — |
| + 8-lane background GLM | 40.1 s | 33.4 s |
| + centroid point buffer (70ac6b3) | 37.6 s | 31.0 s |

Peak PSS was 11.5 GB. The stage changes come from `perf record`
samples, normalised by code that didn't change (bslz4 decode,
`mask_plane`, `FitGrid::fit`, which agree to ±2%):

| Stage | Change |
|---|---:|
| `OpenBox::finish` (background GLM, summation, fit) | −51% |
| `centroid` | −53% |
| push copy into open boxes | −23% |
| forward `transform` | −9% |
| `mask_plane`, `FitGrid::fit`, median select | unchanged |

After these changes `transform` is the largest stage at 20%,
followed by `finish` (17%), push (8%), crossbeam/rayon overhead (~8%),
`mask_plane` (4%) and `malloc` (4%). The zero-weight skip in `transform`
did less than its weight counts suggested (22 of 154 weights nonzero in
the unit test). Why is not yet measured. The likely suspects are the
per-pixel coordinate work outside the weight loop, or wider nonzero
ranges on real boxes. x86-64 timings (AVX2, AVX-512 via `multiversion!`) are not
measured from this host.

### Rotation integration SIMD on x86-64 (2026-12-19)

These timings predate the relaxed-agreement changes and the corner reformulation
(rotation plan §6.4): f32 transform, fused multiply-adds, the histogram GLM and the
reformulated mask. They are to be remeasured with the current arithmetic.

Build `ae410ea`, Rust 1.100.1, release with LTO disabled, on a Xeon
W-2275 (14 physical cores). The kernel benchmark used one pinned core
and 10,000 deterministic 9XYK-like shoeboxes (177,812,910 voxels).
Times are median milliseconds per pass over nine passes in
`quicken bench kernels=false pipeline=false rotation.boxes=10000 rotation.repeats=9`.
Each of the 40,000 kernel/box comparisons in each mode matched its
staged reference bit for bit.

| Kernel | Scalar | AVX2 | AVX-512 |
|---|---:|---:|---:|
| Mask plane | 107.52 | 92.19 | 95.31 |
| Background GLM | 1,044.02 | 1,070.01 | 1,059.63 |
| Forward transform | 1,378.52 | 1,373.95 | 1,449.46 |
| Profile fit | 189.82 | 189.87 | 190.66 |

The full hdrmx runs used each dataset's archived refined inputs and
`quicken integrate nproc=12 memory_limit=24GiB`, pinned to physical
cores 0–13. The detector files were read into the filesystem cache
before the three runs for each dataset. The table gives one
`/usr/bin/time` wall measurement per mode, including decoding and
output. `QUICKEN_SIMD` also controls the decoder, so the wall times
measure the entire integration command. Each run used single-pass
integration.

| Dataset | Scalar (s) | AVX2 (s) | AVX-512 (s) | Integrated rows |
|---|---:|---:|---:|---:|
| 1VQR | 3.36 | 3.20 | 3.45 | 229,001 |
| 8BXT | 31.79 | 25.86 | 27.86 | 2,585,086 |
| 9XYK | 105.24 | 98.88 | 105.68 | 3,286,824 |
| 9S04 | 88.97 | 77.75 | 83.07 | 4,266,844 |

Every reflection column, in output order, was bit-identical to scalar
at both SIMD levels. The experiment models were identical after removing
run history. AVX2 took 5–19% less wall time than scalar across these
four runs. The mask was the only isolated kernel with a clear speedup
at both SIMD levels in the single-core benchmark.

The direct reflection comparison against the archived DIALS
`nproc=24` outputs passed on 8BXT. It exceeded the frozen tolerances
on 1VQR, 9XYK and 9S04. The counts of unmatched DIALS rows on these
three datasets (587, 26,665 and 8,569) equal the counts of extra rows
with repeated DIALS `partial_id` values. Every quicken row had a DIALS
match. The [acceptance study](quicken-integrate-rotation-parity.md#acceptance-against-dials-nproc1)
used DIALS `nproc=1` outputs.

#### 9XYK with the decoder held at AVX2

On the same host, repeat the full 9XYK sweep three times per mode in
alternating AVX2 and AVX-512 order with the same 12-worker affinity and
24 GiB limit. The benchmark build caps only bitshuffle unshuffle
dispatch by using `quicken_accel::level().min(Level::Avx2)` in
`unshuffle_with`. Both modes use the same AVX2 decoder. The source
change was temporary and the integration kernels use ordinary dispatch.

`perf stat` collects process-wide user-space cycles, reference cycles,
instructions and task clock. Effective clock is aggregate cycles per
task-second, weighted by CPU time over the worker threads.

| Integration SIMD | Wall runs (s) | Median clock (GHz) | Median user cycles (trillion) | Median instructions (trillion) |
|---|---|---:|---:|---:|
| AVX2 | 99.45, 99.21, 99.16 | 3.655 | 4.124 | 8.695 |
| AVX-512 | 106.09, 106.08, 106.04 | 3.360 | 4.068 | 8.514 |

AVX-512 used 1.4% fewer cycles and retired 2.1% fewer instructions.
Its effective clock was 8.1% lower and its median wall time was 6.9%
longer. Cycles per reference cycle fell from 1.120 to 1.029, confirming
the frequency difference independently of task clock. All six runs
matched the scalar result bit for bit across 3,286,824 rows and all
32 reflection columns, with identical experiment models after excluding
run history.

A separate AVX2 run sampled user-space cycles with
`perf record -e cycles:u -F 49 --call-graph dwarf,8192` (about 55,000
samples). In the transform, roughly 5.0% of total samples were
attributed to deciding which pixel columns contribute, and 5.7% fell
directly in quad-to-grid overlap and polygon clipping. The inlined
pixel-corner computation accounted for about 2.1%, with a further 0.8%
sampled in the separate depth correction helper. The vectorized
frame-spread routine had 0.3% self and 1.0% inclusive. Pixel selection
and clipping offer more room for savings than batching corner
coordinates or widening the spread.

### Rotation integration timings against DIALS (2026-12-19)

Build 874f149, full sweeps from the hdrbench baselines' `refined.expt` and
`refined.refl`, on the 72-core aarch64 host (Neoverse-V2, one NUMA node). The
host was otherwise quiet. Peak RSS comes from `/usr/bin/time`. quicken is one
process, so its RSS bounds its PSS. The DIALS figures are the baseline runs'
`dials.integrate nproc=24` steps (hdrbench `peak_pss_bytes`, PSS summed over
the workers). Every quicken run below is byte-identical, column by column,
to the reference output.

| Dataset | DIALS nproc=24 | quicken 24 threads | on cores 0–23 | 72 threads | 1 thread |
|---|---:|---:|---:|---:|---:|
| 8BXT (720 × 16M) | 121.1 s, 13.4 GB | 30.3 s, 2.0 GB | 17.7 s, 2.2 GB | 16.6 s, 2.4 GB | 175.2 s, 1.8 GB |
| 9XYK (1800 × 9M) | 206.7 s, 68.6 GB | 60.0 s, 8.6 GB | 42.4 s, 8.7 GB | 24.5 s, 9.6 GB | — |
| 9S04 (1800 × 16M) | 463.5 s, 22.2 GB | 60.4 s, 4.7 GB | 36.6 s, 4.8 GB | 22.8 s, 5.1 GB | 475.1 s, 4.5 GB |

At 24 threads quicken is 4.0×, 3.4× and 7.7× faster than DIALS. On cores 0–23
it is 6.8×, 4.9× and 12.7× faster. Its peak memory is 16%, 13% and 22% of
DIALS'. Plan §4's targets of ≥ 3–4× and ≤ ¼ hold on all three.

**Clock rate.** The host uses the `ondemand` cpufreq governor: idle cores
drop to 0.08–0.6 GHz, against 3.47 GHz at most. Under `perf stat` (cycles over
task-clock):

| Run (8BXT) | Average clock | CPU-s |
|---|---:|---:|
| DIALS nproc=24 | 3.30 GHz | 1,356 |
| quicken 24 threads, any core | 1.75 GHz | 364 |
| quicken 72 threads | 1.84 GHz | 500 |
| quicken 24 threads, `taskset -c 0-23` | 2.36 GHz | 262 |

DIALS' 24 workers stay busy and keep their cores at full clock. quicken's
pool threads work in bursts between join points. The scheduler spreads them
over all 72 cores, so a burst often starts on a cold core. In isolation, one
frame's parallel bslz4 decode split into 24 equal parts had parts that took
1.4 to 16 ms, though every part took 1.4–2.1 ms when run serially. With the
process confined to 24 cores the same work used 28% fewer CPU-seconds. The
"on cores 0–23" column shows quicken with its threads kept warm; the plain
24-thread column is what an unconfined run gets on this host. A batch system
that gives the job a cpuset of `nproc` cores (Slurm, cgroups) already behaves
like the confined column. quicken does not pin threads itself.

**Stage times on one thread** (cores pinned; the frame loop's own timers):

| | 8BXT | 9S04 |
|---|---:|---:|
| Pass wall | 166.5 s | 455.5 s |
| measure (background, sums, centroids, transform) | 23.7 s | 251.8 s |
| profile fits (first-pass fitting) | 86.6 s (81.8 s) | 86.5 s (68.8 s) |
| copy into open boxes | 8.1 s | 34.6 s |
| opening boxes and decoding ahead | ~48 s | ~83 s |

On 8BXT, half the single-thread time is profile fitting: 2.57 M fits against
648 reference profiles. 9S04's narrower boxes per reflection but 1.6× the
reflections make its measure stage the largest.

**Kernels** (`quicken bench`, synthetic 4148 × 4362 frames, 2,000 boxes,
35.5 M voxels, one thread, NEON; `target/rotation/bench/quiet-874f149.json`):

| Kernel | bc99c77 | 874f149 | reference (874f149) |
|---|---:|---:|---:|
| `mask_plane` | 23.0 ms | 22.8 ms | 34.4 ms |
| background | 180.2 ms | 179.5 ms | 250.6 ms |
| transform | 208.2 ms | 144.3 ms | 150.3 ms |
| fit | 31.6 ms | 32.2 ms | 36.8 ms |

Each kernel's output is bit-identical to its reference. The transform's
reference now takes the §6.1 shape (clip, project, spread), so it sped up
with the kernel. The pipeline benchmark ran at 13.7, 226, 421 and 793
frames/s on 1, 18, 36 and 72 threads. x86-64 timings are not measured from
this host.

### Rotation integration scaling with core count (2026-12-19)

Build da1b1e8. Each run was confined to cores `0..n-1` with `taskset` and
given `nproc=n`, so the cores it uses stay at full clock (see the clock-rate
note above). That is also the behaviour under a batch system's cpuset.
DIALS was run the same way, except the 24-worker figures, which are the
unconfined hdrbench baselines. quicken's output was identical, column by
column, in every run.

| Cores | 8BXT DIALS | 8BXT quicken | 9XYK DIALS | 9XYK quicken | 9S04 DIALS | 9S04 quicken |
|---|---:|---:|---:|---:|---:|---:|
| 1 | — | 175.2 s | — | — | — | 475.1 s |
| 8 | 220.8 s | 30.7 s (7.2×) | 442.4 s | 91.7 s (4.8×) | 701.1 s | 71.8 s (9.8×) |
| 16 | 145.1 s | 21.2 s (6.8×) | 265.5 s | 55.7 s (4.8×) | 515.1 s | 46.4 s (11.1×) |
| 24 | 121.1 s | 17.7 s (6.8×) | 206.7 s | 42.4 s (4.9×) | 463.5 s | 36.6 s (12.7×) |
| 32 | — | 17.1 s | — | 35.2 s | — | 32.3 s |
| 72 | — | 16.6 s | — | 24.5 s | — | 22.8 s |

The DIALS 8-core runs on 9XYK and 9S04 shared the host with other jobs on
cores 16–71. Those jobs were separate quicken runs and the CI build, so
those two DIALS times may be slightly long.

quicken's speedup over one thread is 5.7× on 8 cores for 8BXT and 6.6× for
9S04, falling to 10× and 14.7× on 32 cores. `perf record -a -e cpu-clock`
over the frame loop of 9S04 found the cores idle 5% of the time on 8 cores,
19% on 24 and about 27% on 72. The frame loop is a rayon join per frame: copy
then measure, delivery to the sink, and the next frame's open and decode.
Two ways of overlapping more of it were tried and dropped, though both
kept the output identical. Measuring a frame's completed boxes during the
next frame took the 24-core frame loop from 32 s to 47–50 s, with or
without a separate pool. Measuring each box on the worker that copied its
last frame took it to 47 s. Every concurrent stage slowed down: late
measurement read cold data, and branches waiting at a join stole long
measurement jobs. Removing the per-frame join needs a pipeline that does
not wait at joins. That is worth at most 5% on 8 cores.

### LZ4 decoding: C library against lz4_flex (2026-12-19)

`quicken_codecs::bslz4` now decodes LZ4 blocks with `lz4-sys` 1.11.1 (liblz4 1.10.0,
built from the crate's bundled source at `-O3` into a static library), replacing
`lz4_flex` 0.14.2. Encoding stays on `lz4_flex`. Measured on the 72-core aarch64 host
(Neoverse-V2), one pinned core. The test decompresses every full block of one real
chunk, taking the best of 30 passes. Both libraries produced identical bytes for
every block, and `lz4_flex` ran at the same speed without `checked-decode`.

| Chunk | Output | `lz4_flex` | `lz4-sys` | Speedup |
|---|---:|---:|---:|---:|
| 8BXT frame 100 (u32, 8834 blocks) | 72.4 MB | 23.6 ms (3.07 GB/s) | 4.74 ms (15.3 GB/s) | 4.97× |
| 9S04 (u16, 4428 blocks) | 36.3 MB | 12.0 ms (3.01 GB/s) | 2.83 ms (12.8 GB/s) | 4.26× |
| 9XYK (u16, 2482 blocks) | 20.3 MB | 8.00 ms (2.54 GB/s) | 1.62 ms (12.6 GB/s) | 4.94× |

On 8BXT, `quicken bench` decodes a frame (LZ4 plus unshuffle) in 22.0 ms, down from
41.5 ms. Unshuffle (18.2 ms) is now most of it. The bench pipeline runs at 6.0 frames/s
on 1 thread and 311 on 72, up from 5.4 and 288. `quicken integrate` on 24 confined
cores, with output identical:

| Dataset | Wall | CPU |
|---|---:|---:|
| 8BXT | 18.96 → 16.56 s | 256.9 → 228.0 s |
| 9S04 | 37.88 → 35.68 s | 607.9 → 581.0 s |

`find_spots` and `screen` decode through the same function, both the whole-frame
reads and the block-streamed reader of the fused threshold paths. x86-64 is not yet
measured. `cargo bench -p quicken-codecs -- lz4_only` compares `lz4_only` (C) with
`lz4_only_flex` on synthetic chunks; run it there before relying on the choice. On
this host it gives 13.5 against 3.51 GiB/s for u16 (3.8×) and 16.8 against 3.68 GiB/s
for u32 (4.6×).

### Rotation integration with relaxed agreement (2026-12-20)

Rotation plan §6.4 changes 1, 2, 2a, 3 and 6 (build 438ea61) against `main` at
d7a7ebf, on 24 confined cores, mean of two runs each:

| Dataset | CPU | Wall |
|---|---:|---:|
| 8BXT | 226.3 → 208.2 s (−8%) | 16.9 → 16.8 s |
| 9XYK | 727.9 → 608.6 s (−16%) | 39.8 → 35.0 s (−12%) |
| 9S04 | 546.7 → 497.2 s (−9%) | 34.0 → 32.4 s (−5%) |

One change at a time on 9S04: the histogram GLM background −3.7% CPU (−11% on 9XYK,
whose backgrounds are larger), f32 transform −3.3%, one division per fit term −0.9%,
fused multiply-adds about −2.3%; frame-innermost accumulation was neutral on 9S04 and
−2.3% on 8BXT, whose boxes span more frames. Wall time falls less than CPU because the
frame loop's per-frame joins leave cores idle (the core-count scaling section above).
All five widen with SIMD width, so AVX2 and AVX-512 should gain more; x86 is not yet
measured. Agreement with DIALS is in the parity record.

### Rotation corner geometry without cancellation (2026-12-20)

Rotation plan §6.4's reformulated corner geometry. The transform's corners moved to
f32 (6aa02d9): CPU was unchanged on NEON (9S04 −0.2% and +1.3%, 8BXT −1.6% and 0% over
two runs). The mask's corner test, reformulated in f64 (75a7f2e), gave identical output
and cost less, on 24 confined cores:

| Dataset | CPU | Wall |
|---|---:|---:|
| 8BXT | 206.3 → 184.6 s (−10.5%) | 16.4 → 14.2 s |
| 9XYK | 611.8 → 595.7 s (−2.6%) | 35.2 → 34.7 s |
| 9S04 | 492.4 → 473.7 s (−3.8%) | 32.0 → 31.4 s |

### Integration thread scaling: stills and the strip pass (2026-12-20)

Build 4136aaf on the 72-core aarch64 host (quiet, `ondemand` governor, inputs in
the page cache). `/usr/bin/time` for wall, CPU and RSS; `QUICKEN_INTEGRATE_PROFILE=1`
for the stills stage times.

**Stills.** galileo run 193 hits, quicken's `indexed.expt`/`indexed.refl`
(`data/emc_packet9/galileo/hits`): 3343 crystals on 3343 images, 2854 integrated,
3,075,696 reflections, `output.batch_size=100000`. "Confined" is
`taskset -c 0-(n−1)`.

| Threads | Wall confined | Wall unconfined | Speedup (confined) | CPU s | Integration phase s | Read ms/image | Decode ms/image |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 325.3 s | — | 1.0× | 325 | 323.8 | 0.40 | 11.9 |
| 6 | 55.9 s | 56.2 s | 5.8× | 328 | 54.4 | 0.45 | 12.4 |
| 12 | 29.1 s | 29.2 s | 11.2× | 330 | 27.3 | 0.55 | 12.4 |
| 24 | 15.5 s | 20.7 s | 21.0× | 334 | 13.9 | 0.88 | 13.2 |
| 48 | 9.1 s | 9.3 s | 36.0× | 337 | 7.3 | 4.70 | 13.5 |
| 72 | 7.8 s | 7.7 s | 41.7× | 345 | 6.0 | 25.5 | 14.6 |

CPU stays within 6% of one thread's at every count, so no work is wasted; the
loss is waiting. Two causes:

- **The HDF5 library lock.** `read_raw` (`H5Dread_chunk`, through
  `dx2rs::image::nexus`) runs on every worker and takes the library lock.
  Per-image read time grows from 0.40 ms to 4.7 ms at 48 threads and 25.5 ms
  at 72: summed over workers 85 s, about 1.2 s of each worker's 6.0 s, which is
  the gap between the integration phase (6.0 s) and 1/72 of the one-thread time
  (4.5 s). The pread-based `ChunkIndex` that `.refl` reading already uses
  (`crates/h5io/src/chunk.rs`) avoids the lock.
- **Serial work around the parallel phase.** Setup 0.25 s, output 1.39 s and
  input reading take 1.8 s, 23% of wall at 72 threads.

The slowest crystal took 0.35 s, so the tail is not load imbalance. One-thread
stage sums: summation 112 s, preprocessing 109 s, prediction 58 s, decode 40 s,
refinement 4 s. System time is small (7–11 s), so the allocator is not a problem
here.

**Strip pass.** 9S04 (`/tmp/qr-data/9S04/refined.*`), `nproc=72 memory_limit=2GiB`
under `perf record -F 199 -g`: reference pass and one row strip, 43 workers,
91.2 s wall, 1338 s user, 308 s system, 1.27 GB peak RSS, 3.9 M voluntary
context switches. Kernel samples by the user-space function that entered the
kernel:

| Caller | Share of kernel samples | Source |
|---|---:|---|
| `__lll_lock_wait_private` + `__lll_lock_wake_private` | 42% | glibc arena lock in `free`, from `scatter` (`rotation_decode.rs`) |
| `sched_yield` | 22% | rayon idle workers |
| `syscall` (futex) | 15% | rayon `wake_specific_thread` |
| `pread` | 13% | `rotation::read_at`, the prediction spool (and 1.5% HDF5) |

`scatter` builds one `Vec<Segment>` per bitshuffle block on the calling thread
for every frame, then drains them with `into_par_iter`: each worker frees
vectors allocated in the calling thread's arena, so all of them queue on that
arena's lock, about 130 s of system time. `map_init` also allocates a decode
buffer and scratch for every rayon split of every frame. In user time, rayon's
idle loop (`crossbeam_epoch` pinning, `wait_until_cold`, `try_advance`) takes
about 19% of samples: the per-frame join of rotation plan §6.

**Fix (2026-12-20).** `scatter` now drains the per-block lists with `par_iter_mut`,
so workers borrow them and the calling thread frees them, and each worker keeps
its block decode buffer and scratch in a thread-local across frames. Collecting
all segments into one vector sorted by block was tried first: system time fell as
much, but the serial sort on the calling thread made the 24-core reference pass
5 s slower. Output is identical (`h5diff` on `integrated.refl`, `integrated.expt`
apart from its history). 9S04, `memory_limit=2GiB`, two runs each:

| Threads | Wall before → after | System s before → after | Reference pass frames |
|---|---:|---:|---:|
| 24 (cores 0–23) | 52.5, 52.8 → 51.7, 52.5 s | 87, 91 → 43, 44 | 11.8 → 11.0 s |
| 72 | 88.2, 89.5 → 84.0, 83.8 s | 306, 303 → 135, 134 | 29.1 → 24.5 s |

The strip pass itself (45.5 s at 72 threads) did not change; the next record
traces the remaining system time. With
the default memory limit neither 9S04 nor 9XYK sends any frame through
`scatter` (no "decoded N of M blocks" lines at `-v`), and 9XYK single-pass times
at 72 threads were unchanged (22.1, 22.3 → 21.8, 22.1 s). 9S04 single pass at 72
threads measured 20.2, 20.0, 19.7 → 21.1, 20.6, 20.5 s; that code does not run
there, so the difference comes from the build, not from `scatter`.

### Strip pass scaling, confined and unconfined (2026-12-20)

Build e93d361, 9S04 at `memory_limit=2GiB` (reference pass and one row strip),
one run each. `nproc=72` fits 43 workers under this limit. "Confined" is
`taskset -c 0-(n−1)`.

| Workers | Wall | CPU s (user + sys) | Reference pass frames (copy) | Strip frames (measure, emit) |
|---|---:|---:|---:|---:|
| 12 confined | 67.5 s | 544 + 28 | 12.9 s (6.9) | 45.6 s (30.4, 5.5) |
| 24 confined | 51.7 s | 673 + 43 | 11.0 s (6.3) | 31.4 s (18.6, 5.7) |
| 43 confined | 48.6 s | 913 + 78 | 13.9 s (8.6) | 25.0 s (12.7, 5.6) |
| 24 unconfined | 94.5 s | 963 + 85 | 24.8 s (16.0) | 54.5 s (30.5, 11.5) |
| 43 unconfined | 82.9 s | 1310 + 134 | 24.1 s (15.7) | 45.6 s (23.4, 10.2) |

Confined, the strip keeps scaling past 24 workers (31.4 → 25.0 s); the earlier
"does not scale past about 24 threads" came from unconfined runs. Unconfined, the
same work takes 1.7–1.8× the wall time and 45% more CPU: even the serial emit
step doubles, which is clock rate, not contention. This is the `ondemand`
cold-core effect recorded for the single pass
([timings](#rotation-integration-timings-against-dials-2026-12-19)), larger here
because the strip's per-frame work is smaller. A batch system that gives the job a
cpuset behaves like the confined rows; quicken still does not pin threads.

A `perf` profile of the 43-worker unconfined run attributes the remaining kernel
samples to rayon's sleep and wake (futex 33%, `sched_yield` 26%), one 88-byte
`pread` per ray when boxes open (`stream_sweep`'s `open`, 18%), and glibc arena
locks when workers drop `OpenBox` planes opened on other threads (11%). The first
is the per-frame join (rotation plan §6); opening runs alongside the frame loop,
so batching its reads would save CPU more than wall time.

### Lock-free frame reads (2026-12-20)

`NexusImageSource::read_raw` reads chunks with `pread` at addresses from a
per-source `ChunkIndex` ([ingest §1](ingest.md#1-pipeline)). Old build e77f175,
same host; outputs compared with `h5diff` and identical in every case.

| Run | Before | After |
|---|---:|---:|
| `find_spots`, galileo run 193, 25,600 frames, 72 threads | 68.0, 68.2 s (sys 62 s) | 36.2, 36.0 s (sys 29 s) |
| `find_spots`, lysozyme SSX, 72 threads | 5.4 s | 1.65 s |
| stills `integrate`, galileo, 72 confined | 7.8 s | 6.7 s |
| stills `integrate`, galileo, 48 confined | 9.1 s | 8.9 s |
| stills `integrate`, galileo, 24 confined | 15.5 s | 15.7 s |
| rotation `integrate`, 8BXT, 24 confined | 15.0 s | 14.5 s |
| `screen`, galileo, 72 threads | 43.0 s | 43.5 s |

Stills integration at 72 threads: read time per image 25.5 → 1.7 ms, integration
phase 6.0 → 5.0 s (1/72 of the one-thread time is 4.5 s); 1.8 s of serial setup
and output remain. `screen` reads on one reader thread and did not change. The
pixel-hash parity tests (`crates/dx2rs/tests/image_parity.rs`) skip on this host
for want of their fixtures; run them on the development machine.

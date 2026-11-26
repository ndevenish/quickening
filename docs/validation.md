# Validation and benchmarking

How quicken is checked against DIALS and against usefulness metrics. The top-level plan is
[PLAN.md](../PLAN.md); the open question on how strict parity must be is in PLAN §10.

---

## 1. Reference datasets

`DIALS_DATA=/Users/nickd/dials/data/dials_data`, fetched with `dials.data get <name>`:

| Dataset | Use |
|---|---|
| `thaumatin_i03_rotation` | Rotation, Eiger2 XE 16M, 100 images. Primary rotation parity set. Downloaded (304 MB: `thau_2_1.nxs`, `_000001.h5`, `_meta.h5`). |
| `thaumatin_i03_grid_scans` | Two orthogonal grid scans (`thau_3_113.nxs`, 420 images, omega 0°; `thau_3_114.nxs`, 810 images, omega 90°) sharing two data files. Hit/miss classification. Only the `.nxs` and `_meta.h5` files are complete (hash-checked), which is all import parity needs. The 3.6 GB of data files are partial: the download failed on 2026-11-27, and large downloads are deferred for now. `dials.import` gives each scan one shared goniometer and a scan per image, as in PLAN §4.2. |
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
- `.refl`: match spots per image by centroid, then compare all columns.

The harness runs in CI wherever DIALS is available. The `fast-feedback-service` `baseline/`
implementations are a second reference for the exact threshold semantics.

---

## 3. Usefulness metrics

For `screen` and non-DIALS algorithms:

- **Hit classification:** the ground truth is `dials.ssx_index` run on every image of
  albion and the grid scans. Report ROC/AUC per candidate score, and agreement with the
  DIALS ≥ 30-spot proxy (this also tests the proxy itself,
  [spotfinding §2](spotfinding.md#2-hit-finding-outputs)).

  Measured by `tools/parity/screen_roc.py` (truth from `dials.ssx_index` without a
  cell, in `quicken_ref/albion_ssx/`). **albion, 2026-11-27**, `poisson_local` defaults
  (7×7, k = 3, min_count = 2): 268 of 1600 images indexed.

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
  (`fwhm_med`), 0.908 (`fwhm_radial_med`), 0.915 (`fwhm_tangential_med`), ellipticity
  0.727. Among the 694 images with ≥ 30 spots, where `n_spots` has no power (AUC 0.504),
  `fwhm_tangential_med` still has AUC 0.813. `n_spots >= 30 && fwhm_tangential_med >= 4.5`
  selects 493 images at recall 0.858 and precision 0.467. Why large spots index better
  here (a few-pixel noise and hot-pixel clusters on misses, or real crystal properties)
  is still to check.
- **Spot recall and precision** against DIALS `dispersion_extended`, matching spots by
  centroid within 1.5 px, plus a rank correlation of per-frame spot counts.
- **Beam centre:** truth is the centre after `dials.refine` on the reference sets. Shift
  the header centre by known amounts (0–20 px) and measure how much `screen` recovers.
- **FWHM:** synthetic Gaussian spots with known σ, Poisson noise and random sub-pixel centres.
  Measure bias curves, especially for σ < 1 px. Measured (`quicken-screen` `shape` tests, 2026-11-27):
  strong-pixel moments are truncated by the threshold (FWHM −22% at σ = 1 px, −43% at
  2, −74% at 3), so `screen` uses adaptive Gaussian-weighted moments on the
  background-subtracted frame: within 0.6% for σ = 0.7–2 px (−2.4% at σ = 3), and within
  0.3% for σ = 1–2 with a 1 count/px background and Poisson noise. About a quarter of
  σ = 0.7 spots do not converge, and sub-pixel spots (σ ≤ 0.5) are out of reach.
- **Rings:** synthetic frames with ring fragments + Bragg spots + noise. Real ice and calibrant
  data are still to be found (check `dials_data` first).

---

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
- **Pipeline:** the `screen` pipeline at several thread counts, as frames/s, with
  per-frame CPU time in read, decode, kernel and post.
- **Results JSON** (default `quicken-bench-<host>-<UTC>.json`): machine (CPU model,
  detected SIMD features, cores, memory, OS), build (git commit, rustc, target, profile,
  HDF5), backend and SIMD level, data, kernels, pipeline. `schema` is bumped on
  incompatible changes. GPU backends will add their device and driver here.
- Synthetic frames (`synthetic.size`, `.pixel_type`, `.spots`) are generated in memory
  and encoded with bitshuffle/LZ4, so machines without the data can run it. `read_raw`
  is then a memory copy.

Baseline, scalar code, M3 Pro, 2026-11-27: synthetic 16M u16, decode 31 ms (22 ms of it
the bit transpose), fused threshold + label 114 ms; pipeline 54 frames/s on 12 threads.
albion (9M u32): decode 34 ms, fused 63 ms; 83 frames/s on 12 threads.

Later (M7): `criterion` micro-benchmarks per SIMD level for kernel development.

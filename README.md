# DIALS: The Quickening

A Rust reimplementation of [DIALS](https://dials.github.io) processing
with a heavy focus on CPU performance and memory usage. This achieves:

- Generally 10x performance of DIALS standard algorithms, end-end.
- Drastically reduced memory usage (at least 5x reduction)
- Operation with as little as 2 GB of memory, by dynamically changing
  algorithmic implementations vs available memory (currently 2 GB costs
  1.5x the performance if the dataset needed more).
- Single executable with no external dependencies.

quicken reads and writes DIALS' own files (`.expt` JSON and HDF5 `.refl`), and
its commands take DIALS' PHIL parameters. You can mix quicken and DIALS programs in one
workflow, and DIALS command lines work unchanged (`quicken dials.find_spots …`,
`quicken fs …`). One binary holds every subcommand: `import`, `find_spots`, `screen`,
`search_beam_position`, `index`, `refine`, `integrate`, `symmetry`, `scale`, `two_theta_refine`, `merge`, `xia2` (one rotation
sweep from images to merged MTZ, in progress: [plan](docs/quicken-xia2-plan.md)), `bench`, and `sim` (synthetic NXmx data from a
PDB or MTZ, [docs/sim.md](docs/sim.md)).

**Input support.** NXmx is the primary high-throughput format. For rotation
data, numbered PILATUS and EIGER miniCBF, ADSC SMV and Rayonix MMX images
are also read directly. See
[Numbered rotation images](docs/formats.md#numbered-rotation-images) for
multi-sweep examples and supported layouts. Rotation integration accepts
`quicken integrate refined.expt refined.refl` from quicken or DIALS refinement with
shoeboxes. Integration runs natively for every sweep, static or scan-varying.
Set `QUICKEN_MEMORY_LIMIT=16GiB` or pass `memory_limit=16GiB` to cap the
run. The [rotation notes](docs/quicken-integrate-rotation-plan.md) describe
the startup estimates and current backend.

**Static refinement** runs entirely in Rust for stills and rotation sweeps.
Build with `cargo build --release -p quicken`. For a sweep use
`quicken refine indexed.expt indexed.refl scan_varying=False --nproc 8`.
For stills, static refinement is the default. The native solver accepts
single-panel monochromatic data without scan-point models. See the
[supported settings and limits](docs/quicken-refine-plan.md#implementation-status).

**Rotation indexing and scan-varying refinement** also run entirely in Rust,
with no DIALS installation: single-panel sweeps index with FFT3D, and the default
`scan_varying=Auto` refines a varying crystal. Settings not yet ported (multiple
lattices, known symmetry, multi-panel detectors, varying beam, detector or
goniometer, and others) stop with a "Not implemented" error rather than running
DIALS. See [rotation indexing](docs/indexing.md#45-rotation-indexing) and the
[refinement limits](docs/quicken-refine-plan.md#implementation-status).

```sh
quicken index imported.expt strong.refl
quicken refine indexed.expt indexed.refl
quicken integrate refined.expt refined.refl
quicken symmetry integrated.expt integrated.refl
quicken scale symmetrized.expt symmetrized.refl d_min=auto
quicken merge scaled.expt scaled.refl
```

For a single-panel rotation sweep, refine the final cell after scaling and
use it in the merge with

```sh
quicken two_theta_refine scaled.expt scaled.refl output.json=cell.json
quicken merge refined_cell.expt scaled.refl
```

The fit also accepts an integrated experiment and reflection pair. It
preserves the original crystal and adds the recalculated cell and its
uncertainties to `refined_cell.expt`. Set `output.experiments` to change
the filename. The optional JSON report includes the 2θ RMSD at every
iteration in radians. The terminal shows the initial and final RMSD in
degrees, the cell changes (Δ) and estimated standard deviations (σ).
Bold starts at the first changed decimal digit and continues to the end
of the number. When the integer part changes, the entire refined value
is bold. Comparisons use the displayed precision.
See the [comparison with DIALS](docs/quicken-xia2-parity.md#final-cell-packet-3a).

Preview the 9XYK terminal report with its captured colours or save your own.

```sh
cat docs/quicken-two-theta-refine.ansi
quicken two_theta_refine scaled.expt scaled.refl --colour=always > report.ansi
```

As with `symmetry`, `--color` and `--colour` accept `auto`, `always` and
`never`. Auto mode writes plain text to a pipe or file by default and
respects `NO_COLOR=1` and `CLICOLOR_FORCE=1`. Explicit `always` and
`never` take precedence.

**Rotation symmetry** accepts unscaled P1 rotation experiments and
integrated reflections, including multiple sweeps. It scores Laue groups,
tests screw axes and reindexes the experiments and full reflection table.
The [symmetry comparisons](docs/quicken-symmetry-parity.md) cover five
datasets and describe the limits of the native setting search and scores.

Refinement defaults to static for stills and static followed by scan-varying
for sweeps. Pass `scan_varying=False` for static only, or `scan_varying=True`
to start with the varying fit. For a crystal-only fit use `beam.fix=all
detector.fix=all` with the default fixed goniometer. See the
[freeze controls](docs/quicken-refine-plan.md#2-parameter-selection-is-part-of-the-first-milestone)
and [rotation indexing](docs/indexing.md#45-rotation-indexing). See
[PLAN.md](PLAN.md) for the plan and milestones, and [docs/](docs/) for the designs and
validation records.

## Building

You need a current stable Rust (≥ 1.100). With [pixi](https://pixi.sh), that is all:
pixi supplies the rest of the build tools.

```sh
git clone --recurse-submodules git@github.com:ndevenish/quickening.git
cd quickening
pixi run build                # or: pixi shell, then cargo build --release
```

Without pixi, run `cargo build` directly. By default HDF5 2.2 is built from source and
linked statically, which needs cmake ≥ 3.26 and a C compiler. To link an installed
HDF5 (≥ 2.0) instead, set `HDF5_DIR`. The binary is `target/{debug,release}/quicken`. `tools/ci.sh` runs the CI checks (fmt, clippy, tests) locally in
a micromamba environment.

## Implementations

The speed-ups compare wall times measured on the same data and machine, and the memory
reductions compare peak resident memory. The thread counts on the two sides sometimes
differ, as noted. These are single measurements, not
benchmarks; the source docs have the exact conditions.

| Command | DIALS equivalent | Speed vs DIALS | Memory (peak; bound; vs DIALS) | Verified compatibility |
|---|---|---|---|---|
| `import` | `dials.import` | not measured | not measured | `.expt` identical to DIALS' on the reference sets (rotation with a multi-axis goniometer, still sequences); pixels identical to dxtbx on Eiger u16/u32 data |
| `find_spots` | `dials.find_spots` | **~15–20×**: thaumatin rotation 66 vs ~3 images/s; albion SSX 108 vs ~7 images/s (quicken 12 threads, DIALS `nproc=8`, M3 Pro) | 670 MB on Eiger2 16M (12 threads); 190–320 MB on 1440² PAL batches (20 threads). Bounded by design, independent of the number of images (bounded chunk queue, band-wise decode). DIALS not measured | Identical spots, every column, row for row: albion (44,012 spots), thaumatin rotation with 3D merge (8,928), and grid scans except 3 variances that differ by FMA rounding |
| `screen` | none (closest: `dials.find_spots`) | 181 frames/s on albion (M3 Pro, 12 threads); 280 frames/s on synthetic Eiger2 16M (72-thread Xeon) | Same pipeline and bound as `find_spots`; not measured separately | No DIALS counterpart. Judged by usefulness (hit-classification ROC against `dials.ssx_index`), not parity |
| `index` | `dials.ssx_index` | **~13×** albion (12 vs 159 s); **~100×** with a known cell (2.2 vs 236 s); **~5×** grid scans | not measured | Same 268 albion images indexed, same cells; with a known cell, 461 of DIALS' 462 images |
| `index` (rotation) | `dials.index` | **~18×** in total on 15 [HDRMX datasets](docs/quicken-refine-plan.md#hdrmx-validation-on-2026-12-20) (12–21× per dataset; quicken eight CPUs, DIALS 14) | 2–5× less than DIALS | All 15 pass: same basis, Miller-index agreement 1, indexed-set overlap (IoU) ≥ 0.9949 per sweep, multi-sweep sets included |
| `search_beam_position` (rotation) | `dials.search_beam_position` | Single CPU: median 11.8 vs 12.3 s per search on the [perturbation corpus](docs/quicken-beam-search-parity.md) | 0.4–0.7 GB | Not a parity target: 320/320 perturbed HDRMX headers (0.5–32 mm shifts, header errors) index correctly with no false accepts, against DIALS' 106/320 with 22 |
| `refine` (rotation, default `scan_varying=Auto`) | `dials.refine` | **~70×** in total on the same 15 datasets (38–99× per dataset) | 2–5× less than DIALS | 14 of 15 identical to DIALS in models and every reflection column; in 9PBX one reflection's outlier decision differs by roundoff |
| `refine` (static rotation) | `dials.refine scan_varying=False` | **9.8–14.4×** end-to-end on eight CPUs. Four of five [HDRMX datasets](docs/quicken-refine-plan.md#native-static-benchmark-on-hdrmx) reached the 10× target in single runs | 19–58% of DIALS peak RSS | All five matched models and predictions within tolerance, with exact flags and row order |
| `integrate` | `dials.ssx_integrate` | **~19×** single-threaded (48 ms vs ~0.9 s per crystal) | not measured | Same 246 crystals integrate and the same 22 fail; 49,068 reflections with identical summed intensities, centroids, backgrounds and flags |
| `integrate` (rotation) | `dials.integrate` | **3.4–7.7×** unconfined, **4.9–12.7×** on 24 confined cores (three datasets, 24 threads, aarch64; [timings](docs/validation.md#rotation-integration-timings-against-dials-2026-12-19)) | 13–22% of DIALS peak PSS. `memory_limit=2GB` ran 14 HDRMX datasets in ≤ 1.84 GB at 1.23× the unlimited time in total ([record](docs/quicken-integrate-rotation-parity.md)) | Accepted against DIALS on 1VQR, 8BXT, 9XYK and 9S04 ([parity record](docs/quicken-integrate-rotation-parity.md)) |
| `scale` | `dials.scale` (as `xia2.ssx_reduce` runs it) | **~300×** CcP (71 s vs 5 h 54 min); **~1,300×** Helsinki, 72,856 crystals (4 min vs 88.7 h) (quicken 20 threads, DIALS 20 CPUs) | ~250 B per observation, no fixed cap: CcP 5.1 GB, Helsinki 30.1 GB. **~6–7×** less than DIALS (~34 and ~209 GB) | Same flags on every row; scale factors agree to rounding (median relative 1.6e-10) |
| `merge` | `dials.merge` | **~2,300×** Helsinki (14.9 s vs 9 h 43 min) | Helsinki 2.6 GiB, **~48×** less than DIALS (125.6 GiB). Budget: < 8 GB at any size, plus 12 B per observation with R factors (capped by `merging.retain_limit`); 3.0 G rows ran in 3.8 GiB without them | Merged intensities and amplitudes identical in the MTZ; every split-independent statistic matches |
| `bench` | none | — | — | Kernel and pipeline benchmark; checks every timed frame against the scalar reference |

Inside `xia2.ssx`, through its quicken backends (xia2's `quicken-backend` branch):
albion spotfinding, indexing and integration takes 49 s instead of 528 s, with the same
462 crystals integrated. `xia2.ssx_reduce` of CcP (21,160 crystals) takes 2 min 20 s
instead of 6 h 13 min, and suggests the same resolution limit. Symmetry determination
(`cosym`) still runs in DIALS.

### What "verified" means

- **`import` and `find_spots`** have to match DIALS exactly: the same spots per image,
  and the same columns and values. The parity harness in `tools/parity/` checks this
  ([validation §2](docs/validation.md#2-parity-harness)). Differences are accepted only
  when they are shown to be floating-point ordering or rounding (FMA contraction, sum
  order), each one explained by a test or an investigation.
- **The SIMD kernels** (NEON, AVX2, AVX-512) each have a staged scalar reference, and tests
  require bit-identical output at every dispatch level.
- **`index`, `integrate`, `scale` and `merge`** are compared with DIALS run on the same
  inputs: indexed images and cells, integrated reflections, scale factors and flags,
  merged MTZ columns and merging statistics. Records: [indexing §5](docs/indexing.md#5-validation),
  [integration §4](docs/integration.md#4-validation),
  [scale parity](docs/quicken-scale-parity.md),
  [merge parity](docs/quicken-merge-parity.md). Some statistics (CC½, Rsplit) depend on
  random half-dataset splits. They are compared against DIALS' spread over reseeded
  splits, not value for value.
- **`screen`** and quicken's own threshold algorithm (`poisson_local`) don't aim for
  parity. They are judged by usefulness metrics
  ([validation §3](docs/validation.md#3-usefulness-metrics)).

## License

BSD-3-Clause. See [LICENSE](LICENSE).

# quicken — plan

A Rust reimplementation of the DIALS processing pipeline, starting with a very fast
`find_spots` for hit-finding over large serial and rotation datasets. It reads and writes
DIALS-compatible files (`.expt` JSON, `.refl` HDF5), so you can mix quicken and DIALS
programs in one workflow.

Status: **in progress**. Milestones marked ✅ in §9 are done.

This file is the top-level plan. Detailed designs live in `docs/`:

| Document | Contents |
|---|---|
| [docs/phil.md](docs/phil.md) | PHIL parameters: phil-rs, its known bugs, architecture, `--help` |
| [docs/ingest.md](docs/ingest.md) | Image ingest: pipeline, streamed decode, supported layouts, pixel type and bit depth |
| [docs/spotfinding.md](docs/spotfinding.md) | Threshold algorithms, hit-finding outputs, kernel structure, CPU/GPU acceleration, `quicken screen` |
| [docs/indexing.md](docs/indexing.md) | Candidate-cell choice in `screen` (powder likelihood), `quicken index` |
| [docs/quicken-refine-plan.md](docs/quicken-refine-plan.md) | Static and scan-varying refinement, parameter freezes, HDRMX validation and timings |
| [docs/validation.md](docs/validation.md) | Reference datasets, parity harness, usefulness metrics, benchmarks |
| [docs/formats.md](docs/formats.md) | On-disk formats: `.expt`, `.refl`, `.reflex` notes, Eiger chunks |
| [docs/sim.md](docs/sim.md) | `quicken sim`: synthetic rotation and stills data, determinism, resolution calibration |
| [docs/plan-review-2026-11-26.md](docs/plan-review-2026-11-26.md) | Historical review snapshot, superseded by this plan |

---

## 1. Goals and non-goals

**Goals**

- One binary, `quicken`, with DIALS-like subcommands (`import`, `find_spots`, `screen`,
  `index`, `refine`, `integrate`, …) and forgiving names (`quicken fs`).
- **Rapid feedback first.** `quicken screen` ([spotfinding §4](docs/spotfinding.md#4-quicken-screen-rapid-feedback))
  classifies frames and measures per-frame quantities (spots, spot size, rings, beam-centre
  offset) as fast as the data arrives. It optimises for useful answers, not DIALS parity.
- A `dx2rs` crate that reproduces the dxtbx data models (Beam, Detector, Goniometer, Scan,
  Crystal, Experiment, ExperimentList, imagesets) with byte-compatible `.expt` JSON.
- Explicit, first-class support for **both serial (stills) and rotation** Nexus data. Serial
  comes first: spots on consecutive images are **never** merged.
- `find_spots` that runs without an explicit import: if you pass a `.nxs` file instead of an
  `.expt`, it imports internally.
- Throughput limited by I/O and decompression, not computation. CPU SIMD with runtime
  multi-dispatch from day one, and a backend seam so GPU can be added without restructuring.
- `find_spots` with the DIALS algorithms matches DIALS (`dials.find_spots`), checked on
  every change by a parity harness. Other algorithms
  ([spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)) and `screen` are validated
  by usefulness metrics instead ([validation §3](docs/validation.md#3-usefulness-metrics)).

**Non-goals (for now)**

- General CBF, SMV and TIFF support beyond the [numbered rotation layouts](docs/formats.md#numbered-rotation-images).
- `ImageSet` and `ImageSweep`. Serial data uses still sequences (§4.2).
- The Python API, PHIL compatibility beyond the subset of parameters we implement, and
  multi-process (`mp.method`) emulation.

---

## 2. Phase 1 target

```
quicken screen /dls/i24/data/.../serial_1.nxs --table screen.parquet \
    --select "n_spots >= 30 && fwhm_med < 4.8" --selected frames.txt
quicken fs     /dls/i24/data/.../serial_1.nxs output.hits=hits.json -o strong.refl
```

`screen` comes first ([spotfinding §4](docs/spotfinding.md#4-quicken-screen-rapid-feedback),
M4). It shares the image pipeline and the threshold and labelling kernels with `fs`. The
steps below describe `fs`.

1. Open the Nexus file. Build an `ExperimentList` in memory: one experiment per image for
   serial data, one per sweep for rotation data.
2. Read raw compressed chunks, then decompress and threshold them in parallel.
3. Serial: label each image in 2D independently. Rotation: label in 2D, then merge across
   frames in 3D (as DIALS does).
4. Compute per-image statistics and classify each image as hit or miss.
5. Write any of: a per-image summary (JSON/CSV), `strong.refl` (DIALS-readable),
   `imported.expt`. Optionally keep hits only.

Success criteria for Phase 1:

- Spot lists match `dials.find_spots` on the reference datasets
  ([validation](docs/validation.md)), with centroids within 1e-3 px. Spot counts per image
  match exactly (§10, decision 27).
- `dials.index` / `dials.ssx_index` accept quicken's `imported.expt` + `strong.refl`
  unchanged.
- A sustained rate of at least the detector frame rate (Eiger2 16M, 500+ Hz) on a
  workstation with many cores. Measure, don't guess: a benchmark harness comes before
  optimisation.

---

## 3. Workspace layout

A Cargo workspace. Library crates keep compile units and dependency boundaries clean, and
there is exactly one binary.

```
quickening/
  Cargo.toml                 # [workspace]; rust-version = "1.100", edition 2024
  crates/
    dx2rs/                   # dxtbx reproduction: models, .expt JSON, Format/Nexus, image I/O
      src/model/             #   beam, detector (+ hierarchy), goniometer, scan, crystal,
                             #   experiment, experiment_list, imageset
      src/serialize/         #   .expt JSON (serde) — exact field names/order/shape
      src/format/            #   trait Format + registry; nexus/ (NXmx) first
      src/image/             #   ImageSource trait, pixel types, masks, trusted ranges
    h5io/                    # thin safe layer over hdf5-metno: direct chunk read/write,
                             #   attribute helpers, filter registration (bitshuffle/LZ4)
    codecs/                  # bitshuffle + LZ4 decode/encode, SIMD multi-dispatched
    reflection/              # columnar ReflectionTable; .refl (HDF5 v1) I/O behind a Store trait
    spotfinder/              # threshold algorithms, labelling, spot moments, filters
      src/reference/         #   staged scalar reference per algorithm (spotfinding §3.1)
      src/cpu/               #   fused SIMD/rayon kernels (default)
      src/gpu/               #   wgpu / cuda (later)
    screen/                  # per-frame features (FWHM, rings, beam centre), Arrow table,
                             #   selection-expression parser
    index/                   # cells, space groups, reflection lists, candidate-cell
                             #   likelihood, indexing and static refinement
    integrate/               # stills and rotation integration
    nxsubset/                # NeXus file of selected frames (VDS over the data files);
                             #   HDF5/NeXus only, independent of the other crates
    sim/                     # synthetic NXmx data: rotation and stills (docs/sim.md)
    accel/                   # backend trait, CPU feature detection, dispatch, buffer pools
    quicken/                 # the binary: CLI, subcommand resolution, pipelines, reporting
  external/phil-rs/          # git submodule → github.com/ndevenish/phil-rs (docs/phil.md)
  tools/parity/              # scripts that run DIALS vs quicken and diff outputs
  docs/
```

Package names: `dx2rs` and `quicken` keep their names. The other crates are published
under a `quicken-` prefix (`quicken-h5io`, `quicken-codecs`, `quicken-accel`,
`quicken-reflection`, `quicken-spotfinder`, `quicken-screen`, `quicken-nxsubset`,
`quicken-index`, `quicken-integrate`, `quicken-sim`) so their generic directory names don't read as
third-party crates. Workspace settings: edition 2024, `rust-version = "1.100"` (no
`rust-toolchain.toml` pin; use the current stable), release profile with fat LTO and one
codegen unit, and dependencies optimised in dev builds.

Why `h5io` and `codecs` are separate crates: the fast path needs raw chunk access, not the
HDF5 filter pipeline ([ingest](docs/ingest.md)). Both crates are reused by the `.refl`
writer (LZ4 shoeboxes), and they are the parts most likely to get platform-specific SIMD
code.

**Key dependencies (proposed)**

| Need | Crate | Notes |
|---|---|---|
| HDF5 | `hdf5-metno` 0.15 / `-sys` 0.12.7 | **Require HDF5 ≥ 2.0** (decided). That gives one API surface (references, chunk I/O) and no 1.x compatibility code. The bindings support 2.0–2.2 (conda here has 2.1.0, brew 2.2.0). Needs `H5Dread_chunk` / `H5Dwrite_chunk` via `-sys`. A `build.rs` check fails the build with a clear message on 1.x. |
| LZ4 | `lz4-sys` (decode), `lz4_flex` (encode) | Decided 2026-12-19 on aarch64: the C library, compiled from `lz4-sys`' bundled source into a static library (no system liblz4, no `*_DIR` setting; needs only the C compiler the bundled HDF5 build already uses), decodes Eiger frames 4.3–5× faster than `lz4_flex` ([benchmark](docs/validation.md#lz4-decoding-c-library-against-lz4_flex-2026-12-19)). Encoding, for tests and `quicken sim`, stays on `lz4_flex`. **Not yet validated on x86-64:** run `cargo bench -p quicken-codecs -- lz4_only` there (`lz4_only` against `lz4_only_flex`) before relying on it. |
| Bitshuffle | in-house (`codecs`) | Small bit-transpose kernel. Write it with NEON/AVX2/AVX-512 variants. |
| CLI | `clap` (derive) | Subcommand names are resolved *before* clap (§5). |
| JSON | `serde`, `serde_json` (with `preserve_order`, `float_roundtrip`) | Keeps field order and float formatting stable for diffing. |
| Parallelism | `rayon`, `crossbeam-channel` | Bounded pipelines. |
| SIMD dispatch | in-house `quicken_accel::multiversion!` (runtime level, `QUICKEN_SIMD`), `std::arch` where needed | See [spotfinding §3.2](docs/spotfinding.md#32-cpu-first-and-always-available). |
| Linear algebra | `nalgebra` (fixed-size `Vector3`/`Matrix3`) | Models only, not hot loops. |
| PHIL | `phil-rs` (**separate project**, `github.com/ndevenish/phil-rs`) | A **git submodule** at `external/phil-rs`, used as a Cargo path dependency (`phil-rs = { path = "external/phil-rs" }`). It is not a workspace member, so it keeps its own `Cargo.lock`/CI. Shared with the future Rust `dials` front end ([phil](docs/phil.md)). |
| Logging | `tracing` | |
| Tables | `arrow`, `parquet` | `screen` tables, and an optional columnar spot output from `fs` ([spotfinding §2](docs/spotfinding.md#2-hit-finding-outputs)). `.refl` stays HDF5 for DIALS. |
| GPU (later) | `cudarc` | Port the fast-feedback-service kernels ([spotfinding §3.3](docs/spotfinding.md#33-gpu-not-in-the-initial-pass-behind-a-backend-trait)). |

---

## 4. dx2rs — the dxtbx model reproduction

The JSON shapes these models read and write are in [formats.md §1](docs/formats.md#1-expt--dxtbx-experimentlist-json).

### 4.1 Models

Plain Rust structs that mirror the dxtbx JSON, plus the derived geometry quantities that
spotfinding needs (pixel → lab coordinates, resolution per pixel for `d_min`/`d_max`,
and ice-ring filtering).

- `Beam`: monochromatic first. Keep room for the polychromatic and TOF variants without
  implementing them.
- `Detector`: panels plus the hierarchy tree, written out in full, because DIALS writes
  `hierarchy` even for single-panel detectors. Handle `px_mm_strategy` (Simple vs
  ParallaxCorrected), `mu`, `thickness` and `material` because the parallax correction
  changes `xyzobs.mm`. Per-panel `mask` rectangles and `trusted_range`.
- `Goniometer`: single-axis (`rotation_axis`, `fixed_rotation`, `setting_rotation`) **and**
  multi-axis (`axes`, `angles`, `names`, `scan_axis`), both in M1. Nexus rotation imports
  always produce the multi-axis form (formats.md §1), so M1's round-trip and M2's import
  parity both need it. Derive `rotation_axis`/`fixed_rotation`/`setting_rotation` from the
  axes exactly as dxtbx's `MultiAxisGoniometer` (in dxtbx `format/nexus.py`) does.
- `ExperimentList` history: quicken preserves the history it reads and appends its own
  entry, `<UTC>Z|quicken.<cmd>|v<version>`, on every write, as dxtbx does (formats.md §1).
  `<version>` is the Cargo version plus git build metadata, e.g. `0.1.0+gabcdef123456.dirty`
  (`crates/quicken/build.rs`); `quicken --version` and the JSON outputs report the same.
- `Scan`: `image_range`, `oscillation`, per-image `exposure_time` / `epochs`, `batch_offset`,
  `valid_image_ranges`, extensible `properties`.
- `Crystal`: storage and JSON round-trip only in Phase 1.
- `Experiment` / `ExperimentList`: model sharing and deduplication by identity (dxtbx
  writes each shared model once and refers to it by index). Experiment `identifier`s are
  UUIDs that must stay consistent with the `.refl` identifier map.

Represent model sharing with index-based arenas (`Vec<Beam>` + `BeamId`), not `Rc`
pointers. This maps directly onto the JSON, avoids identity-comparison bugs, and costs
nothing for 100k-image serial lists.

### 4.2 Imagesets: `ImageSequence` only (decided)

Only `ImageSequence` is supported, for both rotation and serial data. `ImageSet` and
`ImageSweep` are rejected on read with a clear error ("legacy imageset; re-import with
`convert_stills_to_sequences=True`"). Serial data is represented as **still sequences**,
which is what all current DIALS serial workflows produce
(`dials.import convert_stills_to_sequences=True`; the shape is in formats.md §1). Unlike
`ImageSet`, still sequences keep the goniometer and scan, which matters for grid-scan
analysis (motor positions, per-image timing).

The Rust model therefore needs no imageset kinds:

```rust
struct ImageSequence {
    template: PathBuf,                        // the Nexus master file
    single_file_indices: Option<Vec<usize>>,  // present for still sequences
    mask, gain, pedestal, dx, dy: Option<…>,
    params: ImageSetParams,                   // dynamic_shadowing, multi_panel
}
```

Serial vs rotation is a property of the **experiments**, not of the imageset type. A still
experiment has a single-image scan with zero `oscillation_width`. A rotation experiment has
a multi-image scan. `find_spots` uses this to choose between 2D-per-image and 3D-merge
([spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)).

**Scaling concern:** a serial `.expt` holds one experiment, scan and beam per image, so
100k+ JSON objects. The JSON reader/writer must handle that efficiently: stream the write,
and use arena storage with optional deduplication of identical beams on read. Keep the
models independent of JSON so a more compact layout stays possible later (§6.3).

### 4.3 Format abstraction

```rust
trait Format {
    fn understand(path: &Path) -> Confidence;          // cheap sniff
    fn experiments(&self) -> Result<ExperimentList>;   // models + imagesets
    fn image_source(&self) -> Box<dyn ImageSource>;    // pixel access
}
```

A registry ordered by specificity, as in dxtbx, so that later formats (CBF, other
facilities' Nexus layouts) slot in. Phase 1 implements **NXmx** only, following
`dxtbx/format/nexus.py` and `FormatNXmx*.py` in `dist/modules/dxtbx`, including:

- Serial vs rotation detection, made **explicit** rather than inferred deep in the format
  code. The rule: the scan axis has non-zero oscillation width → rotation; otherwise
  stills. Allow a CLI override (`--serial` / `--rotation`) because beamline metadata is
  sometimes wrong.
- `pixel_mask` (Eiger bit meanings), `saturation_value` / underload → `trusted_range`, gaps
  between modules.
- `NXdetector_module` → panels (multi-module Nexus, e.g. the SACLA test file).
- External links / VDS from master files into `_000001.h5` data files. Resolve these to
  concrete (file, dataset, chunk) addresses once, at open time.

### 4.4 Image access

```rust
trait ImageSource: Send + Sync {
    fn n_images(&self) -> usize;
    fn shape(&self) -> (usize, usize);                  // (slow, fast)
    fn pixel_type(&self) -> PixelType;                  // stored type: U16 | U32
    fn value_map(&self) -> ValueMap;                    // stored → dxtbx values (ingest §4)
    fn read_raw(&self, index: usize, out: &mut RawChunk) -> Result<()>; // bytes + filter mask
    fn decode_into(&self, chunk: &RawChunk, out: &mut ImageBuf) -> Result<()>;
}
```

`dx2rs::image` (M3) implements it for NXmx as `NexusImageSource`. Splitting `read_raw`
(I/O, ideally serial per file) from `decode_into` (CPU, parallel) is
the core performance decision ([ingest](docs/ingest.md)). Generic code is monomorphised
over the pixel type, so there is no per-pixel branch and no separate 16-bit and 32-bit
builds.

---

## 5. CLI and subcommand resolution

Single binary `quicken`. Subcommands are registered with a canonical name and optional
aliases. Before clap parses the arguments, a resolver rewrites `argv[1]` using these rules,
in order:

1. **Normalise:** strip a leading `dials.` and treat `-`/`_`/`.` as equivalent
   (`find-spots`, `dials.find_spots` → `find_spots`).
2. **Exact match** on the canonical name or an alias.
3. **Word initials:** `fs` → `find_spots`; a word may contribute a prefix instead of
   its initial, so `ssxi` → `ssx_index` later.
4. **Unique prefix:** `imp` → `import`; `find` → `find_spots`.
5. **Unique per-word prefix:** `fi_sp` → `find_spots`.
6. **Typo:** a unique name or alias one edit away (insert, delete, replace, or swap two
   adjacent characters) for inputs of ≥ 4 characters: `scren` → `screen`. The
   correction is reported on stderr (`'scren' taken as 'screen'`).
7. **Ambiguous** → error listing the candidates. **No match** → error with the closest
   names by edit distance. Never guess silently.

Resolve against an explicit table so that adding a subcommand later can't silently change
what an abbreviation means. A unit test asserts that every documented abbreviation resolves
uniquely.

**Inputs.** Each processing subcommand accepts either models (`.expt` [+ `.refl`]) or raw
data (`.nxs`, `_master.h5`). For raw data it runs the same code path as `quicken import`
in memory. `--write-imported <path>` saves the result. Phase 1 accepts a **single input
file** per invocation; multiple inputs come later. Exception: `screen` takes several raw
data files and screens them in turn into one table
([spotfinding §4](docs/spotfinding.md#4-quicken-screen-rapid-feedback)).

**Argument classification** (as in DIALS): clap owns program-level flags (`-v`, `--nproc`,
`-c/--show-config`, `-e/--expert-level`, `-a/--attributes-level`, `--help`, `--show-schema=<output>` (a JSON output's schema, [formats §6](docs/formats.md#6-quickens-own-json-outputs-and-their-schemas));
`find_spots` also reads DIALS' `nproc=` (`spotfinder.mp.nproc`), and `--nproc` wins). Every
positional argument is then classified:

- An existing file with a data or model extension → input.
- `*.phil` → parameter file.
- `key=value` → PHIL assignment.
- Anything else → error.

Algorithm parameters live **only** in PHIL. There are no parallel `--sigma-strong` flags,
so DIALS command lines copy-paste unchanged and the parity harness can drive both programs
with identical arguments. Parameter parsing, phil-rs and `--help` are designed in
[docs/phil.md](docs/phil.md).

---

## 6. Data flow and file formats

### 6.1 Image ingest

Raw compressed chunks are read directly (bypassing the HDF5 filter pipeline) on reader
threads, then decoded block by block straight into the threshold's row band on worker
threads. Only whole-frame layouts are supported in Phase 1; anything else aborts. Design:
[docs/ingest.md](docs/ingest.md).

### 6.2 `.expt` and `.refl` compatibility

- `.expt`: dxtbx JSON ([formats.md §1](docs/formats.md#1-expt--dxtbx-experimentlist-json)).
  The test suite round-trips `.expt` files written by current DIALS for the reference sets
  (M1); legacy files in `dials_data` are rejected (§4.2).
- `.refl`: quicken reads and writes **HDF5 v1 only**
  ([formats.md §2.1](docs/formats.md#21-hdf5-file_version-1-dials-current-default)).
  Legacy msgpack `.refl` is out of scope: not read, written or detected. Parity references
  are regenerated with current DIALS rather than taken from old `dials_data` files.
- `ReflectionTable`: a struct-of-arrays with typed columns (`Int`, `Double`, `Vec3<f64>`,
  `Int6`, `Miller`, `Shoebox`, `Flags u64`, …) and an identifier map
  `HashMap<i32, String>`. The column names follow DIALS conventions exactly.

### 6.3 Keeping room for a combined format (`.reflex`, undecided)

A combined experiments + reflections file (working name `.reflex`) **is not a decided
format and is not on the roadmap**. It is listed so that quicken's structure doesn't rule
it out. The constraints it puts on the design now:

- **Storage behind a trait.** Commands load and save through a `Store` trait
  (`read_experiments`, `read_reflections`, `write_*`), and never open files or branch on
  extensions themselves. `.expt` + `.refl` is the only implementation for now, and a
  combined file would be a second one.
- **Models independent of serialisation.** `ExperimentList` and `ReflectionTable` don't
  assume JSON or a separate file. The `.expt` JSON code is one serialiser; others (e.g. an
  HDF5-embedded or columnar experiment layout) must be addable without changing the models.
- **Identifiers are the link.** Experiment identifiers ↔ the reflection table's identifier
  map is the only join between the two halves, and it's validated on load. Then
  co-locating them in one file needs no new linking scheme.
- **HDF5 writer is reusable.** The `.refl` writer writes into a caller-supplied HDF5
  group/file, not only a path it creates, so other content can share the file.
- **Serial scale.** Nothing assumes the experiment list is small. Arena storage and
  streaming (§4.2) also suit a future columnar layout.

[formats.md §3](docs/formats.md#3-combined-experiments--reflections-reflex-design-notes-only)
has notes on how a combined file could stay readable by DIALS' `.refl` decoder. They are
notes, not a specification.

---

## 7. find_spots and screen

Three threshold algorithms (`dispersion_extended`, `dispersion`, and quicken's
`poisson_local`), each with a staged scalar reference that fused CPU/GPU kernels must match
bit for bit. Hit-finding outputs, the CPU and GPU backends, and `quicken screen` are all in
[docs/spotfinding.md](docs/spotfinding.md).

---

## 8. Validation and benchmarking

Reference datasets, the DIALS parity harness, usefulness metrics and benchmarks:
[docs/validation.md](docs/validation.md).

---

## 9. Milestones

| # | Deliverable | Done when |
|---|---|---|
| M0a ✅ | `git init`, phil-rs submodule at `external/phil-rs`, Cargo workspace skeleton (all crates from §3, empty), BSD-3 licence | `cargo build` / `cargo test` / `cargo clippy` pass on the empty workspace |
| M0b ✅ | CLI subcommand resolver (§5), `tracing`, CI (fmt, clippy, test) | `quicken fs --help` works; abbreviation tests pass |
| M0.5 ✅ | In the phil-rs repo ([phil](docs/phil.md)): word tokeniser + disabled flag + quoting-preserving writer; split parsing from validation; spans, types, merge, command-line interpretation, PHIL/JSON output, `serde` extraction, help table. In quicken: depend on it. | **Zero differences against `libtbx.phil`** on `all_dials.phil` and `all.phil`; `quicken fs -c` round-trips; `sigma_strong=4` resolves by suffix; `quicken fs --help` shows the table |
| (later) | `phil-derive` proc-macro; port quicken commands to it | Derived masters parse with phil-rs and `libtbx.phil`; defaults extract to `Default` |
| M1 ✅ | `dx2rs` models + `.expt` JSON round-trip (ImageSequence, including still sequences) | `.expt` files written by current DIALS for the reference sets (rotation with a multi-axis goniometer, still sequence) round-trip to semantically identical files, apart from the one history entry quicken appends |
| M2 ✅ | NXmx `Format`: `quicken import` for serial and rotation | `imported.expt` matches `dials.import` on the reference sets (multi-axis goniometer included; history compared up to timestamp/dispatcher) |
| M3 ✅ | `h5io` direct chunk read + `codecs` (scalar), `ImageSource` with layout check and whole-frame VDS resolution ([ingest §3–4](docs/ingest.md#3-supported-image-layouts-phase-1)) | Pixel-identical images vs dxtbx on Eiger data (u16 thaumatin, u32 albion) and on VDS/source dtype-mismatch fixtures (both directions); every unsupported layout aborts with a clear error (tests) |
| M4 ✅ | `quicken screen` core ([spotfinding §4](docs/spotfinding.md#4-quicken-screen-rapid-feedback)): banded threshold (staged reference + first fused CPU kernel), moment labelling, spot counts, Parquet table, `--select`/`select`, frame list | Hit-classification ROC on albion and grid scans reported against `dials.ssx_index`; fused kernel bit-identical to staged reference |
| M4c ✅ | Benchmark app (`quicken bench`, a subcommand: PLAN §3 keeps one binary): each kernel (decode, staged and fused thresholds, labelling) and whole-pipeline runs on real or synthetic data, JSON results with machine and build details, and a compare tool, to run across targets, drivers and backends | Runs on this machine; results from two machines compare side by side |
| M4b (done except beam-shift recovery on real data: none suitable yet, validation §3) | `screen` features: FWHM/HFR (radial/tangential), rings + ice score, beam-centre offset (ring fit, virtual powder, point symmetry) | Synthetic bias/recovery tests pass; beam-shift recovery measured on the reference sets |
| M4d ✅ | `screen` writes a NeXus file of the selected frames (`output.nxs`): a copy of the input whose `data` is a VDS over only the selected images, serial and grid data first ([spotfinding §4](docs/spotfinding.md#4-quicken-screen-rapid-feedback)) | `dials.import` on the output gives the same models as on the input, and pixel-identical images at the selected frames; rotation input is refused |
| M5 ✅ | `fs` serial: DIALS algorithms (staged references) + `.refl` writer + hit summary (`output.hits`) + optional spot table (`output.spots`) | Serial spots match DIALS; `dials.ssx_index` runs on output |
| M6 ✅ | Rotation 3D merge | Rotation spots match DIALS on `thaumatin_i03_rotation` |
| M7 (started: aarch64 `screen` and `fs` kernels and bitshuffle; `criterion` micro-benchmarks, `i32` dispersion sums, banded single-image threading in `fs`; x86-64 AVX2 dispatch, unshuffle and kernels; AVX-512 dispatch and kernels; validation §4) | Performance: pipeline, fused SIMD kernels (runtime dispatch) for all algorithms, buffer pools, benchmarks; decide fusion granularity | Documented frames/s for `screen` and `fs`; fused paths bit-identical to staged references |
| M8 | GPU backend (`wgpu` first; [spotfinding §3.3](docs/spotfinding.md#33-gpu-not-in-the-initial-pass-behind-a-backend-trait)) | Bit-identical to the staged references on macOS and Linux; throughput numbers |
| M10 (implemented 2026-11-27; calibrated against decoys of the best 2026-11-28: no wrong cell called on the PAL runs; albion, streaming, per-frame columns and Niggli flags not yet: indexing §2, §5) | Candidate cells in `screen` ([indexing §2](docs/indexing.md#2-candidate-cells-in-screen-the-powder-likelihood)): `quicken-index` crate (cells, space-group absences, reflection lists), powder likelihood with global geometry fit and per-shot wavelength jitter integrated out, frame bootstrap, report and line-overlay plot | albion picks its cell against decoys, with hits-to-decisive reported; a scale-degenerate decoy is flagged; synthetic recovery of cell, beam offset and jitter ([indexing §5](docs/indexing.md#5-validation)) |
| M11 ✅ (2026-11-29: §4.1 without a cell, `max_lattices` loop; known cell and/or space group with the `real_space_grid_search` fallback; compared on albion, CuNiR and the grid scans: indexing §4.1, §4.2, §5) | `quicken index` for stills ([indexing §4](docs/indexing.md#4-quicken-index)): no prior knowledge by default, candidate cells optional | Indexed images and cells compared with `dials.ssx_index` on albion and the grid scans |
| M12 ✅ (2026-11-29: indexing §4.3) | `screen index.sample=`: cell suggestion from indexing a sample of hits ([indexing §4.3](docs/indexing.md#43-in-screen-an-opt-in-cell-suggestion)) | Suggests albion's cell |
| M13 ✅ (2026-11-29: [integration](docs/integration.md); albion identical to DIALS, and in xia2.ssx: integration §4, validation) | `quicken integrate` for stills: the ellipsoid integrator (`simple6`, `simple1`) as `dials.ssx_integrate` runs it for xia2.ssx, and an `integration.backend` in xia2.ssx | Crystals and reflections integrated, intensity and partiality correlation with DIALS on albion; `xia2.ssx_reduce` merging statistics from both backends ([integration §4](docs/integration.md#4-validation)) |
| M14 (studied 2026-11-29: [dials-reduction](docs/dials-reduction.md); scale matches DIALS on the full Helsinki job, [scale plan](docs/quicken-scale-plan.md); merge done through full-size acceptance on Helsinki and CcP (packets 1–8, 2026-12-07; partial merges and throughput are follow-ons), [merge plan](docs/quicken-merge-plan.md); xia2 `scaling.backend`/`merging.backend` on the xia2 branch, validation "Reduction backends") | `quicken scale` (KB scaling of stills, as xia2.ssx_reduce runs `dials.scale`) and `quicken merge` (merging, statistics, French–Wilson, MTZ), and a `reduction.backend` in xia2.ssx; cosym stays in DIALS | Scales, error model, scaled and merged intensities and table 1 against DIALS on albion (I23) and dtpb ([dials-reduction §8.2](docs/dials-reduction.md#82-the-parity-bar)) |
| M15 (implemented 2026-12-11: rotation and stills processed by DIALS with recovered models matching the truth, and the CC½ point near the requested resolution on rotation; open: the stills calibration against xia2.ssx CC½, PDB input through DIALS: [sim](docs/sim.md)) | `quicken sim`: synthetic NXmx rotation sweeps and stills from a PDB or MTZ, Poisson counts, air/ring/ice background and beamstop, the true models alongside, bit-reproducible across machines and thread counts | DIALS imports, indexes and processes the data; recovered models match the truth; DIALS' CC½ = 0.3 point near the requested resolution ([sim §6](docs/sim.md#6-validation-and-open-points)) |
| M16 (implemented 2026-12-19: native for static and scan-varying sweeps; accepted against DIALS nproc=1 on 1VQR, 8BXT, 9XYK and 9S04; single pass, two passes or row strips chosen from the memory limit; 3.4–12.7× faster than DIALS on 24 cores at 13–22% of its memory; relaxed agreement with DIALS accepted 2026-12-20; open: running the x86-64 SIMD kernels' bit-identity tests and timings with the current arithmetic, an f32/SIMD foreground mask (change 5), the per-frame join on unconfined many-core runs: [rotation integration plan](docs/quicken-integrate-rotation-plan.md)) | `quicken integrate` for rotation sweeps: `dials.integrate` defaults (`gaussian_rs`, GLM background, profile fitting in reciprocal space) on `dials.refine` output | Statistically equivalent to `dials.integrate` and the same merging statistics downstream on 8BXT, 9S04 and 9XYK and on multi-sweep 1VQR (36GK out of scope: non-NXmx input); at least 3–4× faster than DIALS on the same cores, at a quarter of its memory or less ([plan §4](docs/quicken-integrate-rotation-plan.md#4-parity-bar)) |
| M17 (implemented 2026-12-18: single sweeps and multi-sweep 1VQR match `dials.scale`, accepted by both mergers; open: weak or disconnected sweeps, end-to-end fixtures, thread comparisons, performance goals: [rotation scaling plan](docs/quicken-scale-rotation-plan.md)) | `quicken scale` for rotation sweeps: `dials.scale`'s physical model (smooth scale and decay, spherical-harmonic absorption), intensity combination, full-matrix errors, `d_min=auto`, several sweeps; symmetry is covered by M18 | Statistically equivalent to `dials.scale` and the same merging statistics downstream on 8BXT, 9S04, 9XYK, 1VQR and 36GK ([plan §4](docs/quicken-scale-rotation-plan.md#4-parity-bar)) |
| [M18 (native P1 rotation inputs)](docs/quicken-symmetry-plan.md) | `quicken symmetry` for rotation sweeps, from integrated data through Laue scoring, reindexing and screw-axis tests | [All five reference pairs](docs/quicken-symmetry-parity.md) match DIALS Hall symbols and every reflection column. Open work includes score parity, centred inputs and wider lattice coverage. |
| [Static refinement](docs/quicken-refine-plan.md#implementation-status) (native for single panels) | `quicken refine` on stills and `scan_varying=False` sweeps without Python | [Five HDRMX comparisons](docs/quicken-refine-plan.md#native-static-benchmark-on-hdrmx) passed. Four reached 10× end-to-end on eight CPUs. 36GK measured 9.8×. |
| [Rotation indexing](docs/indexing.md#45-rotation-indexing) (native) | Single-panel sweeps index in Rust (FFT3D search, candidate fits, refine_shells); other inputs are rejected as not implemented | [Validated on 15 HDRMX datasets](docs/quicken-refine-plan.md#hdrmx-validation-on-2026-12-20), multi-sweep included, 18× faster than DIALS in total. Next: multi-panel, known symmetry, multiple lattices, joint indexing. |
| [Scan-varying refinement](docs/quicken-refine-plan.md#3-implementation-sequence) (native, crystal only) | `scan_varying=Auto`/`True` with a varying crystal run in Rust; other settings are rejected as not implemented | [14 of 15 HDRMX datasets identical to DIALS](docs/quicken-refine-plan.md#hdrmx-validation-on-2026-12-20) (9PBX: one roundoff outlier flip), 70× faster in total. Next: centroid analysis for Auto interval widths; varying beam, detector and goniometer models. |
| [M19 (implemented 2026-12-21: packets 1–6; 320/320 perturbed HDRMX cases and no false accepts against DIALS' 106/320; header-first revision: [parity](docs/quicken-beam-search-parity.md))](docs/quicken-beam-search-plan.md) | `quicken search_beam_position` for rotation sweeps: candidates from the header, common header errors, point symmetry, local Sauter–Poon phase peaks and a wide grid, each checked by native indexing, with an off-by-one check; the first prerequisite of a xia2-style driver | On HDRMX and dials.data sets with perturbed headers (0.5–32 mm shifts, header errors) and narrow sim sweeps: preserve downstream success with zero false accepts and report unverified headers separately ([plan §4–5](docs/quicken-beam-search-plan.md#4-validation)) |
| [M20 (in progress: packets 1–2 and one-sweep header verification from packet 6, 2026-12-21: [parity](docs/quicken-xia2-parity.md))](docs/quicken-xia2-plan.md) | `quicken xia2`: native rotation processing from images to merged MTZ in one command, integrating in P1 and deciding symmetry afterwards; blank detection, a common setting across sweeps, resolution then rescale, absences, unmerged MTZ, a decision report. Needs M19 for the default `trust_beam_centre=False` | Against xia2 (`integrate_p1=True reintegrate_correct_lattice=False`) on the HDRMX and dials.data rotation sets: same space group, cell within 0.1%, resolution within 0.05 Å, table 1 within M17's tolerances; speed target agreed from the baselines ([plan §5](docs/quicken-xia2-plan.md#5-validation)) |
| M9 | General image layouts: split-frame VDS (e.g. Jungfrau module mosaics), sub-frame chunks, further filters ([ingest §3](docs/ingest.md#3-supported-image-layouts-phase-1)) | Pixel-identical vs dxtbx on a split-frame VDS dataset; streaming and fused paths still bit-identical |

M1–M3 can partly run in parallel. `screen` (M4) comes first because rapid feedback is the
priority. Serial (M5) comes before rotation (M6) by design.

---

## 10. Decisions

Decided (2026-11-26). One line each; the detail lives where linked.

1. **Imagesets:** `ImageSequence` only, serial as still sequences; no legacy shapes or scan JSON; msgpack `.refl` out of scope (§4.2, §6.2).
2. **Serial vs rotation detection:** automatic from the scans (no DLS-specific metadata takes priority), with a CLI override (§4.3).
3. **Hit:** an indexable image; proxy ≥ 30 strong spots ([spotfinding §2](docs/spotfinding.md#2-hit-finding-outputs)).
4. **`hits_only` (later):** keeps original image indices ([spotfinding §2](docs/spotfinding.md#2-hit-finding-outputs)).
5. **`.reflex`:** not a format, only a design constraint (§6.3).
6. **GPU:** macOS, Linux, Windows if possible; later; `wgpu` first ([spotfinding §3.3](docs/spotfinding.md#33-gpu-not-in-the-initial-pass-behind-a-backend-trait)).
7. **License:** BSD-3-Clause.
8. **PHIL:** phil-rs is a separate project, a submodule at `external/phil-rs` ([phil §1–2](docs/phil.md#1-phil-rs-as-an-independent-project)).
9. **Correction:** scalar gain/pedestal now; per-pixel maps abort ([spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)).
10. **`per_image_statistics`:** not implemented; the per-image table is `output.hits` ([phil §6](docs/phil.md#6-unsupported-dials-parameters-and-provenance)).
11. **Inputs:** one input file per invocation in Phase 1 (§5); `screen` takes several.
12. **`output.hits` resolution limit:** min-d over the strong spots, for now ([spotfinding §2](docs/spotfinding.md#2-hit-finding-outputs)).
13. **Multi-axis goniometer:** in M1 (§4.1).
14. **`.expt` history:** preserve and append one quicken entry per write (§4.1).
15. **`quicken screen` first** (M4), 2D per frame, usefulness-validated ([spotfinding §4](docs/spotfinding.md#4-quicken-screen-rapid-feedback)).
16. **Threshold sums:** integer banded sliding windows, no SAT, no double replica ([spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)).
17. **Kernels:** staged scalar references; fused CPU/GPU kernels bit-identical to them ([spotfinding §3.1](docs/spotfinding.md#31-kernel-structure-staged-references-fused-production-kernels)).
18. **`fs` algorithms selectable** via `threshold.algorithm` ([spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)).
19. **Tables:** Arrow/Parquet for `screen` and optional `fs` outputs; `.refl` stays HDF5 ([spotfinding §2](docs/spotfinding.md#2-hit-finding-outputs)).
20. **Image layouts:** whole-frame bitshuffle/LZ4 only in Phase 1; others abort; split-frame VDS in M9 ([ingest §3](docs/ingest.md#3-supported-image-layouts-phase-1)).

Decided (2026-11-27):

21. **Gain:** default `None`; `gain = 1` is treated as no gain in `poisson_local`, while the DIALS algorithms keep DIALS' gain formulas for exact parity ([spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)).
22. **`screen` kernel:** fixed 7×7, possibly compile-time; `kernel_size` stays user-adjustable in `fs` ([spotfinding §4](docs/spotfinding.md#4-quicken-screen-rapid-feedback)).
23. **`fs` output:** no `xyzobs.mm.*` ([spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)).
24. **`force_2d`:** not supported ([phil §6](docs/phil.md#6-unsupported-dials-parameters-and-provenance)).
25. **Pixel storage:** pixels stay in their stored type; wide sums only off the fast path ([ingest §4](docs/ingest.md#4-pixel-type-and-bit-depth), [spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)).
26. **DIALS bugs:** not reproduced bug for bug where a correct version is simpler or faster ([spotfinding §1](docs/spotfinding.md#1-threshold-algorithms)).
27. **Parity criterion:** exact parity with `dials.find_spots` (spot counts per image and spots); revisit only if a big problem turns up. Floating-point ordering and rounding differences are accepted (2026-11-27): DIALS' double accumulation (decision 16), FMA contraction in DIALS' arm64 build, and the reordering optimised kernels need. Each must be shown to be one by a test or an investigation ([validation §2](docs/validation.md#2-parity-harness)).
28. **`output.shoeboxes`:** default `False` in quicken (DIALS defaults `True`; the parity harness sets it explicitly on both sides).
29. **`-o`:** kept as a quicken alias of `output.reflections`.
30. **`/nx_reflections`:** not written; `dials.ssx_index` runs on quicken's `.refl` without it ([validation §2](docs/validation.md#2-parity-harness)).
31. **`index` name:** full indexing, no prior knowledge by default, candidate cells optional; choosing between candidate cells from pooled spots is in `screen`; both use a `quicken-index` library crate ([indexing §1](docs/indexing.md#1-scope-and-names)).

Decided (2026-11-28):

32. **`index` starts DIALS-equivalent:** `fft1d`, the stills candidate choice, the greedy multiple-lattice loop, and `real_space_grid_search` as a fallback when a cell is given; other methods are candidate options judged against it ([indexing §4.1, §4.4](docs/indexing.md#41-without-prior-knowledge-the-default)).

Decided (2026-12-17):

33. **Rotation: integration before indexing.** `quicken integrate` for rotation data comes first, on `dials.refine` output; the follow-on [rotation indexing design](docs/indexing.md#45-rotation-indexing) depends on the static library in the [refinement plan](docs/quicken-refine-plan.md). Its parity bar is statistical equivalence with DIALS, not ULP parity ([rotation integration plan §4](docs/quicken-integrate-rotation-plan.md#4-parity-bar)).

Open:

- **CLI `--serial`/`--rotation` override (§4.3):** not implemented yet in `quicken
  import`; detection is automatic from the scan.
- **Multi-wavelength (MAD) merge:** `quicken merge` stops when the wavelengths form more
  than one group (`wavelength_tolerance`), so HDRMX 3OUT (0.97856 and 0.77483 Å) does not
  merge. `dials.merge` (`merge_data_to_mtz`) merges and truncates each wavelength group
  separately, with one best unit cell over all experiments, per-wavelength statistics and
  FreeR flags generated once over the combined Miller set. Its MTZ has HKL_base and one
  dataset per wavelength (crystal_2, crystal_3…, dataset FROMDIALS) with every column
  suffixed `_WAVE1`, `_WAVE2`…. Single-wavelength output must not change.
- **Eiger "nearly NeXus" masters:** HDRMX 36GK's CLS master files have no
  `definition = NXmx`, which dxtbx reads as `FormatHDF5EigerNearlyNexus`. dx2rs rejects
  them, so `quicken import` needs the `bench convert` NXmx copies (`36GK_NXS`).
- **`valid_image_ranges` in scale's `.expt`:** `dials.scale` writes
  `scan.valid_image_ranges` keyed by experiment identifier (e.g. `{"<id>": [[1, 200]]}`),
  the image ranges kept after any `exclude_images` or batch rejection; quicken scale writes
  it empty (seen on HDRMX 6DKM, 2026-12-20). Downstream DIALS tools that read it (image
  exclusion, multi-crystal workflows) then see no valid ranges. Write it as DIALS does.
- **Possible: dxtbx format fallback.** Read formats dx2rs does not understand through
  dxtbx's format registry, much slower than native but covering the inputs dxtbx reads
  (non-NXmx HDF5 such as the Eiger masters above, TIFF, stills or multi-panel CBF headers
  outside the numbered layouts, beamline-specific classes). Pixels would come through a
  `Source::Dxtbx` variant beside `Nexus` and `Files` in `crates/dx2rs/src/image/source.rs`,
  implementing `ImageSource` with `get_raw_data(i)`; masks and trusted ranges come from
  dxtbx too (`imageset.get_mask`, static masks). Options, roughly in order of effort:
  - *External `dials.python` workers*: import by running `ExperimentListFactory` and
    reading back its `.expt` (small); pixels from a pool of worker processes through
    shared memory (about a week). Needs a DIALS installation.
  - *Embedded interpreter (pyo3)*: models and frames read in process with no copies or
    protocol. dxtbx decoding mostly holds the GIL (h5py releases it during reads, cbflib
    does not), and boost.python extensions rule out per-interpreter GILs, so decoding
    would be close to serial; a format-class crash takes quicken down.
  - *Embedded, run as quicken's own workers*: quicken re-executes itself
    (`quicken __dxtbx-worker`) with the embedded interpreter, for process-level
    parallelism and crash isolation from one binary; shared memory between quicken
    processes for frames; imports can stay in process.
  - *Bundled dxtbx*: a statically linked interpreter (e.g. python-build-standalone) with
    dxtbx's pure-Python modules zipped in the binary (`zipimport`) and its compiled
    extensions (dxtbx, boost.python, cctbx scitbx/flex, cbflib, HDF5/h5py, hdf5plugin,
    numpy) unpacked to a cache on first use, as PyInstaller does: no DIALS needed, but
    hundreds of MB and per-platform builds for each dxtbx update. A middle way loads
    dxtbx from an installed DIALS/conda environment when found, bundling as a build option.
  Multi-panel detectors would import but may not process end to end. Make the fallback
  opt-in or loudly logged (e.g. `format.fallback=dxtbx`) so a slow path never slips into
  benchmarks unnoticed.

New questions go here as they come up.

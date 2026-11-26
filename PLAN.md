# quicken — plan

A Rust reimplementation of the DIALS processing pipeline, starting with a very fast
`find_spots` for hit-finding over large serial and rotation datasets. It reads and writes
DIALS-compatible files (`.expt` JSON, `.refl` HDF5), so you can mix quicken and DIALS
programs in one workflow.

Status: **planning**. Nothing is implemented yet. See [docs/formats.md](docs/formats.md)
for the on-disk format details this plan depends on.

---

## 1. Goals and non-goals

**Goals**

- One binary, `quicken`, with DIALS-like subcommands (`import`, `find_spots`, `screen`, and
  later `index`, `integrate`, …) and forgiving names (`quicken fs`).
- **Rapid feedback first.** `quicken screen` (§7.4) classifies frames and measures
  per-frame quantities (spots, spot size, rings, beam-centre offset) as fast as the data
  arrives. It optimises for useful answers, not DIALS parity.
- A `dx2rs` crate that reproduces the dxtbx data models (Beam, Detector, Goniometer, Scan,
  Crystal, Experiment, ExperimentList, imagesets) with byte-compatible `.expt` JSON.
- Explicit, first-class support for **both serial (stills) and rotation** Nexus data. Serial
  comes first: spots on consecutive images are **never** merged.
- `find_spots` that runs without an explicit import: if you pass a `.nxs` file instead of an
  `.expt`, it imports internally.
- Throughput limited by I/O and decompression, not computation. CPU SIMD with runtime
  multi-dispatch from day one, and a backend seam so GPU can be added without restructuring.
- `find_spots` with the DIALS algorithms matches DIALS (`dials.find_spots`), checked on
  every change by a parity harness. Other algorithms (§7.1) and `screen` are validated by
  usefulness metrics instead (§8).

**Non-goals (for now)**

- Image formats other than Nexus/HDF5 (CBF etc.). The `Format` abstraction must still allow
  adding them later.
- `ImageSet` and `ImageSweep`. Serial data uses still sequences (§4.2).
- The Python API, PHIL compatibility beyond the subset of parameters we implement, and
  multi-process (`mp.method`) emulation.

---

## 2. Phase 1 target

```
quicken screen /dls/i24/data/.../serial_1.nxs --table screen.parquet \
    --select "n_spots >= 30 && fwhm_med < 4.8" --selected frames.txt
quicken fs     /dls/i24/data/.../serial_1.nxs --hits hits.json -o strong.refl
```

`screen` comes first (§7.4, M4). It shares the image pipeline and the threshold and
labelling kernels with `fs`. The steps below describe `fs`.

1. Open the Nexus file. Build an `ExperimentList` in memory: one experiment per image for
   serial data, one per sweep for rotation data.
2. Read raw compressed chunks, then decompress and threshold them in parallel.
3. Serial: label each image in 2D independently. Rotation: label in 2D, then merge across
   frames in 3D (as DIALS does).
4. Compute per-image statistics and classify each image as hit or miss.
5. Write any of: a per-image summary (JSON/CSV), `strong.refl` (DIALS-readable),
   `imported.expt`. Optionally keep hits only.

Success criteria for Phase 1:

- Spot lists match `dials.find_spots` on the reference datasets (§8): same number of
  spots per image, and centroids within 1e-3 px.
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
      src/reference/         #   staged scalar reference per algorithm (§7.3)
      src/cpu/               #   fused SIMD/rayon kernels (default)
      src/gpu/               #   wgpu / cuda (later)
    screen/                  # per-frame features (FWHM, rings, beam centre), Arrow table,
                             #   selection-expression parser
    accel/                   # backend trait, CPU feature detection, dispatch, buffer pools
    quicken/                 # the binary: CLI, subcommand resolution, pipelines, reporting
  external/phil-rs/          # git submodule → github.com/ndevenish/phil-rs (§5.1)
  tools/parity/              # scripts that run DIALS vs quicken and diff outputs
  docs/
```

Package names: `dx2rs` and `quicken` keep their names. The other crates are published
under a `quicken-` prefix (`quicken-h5io`, `quicken-codecs`, `quicken-accel`,
`quicken-reflection`, `quicken-spotfinder`, `quicken-screen`) so their generic directory names don't read as
third-party crates. Workspace settings: edition 2024, `rust-version = "1.100"` (no
`rust-toolchain.toml` pin; use the current stable), release profile with fat LTO and one
codegen unit, and dependencies optimised in dev builds.

Why `h5io` and `codecs` are separate crates: the fast path needs raw chunk access, not the
HDF5 filter pipeline (§6.1). Both crates are reused by the `.refl` writer (LZ4 shoeboxes),
and they are the parts most likely to get platform-specific SIMD code.

**Key dependencies (proposed)**

| Need | Crate | Notes |
|---|---|---|
| HDF5 | `hdf5-metno` 0.15 / `-sys` 0.12.7 | **Require HDF5 ≥ 2.0** (decided). That gives one API surface (references, chunk I/O) and no 1.x compatibility code. The bindings support 2.0–2.2 (conda here has 2.1.0, brew 2.2.0). Needs `H5Dread_chunk` / `H5Dwrite_chunk` via `-sys`. A `build.rs` check fails the build with a clear message on 1.x. |
| LZ4 | `lz4_flex` | Pure Rust and fast. Benchmark against `lz4` (C) before deciding. |
| Bitshuffle | in-house (`codecs`) | Small bit-transpose kernel. Write it with NEON/AVX2/AVX-512 variants. |
| CLI | `clap` (derive) | Subcommand names are resolved *before* clap (§5). |
| JSON | `serde`, `serde_json` (with `preserve_order`, `float_roundtrip`) | Keeps field order and float formatting stable for diffing. |
| Parallelism | `rayon`, `crossbeam-channel` | Bounded pipelines. |
| SIMD dispatch | `multiversion` (first choice), `std::arch` where needed | See §7.1. |
| Linear algebra | `nalgebra` (fixed-size `Vector3`/`Matrix3`) | Models only, not hot loops. |
| PHIL | `phil-rs` (**separate project**, `github.com/ndevenish/phil-rs`) | A **git submodule** at `external/phil-rs`, used as a Cargo path dependency (`phil-rs = { path = "external/phil-rs" }`). It is not a workspace member, so it keeps its own `Cargo.lock`/CI. Shared with the future Rust `dials` front end (§5.1). |
| Logging | `tracing` | |
| Tables | `arrow`, `parquet` | `screen` tables, and an optional columnar spot output from `fs` (§7.2). `.refl` stays HDF5 for DIALS. |
| GPU (later) | `cudarc` | Port the fast-feedback-service kernels (§7.3). |

---

## 4. dx2rs — the dxtbx model reproduction

### 4.1 Models

Plain Rust structs that mirror the dxtbx JSON, plus the derived geometry quantities that
spotfinding needs (pixel → lab coordinates, resolution per pixel for `d_min`/`d_max`,
ice-ring filtering, and the `xyzobs.mm` conversions).

- `Beam`: monochromatic first. Keep room for the polychromatic and TOF variants without
  implementing them.
- `Detector`: panels plus the hierarchy tree, written out in full, because DIALS writes
  `hierarchy` even for single-panel detectors. Handle `px_mm_strategy` (Simple vs
  ParallaxCorrected), `mu`, `thickness` and `material` because the parallax correction
  changes `xyzobs.mm`. Per-panel `mask` rectangles and `trusted_range`.
- `Goniometer`: single-axis (`rotation_axis`, `fixed_rotation`, `setting_rotation`) **and**
  multi-axis (`axes`, `angles`, `names`, `scan_axis`), both in M1. Nexus rotation imports
  always produce the multi-axis form (dxtbx `format/nexus.py` builds it from the
  NXtransformations chain; thaumatin: 3 axes, `scan_axis=2`), so M1's round-trip and M2's
  import parity both need it. Derive `rotation_axis`/`fixed_rotation`/`setting_rotation`
  from the axes exactly as dxtbx's `MultiAxisGoniometer` does.
- `ExperimentList` history: dxtbx always writes a top-level `"history"` list and appends
  one entry per `as_json` call (`docs/formats.md` §1). quicken preserves the history it
  reads and appends its own entry, `<UTC>Z|quicken.<cmd>|v<version>`, on every write.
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
(`dials.import convert_stills_to_sequences=True`). Unlike `ImageSet`, still sequences keep
the goniometer and scan, which matters for grid-scan analysis (motor positions, per-image
timing).

I checked what DIALS writes for a serial Nexus file (`SACLA-MPCCD-run197287-0-nexus.h5`,
`convert_stills_to_sequences=True`):

- **One** `ImageSequence` for the file, with `"single_file_indices": [0, 1, 2, …]`.
- **One experiment per image.** All share the detector, the goniometer and the imageset.
  Each has its **own scan** (`image_range [i, i]`, `oscillation_width` 0) and its **own
  beam**.

Rotation data is the same structure with one experiment covering the scan.

The Rust model therefore needs no imageset kinds:

```rust
struct ImageSequence {
    template: PathBuf,                        // the Nexus master file
    single_file_indices: Option<Vec<usize>>,  // present for still sequences
    mask, gain, pedestal, dx, dy: Option<…>,
    params: ImageSetParams,                   // dynamic_shadowing, multi_panel, lazy
}
```

Serial vs rotation is a property of the **experiments**, not of the imageset type. A still
experiment has a single-image scan with zero `oscillation_width`. A rotation experiment has
a multi-image scan. Note that the DIALS rotation output has per-image `oscillation`
(start angles) but **no** `oscillation_width` key, so derive the width from the start
angles when the key is missing. Rotation sequences also carry `single_file_indices`
(`[0 … n-1]`).
`find_spots` uses this to choose between 2D-per-image and 3D-merge (§7.1).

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
    fn pixel_type(&self) -> PixelType;                  // U16 | U32 | I32 | F32…
    fn raw_chunk(&self, index: usize) -> Result<RawChunk>; // compressed bytes + filter info
    fn decode_into(&self, chunk: &RawChunk, out: &mut ImageBuf) -> Result<()>;
}
```

Splitting `raw_chunk` (I/O, ideally serial per file) from `decode_into` (CPU, parallel) is
the core performance decision (§6.1). Generic code is monomorphised over the pixel type, so
there is no per-pixel branch and no separate 16-bit and 32-bit builds.

---

## 5. CLI and subcommand resolution

Single binary `quicken`. Subcommands are registered with a canonical name and optional
aliases. Before clap parses the arguments, a resolver rewrites `argv[1]` using these rules,
in order:

1. **Normalise:** strip a leading `dials.` and treat `-`/`_`/`.` as equivalent
   (`find-spots`, `dials.find_spots` → `find_spots`).
2. **Exact match** on the canonical name or an alias.
3. **Word initials:** `fs` → `find_spots`; `ssxi` → `ssx_index` later.
4. **Unique prefix:** `imp` → `import`; `find` → `find_spots`.
5. **Unique per-word prefix:** `fi_sp` → `find_spots`.
6. **Ambiguous** → error listing the candidates. **No match** → error with the closest
   names by edit distance. Never guess silently.

Resolve against an explicit table so that adding a subcommand later can't silently change
what an abbreviation means. A unit test asserts that every documented abbreviation resolves
uniquely.

**Inputs.** Each processing subcommand accepts either models (`.expt` [+ `.refl`]) or raw
data (`.nxs`, `_master.h5`). For raw data it runs the same code path as `quicken import`
in memory. `--write-imported <path>` saves the result. Phase 1 accepts a **single input
file** per invocation; multiple inputs come later.

**Argument classification** (as in DIALS): clap owns program-level flags (`-v`, `--nproc`,
`-c/--show-config`, `-e/--expert-level`, `-a/--attributes-level`, `--help`). Every
positional argument is then classified:

- An existing file with a data or model extension → input.
- `*.phil` → parameter file.
- `key=value` → PHIL assignment.
- Anything else → error.

Algorithm parameters live **only** in PHIL. There are no parallel `--sigma-strong` flags,
so DIALS command lines copy-paste unchanged and the parity harness can drive both programs
with identical arguments.

### 5.1 PHIL parameters (`phil-rs`, a separate project)

DIALS programs have dozens of nested parameters, and PHIL is how users already express
them. quicken uses PHIL syntax and parameter names wherever the parameter exists in DIALS.

**phil-rs stays an independent repository and crate.** It has a second, earlier-planned
consumer: a Rust `dials` executable (`dials import`, `dials find_spots`, …) that parses and
validates arguments in milliseconds and then hands off to Python. Both consumers need the
same core, so phil-rs must stay **application-agnostic**:

- **No quicken dependencies.** Domain types (`experiment_list`, `reflection_table`,
  `space_group`, `unit_cell`) are registered by the consumer through a `TypeRegistry`
  trait. quicken registers real loaders. The `dials` front end registers lightweight
  checks such as "file exists and has a plausible extension".
- **Masters loaded at runtime, not only embedded.** The `dials` front end will load master
  PHIL dumped from the Python programs (like `all_dials.phil`, split per program and cached).
  quicken embeds its own with `include_str!`. Same API either way.
- **Output of the merged, validated parameters** as PHIL text (what
  `libtbx.phil` will re-parse on the Python side) and as JSON. This is the hand-off format
  to Python, and it is also what quicken stores in provenance.
- **Optional features:** `serde` (typed extraction; quicken needs it, the front end may
  not) and `diagnostics` (pretty error rendering).
- **Shared CLI pieces, possibly:** both executables want the same fuzzy subcommand
  resolution (`dials fs` / `quicken fs`) and the same positional-argument classification
  (file / `.phil` / `key=value`). These could live in phil-rs behind a `cli` feature, or
  in a tiny separate crate. Decide when the `dials` front end starts. Until then, keep
  them in a self-contained `quicken::cli` module with no quicken-specific dependencies, so
  moving them out is mechanical.

**quicken may change phil-rs freely.** It can rewrite the parse tree, change the API,
replace the grammar or restructure the crate, whenever quicken's needs call for it. phil-rs
has no other users yet, so there is no compatibility to preserve. The only constraint is
**logical separation**: changes are made and committed in the phil-rs repo as
general-purpose PHIL features, and nothing in phil-rs may reference quicken, dxtbx models
or file formats. quicken-specific parameter definitions, structs and type registrations
live in quicken. The submodule pointer moves whenever quicken needs a newer phil-rs.

**Starting point: `/Users/nickd/dials/phil/phil-rs`.** I checked it:

- The committed `HEAD` builds and passes its 83 tests.
- It accepts the full `all_dials.phil` corpus (31.6k lines covering 69 DIALS programs at
  attribute level 3) and `all.phil` (cctbx-wide) without a parse error.
- The grammar is a single rust-peg parser that already handles the *structure* of many
  PHIL quirks: continued quoted strings, `\` line escapes, comments inside values, dotted
  definitions, inline options, and `call=` with arguments.
- The uncommitted `QuoteStateTracker` refactor in its working tree is **abandoned**
  (decided). It was an attempt to fix writer quoting by guessing after the fact which
  strings need quotes. That approach is unreliable because the parser had already thrown
  away the original quoting. The fix is to keep each token's quote style from the parser
  (below).

**Differential test against `libtbx.phil` (2026-11-26).** I parsed both corpus files with
`libtbx.phil` and with phil-rs, then compared every definition's path and value. Scripts:
`/private/tmp/claude-504/-Users-nickd-dials-quickening/9717c3c4-3bc3-4af0-9e55-c04a3265f6db/scratchpad/philcmp/`.
They're in a temporary directory, so turn them into a permanent phil-rs test.

| Corpus | Definitions (libtbx / phil-rs) | Findings |
|---|---|---|
| `all_dials.phil` | 2088 / 2088, same paths | **28 values tokenised wrongly** (all DIALS-relevant): `3,3` → `3 ,3`, `20.` → `20 .`, `1. 0. 0.` → `1 . 0 . 0 .`, and choices `*auto 3d flat3d 2d` → `*auto 3 d flat3d 2 d`, which breaks the choice itself. |
| `all.phil` | 7309 / 7326; paths diverge at index 363 | The `!` disable marker is parsed then **discarded**, so disabled scopes and definitions (`!name {…}`, `!a=b`) become active. Also `d=1 1/2` → `1 1 /2` (the same tokeniser bug). |

Root causes:
1. **Tokenising:** the grammar tries `number()` before `string()` with no word-boundary
   check, so a word that starts with a number is split. PHIL values are
   **whitespace-delimited words** (plus quoted strings). Numbers have no meaning at the
   syntax level; type conversion belongs in stage 2.
2. **Disable marker dropped:** `("!" _*)?` is matched but not recorded. It must be a flag
   on the node (and on options: `!.help`).
3. **Writer (`to_philstr`):** values are written unquoted, so words containing `;`, `{`,
   `}`, `#`, whitespace or quotes are misread on re-parse (e.g. `f="1;1/2"`,
   `template = "{prefix}_…"`). `.type` is printed with Rust `Debug`
   (`Other("choice")`). Explicit `None` attributes are replaced by defaults
   (`.optional = None` → `True`), and `.style` is written empty. The regenerated text is
   not valid PHIL, so round-trip tests against `libtbx.phil` fail. That is how these bugs
   went unnoticed.

A simpler grammar that mirrors `libtbx.phil.tokenizer` probably fixes 1 and 2 by design:
a word tokeniser (quoted / unquoted words, with spans and quote style) and a small
structural parser over the tokens.

So the syntax layer is a **usable starting point with real bugs**. Its test cases and
corpus are worth more than its grammar. Remaining gaps:

| Gap in phil-rs | Needed for quicken |
|---|---|
| Tokeniser splits numbers from words; `!` discarded; writer doesn't quote | Word-based tokeniser; disabled flag on nodes; writer that re-emits original quoting and synthesises quotes only for new values. **Differential tests against `libtbx.phil` on both corpora** (paths, values, attributes, disabled state), run wherever DIALS is installed. |
| `.type` is stored as unparsed text (`DefinitionType::Other`) | A type registry: `bool int float str path choice ints floats strings words`, with `size`, `value_min/max` and `allow_none`, plus application-registered domain types (corpus has `experiment_list` ×64, `reflection_table` ×38, `space_group`, `unit_cell`). |
| Values are `Vec<String>`; quoting is lost | Keep tokens with quote status and source span, so that `None`/`Auto` stay distinct from `"None"` and choice `*` markers survive. |
| No source spans | Errors that point at file:line:col of the user's `.phil` or the command-line argument. |
| Errors via `String::leak()` into rust-peg's `&'static str`. Root cause: validation runs *inside* grammar actions (`{? Ok(DefinitionOptions::from_phil(o)?) }`) | Split parsing from validation (below). The grammar never fails for semantic reasons, so it never needs dynamic messages. |
| No semantics | **fetch/merge** (master + files + command line, with `.multiple` scope instances), **command-line interpretation** (unique path-suffix match: `sigma_strong=4` → `spotfinder.threshold.dispersion.sigma_strong`; ambiguity is an error listing candidates), **extract** to typed Rust, **show/diff** at expert/attribute levels. |
| `include scope x.y` refers to Python modules | Named-scope registry in Rust. quicken masters are written to need few includes. |
| Definition expert-level filter is inverted (`expert_level > def_level` hides) | Show items with `level <= requested`. The scope branch is already correct. |

**Architecture: three stages, each with its own error type.**

1. **Syntax (rust-peg):** text → a *raw* tree of scopes, definitions, includes and
   `.key = tokens` options. Every node and token carries a `Span`; tokens keep quote style.
   No interpretation and no `{? }` actions, so the only errors are peg's own
   expected-token errors. Unknown option keywords parse as raw options, to be rejected in
   stage 2 with a proper message. This is the phil-rs grammar minus its `from_phil` calls.
2. **Lowering/validation (plain Rust):** raw tree → typed `MasterScope`. This stage parses
   `.type` expressions (`float(value_min=0, allow_none=True)`), converts option values
   (bool variants, expert_level), validates defaults against types, and resolves includes
   from the registry. It collects **all** errors (`Vec<Diagnostic { span, message, notes }>`)
   instead of stopping at the first. Render diagnostics with `annotate-snippets` or
   `miette`.
3. **Semantics:** merge user sources into the master, interpret the command line, extract
   into structs, and show/diff output. User files and `key=value` arguments go through
   stage 1, then get validated against the *master* (not lowered as masters).

The split also means a user parameter file and a master definition share one grammar,
differing only in their stage-2/3 rules.

**How quicken code defines and consumes parameters.** There are two routes to the same
master; the derive route is the goal.

*Route A, text master (first, and kept for the Python front end):*

1. A command embeds a master PHIL string (`include_str!("find_spots.phil")`). Where a
   parameter exists in DIALS, copy its text from DIALS so names, defaults and help match.
2. Extract the merged tree into `#[derive(Deserialize)]` structs through a **serde
   `Deserializer` over the extracted PHIL tree**: scopes become structs, `.multiple` becomes
   `Vec`, `None` becomes `Option`, and choices become enums. `Auto` becomes an explicit
   `enum Auto<T>` wrapper (DIALS uses it heavily, e.g. `min_spot_size = Auto`).
3. A unit test per command checks the master and struct are in sync.

*Route B, derive macro (goal; a `phil-derive` proc-macro crate in the phil-rs repo):*

```rust
#[derive(Phil)]
/// Parameters for the dispersion threshold.
struct Dispersion {
    /// Gain of the detector
    #[phil(default = 1.0, min = 0.0)]
    gain: f64,
    #[phil(default = [3, 3], expert_level = 1)]
    kernel_size: [u32; 2],
    #[phil(default = Auto)]
    min_spot_size: Auto<u32>,
    algorithm: Algorithm,          // enum → .type = choice, default marked by #[phil(default)]
}
```

- The macro generates the master tree, emitted as PHIL text (`-c`, docs, the Python
  hand-off) **and** as the typed extraction, so struct and master can't drift apart.
- Doc comments become `.help`. Field types map to PHIL types (`f64` → `float`,
  `Option<T>` → `allow_none`, `Vec<T>` → `floats/ints/strings`, enums → `choice`,
  `Vec<Struct>` → `.multiple` scope). Attributes cover `expert_level`, `alias`, `caption`,
  `short_caption`, `style` and `deprecated`.
- Nested structs become scopes. `#[phil(flatten)]` and `#[phil(include = Other)]` replace
  `include scope`, so shared blocks (e.g. the spotfinder scope used by several commands)
  are a Rust type reused across commands.
- Tests per derived type: generated text parses with phil-rs **and** `libtbx.phil`, and
  defaults extract to `Default::default()`.

Sequencing: build stages 1–3 and route A first, because the derive macro targets their
data model. Once the derive exists, port quicken's commands to it. Keep route A for loading
masters at runtime (the Python front end).

**`--help` and parameter display.** Make help readable, not a PHIL dump:

- `quicken fs --help` prints the usage line, input forms, program flags, and a **parameter
  table**: one row per definition visible at the current expert level, with columns
  `parameter` (the shortest unique suffix, full path on `-v`), `type`, `default`, `help`
  (first sentence, wrapped to the terminal width).
- `--help -e 1|2|…` adds expert parameters. `--help <pattern>` filters rows by path
  substring (`quicken fs --help sigma`). A scope heading row groups each block.
- `-c` / `--show-config` still prints the effective PHIL (with `-a` attribute levels), for
  copying into files.
- Table rendering lives in phil-rs (a `help` feature), so the Python front end gets the same
  table. Terminal-width detection and colour come from the caller.

**DIALS parameters quicken doesn't implement:** recognise them by name but reject them.
Ship a frozen list of DIALS parameter paths per program, so we can say "known DIALS
parameter, not supported by quicken". That's better than "unknown parameter", and avoids
silently ignoring a parameter the user expected to take effect. The list starts with
`find_spots`' `per_image_statistics` — the per-image table stays quicken's own `--hits`
output, kept separate from the DIALS feature.

Effective parameters are logged at startup (`-c` prints them and exits) and stored in the
output provenance: a `/provenance` group at the root of the `.refl` HDF5 file. DIALS'
decoder only reads `/dials`, so it ignores this group (verify when the writer lands).

---

## 6. Data flow and file formats

### 6.1 Image ingest (the critical path for hit-finding)

For Eiger data (bitshuffle + LZ4, one chunk per image), the HDF5 filter pipeline is
single-threaded and is the bottleneck. Instead:

```
[reader thread per file] --H5Dread_chunk--> raw bytes
      │  bounded channel (backpressure; caps memory)
      ▼
[rayon workers]  bitshuffle+LZ4 decode, block-streamed into the threshold's row band
      ▼          → threshold → label → spot moments (same worker, band stays in cache)
      ▼
[collector]  orders results by image index, aggregates, writes outputs
```

**Stream the decode; don't materialise the frame.** The reason is memory bandwidth, not
latency. Parallelism across frames already hides the time spent waiting for one frame to
decode. But an Eiger2 16M frame (4148 × 4362 ≈ 18 Mpx) is 72 MB decoded as u32,
far larger than any cache. Decoding the whole frame and then thresholding it costs ≥ 72 MB
written and ≥ 72 MB read per frame through DRAM, more than 72 GB/s at 500 Hz, a large
share of an M3 Pro's ~150 GB/s. Streaming the decode into the ~11-row threshold band (§7.1)
keeps decoded pixels in cache, so DRAM only sees the compressed input (about 1–5 MB per serial
frame). For a GPU this matters even more (§7.3).

The bitshuffle/LZ4 chunk format supports this directly (`bitshuffle_core.c`; details in
`docs/formats.md` §4):

- a 12-byte header (total size, block size), then independent blocks, each bitshuffled
  and LZ4-compressed and prefixed by its compressed size. The default block is 8192 bytes
  (2048 u32 or 4096 u16 pixels, about half or one row). It is followed by one shorter
  last block and fewer than 8 trailing elements copied raw.
- **Streaming:** decode blocks in order into the band ring buffer. Block and row
  boundaries don't align, so carry a partial row over to the next block. Release each row
  once it is complete.
- **Parallel within a frame:** walking the size prefixes (one 4-byte read per block) gives every
  block's offset. A band's blocks can then be decoded on several cores or GPU workgroups.
  This is for latency (few frames, live streams) and the GPU. Batch throughput already comes
  from parallelism across frames.
- **API:** `codecs` decodes block ranges from the start (`decode_blocks(chunk, range,
  out)` plus a block-offset index). Whole-frame decode is built on top of that. Whole-frame decode
  is the staged reference (§7.3). A fused decode+threshold path must be bit-identical to it,
  which is easy because decoding is exact.
- Tile skip (§7.4) does not save decode work: a tile must be decoded to know its maximum.

**Supported image layouts (Phase 1).** The fast path handles exactly these layouts, and
`ImageSource` checks for them when it opens the file:

- A chunked dataset `(N, H, W)` with chunk `(1, H, W)` (one chunk per frame), filtered by
  bitshuffle/LZ4 (HDF5 filter 32008, compression = LZ4; `docs/formats.md` §4). u16 and u32
  both occur: thaumatin is u16, albion u32.
- A **whole-frame VDS** whose every mapping maps complete frames: virtual and source
  selections are regular hyperslabs with stride 1, spanning the full `H × W`, with
  frame ranges starting at `(k, 0, 0)`. Each source is a dataset of the kind above,
  usually reached through an external link (`FILE "."` + `data_00000N → file.h5//data`).
  This is the DLS master-file pattern, used by both reference sets. The mapping is
  resolved once at open into a table frame → (source file, dataset, local frame), and
  reader threads read raw chunks directly from the sources.

**Pixel type and bit depth.** The declared types can be wrong: sometimes the VDS has the
right data type and the source is mislabelled, sometimes the reverse. dxtbx copes because
it reads through the VDS (HDF5 converts source values to the VDS's declared type), then
applies a separately determined bit depth (`dxtbx/nexus/__init__.py` `_dataset_as_flex`,
`FormatNXmx*.get_raw_data`). Raw chunk reads bypass HDF5's conversion, so quicken must
settle this explicitly:

1. **Storage element size (how to decode the bytes):** take it from the chunk itself,
   i.e. the bitshuffle header's uncompressed byte count ÷ (H·W). Cross-check it against the
   filter's `elem_size` parameter and the source and VDS dtypes. A disagreement is logged
   with all values; a chunk whose size is inconsistent with the frame shape aborts.
2. **Bit depth (what the values mean), in dxtbx's order of precedence:**
   `/entry/instrument/detector/bit_depth_image` (Eiger filewriter) >
   `bit_depth_readout` > DLS legacy meta file `/_dectris/bit_depth_image` > meta
   `datatype` > 16 with a warning.
3. **Values, as dxtbx produces them:** convert to `i32` (u32 wraps). Then with
   `top = 2^31` for 32-bit, else `2^bit_depth`, map `top−1 → −1` (masked/bad) and
   `top−2 → −2`. Where the VDS's declared type is narrower than the stored elements,
   emulate HDF5's conversion to the VDS type first, because that is what dxtbx sees.
   Test this against dxtbx on a fixture.
4. The M3 pixel-identical test covers a deliberately mismatched VDS/source pair
   (both directions), compared against dxtbx.

**Anything else aborts with a clear error** naming the dataset and the rule it breaks.
That covers VDS mappings that split a frame across sources (e.g. Jungfrau modules assembled
into one frame), unlimited or printf-style (`%b`) VDS mappings, chunks other than one per
frame, contiguous/compact layouts, and filters other than bitshuffle/LZ4. There is no
silent slow fallback through the HDF5 filter pipeline. Tests build a small HDF5 file
for each rejected layout and assert the error.

Supporting these layouts is **essential but late (after the GPU backend, M9)**. Split-frame
VDS needs a band to gather rows from several sources, each with its own chunking. The
band-streaming design (§7.1) suits this, since each module covers a range of rows and columns,
but nothing before M9 is built for it beyond keeping `ImageSource` behind a trait.
- Buffer pools mean steady-state processing does no allocation.
- The HDF5 C library is not reentrant (the crate serialises calls through a global lock).
  So all HDF5 calls happen on the reader threads, and all CPU work happens off the lock.
- Later, `ImageSource` can also take images from a live stream (shared memory or ZeroMQ
  from the detector), using the same downstream pipeline.

### 6.2 `.expt` and `.refl` compatibility

- `.expt`: dxtbx JSON. The exact shapes are listed in `docs/formats.md`. The test suite
  round-trips every `.expt` in `dials_data`.
- `.refl`: DIALS now writes HDF5 by default (`file_type = "dials_processed_data"`,
  `file_version = 1`), with columns under `/dials/processing/group_N` and NeXus-style
  references under `/nx_reflections`. quicken reads and writes **HDF5 v1 only**. Legacy
  msgpack `.refl` files are detected by their header and rejected with a clear error.
  Parity references are regenerated with current DIALS rather than taken from old
  `dials_data` files.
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

`docs/formats.md` §3 has notes on how a combined file could stay readable by DIALS' `.refl`
decoder. They are notes, not a specification.

---

## 7. find_spots

### 7.1 Algorithm

`threshold.algorithm` (DIALS' PHIL name) selects the threshold:

| Algorithm | Source | Validated by |
|---|---|---|
| `dispersion_extended` (default for `fs`) | DIALS | Parity with `dials.find_spots` |
| `dispersion` | DIALS | Parity with `dials.find_spots` |
| `poisson_local` (default for `screen`) | quicken: `I ≥ m + k·√(g·m)` over a box mean, plus a minimum count. This is DIALS' extended step 3 alone: one box sum, no Σ², no erosion | Usefulness metrics (§8) |

More quicken algorithms may be added on the same terms. Each algorithm has a staged scalar
reference (§7.3). The DIALS algorithms are as follows.
Parameters and defaults follow `dials/extensions/dispersion*_threshold_ext.py`:
`gain = 1`, `kernel_size = 3,3`, `sigma_background = 6`, `sigma_strong = 3`,
`min_local = 2`, `global_threshold = 0`. Steps:

1. **Correct and mask.** Apply `(raw − pedestal) / gain` when the imageset carries scalar
   gain/pedestal (normally 0/None and 1/integer), as in dxtbx' `get_corrected_data`
   (pedestal first, then gain division, in double); **abort with a clear error** for a
   2-D+ (per-pixel) gain or pedestal map — rare, to be supported later. Then combine the
   static mask (detector rectangles, pixel_mask, user mask) with the per-image
   trusted-range mask; the trusted-range test is against **raw** (uncorrected) values,
   bounds inclusive. Later: resolution and ice-ring masks from geometry, and dynamic
   shadowing.
2. **Threshold: banded sliding windows, no summed-area table (decided).** Every box
   sum is a sliding window: keep per-column sums over a ring buffer of rows, add the
   incoming row and subtract the outgoing one, then take a horizontal running sum.
   With integer counts this equals an integer SAT exactly, using O(width × rows)
   memory instead of whole-image u64 tables. Column updates are lane-parallel (SIMD), and
   one GPU thread per column walking down a tile maps directly onto SIMT. Per-tile
   sums fit in `u32` on Eiger data, so no 64-bit atomics are needed.
   `dispersion_extended` (`dials/algorithms/image/threshold/local.h`) is three windowed
   steps:
   1. masked count, Σ, Σ² over the 7×7 kernel (`kernel_size=3,3`) → dispersion test →
      `cv_mask`;
   2. erosion: Chebyshev distance to background ≥ 3, i.e. "the 7×7 box is all
      `cv_mask`", another box count;
   3. masked mean over the widened 11×11 kernel (`kernel+2`) excluding the eroded pixels,
      then `I ≥ m + σ_s·√(g·m)`.

   A row band therefore needs about 3 + 3 + 5 = 11 rows of context. Integer sums and
   multiplication-based comparisons are the reference. DIALS accumulates in double,
   which can flip borderline pixels on very high-count frames. Such flips are explained
   differences, to be shown by a test, and there is no double-SAT replica (decided). Any
   other divergence from DIALS must be explained by a test, not left as tolerance.
3. **Label:**
   - **Serial:** 2D connected components per image. Images are fully independent, so they
     parallelise trivially and **never merge** across images.
   - **Rotation:** 2D per image, then a 3D merge across consecutive frames, matching
     `PixelListLabeller`. Merging is an ordered reduction over image blocks, and the
     only stage that needs neighbouring images.
   - `force_2d` gives rotation data the serial behaviour, as in DIALS.
4. **Filter:** `min_spot_size` (`Auto` → detector-dependent, as in DIALS), `max_spot_size`
   = 1000, `max_separation` = 2 (peak–centroid distance). Later: `d_min`/`d_max` and ice
   rings.
5. **Measure:** `bbox`, `xyzobs.px.value/variance`, `intensity.sum.value/variance`,
   `n_signal`, `panel`, `flags` (strong), `id`; then `xyzobs.mm.*` via the detector's
   px↔mm strategy. Shoeboxes are optional (off for hit-finding: they dominate output size).

### 7.2 Hit-finding outputs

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
Output options:

- `--hits hits.json|.csv|.parquet`: per-image table (written incrementally, so partial
  results survive a crash; Parquet in row groups).
- `--spots spots.parquet` (optional): spots as a flat Arrow table with the `.refl` column
  names, for fast inspection outside DIALS. It supplements `-o strong.refl` and doesn't
  replace it.
- `-o strong.refl` (+ `imported.expt`), with `--hits-only` to restrict experiments and
  reflections to hits. **Original image indices are kept** (decided), so outputs are sparse
  and trace back to the raw data. This is the input for `dials.ssx_index`.
- Live progress (images/s, hit rate) on stderr.

### 7.3 Acceleration strategy

**Kernel structure: staged references, fused production kernels.**

- **Staged scalar references** (CPU, always built): one simple stage per step (correct/
  mask, each threshold step, label, measure), materialising whole-image intermediates.
  These are the specification. The DIALS algorithms' references are checked against
  DIALS; quicken's own algorithms' references are checked against the usefulness
  metrics (§8).
- **Fused production kernels** (CPU SIMD and GPU): one band-streaming pass per image that
  decodes, thresholds, labels and accumulates spot moments while the data is in cache or
  on the device. Each fused kernel must match its staged reference bit for bit, so
  every fast path is validated against both its reference and, through it, against
  DIALS where that applies.
- How much to fuse (e.g. whether decompression joins the CPU pass, or the threshold and
  labelling stay separate on GPU) is decided by benchmarks in M7/M8, not up front. The
  `SpotfindBackend` seam below allows either. The block-streamed `codecs` API (§6.1)
  keeps decode fusion available.
- **GPU: send compressed bytes, decode on the device (planned default for M8).**
  fast-feedback-service decodes on the CPU and copies the 72 MB decoded frame
  (`spotfinder.cc` ~L817–840). Over PCIe 4 (~25 GB/s) that is ~3 ms per frame, capping it near
  350 Hz before any compute. Sending the compressed chunk (15–70× smaller) plus its
  block-offset index lets one workgroup decode each bitshuffle block straight into the
  threshold tile.

**CPU, first and always available**

- Parallelism across images via rayon, plus parallel decompression (§6.1). For a 16M
  detector a single image is already big enough to also split by row-blocks when the image
  count is small.
- SIMD with runtime dispatch: the hot kernels are bitshuffle, LZ4 decode, the
  summed-area-table passes, the dispersion compare and mask/threshold packing.
  - First tool: `#[multiversion(targets(...))]`. It compiles each kernel for x86-64-v3
    (AVX2), x86-64-v4 (AVX-512) and aarch64 NEON, and picks at runtime. Write kernels in
    autovectorisation-friendly form (column-major SAT updates, no branches in inner loops,
    fixed-width lane chunks).
  - Hand-written `std::arch` intrinsics only where autovectorisation measurably falls short.
    Bitshuffle likely needs this.
  - `accel::cpu_features()` logs the selected path at startup so benchmarks are
    reproducible. `QUICKEN_SIMD=scalar|avx2|…` forces a level, for testing each path
    against the scalar reference.
- Every SIMD kernel has a scalar reference, and property tests require bit-identical
  results.

**GPU, not in the initial pass, behind a backend trait**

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
  - the lack of guaranteed 64-bit atomics (keep the summed-area-table sums in `u32` or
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

### 7.4 `quicken screen` (rapid feedback)

Purpose: **rapid feedback**. Say which frames have diffraction and how they look, at
the rate the data arrives. Exact agreement with DIALS is not required. SIMD- and GPU-shaped
approximations are fine as long as they give useful results (§8).

- **2D only, per frame**, for serial and rotation data alike. Screening the sub-frames of a
  rotation sweep separately doesn't make sense, so there is no 3D merge.
- Same pipeline as `fs`: direct chunk reads → decode → fused threshold+label. The default
  threshold is `poisson_local`; any `fs` algorithm can be selected.
- **Tile skip:** if a tile's maximum can't pass its threshold, skip it. Sparse serial
  frames are mostly skipped.
- **Spots as moments, not pixel lists:** union-find per band, accumulating per spot
  `n, Σw, Σwx, Σwy, Σwx², Σwxy, Σwy², peak` (w = background-subtracted counts).

**Per-frame quantities** (columns of the table):

- Spot counts: `n_spots`, counts in resolution shells, `d_min` from the spots.
- **Spot size:** FWHM = 2.355·σ from the second moments, with the 1/12 px² pixel-box
  variance removed. Report the median per frame. Also report half-flux radius (more robust to
  threshold truncation), ellipticity, and **radial vs tangential** FWHM relative to the
  beam (radial ↔ energy spread or split crystals, tangential ↔ mosaicity or crystal motion
  during exposure).
  Spots are 2–4 px on Eiger, so FWHM is coarse.
- **Rings:** histogram strong pixels/spots by radius. A ring is a radial peak with high
  *azimuthal coverage* (fraction of occupied φ bins). That catches whole rings and aligned
  fragments, and rejects Bragg spots. Peaks at ice d-spacings (3.90, 3.67, 3.44, 2.67,
  2.25 Å, …) give `ice_score`. Water-ring intensity in the background profile gives a
  "sample in beam" signal.
- **Background and detector:** background median (beam off, empty jet, shutter), number of
  saturated/overloaded pixels, total intensity.

**Beam-centre offset** (per frame where rings allow, and per dataset with an
uncertainty):

1. **Ring fit:** an offset (dx, dy) shows as r(φ) ≈ R + dx·cos φ + dy·sin φ.
   Take spots in a wide band around each ring peak, use RANSAC with an algebraic circle fit, then refine
   geometrically. Concentric rings share one centre. Later, an ellipse fit could also give
   detector tilt.
2. **Virtual powder:** accumulate spot positions over all hits. With random orientations
   this forms rings, so (1) applies even when no single frame has rings.
3. **Point symmetry:** accumulated spot density is symmetric under 180° rotation about the
   true centre (Friedel symmetry + random orientations). Its self-convolution peaks
   at 2×centre (FFT), normalised by the self-convolution of the mask (gaps, beamstop).
   Pairing Friedel mates within one still doesn't work: an exact h, −h pair can't both be
   in diffraction on the same still.

**Outputs and selection:**

```
quicken screen data.nxs --table screen.parquet \
    --select "n_spots >= 30 && fwhm_med < 4.8 && ice_score < 0.2" --selected frames.txt
quicken screen select screen.parquet --where "..." --selected frames.txt   # no reprocessing
```

- The table is Arrow, written as Parquet (CSV and JSON also available), in row groups as frames
  complete.
- `--select` / `--where`: a small hand-written expression language over the table's
  columns: numbers, arithmetic, comparisons, `&& || !`, and a few functions (`abs`, `sqrt`,
  `isnan`). Unknown column names get an error that lists the available ones.
- `--selected`: a frame list (indices/ranges), or a sparse `.expt` that keeps original
  indices (as `--hits-only`) and goes straight into `dials.ssx_index`.
- Live progress on stderr: frames/s and the running fraction that passes the selection.

---

## 8. Validation and benchmarking

**Reference datasets** (`DIALS_DATA=/Users/nickd/dials/data/dials_data`, fetched with
`dials.data get <name>`):

| Dataset | Use |
|---|---|
| `thaumatin_i03_rotation` | Rotation, Eiger2 XE 16M, 100 images. Primary rotation parity set. Downloaded (304 MB: `thau_2_1.nxs`, `_000001.h5`, `_meta.h5`). |
| `thaumatin_i03_grid_scans` | Grid scans. Hit/miss classification. |
| `image_examples/SACLA-MPCCD-*-nexus.h5` | Serial, multi-panel Nexus. Format/import coverage. |
| `image_examples/dectris_eiger_master.h5` | Small Eiger Nexus smoke test. |
| `/Users/nickd/dials/data/i24_albion_ssx` | **Primary serial set.** A real I24 SSX collection (`albion_3055.nxs` + `albion_3055_00000N.h5`; copy was in progress on 2026-11-26). Serial parity, hit-rate checks and the throughput benchmark. |
| `lysozyme_ssx_25keV` | Secondary serial set, if needed. Confirm it is Eiger Nexus first. |

**Parity harness** (`tools/parity/`): run `dials.import` + `dials.find_spots` (via
`source /Users/nickd/dials/dist/dials`) and quicken on the same input, then diff:

- `.expt`: structural JSON diff with float tolerance.
- `.refl`: match spots per image by centroid, then compare all columns.

The harness runs in CI wherever DIALS is available. The `fast-feedback-service` `baseline/`
implementations are a second reference for the exact threshold semantics.

**Usefulness metrics** (for `screen` and non-DIALS algorithms):

- **Hit classification:** the ground truth is `dials.ssx_index` run on every image of
  albion and the grid scans. Report ROC/AUC per candidate score, and agreement with the
  DIALS ≥ 30-spot proxy (this also tests the proxy itself, §7.2).
- **Spot recall and precision** against DIALS `dispersion_extended`, matching spots by
  centroid within 1.5 px, plus a rank correlation of per-frame spot counts.
- **Beam centre:** truth is the centre after `dials.refine` on the reference sets. Shift
  the header centre by known amounts (0–20 px) and measure how much `screen` recovers.
- **FWHM:** synthetic Gaussian spots with known σ, Poisson noise and random sub-pixel centres.
  Measure bias curves, especially for σ < 1 px.
- **Rings:** synthetic frames with ring fragments + Bragg spots + noise. Real ice and calibrant
  data are still to be found (check `dials_data` first).

**Benchmarks:** `criterion` for kernels (per-SIMD-level), and an end-to-end
`quicken fs --bench` reporting images/s split into I/O, decompress and spotfind time.

---

## 9. Milestones

| # | Deliverable | Done when |
|---|---|---|
| M0a ✅ | `git init`, phil-rs submodule at `external/phil-rs`, Cargo workspace skeleton (all crates from §3, empty), BSD-3 licence | `cargo build` / `cargo test` / `cargo clippy` pass on the empty workspace |
| M0b | CLI subcommand resolver (§5), `tracing`, CI (fmt, clippy, test) | `quicken fs --help` works; abbreviation tests pass |
| M0.5 | In the phil-rs repo: word tokeniser + disabled flag + quoting-preserving writer; split parsing from validation; spans, types, merge, command-line interpretation, PHIL/JSON output, `serde` extraction, help table. In quicken: depend on it. | **Zero differences against `libtbx.phil`** on `all_dials.phil` and `all.phil`; `quicken fs -c` round-trips; `sigma_strong=4` resolves by suffix; `quicken fs --help` shows the table |
| (later) | `phil-derive` proc-macro; port quicken commands to it | Derived masters parse with phil-rs and `libtbx.phil`; defaults extract to `Default` |
| M1 | `dx2rs` models + `.expt` JSON round-trip (ImageSequence, including still sequences) | `.expt` files written by current DIALS for the reference sets (rotation with a multi-axis goniometer, still sequence) round-trip to semantically identical files, apart from the one history entry quicken appends |
| M2 | NXmx `Format`: `quicken import` for serial and rotation | `imported.expt` matches `dials.import` on the reference sets (multi-axis goniometer included; history compared up to timestamp/dispatcher) |
| M3 | `h5io` direct chunk read + `codecs` (scalar), `ImageSource` with layout check and whole-frame VDS resolution (§6.1) | Pixel-identical images vs dxtbx on Eiger data (u16 thaumatin, u32 albion) and on VDS/source dtype-mismatch fixtures (both directions); every unsupported layout aborts with a clear error (tests) |
| M4 | `quicken screen` core (§7.4): banded threshold (staged reference + first fused CPU kernel), moment labelling, spot counts, Parquet table, `--select`/`select`, frame list | Hit-classification ROC on albion and grid scans reported against `dials.ssx_index`; fused kernel bit-identical to staged reference |
| M4b | `screen` features: FWHM/HFR (radial/tangential), rings + ice score, beam-centre offset (ring fit, virtual powder, point symmetry) | Synthetic bias/recovery tests pass; beam-shift recovery measured on the reference sets |
| M5 | `fs` serial: DIALS algorithms (staged references) + `.refl` writer + hit summary + optional `--spots` Parquet | Serial spots match DIALS; `dials.ssx_index` runs on output |
| M6 | Rotation 3D merge | Rotation spots match DIALS on `thaumatin_i03_rotation` |
| M7 | Performance: pipeline, fused SIMD kernels (multiversion) for all algorithms, buffer pools, benchmarks; decide fusion granularity | Documented frames/s for `screen` and `fs`; fused paths bit-identical to staged references |
| M8 | GPU backend (`wgpu` first; §7.3) | Bit-identical to the staged references on macOS and Linux; throughput numbers |
| M9 | General image layouts: split-frame VDS (e.g. Jungfrau module mosaics), sub-frame chunks, further filters (§6.1) | Pixel-identical vs dxtbx on a split-frame VDS dataset; streaming and fused paths still bit-identical |

M1–M3 can partly run in parallel. `screen` (M4) comes first because rapid feedback is the
priority. Serial (M5) comes before rotation (M6) by design.

---

## 10. Decisions

Decided (2026-11-26):

1. **Imagesets:** `ImageSequence` only; serial data as still sequences (§4.2). No legacy
   shapes, legacy scan JSON, or msgpack `.refl`.
2. **Serial vs rotation detection:** automatic from the scans, with a CLI override. There's
   no DLS-specific metadata that should take priority.
3. **Hit:** an image that can be indexed. Proxy: ≥ 30 strong spots (§7.2).
4. **`--hits-only`:** keep original image indices (sparse output).
5. **`.reflex`:** not a decided format. It is a design constraint only: keep storage
   behind a `Store` trait, and keep models independent of serialisation (§6.3).
6. **GPU:** macOS, Linux, Windows if possible. Not in the initial pass. `wgpu` is the
   recommended first backend; `cuda` optional (§7.3).
7. **License:** BSD-3-Clause.
8. **PHIL:** phil-rs stays a separate project, included as a git submodule at
   `external/phil-rs` (§5.1). quickening must therefore be a git repository. The phil-rs
   quoting refactor is abandoned. Eventual derive-macro support and a `--help` table are
   goals.
9. **Correction:** scalar gain/pedestal supported now — apply `(raw − pedestal) / gain`
   as in dxtbx; abort with a clear error on 2-D+ per-pixel gain/pedestal maps (later).
10. **`per_image_statistics`:** not implemented in Phase 1 (goes on the not-supported
   list); the per-image table is quicken's own `--hits` output.
11. **Inputs:** Phase 1 takes a single input file per invocation.
12. **`--hits` resolution limit:** min-d over the strong spots, for now.
13. **Multi-axis goniometer:** in M1, not later (Nexus rotation imports need it).
14. **`.expt` history:** preserve the history that was read, and append one
   `<UTC>Z|quicken.<cmd>|v<version>` entry per write, as dxtbx does.
15. **`quicken screen` first** (M4): rapid feedback is the priority. It is 2D per frame
   only, approximations are fine if useful, and it is validated by usefulness metrics (§7.4,
   §8).
16. **Threshold sums:** banded sliding windows with integer arithmetic, no SAT. No
   replica of DIALS' double accumulation: rounding flips on very high-count frames
   are explained differences (§7.1). (Closes the earlier "threshold precision" question.)
17. **Kernels:** staged scalar references per algorithm; fused band-streaming production
   kernels on CPU and GPU must be bit-identical to them. How much to fuse is decided by
   benchmarks (§7.3).
18. **`fs` algorithms are selectable** (`threshold.algorithm`): the DIALS ones
   (parity-tested) plus quicken's own (usefulness-tested).
19. **Tables:** Arrow/Parquet for `screen` and as an optional `fs` spot/hit output;
   `.refl` stays HDF5.
20. **Image layouts:** Phase 1 supports one-chunk-per-frame bitshuffle/LZ4 datasets, read
   directly or through a whole-frame VDS. Every other layout aborts with a tested, clear
   error. Split-frame VDS (Jungfrau) is essential but comes after GPU (M9) (§6.1).

Open:

- **Parity criterion strength (§1, §8):** exact spot counts, or an explicit
  divergence-exception clause (see docs/plan-review-2026-11-26.md §"Open questions").
  Decision 16 already admits one exception class (rounding flips in double accumulation).

New questions go here as they come up.

# On-disk formats

Reference for the formats quicken reads and writes ([PLAN.md](../PLAN.md) is the top-level plan). Facts here come from the installed
DIALS/dxtbx sources (`/Users/nickd/dials/dist/modules/{dials,dxtbx}`) and from files they
actually produce. Re-check them when upgrading the DIALS reference.

---

## 1. `.expt` — dxtbx ExperimentList JSON

Top level:

```json
{
  "__id__": "ExperimentList",
  "history":    [ "2026-11-26T10:00:00Z|dials.import|v3.x" ],
  "experiment": [ {"__id__": "Experiment", "identifier": "<uuid>",
                   "beam": 0, "detector": 0, "goniometer": 0, "scan": 0,
                   "crystal": 0, "imageset": 0, ...} ],
  "imageset":   [ ... ],
  "beam":       [ ... ],
  "detector":   [ ... ],
  "goniometer": [ ... ],
  "scan":       [ ... ],
  "crystal":    [ ... ],
  "profile":    [ ... ],
  "scaling_model": [ ... ]
}
```

- Models are written once and referenced by index. A missing key in an experiment means
  `None`. Still sequences (quicken's serial form) have both a `goniometer` and a `scan`.
- `history` is a list of strings. `ExperimentList.to_dict` always writes it, possibly as
  `[]`. `as_json` merges the experiments' histories (`consolidate_histories`) and appends
  one item per write: `<ISO-8601 UTC, seconds>Z|<dispatcher>|v<version>`, plus
  `|integrated`, `|scaled` or `|integrated,scaled` when those flags are set
  (`dxtbx/model/history.h` `append_history_item`). Round-trip tests must compare
  `history[:-1]` and check only the shape of the last entry.
- `profile` and `scaling_model` are opaque to quicken for now. Keep them as
  `serde_json::Value` and write them back unchanged.

**Beam** (monochromatic): `direction`, `wavelength`, `divergence`, `sigma_divergence`,
`polarization_normal`, `polarization_fraction`, `flux`, `transmission`, `probe`
(`"x-ray"`), `sample_to_source_distance`. Later, check for
the extra fields of the polychromatic/TOF variants in dxtbx before claiming support.

**Detector:** `{"panels": [...], "hierarchy": {...}}`. Each panel has `name`, `type`,
`fast_axis`, `slow_axis`, `origin`, `raw_image_offset`, `image_size [fast, slow]`,
`pixel_size`, `trusted_range`, `thickness`, `material`, `mu`, `identifier`,
`mask` (a list of `[x0, y0, x1, y1]` rectangles), `gain`, `pedestal`, and
`px_mm_strategy: {"type": "SimplePxMmStrategy" | "ParallaxCorrectedPxMmStrategy"}`.
`hierarchy` is a recursive group node with the same geometric fields plus
`children: [{"panel": i} | {group...}]`. DIALS writes it even for one panel.

**Goniometer** (single axis): `rotation_axis`, `fixed_rotation` (9),
`setting_rotation` (9). The multi-axis form adds `axes`, `angles`, `names`, `scan_axis`.
Nexus rotation imports always produce the multi-axis form (`dxtbx/format/nexus.py`). It
contains every axis in the NXtransformations chain, with exactly one scan axis
(thaumatin_i03: 3 axes, `scan_axis = 2`).

**Scan:** dxtbx **writes** (from `dxtbx/model/boost_python/scan.cc` `to_dict`):

```json
{"image_range": [1, 1], "batch_offset": 0,
 "properties": {"epochs": [0.0], "exposure_time": [0.0],
                "oscillation": [0.0], "oscillation_width": [0.0]},
 "valid_image_ranges": {}}
```

- `image_range [first, last]` is 1-based and inclusive.
- `properties` is a table of per-image columns (length = number of images). Its keys
  are written sorted by name (dxtbx stores them in a `std::map`).
  `oscillation` is the per-image start angle, in degrees in JSON (radians internally in
  dxtbx). `oscillation_width` is the per-image width. It is present in still-sequence
  scans (value 0) but **absent** in the rotation scan DIALS wrote for
  `thaumatin_i03_rotation`, so derive the width from consecutive `oscillation` values
  when the key is missing. Other property columns may appear (int/double/bool/string/vec
  types, e.g. `time_of_flight`). Keep unknown ones as typed columns and write them back.
- `valid_image_ranges` maps experiment identifier → list of ranges.
- Only the `properties` form is supported. Old files with top-level
  `oscillation`/`exposure_time`/`epochs` (e.g. `cunir_serial_processed`) are rejected with
  a "re-import with current DIALS" error.

**Imageset:** `ImageSequence` only ([PLAN §4.2](../PLAN.md#42-imagesets-imagesequence-only-decided)). `ImageSet` / `ImageSweep` are rejected.

```jsonc
// Rotation (rotation sequences also carry "single_file_indices": [0, …, n-1])
{"__id__": "ImageSequence", "template": "…/thau_2_1.nxs", "mask": null, "gain": null,
 "pedestal": null, "dx": null, "dy": null,
 "params": {"dynamic_shadowing": "Auto", "multi_panel": false}}

// Serial: still sequence (dials.import convert_stills_to_sequences=True)
{"__id__": "ImageSequence", "template": "…/serial.h5", "single_file_indices": [0, 1, 2],
 "mask": null, "gain": null, "pedestal": null, "dx": null, "dy": null,
 "params": {"dynamic_shadowing": "Auto", "multi_panel": false}}
```

A still sequence (checked on `SACLA-MPCCD-run197287-0-nexus.h5` with
`convert_stills_to_sequences=True`) is one imageset for the whole file. There is one experiment per image,
and the experiments share the detector, goniometer and imageset. Each experiment has its
own `scan` (`image_range [i, i]`, zero `oscillation_width`) and its own `beam`.
`single_file_indices` are 0-based indices into the Nexus data. Scan `image_range`s are
1-based. Rotation data has the same structure, with one experiment covering the scan.

`dials.import` produces two still-sequence shapes (both implemented in
`dx2rs::format::nxmx`, checked against DIALS 2026-11-27):

- **Sample with a goniometer chain but no varying axis** (e.g. albion, DLS I24): the
  file's scan has zero width, so the experiments share **one beam** and the file's
  goniometer; each has a one-image scan with `oscillation` = the axis start and
  `oscillation_width` = 0. `params` has no `lazy` key.
- **No sample `depends_on`** (e.g. SACLA): images start as an `ImageSet` and are converted
  with `convert_stills_to_sequences`: **one beam per image** (per-image wavelengths),
  goniometer `(0, 1, 0)` with identity rotations, and `params.lazy = false`.

Rotation scans have no `oscillation_width` column; still scans do.

Paths may be relative to the `.expt` location (as in `cunir_serial_processed`): resolve them
against the `.expt` directory on read.

**Compatibility rules for the writer:**
- Keep key order as dxtbx writes it (`serde_json` `preserve_order`), so text diffs against
  DIALS output are meaningful.
- Floats must round-trip exactly (`float_roundtrip`). The textual form may differ from
  Python's `repr`, which is acceptable as long as parsing gives the same `f64`.

---

## 2. `.refl` — DIALS reflection table

### 2.1 HDF5, file_version 1 (DIALS current default)

Written by `dials/util/table_as_hdf5_file.py` (`ReflectionListEncoder`). DIALS opens it
with `libver="latest"`.

```
/                         attrs: file_type = "dials_processed_data", file_version = 1
/dials/                   (track_order)
  processing/             second-level "process name"; DIALS currently always uses "processing"
    group_0/              attrs: identifiers = [str…], experiment_ids = uint64[…]
      <column>            one dataset per column (see type mapping)
      shoebox/            group: shoebox_data, shoebox_background, shoebox_mask,
                                 bbox (N,6), panel   — bitshuffle + LZ4 (§4 chunk format)
    group_1/ …
/nx_reflections/
  group_0/                attrs: NX_class = "NXreflections"
                          hard links to some columns under NeXus names (e.g. id, flags,
                          bounding_box, int_sum…), plus *region references* for split
                          vector columns (h/k/l, observed_px_x/y/frame…)
```

The reader takes **the last group at the second level** under `/dials`. It then decodes
every `group_N` within it as a separate table.

**Column type mapping.** The decoder infers types from shape and dtype, so the writer must
produce exactly these:

| Shape / dtype | flex type | Typical columns |
|---|---|---|
| `(N,)` int32 | `int` | `id`, `n_signal` |
| `(N,)` uint64 | `size_t` | `flags`, `panel` |
| `(N,)` float64 | `double` | `intensity.sum.value/variance`, `d`, `partiality` |
| `(N,)` bool | `bool` | `entering` |
| `(N,)` vlen str (object) | `std_string` | |
| `(N,3)` integer | `miller_index` | `miller_index` |
| `(N,3)` float64 | `vec3_double` | `xyzobs.px.value`, `xyzobs.px.variance`, `xyzobs.mm.*`, `s1` |
| `(N,2)` float64 | `vec2_double` | |
| `(N,6)` int32 | `int6` | `bbox` |
| `(N,3,3)` float64 | `mat3_double` | |
| group with `shoebox_*` | `shoebox` | `shoebox` (`shoebox_data`/`_background` f32, `_mask` u8, flat; `bbox` (N,6) i32, `panel` u64) |
| group with `num_frames` | `frame_sliced_shoebox` | |

**Checked 2026-11-27** with `h5dump -H -p` on `dials.find_spots`' albion `strong.refl`:
root attrs `file_type` (scalar vlen UTF-8) and `file_version` (scalar i64); `group_0`
attrs `identifiers` (vlen UTF-8 array) and `experiment_ids` (u64 array); every dataset
chunked (h5py's automatic sizes, e.g. `(5502, 1)` for `bbox`, `(1376,)` for `flags`)
with bitshuffle/LZ4, filter 32008 params `{0, 4, elem_size, 0, 2}`. `n_signal` is int32
(`count_mask_values` returns `flex.int`).

**quicken's writer** (`quicken-reflection` `refl`): the same groups, attributes, dtypes
and filter; chunks of whole rows (~1 MiB), written pre-compressed with `H5Dwrite_chunk`;
empty columns are contiguous (a chunk may not exceed a fixed empty extent); file
format bounds `V110`–latest (readable by HDF5 ≥ 1.10; DIALS uses `libver="latest"`);
no `/nx_reflections` (below). Column types so far: `int`, `size_t`, `double`,
`vec3_double`, `int6`, `miller_index` ((N,3) int32), `bool` (h5py's 8-bit enum), and
`shoebox` (the group above, read and written; frame-sliced shoeboxes are skipped on
reading). Checked 2026-11-27: DIALS' decoder reads quicken's albion spots
with identical types and values to `strong.refl` (`tools/parity/compare_refl.py`);
2026-11-29: with `output.shoeboxes=True`, all 44012 albion shoeboxes (bbox, data, mask,
background) are identical to `dials.find_spots`'.

**Gotchas for the Rust writer:**
- `/nx_reflections` uses HDF5 **region references**. quicken requires HDF5 ≥ 2.0, so
  target only the 2.x reference API (`H5R_ref_t`). Check what `hdf5-metno` exposes; we
  may need `-sys` calls directly. DIALS' decoder ignores `/nx_reflections`, so v0 of
  the writer may skip it if that is hard, but say so in the file's provenance.
- Datasets are compressed with bitshuffle + LZ4, in the same chunk format as the Eiger
  images (§4). Write the chunks ourselves with `H5Dwrite_chunk`, so we don't need the
  plugin at runtime. Readers (DIALS) do need the plugin, which `hdf5plugin` provides.
- `identifiers` is a variable-length string array attribute.

---

## 3. Combined experiments + reflections (`.reflex`), design notes only

**Not a decided format and not scheduled.** These notes exist so the I/O design keeps room
for it ([PLAN §6.3](../PLAN.md#63-keeping-room-for-a-combined-format-reflex-undecided)). Nothing here should be implemented without a separate decision.

One possible shape: a file that holds experiments and reflections, which DIALS can still
read through its existing HDF5 `.refl` decoder.

### A possible layout

```
/                       attrs: file_type = "dials_processed_data", file_version = 1,
                               quicken_reflex_version = 1
/dials/processing/…     identical to .refl v1 (§2.1)
/experiments            scalar vlen UTF-8 string: the full .expt JSON
                        attrs: format = "dxtbx_json"
/provenance/            optional: program, version, command line, timestamp, inputs
```

- The `.expt` JSON keeps experiments lossless and shares all serialisation code with
  `.expt`. Compress it (gzip filter) because serial lists are large and repetitive.
- Experiment identifiers in the JSON must equal the `identifiers` attribute of each
  reflection group. Enforce this on write and validate it on read.

Everything quicken adds goes at the root, **never under `/dials`**. DIALS' decoder
(`validate_format_return_groups` in `dials/util/table_as_hdf5_file.py`) checks every entry
under `/dials`: each must be a group, each of its children a group carrying `identifiers`
and `experiment_ids` attributes. Any other dataset or group there makes DIALS reject the
file, whatever its creation order. The decoder never looks outside `/dials`, so root-level
`/experiments` and `/provenance` are invisible to it. Test this against DIALS before
freezing.

### A possible later refinement

Structured experiments for serial data: per-image beams, detector shifts and crystal
models stored as columnar datasets, with a table mapping experiment → (imageset, beam,
detector, …) indices, instead of 100k JSON objects.

---

## 4. Eiger image chunks: bitshuffle + LZ4

Read as raw chunks with `H5Dread_chunk`, one chunk per image ([ingest.md](ingest.md)). Facts from
`bitshuffle_core.c` / `bitshuffle.c` (a vendored copy is in
`/Users/nickd/dials/fauxdin/gw-eiger/RED_DIAMOND/`). Implemented in `quicken-codecs`
(`bslz4`, scalar `bitshuffle`); decoded frames match dxtbx pixel for pixel on both
reference sets (M3).

```
chunk  = header block* last_block? leftover
header = u64 BE  uncompressed size in bytes
         u32 BE  block size (bytes, per the HDF5 filter; 0 in the filter params = default)
block  = u32 BE  compressed size n
         n bytes LZ4 (raw block format) of the bitshuffled block
```

- Default block size: `8192 / elem_size` elements, rounded down to a multiple of 8
  (`BSHUF_BLOCKED_MULT`), minimum 128. For u32 that is 2048 elements and for u16 it is 4096.
- Bitshuffle (the bit transpose) works within one block, so every block decodes
  independently into a known output range: block *i* covers elements
  `[i·B, (i+1)·B)`.
- `last_block`: the remainder `size % B`, rounded down to a multiple of 8, is shuffled and
  compressed the same way as a shorter block.
- `leftover`: the final `size % 8` elements are copied **raw** (not shuffled or
  compressed) at the end.
- Block offsets are not stored. Walk the `u32` size prefixes to build an index. That costs one read
  per block and enables parallel or GPU decode of a frame's blocks.
- Source datasets on the reference sets (checked 2026-11-27 with `read_direct_chunk` on
  frame 0; both are `(N, H, W)` chunked `(1, H, W)`, one chunk per frame):

  | | thaumatin_i03_rotation | i24_albion_ssx (`_000001.h5`) |
  |---|---|---|
  | Shape | 100 × 4362 × 4148 (Eiger2 XE 16M) | 1000 × 3262 × 3108 (Eiger2 X 9M) |
  | Source dtype / VDS dtype | u16 / – | u32 / u32 (no mismatch) |
  | Bitshuffle filter parameters | `{0, 4, 2, 0, 2}`: bitshuffle 0.4, elem 2, default block, LZ4 | `{0, 3, 4, 0, 2}`: bitshuffle **0.3**, elem **4**, default block, LZ4 |
  | Filter flags | 1 (optional) | 0 (mandatory) |
  | Header: uncompressed bytes ÷ (H·W) | 2.0 | 4.0 |
  | Header: block size | 8192 (bytes, = 4096 elements) | 8192 (bytes, = 2048 elements) |
  | Frame 0 compressed size | 1.66 MB (22× smaller) | 1.04 MB (39× smaller) |
  | Frame 0 pixels at the type's max (gaps/masked) | 1,253,121 (`0xFFFF`) | 684,162 (`0xFFFFFFFF`) |

  The header's block-size field is in bytes, and the element size from the header agrees
  with the filter's `elem_size` and the dtypes on both sets.
- albion's `bit_depth_image`, `bit_depth_readout`, `pixel_mask` and `flatfield` are
  external links into `albion_3055_meta.h5`, which is needed alongside the data files.
- In DLS files the frames are usually reached through a whole-frame VDS in the master
  `.nxs` (`/entry/data/data` → `data_00000N` external links → `file_00000N.h5//data`),
  with mappings in 1000-frame blocks for albion. See [ingest.md §3](ingest.md#3-supported-image-layouts-phase-1)
  for which layouts are supported.
- **Declared types can be wrong:** the VDS and source dtypes can disagree, with either
  one being the correct one. [ingest.md §4](ingest.md#4-pixel-type-and-bit-depth) covers
  how quicken determines the element size and bit depth and maps values as dxtbx does.
- fast-feedback-service skips the 12-byte header and calls `bshuf_decompress_lz4(...,
  block_size = 0)` (`spotfinder/spotfinder.cc` ~L817), i.e. it assumes the default block
  size. quicken should take the block size from the header.

---

## 5. DIALS external masks (pickled `flex.bool`)

`dials.generate_mask` writes, and `dials.import lookup.mask=` and an `.expt` imageset's
`"mask"` field load (`pickle.load(fh, encoding="bytes")`), a pickled **tuple of
`flex.bool`**, one per panel, each with grid `(slow, fast)` and `True` = usable. DIALS has
no other external mask format; the alternative is the NXmx `pixel_mask` in the master
file (nonzero = masked), which dxtbx reads as the static mask
(`dxtbx/nexus/__init__.py` `get_static_mask`) and quicken does too.

A `flex.bool` reduces to `bool()` plus `__setstate__((grid, state))`:

- `grid` = `flex.grid((0, 0), (slow, fast), True)` with `__setstate__((slow, fast))`.
- `state` = the element count in scitbx base-256 (`scitbx/serialization/base_256.h`:
  a byte `1 + len`, or 0 for zero, then `len` little-endian bytes; `1200` →
  `03 b0 04`), then one ASCII `'0'`/`'1'` per element, row-major
  (`flex_pickle_single_buffered.h`).

quicken writes it with pickle protocol 3 and no memo (`dx2rs::serialize::mask`); the
bytes load in DIALS 2026.10 and convert to `ImageBool`. It reads them
(`read_dials_mask`) with a small pickle machine for the opcodes these files use, in any
protocol from 2: DIALS 2026.10 writes protocol 5 with memo and framing, and the state as
`SHORT_BINBYTES`/`BINBYTES` (Python 2 byte strings also load). Anything else is refused.
`screen` ANDs these masks (an `.expt` imageset's `"mask"`, then `spotfinder.lookup.mask`)
into the static mask as dxtbx's `get_mask` and `dials.find_spots` do; checked on 40
frames masked by `dials.generate_mask`: the same spots as `dials.find_spots`.

---

## 6. quicken's own JSON outputs and their schemas

Decided 2026-11-28. Each JSON output quicken defines (not `.expt`, a dxtbx format) has a
JSON Schema (draft 2020-12), checked in under `schemas/` and printed by
`quicken <command> --show-schema=<output>`, so calling programs can validate what they
read:

| Command | `--show-schema=` | Output | Schema file |
|---|---|---|---|
| `screen` | `beam_centre` | `output.beam_centre` ([spotfinding §4](spotfinding.md#4-quicken-screen-rapid-feedback)) | `quicken-screen-beam_centre.v1.schema.json` |
| `screen` | `cells` | `output.cells` ([indexing §2.4](indexing.md#24-output)) | `quicken-screen-cells.v1.schema.json` |
| `screen` | `overlays` | `output.overlays`, JSON Lines: the schema is of one line, a `dataset` or `frame` record by `type` ([spotfinding §4](spotfinding.md#4-quicken-screen-rapid-feedback)) | `quicken-screen-overlays.v1.schema.json` |
| `screen` | `table` | `output.table` as `.json` | `quicken-screen-table.v1.schema.json` |
| `find_spots` | `hits`, `spots` | `output.hits`, `output.spots` as `.json` ([spotfinding §2](spotfinding.md#2-hit-finding-outputs)) | `quicken-find_spots-{hits,spots}.v1.schema.json` |
| `bench` | `results` | the results file ([validation §4](validation.md#4-benchmarks)) | `quicken-bench-results.v1.schema.json` |
| `scale` | `timing` | `output.timing`, the timing report of `quicken scale` ([scale parity §Timing and memory](quicken-scale-parity.md#timing-and-memory)) | `quicken-scale-timing.v1.schema.json` |

- **`$id`** is `https://github.com/ndevenish/quickening/schemas/<file name>`. The file
  name carries the version (`.v1.`), bumped on an incompatible change; adding a field is
  compatible, and unknown fields are allowed everywhere.
- **`$schema`** in the output names that `$id`: in `output.cells`, the bench results and
  each overlays `dataset` record. The `.json` tables are bare arrays of row objects
  (the same layout as `.csv`/`.parquet`), so they carry none. In a table, integer
  columns are integers and float columns are numbers, or `null` for NaN.
- **Generated, not hand-written:** from the serde types with schemars
  (`commands/{cells,overlays,bench}_file.rs`, whose doc comments are the descriptions),
  and from the column lists for the tables (`crates/quicken/src/schemas.rs`, the
  registry). A test fails when a checked-in file differs or is left over, so any output
  change shows up as a schema diff; `QUICKEN_UPDATE_SCHEMAS=1 cargo test` rewrites them.
  Other tests validate sample outputs (constructed, and as `TableWriter` and `bench`
  write them) with the `jsonschema` crate, and
  `QUICKEN_VALIDATE=<command>:<output>:<file> cargo test -p quicken validate_given_file`
  validates a real file. All six validated on PAL run 283/293 outputs (2026-11-28); `beam_centre`, added later, too.

---

## 7. MTZ (merged), written by `quicken merge`

Decided 2026-12-06 (merge plan, packet 3). quicken writes merged MTZ files only, through
`quicken_reflection::mtz`, and reads none. DIALS writes its merged MTZ with gemmi
(`MergedMTZCreator` in `dials/algorithms/merging/merge.py`), so the writer reproduces
gemmi 0.7.5's `Mtz::write_to_stream`: the same values give the same bytes, checked on
every DIALS `merged.mtz` of the merge captures ([merge parity, packet 3](quicken-merge-parity.md#packet-3-mtz-writer-2026-12-06)).

- **Layout.** An 80-byte head (`MTZ `, the header's 1-based word offset as `i32`, or -1
  and an `i64` at byte 12 past 2³¹ words; machine stamp `44 41 00 00`, little-endian
  IEEE), the rows as `f32` in the order given (`SORT 0 0 0 0 0`), then 80-character
  header records, `MTZHIST` lines after `END`, and `MTZENDOFHEADERS`. No batches.
- **What DIALS puts in it.** Title `From <dispatcher>`, one history line
  (`From DIALS <version>, run on <date>`), dataset 0 `HKL_base` with `H K L` and
  `FreeR_flag`, dataset 1 `AUTOMATIC`/`XTAL`/`NATIVE` at the wavelength with the other
  columns, every `DCELL` equal to `CELL`; missing values NaN (`VALM NAN`).
  The 27 columns and types: [reduction §6](dials-reduction.md#6-merging-merge--merge_scaled_array_to_mtz_with_report_collection).
- **What quicken puts in it** (packet 7). The same, except the title `From quicken
  merge` and the history line `From quicken <version>, run on <date> at <time> GMT`;
  the names come from `output.project_name`, `output.crystal_names` and
  `output.dataset_names` (DIALS' defaults). Rows in increasing (h, k, l), as DIALS'
  rows come out. The wavelength is the crystals' common one, or their plain mean
  (`dials.merge` weights each crystal by its reflections, xia2 does not).
- **Symmetry.** `SYMINF` and `SYMM` describe the first setting in gemmi's table with the
  space group's operations (`find_spacegroup_by_ops`), its operations in gemmi's
  generation order. `quicken-index`'s settings table carries gemmi's CCP4 number, point
  group and that order (`tools/gen_spacegroups.py`; `SpaceGroup::ccp4_symmetry`).
- **Numbers.** gemmi formats header numbers with its bundled `stb_sprintf`, which rounds
  ties up and prints `NaN`/`Inf` (`mtz/stb.rs`, a port checked against the C). `RESO`
  is computed from the full-precision cell, so a writer given the cell from a `CELL`
  record (4 decimals) writes a different `RESO`.

## Numbered rotation images

Use one hash per digit, including any leading zeroes. Give each sweep its own
template, either as a positional argument or with `template=`. Quote templates
to protect them from the shell. For example, in the 3OUT image directory run

```sh
quicken import 'template=anomalous_IDP00335-1.###' \
               'template=anomalous_IDP00335-1a.###' \
               'template=non-anomalous_IDP00335-1.###' \
               'template=non-anomalous_IDP00335-1b.###'
quicken find_spots imported.expt
quicken screen imported.expt output.table=frames.csv
```

`find_spots` and `screen` also accept templates directly. Explicit filenames
select just those frames, so a shell glob works for subsets.

```sh
quicken find_spots 'run_1_#####.cbf' 'run_2_#####.cbf' output.experiments=runs.expt
quicken screen scan_00[123].img
```

Numbering starts at one or higher. The importer groups paths by their final
number field, preserves template order, sorts within each group, and starts
a separate scan at each gap. Each contiguous group gets an experiment and
imageset. As with DIALS template import, the first frame supplies the models,
angular increment and initial timing. Further timing entries are zero.
Use distinct templates for changes in geometry or scan settings. Each frame's
pixel layout is checked during decoding. Spot labelling stops at sweep
boundaries. Screening assigns a separate `file` number per sweep. When
screening different image sizes together set `hot_pixels.fraction=None`.
NeXus copy outputs require NeXus input.

The native single-panel readers cover the following rotation layouts.

- PILATUS and EIGER miniCBF with little-endian signed 32-bit byte-offset
  data, rectangular module gaps and a positive angular increment. The
  APS 19-ID PILATUS3 serial 60-0132 uses the reversed rotation axis.
- ADSC SMV (`.img` or `.smv`) with uncompressed little-endian unsigned
  16-bit pixels. The ADSC 905 reader uses DENZO beam coordinates and
  a pedestal of 40.
- Rayonix MMX with a numeric extension or numbered `.mccd`, `.tif` or
  `.tiff`, a 4096-byte header, one uncompressed little-endian 16-bit strip,
  and an untilted detector. The reader subtracts the recorded bias.

NXmx keeps its parallel chunk decoder and sequential streaming path.
Numbered images reuse the same thresholding kernels. CBF and bias-corrected
MMX values retain signed bit patterns in the 32-bit buffers. A trusted range
with many valid negative values can trigger the general value mapper.

For local parity tests, use DIALS Python to run
`tools/parity/numbered_frames.py REF_DIR IMAGE ...` with one representative
file per sweep, then run
`QUICKEN_NUMBERED_REF_DIR=REF_DIR cargo test -p dx2rs --release --test numbered`.

### CBF decode performance

The byte-offset decoder selects AVX-512 or AVX2 at runtime on supported
x86-64 CPUs. It checks 16 bytes for the escape marker, scans the deltas
(AVX2 in two eight-element halves, AVX-512 as one sixteen-lane scan) and
adds the running total before writing consecutive 32-bit pixels. At an
escape, the deltas before it come from the same scan through a masked
store, and the scalar decoder decodes only the escaped delta; it also
handles short tails and other CPUs. Set `QUICKEN_SIMD=scalar` to force the
portable path.

Run `cargo bench -p quicken-codecs --bench codecs -- cbf` to compare
scalar and dispatched decoding in pixels per second on synthetic frames
with different escape frequencies. For real data, compare the `decode`
and `read_raw` medians separately on the same files with a warm cache.

```sh
quicken bench 'run_#####.cbf' frames=16 pipeline=False reference=False
QUICKEN_SIMD=scalar quicken bench 'run_#####.cbf' frames=16 pipeline=False reference=False
```

The environment override also affects other kernels, so the full pipeline
timing includes changes outside the decoder.

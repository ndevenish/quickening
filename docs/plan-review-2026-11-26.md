# Plan review — 2026-11-26

> **Historical snapshot, superseded by [PLAN.md](../PLAN.md).** This review was written
> against `PLAN.md` and `docs/formats.md` as of commit `5d03e35`; its section numbers
> (§7.1, §5.1, M4, …) refer to that version, not to the current plan or the `docs/`
> split. Its still-live open questions (§5) have moved to PLAN.md §10 "Open". Don't
> update this file; record new findings in the plan documents.

Scope: `PLAN.md` + `docs/formats.md`, checked against the installed DIALS
(sources at `/Users/nickd/dials/dist/modules/{dials,dxtbx}`, `v3.25.dev0`),
`dials_data`, live `dials.import` / `dials.find_spots` runs (thaumatin
rotation, SACLA stills, cunir stills), and the `external/phil-rs` submodule.

## Verdict

The plan is solid. Decisions are dated and explicit, scope is disciplined, and
`docs/formats.md` is spec-grade. The factual base is mostly **right**: nearly
every concrete claim about DIALS/dxtbx formats was confirmed, including several
that only survive empirical checking (`oscillation_width` written only for
1-image scans; the still-sequence experiment shape; identity-based model
dedup; the decoder's "last second-level group" pick; the 3D merge being
exact same-pixel).

Where it needs work:

1. **§7.1 describes the wrong threshold algorithm as the default** (the
   non-default `dispersion` test, not the two-stage `dispersion_extended`
   pipeline) and the wrong `gain` default. This is the highest-impact fix:
   it is the core of the parity goal.
2. **The `.refl` compression claim is wrong in both ID and framing** — it is
   bitshuffle (filter 32008) with *internal* LZ4, with a specific chunk
   framing the writer must replicate.
3. **`find_spots` output needs pinning**: exact 10-column set, no
   `xyzobs.mm.*` by default, `xyzobs.px.variance` semantics, and DIALS
   defaults shoeboxes **on** (the plan says off).
4. A batch of small JSON/format corrections (beam fields, `lazy` key, sorted
   property names, `history` entry, `n_signal` dtype, multi-axis goniometer
   needed by M2, `.reflex` validator constraint).
5. Milestones: **M0.5 is oversized and is the critical path**; the parity
   harness needs identifier normalisation; M1's round-trip scope contradicts
   the legacy-rejection rule; the integer-width strategy for U32 data is
   unspecified.

---

## 1. Verified — no change needed

- **phil-rs (§5.1).** 83 tests pass at d3e90fe (clean tree). Both corpora
  (`all_dials.phil` 31,579 lines / 69 programs, `all.phil`) parse without
  error. All three known bugs are real in the committed code: number-first
  tokenising with no word boundary (`3,3` → `3 ,3`, `20.` → `20 .`), the
  parsed-then-dropped `!` disable marker, and the unquoted writer
  (`src/lib.rs` ~286-291, grammar ~563-682). The abandoned QuoteStateTracker
  refactor lives in the *starting-point* tree (`/Users/nickd/dials/phil/phil-rs`,
  uncommitted, doesn't compile), not in the submodule.
- **`.expt`/dxtbx (§4, formats.md §1).** Scan `to_dict` shape byte-identical
  to the documented snippet for stills; `oscillation_width` is created only
  for 1-image scans (`dxtbx/src/dxtbx/model/scan.h:394-408`) and the rotation
  (100-image) thaumatin scan has no such key — the plan's "derive width from
  consecutive oscillation values" is the right call. Stills-sequence shape
  confirmed by live import: one `ImageSequence` with `single_file_indices`,
  one experiment per image, shared detector/goniometer/imageset by index,
  per-image scan (`[i,i]`, `oscillation_width [0.0]`) and per-image beam
  (wavelengths actually differ per image, from NXentry). JSON key order is
  insertion order with no `sort_keys`; missing model = key omitted, not null;
  relative templates resolve against the `.expt` directory
  (`dxtbx/src/dxtbx/serialize/filename.py:9-32`); `valid_image_ranges` is
  keyed by experiment identifier; rotation Nexus imports carry
  `single_file_indices [0..n-1]`; model dedup is identity-based (Beam has
  `__eq__` but no `__hash__`) — plan §4.1 is exactly right.
- **`.refl` (formats.md §2).** Root attrs, `track_order` on `/dials` +
  second level, decoder navigation (`g[list(g.keys())[-1]]` = creation order
  because of tracked link order), `identifiers` (vlen UTF-8) +
  `experiment_ids` (uint64, **0-based ExperimentList indices**),
  `/nx_reflections` hard links + region references, decoder never reads
  `/nx_reflections`, msgpack legacy signature (`93 bb "dials:"` …,
  array(3) with the string at head, version ∈ {1,2}).
- **find_spots (§7).** `dispersion_extended` is the default algorithm
  (`default = True` in the ext, entry points in setup.py). `kernel_size 3 3`,
  `sigma_background 6`, `sigma_strong 3`, `min_local 2`, `global_threshold 0`
  confirmed. 2D labelling is 4-connectivity; 3D merge is **exact same (x,y)
  pixel in the next frame only** (`PixelListLabeller`, union-find, no
  distance/window parameter) — "matching PixelListLabeller" is exact identity,
  not distance-based. `max_spot_size = 1000` confirmed. Still-sequence `.expt`
  → one combined `.refl` with `id` ∈ {0..n-1} per experiment (verified live,
  cunir 5-image: id counts 116/79/267/57/59). Centroid is a float64 weighted
  mean over shoebox mask==Valid pixels in fixed (k,j,i) order.
- **Workspace/dependencies.** M0a done-criterion holds (build/test/clippy
  pass on the skeleton). Crate names and profiles match §3. `hdf5-metno`
  0.15.3 pairs with `hdf5-metno-sys` ^0.12.7 which exposes `H5Dread_chunk`,
  `H5Dwrite_chunk`, `H5R_ref`; `multiversion` 0.9.2 supports aarch64 targets;
  `lz4_flex` 0.14.2 available.

---

## 2. Corrections (factual)

### 2.1 §7.1 — the default threshold algorithm is misdescribed

The plan's step 2 ("SATs of count/sum/sum², then the dispersion test per
pixel") describes the **non-default `dispersion`** algorithm. The default
`dispersion_extended` pipeline (`dials/src/dials/algorithms/image/threshold/local.h`)
is two-stage:

1. **Index-of-dispersion test** (window `2k+2` = **8×8** for k=3, edge-clamped,
   partial windows allowed): with `m` = valid-pixel count, `x = Σcount`,
   `y = Σcount²`, a pixel is candidate-object iff unmasked, `m ≥ min_local`,
   and `a > c` with `a = m·y − x² − x·(m−1)`, `c = x·σb·√(2(m−1))`.
2. **Erosion:** candidate pixels at Chebyshev distance **< min(kernel) = 3**
   from true background are reclassified as background.
3. **Second pass over background only**: second SAT over background pixels,
   final window `k+2` = **12×12**; strong iff survived erosion,
   `src > global_threshold`, and `src ≥ mean_bg + σs·√mean_bg`
   (`mean_bg = x/m` over background pixels).

Additional details the plan should record:

- **`gain` default is `None`, not 1.** `None` selects the non-gain C++ path
  (`threshold.py:75-85`); the gain path (only when the user sets gain) has
  *different* formulas (drops the `−x·(m−1)` term: `a = m·y − x²`,
  `c = g·x·(m−1 + σb·√(2(m−1)))`, final test uses `√(g·mean)`).
- Pixels with value **≥ 2²⁴ are excluded from the SAT** entirely
  (`local.h:404,416`) — treated like masked.
- `min_local` gates on the window's *valid-pixel count*, not spot size.
- `global_threshold` may be `Auto` → elbow estimate (ext, lines 47-56).
- Exact-`dispersion` (the plan's step 2) is still available as a parameter;
  keep it, but label it the non-default.
- Real file names: `dispersion_spotfinder_threshold_ext.py` /
  `dispersion_extended_spotfinder_threshold_ext.py` (plan omits "spotfinder").
- Precision caveat for the plan's "integer ⇒ exact" claim: DIALS' SAT is
  float64 row-prefix sums with 4-corner differences, and both test stages
  involve irrational square roots — DIALS itself is exact only to the last
  ulp. Integer arithmetic is a defensible choice (and better for U32 data),
  but **borderline pixels can flip** vs DIALS; the plan's "divergence must be
  explained by a test" stance is the right one, just don't claim exactness.
- Widths: U16 SATs fit u64 (16.4 M px × 65535² ≈ 7×10¹⁶); **U32 sum-of-squares
  over a 12×12 window needs u128** (144 × 2⁶⁴ > u64) or two-stage block sums.
  DIALS' float64 is imprecise for U32 too (2⁵³), so integer wins.

### 2.2 formats.md §2.1 — the compression is bitshuffle-32008 with internal LZ4

The plan's "LZ4 (hdf5plugin filter 32004)" is wrong twice over:

- DIALS uses `hdf5plugin.Bitshuffle(cname="lz4")`
  (`table_as_hdf5_file.py:15-16`): the **bitshuffle filter, ID 32008**, with
  `cd_values = (0, 4, elem_size, 0, 2)` (2 = internal LZ4). In installed
  hdf5plugin 7.1.0, **32004 is the standalone LZ4 filter, which DIALS never
  uses on `.refl`** — the plan's IDs are inverted for this version.
  (Upstream bitshuffle has defined `BSHUF_H5FILTER 32008` since ~2015.)
- The chunk framing is **not plain LZ4**: 12-byte header
  `[u64 BE uncompressed size][u32 BE block size in bytes]` + per 8192-byte
  block `[u32 BE LZ4-stream length][LZ4_compress_default of the
  bitshuffle-transformed block]` + trailing raw copy of the last `size % 8`
  elements (`bshuf_blocked_wrap_fun`, `BSHUF_BLOCKED_MULT=8`; block = 2048×int32
  / 1024×f64 / 8192×u8). Verified byte-exact against a generated file.
- Applied to every dataset **except** std_string columns and the nx
  regionref stubs. The DIALS decoder is filter-transparent (no ID checks),
  so 32004 wouldn't crash it — but parity means emitting 32008 with this
  framing, and DIALS readers on a vanilla libhdf5 (no embedded filters) need
  hdf5plugin registered for 32008.

Other writer mechanics the plan should fold into formats.md (all verified
against code + a generated file):

- `file_version` is a **scalar int64** attr; `file_type` vlen UTF-8 string.
- bool columns use the **1-byte HDF5 bool type** (H5T_ENUM over I8LE);
  emitting plain I8 decodes as `flex::int`, not `flex::bool`.
- std_string datasets are **vlen** (CSET ASCII, not fixed-length).
- `experiment_ids` semantics: 0-based indices into the ExperimentList
  (`finder.py:728-736` assigns `identifiers[i] = experiments[i].identifier`).
- **Shoebox arrays are flat 1-D** (total pixels across all shoeboxes):
  `shoebox_data`/`shoebox_background` float32, `shoebox_mask` uint8 — not
  (N,sx,sy).
- `track_order` is also set on `/dials/processing` and `/nx_reflections`.
- h5py auto-chunks at ~8–16 KB when the filter is applied; the second-level
  name is always `processing`; `group_N` is a uniqueness counter, not
  semantics; nothing else is written (no provenance group, no dataset attrs).

### 2.3 §7.1 step 5 + §7.2 — pin the `find_spots` output

- **Exact column set (10, verified from a live run):** `panel`,
  `xyzobs.px.value`, `xyzobs.px.variance`, `intensity.sum.value`,
  `intensity.sum.variance`, `bbox`, `shoebox`, `n_signal`, `id`, `flags`.
  **No `xyzobs.mm.*`, no `s1`, no `entering`, no `d`/`partiality`** in the
  default output — the plan's "then `xyzobs.mm.*` via the detector's px↔mm
  strategy" is not what `dials.find_spots` writes (those appear only in the
  `per_image_statistics` branch). `int_sum`/`int_sum_var` are NeXus *aliases*
  in `/nx_reflections`, not DIALS column names.
- **`xyzobs.px.variance` is not a variance**: it is the centroid mean
  squared error = `unbiased_std_err_sq + 1/12` (single-frame z component is
  exactly 1/12). The parity harness comparing "all columns" will trip on
  this semantics.
- `intensity.sum.value = Σ strong counts` (background is all-zero in
  spotfinding); variance = |Is|.
- `flags`: only the Strong bit (32) is set.
- **`n_signal` is int32**, not size_t (fix the formats.md §2.1 table row:
  `(N,) int32 → int`).
- **Shoeboxes are ON by default in DIALS** (`output.shoeboxes = True`). The
  plan's "off for hit-finding" is a deliberate quicken default — fine, but
  then quicken's default output diverges from `dials.find_spots`' default,
  so the parity harness must fix `output.shoeboxes` on both sides (or compare
  the column intersection).
- Related DIALS quirk: **`force_2d` is a no-op in `dials.find_spots` with
  shoeboxes on** (`factory.py:443-444`). The plan's "force_2d gives rotation
  data the serial behaviour, as in DIALS" only holds with shoeboxes off.
- **Per-image analysis is opt-in in DIALS**: `per_image_statistics=True`
  (default False) yields the per-image table (`n_spots_total`,
  `n_spots_no_ice`, `n_spots_4A`, `total_intensity`, `estimated_d_min`, …).
  What DIALS prints always is per-image strong-*pixel* counts, an
  Extracted/Removed/Calculated/Filtered summary, and a spot-count histogram.
  The plan's `--hits` table is quicken's own — good — but the "as
  dials.find_spots_server / per-image analysis does" pointer should name
  `per_image_statistics` so implementers find the right reference.
- **Filter parameters**: `max_separation = 2` is in **pixels** (peak to
  centroid). `min_spot_size = Auto` → **3 if experiment 0's panel 0
  `get_type() == "SENSOR_PAD"` else 6** (`flex_ext.py:161-171`) — Eiger 16M
  and Pilatus import as SENSOR_PAD, so the reference sets use **3**.
  `max_strong_pixel_fraction = 0.25` (throws when exceeded) is unmentioned in
  the plan. Filter order: size at shoebox creation → peak-centroid distance
  (always on) → optional background-gradient / spot-density filters (off).
- **CLI**: DIALS output is the PHIL parameter **`output.reflections`**
  (default `strong.refl`); there is no positional output and no `-o`.
  Good news for §5: `output.reflections=strong.refl` classifies as `key=value`
  → PHIL assignment, and a bare `dials.find_spots imported.expt` copy-pastes
  cleanly (one positional input, default output). Quick's `-o` is an
  addition — keep it, but make sure the find_spots master contains the
  `output` scope (`reflections`, `shoeboxes`) so DIALS-style
  `output.reflections=…` lines work.

### 2.4 Small `.expt`/JSON corrections (formats.md §1, PLAN §4)

- **Beam field list is short by two always-present fields**: `probe`
  (`"x-ray"`) and `sample_to_source_distance` (`beam.cc:227-251`).
- **The rotation `ImageSequence` example shows `"lazy": false`** — rotation
  imports write `params = {"dynamic_shadowing": "Auto", "multi_panel":
  false}` with **no** `lazy` key; only the stills-sequence conversion injects
  `"lazy": false` (`dials_import.py:622`). Fix the example.
- **Scan `properties` keys are emitted name-sorted** (backed by a
  `std::map<string, …>` in `flex_table.h:72`). A byte-diffing writer must
  sort property names.
- **`as_json` always appends a `history` entry** (`"ISO-ts|dispatcher|version"`
  string). Quick's writer should emit an analogous entry (e.g.
  `quicken|<version>`) or text round-trips won't be stable; the parity
  harness should exclude it from diffs.
- **Multi-axis goniometer is needed by M2, not "later"**: rotation Nexus
  imports produce a `MultiAxisGoniometer` (thaumatin: 3 axes, `scan_axis=2`,
  JSON keys `axes/angles/names/scan_axis`, no `__id__`). PLAN §4.1 says
  single-axis first, multi-axis "later" — but M2's "matches dials.import on
  the reference sets" already requires reading and writing the multi-axis
  form. Goniometer discrimination is by key set, since neither form has
  `__id__`.
- **`.reflex` (formats.md §3)**: the decoder's validator is stricter than the
  plan's "must not be the last entry" note — it requires **every** second-level
  entry under `/dials` to be a Group with ≥1 child, and **every** third-level
  child to carry both `identifiers` and `experiment_ids` attrs. A *dataset*
  under `/dials` (e.g. `/dials/experiments`) is rejected outright. The
  plan's recommendation (root-level `/experiments`) is the right call;
  update the note to state the full constraint.
- No-flag stills imports (what quicken will reject) are `ImageSet` with an
  `images` list, no goniometer/scan — convenient discriminator keys:
  `__id__` + `images` vs `template`. `cunir_serial_processed` matches the
  documented legacy top-level-scan-JSON shape, confirming the "reject with
  re-import" rule.

---

## 3. Design / spec gaps

1. **Parity harness: normalise experiment identifiers.** `dials.import`
   mints fresh UUIDs per run, so quick's import can never match DIALS'
   `.expt` identifiers. The M2 "imported.expt matches dials.import" criterion
   and the §8 "structural JSON diff" need to say: exclude/normalise
   `identifier` fields (map by experiment index). `.refl` is robust to this
   because `experiment_ids` are 0-based indices, not UUIDs — compare them as
   indices.
2. **M1's round-trip scope contradicts the legacy-rejection rule.** "Round
   trips every `.expt` in `dials_data`" (M1 / §6.2) includes
   `cunir_serial_processed` (legacy top-level scan JSON, `ImageSet`), which
   the plan deliberately *rejects*. Scope it: round-trip `.expt` files
   written by **current** DIALS imports (rotation + still sequence); assert a
   clean, specific rejection of the legacy `dials_data` files.
3. **M0.5 is too big and sits on the critical path.** It covers phil-rs
   tokenizer, disabled-flag, quoting writer, parse/validation split, spans,
   types, merge, command-line interpretation, serde extraction, and the help
   table — plausibly the single largest work item in the plan — yet M1
   (models + `.expt` round-trip) and M3 (`h5io`/`codecs`/`ImageSource`) don't
   need phil at the library level; only the CLI does. Suggest splitting:
   - **M0.5a (phil-rs correctness gate):** word tokeniser + disabled flag +
     quote-preserving writer + parse/validation split + spans; done when the
     zero-difference `libtbx.phil` harness passes on both corpora.
   - **M0.5b (semantics):** merge, command-line interpretation, extract,
     show/help table.
   and letting M1/M3 start in parallel with M0.5a.
4. **`U32` integer widths** — see §2.1: the plan says "u32/u64 sums"; sum of
   squares over the 12×12 window overflows u64 for U32 pixels. State the
   width strategy (u128 or two-stage block sums) now, since the "integer
   arithmetic" decision is load-bearing for the GPU-parity claim too.
5. **Reference artefacts should be persisted.** The fact-checking run produced
   a real HDF5 `.refl` (`/tmp/refl_check/strong.refl`, 8,928 spots, thaumatin
   `find_spots`) plus imported `.expt` files for rotation and still
   sequences. None of the six `.refl` files in `dials_data` are HDF5 (all
   msgpack), so these generated files are the parity fixtures. Move them into
   `tools/parity/` (or a fetch script) — this also pre-empts M4's "check a
   real file" first job.
6. **Grid-scan goniometers (open, see §6).** The plan says still experiments
   *share* the goniometer; grid scans (motor positions) may need per-image
   goniometers. The reference set `thaumatin_i03_grid_scans` is listed for
   hit/miss classification but not yet downloaded — verify the import shape
   before M2.
7. **Data status.** `i24_albion_ssx` (primary serial set) is only partially
   copied as of 2026-11-26 (master + one data file); `thaumatin_i03_grid_scans`
   and `lysozyme_ssx_25keV` are not downloaded. The throughput benchmark
   (M6) is gated on the albion copy.
8. **phil-rs additions found during the code check** (beyond the plan's bug
   list): the writer's `.type` line drops the `.type =` **keyword entirely**
   (re-emits just `Other("choice")`) — less valid than the plan describes;
   the *live* grammar is the inline `peg::parser!` in `src/lib.rs` —
   `phild.gram` and `src/phil.pest` are stale files (a future editor will
   otherwise patch the wrong grammar); definitions with no `.expert_level`
   default to 0 and are hidden at any requested level > 0 (corollary of the
   inverted filter — the planned `level <= requested` fix covers it);
   `test-case` is a regular dependency, not `[dev-dependencies]`; the corpus
   files are untracked in the starting-point dir (the plan's "turn them into
   a permanent phil-rs test" stands).

---

## 4. Milestones

- **M0a** — verified: build/test/clippy pass on the skeleton.
- **M0.5** — split per §3.3.
- **M2** — needs the multi-axis goniometer (move from "later"), name-sorted
  `properties`, `history` emission, and identifier normalisation in the
  "matches dials.import" criterion.
- **M4** — the "check dtypes against a real file" first job is already done
  (§2.2/§2.3 evidence); update formats.md §2.1 with the verified table
  (`n_signal` int32, int32 for miller_index/bbox, bool type, 32008 framing)
  and point at the persisted fixture.
- **M6** — the per-SIMD-level criterion harness + `QUICKEN_SIMD` forcing +
  scalar reference is a good gate; the 500 Hz Eiger2 16M target is aggressive
  (~16 GB/s raw) but the plan correctly says measure.

---

## 5. Open questions

1. **Grid scans:** does `dials.import` of a grid-scan stills collection
   produce per-image goniometers (`fixed_rotation` per motor position)? If
   so, PLAN §4.2's "share the goniometer" needs a "or per-image for grid
   scans" qualifier. Verify on `thaumatin_i03_grid_scans`.
2. **Quicken's `output.shoeboxes` default:** `True` (byte-parity with the
   DIALS default; the plan's hit-finding flow then sets it False via
   parameter) or `False` (as the plan's §7.1 step 5 implies; then the parity
   harness must override on both sides)? Recommend `True` in the master —
   "copy DIALS' text" already implies it — with quick's hit-finding UX
   setting it.
3. **`-o` flag:** keep as a quicken-specific alias of `output.reflections`?
   (Cosmetic; one line in §5.)
4. **v0 `.refl` writer and `/nx_reflections`:** decoder-ignorable, so
   skipping it (as the plan allows, with a provenance note) is fine — but
   confirm `dials.ssx_index`/`dials.index` also only read the `/dials`
   groups (the M4 criterion "dials.ssx_index runs on output" will check).

---

*Evidence: sub-agent fact-checks with file:line references against
`/Users/nickd/dials/dist/modules/{dials,dxtbx}`; live runs under
`/tmp/quicken-review/` and `/tmp/refl_check/` (DIALS `v3.25.dev0`);
`external/phil-rs` at d3e90fe. Generated reference `.refl`:
`/tmp/refl_check/strong.refl` (8,928 spots) — persist before /tmp is cleaned.*

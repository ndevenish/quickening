# DIALS parity checkpoints for `quicken merge`

The parity record for the [merge plan](quicken-merge-plan.md): what was captured from
DIALS, how, and what each later packet compares against. Bulk data lives in the parity
bundle (`$QUICKEN_PARITY_ROOT`, `docs/handoff-new-machine.md`), not in Git.

## Packet 1: DIALS baselines (2026-12-06)

**Versions** (recorded in each capture's `versions.json`): DIALS 3.dev.1591-gefc16a8bd,
xia2 3.9.dev284+g7b05f01b, cctbx 2026.11, Python 3.14.10, gemmi 0.7.5, from the local
build in `~/dist` (not PAL's 3.dev.1587, which made the scaling fixtures' `run-1`).
Inputs are DIALS' own `run-1/scaled.{expt,refl}`, so the scale itself is not under test.

### Capture

`tools/parity/merge_pal.py` (DIALS python) runs DIALS' code unchanged and wraps the
functions between its stages to record what passes through:

```bash
root=$QUICKEN_PARITY_ROOT/fixtures
py=~/dist/conda_base/bin/python            # any DIALS python with gemmi
for r in 1 2; do
  for f in ccp helsinki ccp-error-fit helsinki-error-fit ccp-centric ccp-replicated; do
    $py tools/parity/merge_pal.py capture $root/$f $root/$f/merge-$r --seeds 50
  done
  $py tools/parity/merge_pal.py capture $root/ccp-partials $root/ccp-partials/merge-$r \
    --seeds 50 --variant combine-partials:combine_partials=True
  $py tools/parity/merge_pal.py capture $root/ccp-small $root/ccp-small/merge-$r \
    --seeds 50 --no-xia2 --command-extra output.json=None
done
for f in ccp helsinki ccp-error-fit helsinki-error-fit ccp-partials ccp-centric ccp-small ccp-replicated; do
  $py tools/parity/merge_pal.py compare $root/$f/merge-1 $root/$f/merge-2
done
```

Each `merge-N/` holds one directory per entry point, each run in its own process with
BLAS/OpenMP at one thread and timed by `/usr/bin/time -v` (`<entry>.time`):

- **`command/`**: the `dials.merge` command in process, with xia2's settings
  (`partiality_threshold=0.25 combine_partials=False assess_space_group=False
  output.additional_stats=True`; R-free flags generated, as by default). Outputs
  `merged.mtz`, `merged.json`, `dials.merge.log`; `args.json` has the exact arguments.
- **`xia2/`**: xia2's `_merge` for one merge group: the median cell
  (`get_recalculated_unit_cell() or get_unit_cell()`), `save_scaled_array_for_merge` →
  `work/group_0_0.{expt,refl}`, `prepare_scaled_array`, then xia2's `merge` →
  `merge_scaled_array_to_mtz_with_report_collection`. When table 1 shows "Suggested",
  `xia2/cut/` is xia2's second merge at that limit (its `merged.mtz` replaces the
  first, which xia2 renames `_full`).
- **`combine-partials/`** (ccp-partials only): the command with `combine_partials=True`.

Checkpoints per entry point:

| File | Contents |
|---|---|
| `checkpoints.npz` | `filtered_*`: the rows after `filter_reflection_table` (and xia2's `inverse_scale_factor > 0`), in order: keys (`parity_pair`, `parity_source_row`), `id`, `partial_id`, hkl, `intensity.scale.*`, `inverse_scale_factor`, d, partiality. `unmerged_*`: the miller array merged. `merged_*`, `merged_anom_*`: indices, I, σ and `_n` multiplicities. `statsN_half{1,2}_*`: the half-dataset merges (IHALF/NHALF) of stats call N. `fw0_*`: French–Wilson input, F, F±, DANO. |
| `checkpoints.json` | `stats_calls`: each `merging_stats_from_scaled_array` call (0 = full, 1 = cut statistics), every bin and overall attribute of the normal and anomalous `dataset_statistics`, plus Rsplit, σ-weighted CC½/Rsplit/CCano. `resolution_fits`: the CC½ fit's inputs (per-bin d, CC½, critical values) and result (`d_star_sq`, `y_obs`, `y_fit`, `d_min`). `truncate`: sizes and rejected count. `wilson_b`, `merged_r_int`, `wall_s` (merge only), `peak_rss_mb`. |
| `seeds.npz`, `seeds.json` | the statistics recomputed from `unmerged_*` with the half split reseeded (below): every trial in `seeds.npz`, the per-bin spread in `seeds.json`. |

### Fixtures

The five scaling fixtures, plus three made by `merge_pal.py derive` from a fixture's
`run-1` (each records its recipe in `derived.json`):

| Fixture | Made by | Why |
|---|---|---|
| `ccp-centric` | ccp, space group set to P m m m | centric space group: every reflection centric, anomalous arrays equal the normal ones, no Wilson B, CCano 0 |
| `ccp-small` | ccp, rows with median-cell d ≥ 14 Å | 104 unique (149 anomalous) < 200: the flat-prior French–Wilson fallback |
| `ccp-replicated` | ccp-error-fit, 4 copies of each crystal under new identifiers, scaled intensity + N(0, (3σ)²) (seeded), variance × 10 | **synthetic**: multiplicity 15 so CC½ falls through 0.3 inside the data. Exercises the suggested limit, the cut statistics and xia2's second merge on a second fixture |

Every DIALS and quicken `scaled.refl` checked keeps each crystal's rows contiguous and
in `id` order (all eight fixtures, and quicken scale's output on helsinki). The merge's
row blocks can end on crystal boundaries (merge plan, Design).

### Results

**Repeatability.** Two complete captures are identical in every checkpoint array, every
JSON value, every `merged.mtz` column except `FreeR_flag` (Python `random`, unseeded),
and every seed trial (`compare`: 43–138 checks per fixture, all pass).

**The two entry points agree exactly.** On every fixture with both, the command and the
xia2 path filter the same rows in the same order and produce bit-identical merged
arrays, multiplicities, half datasets, statistics, fits and French–Wilson output. One
reference serves both. The only difference is where xia2 stops: it rounds the limit to
two decimals in table 1 and merges again at that (3.56 and 2.40 below).

| Fixture | Obs | Unique | Anom. unique | CC½ fit d_min (Å) | xia2 cut | FW rejected | Wilson B | Merge s | Peak RSS MB |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| ccp | 46,195 | 30,321 | 36,430 | none | – | 7,976 | 7.11 | 2.2 | 404 |
| helsinki | 93,174 | 71,474 | 81,017 | none | – | 29,171 | 7.30 | 4.5 | 482 |
| ccp-error-fit | 140,302 | 51,535 | 75,868 | none | – | 27,744 | 5.93 | 4.3 | 532 |
| helsinki-error-fit | 285,299 | 143,552 | 193,933 | 3.558 | 3.56 | 103,876 | 5.43 | 9.5 | 738 |
| ccp-partials | 46,213 | 30,316 | 36,423 | none | – | 8,037 | 7.09 | 2.3 | 413 |
| ccp-partials, `combine_partials=True` | 46,203 | 30,316 | 36,423 | none | – | 8,037 | 7.09 | 2.2 | 413 |
| ccp-centric | 46,195 | 30,321 | 30,321 | none | – | 4,091 | – | 1.7 | 395 |
| ccp-small (command only) | 403 | 104 | 149 | 33.21 | – | 1 | – | 0.35 | 359 |
| ccp-replicated | 561,208 | 51,535 | 75,868 | 2.402 | 2.40 | 30,579 | 0.08 | 10.6 | 1,127 |

"Merge s" is DIALS' merge alone (`wall_s`); the `.time` files include the 50 seed
trials. Peak RSS is each entry point's process, seed trials included.

Notes for later packets:

- **No fit, no error.** Where CC½ never crosses 0.3 inside the data (ccp, helsinki,
  ccp-error-fit, ccp-partials, ccp-centric), `resolution_cc_half` returns `d_min=None`
  without raising; table 1 has no "Suggested" column. No fixture takes the
  `RuntimeError` branch. Packet 5's "fit fails" check uses these.
- **ccp-small: DIALS crashes building the JSON report.** mmtbx xtriage, called from
  `make_merging_stats_plots`, raises `AttributeError: 'ml_iso_absolute_scaling' object
  has no attribute 'scat_info'` with this few reflections. The xia2 path always builds
  the report, so it fails too. The capture is the command with `output.json=None`.
  quicken must not fail here; it writes `merged.json` in full (packet 7).
- **ccp-small** also suggests 33.2 Å, inside its 46.5–14 Å range, so it has cut
  statistics: a fit on a handful of reflections per bin.
- **ccp-centric** drops Wilson B (`show_wilson_scaling_analysis` skips centric groups)
  and reports CCano 0.

### Statistical tolerances (reseeded splits)

DIALS calls `split_unmerged` (cctbx's for CC½ and CCano, `dials_scaling_ext`'s for the
half datasets, Rsplit and the σ-weighted values) with seed 0 in every call. A trial
replaces that seed with *s* in every call, s = 1..50, and recomputes
`merging_stats_from_scaled_array` and `resolution_cc_half(limit=0.3)` from the recorded
unmerged array. Seed 0 replayed this way reproduces the captured statistics exactly
(checked on every capture). `seeds.json` holds mean, sd, min and max per bin and overall
for CC½, CCano, Rsplit and σ-weighted CC½ (normal and anomalous), and the suggested
d_min with the count of trials where the fit gave none.

The xia2 entry point's seeds are identical to the command's, so only the command's are
quoted:

| Fixture | CC½ overall: DIALS (seed 0) / reseeded mean ± sd [min, max] | max per-bin sd of CC½ | sd CCano | sd Rsplit | Suggested d_min: DIALS / reseeded mean ± sd [min, max], no fit |
|---|---|---:|---:|---:|---|
| ccp | 0.2887 / 0.2756 ± 0.0105 [0.2557, 0.3066] | 0.18 | 0.057 | 0.0043 | none / none, 50 of 50 |
| helsinki | 0.2798 / 0.2694 ± 0.0079 [0.2509, 0.2840] | 0.65 | 0.030 | 0.0029 | none / none, 50 of 50 |
| ccp-error-fit | 0.3494 / 0.3500 ± 0.0099 [0.3304, 0.3696] | 0.033 | 0.013 | 0.0029 | none / 3.670 ± 0.157 [3.279, 3.920], 9 of 50 |
| helsinki-error-fit | 0.3639 / 0.3697 ± 0.0059 [0.3579, 0.3795] | 0.49 | 0.016 | 0.0022 | 3.558 / 3.579 ± 0.073 [3.483, 3.744], 0 of 50 |
| ccp-partials | 0.2692 / 0.2776 ± 0.0082 [0.2624, 0.2985] | 0.19 | 0.060 | 0.0043 | none / none, 50 of 50 |
| ccp-centric | 0.2887 / 0.2756 ± 0.0105 [0.2557, 0.3066] | 0.18 | 0 | 0.0043 | none / none, 50 of 50 |
| ccp-small | 0.0559 / 0.0205 ± 0.0454 [−0.0688, 0.1250] | 0.84 | 0.23 | 0.035 | 33.21 / 27.42 ± 2.82 [21.89, 31.60], 11 of 50 |
| ccp-replicated | 0.4937 / 0.4569 ± 0.0396 [0.3898, 0.5029] | 0.15 | 0.020 | 0.0075 | 2.402 / 2.366 ± 0.028 [2.314, 2.431], 3 of 50 |

What this says:

- **DIALS' own value is one draw, and not always a central one.** On ccp-replicated
  seed 0 sits at +0.9 sd, near the top of 50 reseeds; on ccp-small at +0.8 sd. A
  tolerance centred on DIALS' value would penalise quicken for DIALS' luck. The
  windows below are centred on the reseeded mean.
- **Per-bin spreads are large where bins hold few pairs** (up to 0.65 on helsinki,
  whose 1.47 Å bin has 3 CC½ pairs; its last bin has 2, where every split gives the same
  value). The per-bin check is
  informative only where a bin has enough pairs; the overall values and the inner bins
  carry the signal.
- **Whether a limit is suggested is itself random** near the threshold: ccp-error-fit's
  DIALS run gives none, but 41 of 50 reseeds give one.

**The rule packets 4 and 5 apply** (with `seeds.json` from the same fixture):

- Each split-dependent value (CC½, CCano, Rsplit, σ-weighted CC½ and Rsplit; per bin
  and overall, normal and anomalous) lies within the reseeded **mean ± 4 sd**, where the
  bin's reseeded sd is above 0. Per-bin failures in bins with fewer than 20 CC½ pairs
  (`cc_one_half_n_refl`) are reported, not failed.
- The suggested limit: if every reseed gave none, quicken gives none. If none of them
  failed, quicken gives one, within the reseeded mean ± 4 sd. If some failed, either
  outcome passes, and a limit given must lie within the mean ± 4 sd.
- quicken's split is its own (merge plan, Design, "Half split"): the rules it is
  checked by are in packet 4.

### Bundle

New in the parity bundle (2026-12-06): `fixtures/{ccp-centric,ccp-small,ccp-replicated}/`
(`run-1/scaled.{expt,refl}`, `derived.json`) and `fixtures/*/merge-{1,2}/` for all eight
fixtures (~400 MB per capture; `merge-2` only for re-checking repeatability).

## Packet 2: input and merged intensities (2026-12-06)

`quicken merge` reads the crystals and the reflections, applies DIALS' filter and runs
pass 1. It reports counts; `output.checkpoints=DIR` writes the filtered rows and the
merged arrays as `.npy` files. The statistics, amplitudes, MTZ and reports are later
packets.

Code: `crates/quicken/src/merging/` (`source` the observation stream and its two
readers, `state` the per-reflection sums, `cell` the cctbx d and the median cell,
`crystals` the `.expt` summary, `mod` the parallel pass), `commands/merge.rs`, and
`quicken_reflection::refl::TableReader` (row ranges of a `.refl`, chunk by chunk).

### Check

```bash
export QUICKEN_PARITY_ROOT=...  DIALS_PYTHON=~/dist/conda_base/bin/python
tools/parity/merge_parity.sh        # VERBOSE=1 prints every check; also the last step of verify_all.sh
```

For every capture of packet 1 it runs `quicken merge` with the capture's settings, at
the default block length and at `merging.block_rows=4096` (12 to 140 blocks, so the
combiner is exercised; ccp-small's 433 rows are one block either way), each on 1, 2 and 8 threads, and compares with
`tools/parity/compare_merge.py <capture> <checkpoints>`:

- **`command`** (8 fixtures): `run-1/scaled.{expt,refl}` with `partiality_threshold=0.25
  combine_partials=False`.
- **`combine-partials`** (ccp-partials): the same with `combine_partials=True`.
- **`xia2`** (7 fixtures): xia2's `work/group_0_0.{expt,refl}` with the capture's
  `best_unit_cell`.
- **`xia2/cut`** (helsinki-error-fit at 3.56 Å, ccp-replicated at 2.40 Å): the group
  table with `d_min` at xia2's limit.

Rows are keyed by the fixtures' `parity_pair`/`parity_source_row` columns: quicken
reports the row of its input file and the comparator looks the key up there.

### Results

All 18 captures pass at both block lengths (36 comparisons, 10 to 20 checks each).

| Check | Result |
|---|---|
| Filtered rows | identical key sets on every capture (403 to 561,208 rows). With `combine_partials=True`: 46,203 rows, 10 partials absorbed, the kept row being the first of each group, as DIALS |
| Per row: Miller index, partiality | identical |
| Per row: scaled intensity, σ | bit-identical (max relative difference 0) |
| Per row: d from the best cell | within 6.5e-16 relative |
| Merged and anomalous HKL sets, multiplicities | identical (104 to 143,552 unique; up to 193,933 anomalous; multiplicity up to 104) |
| Merged I, normal and anomalous | within 2.4e-14 σ everywhere. Relative: 9.6e-14 to 4.2e-11, the large values on means near zero, which the 1e-12 σ floor of the parity bar covers |
| Merged σ | within 5.8e-16 relative |
| ccp-centric | the anomalous array equals the normal one (30,321 rows) |
| `nproc` 1, 2, 8 | checkpoint directories byte-identical, at both block lengths |
| σ dynamic range | no reflection affected on any fixture |

The xia2 cut selects `d >= limit` on its array where quicken (as DIALS' filter) keeps
`d > limit`. They agree on both fixtures (51,751 and 254,988 observations); a reflection
exactly at the limit would differ.

### Memory

Peak RSS (`/usr/bin/time`, release build, this 72-core aarch64 machine), with the input
copied 1, 10 and 30 times under new crystal identifiers (`tools/parity/merge_copies.py`;
quicken refuses a crystal given twice), checkpoints off:

| Fixture (observations per copy, unique) | Threads, block rows | 1× | 10× | 30× |
|---|---|---:|---:|---:|
| helsinki-error-fit (285,299; 143,552) | 1, 4096 | 54 MB | 45–54 | 45–54 |
| | 8, 4096 | 45–54 | 27–45 | 36–54 |
| | 1, default | 81–85 | 103–122 | 114–134 |
| | 8, default | 90 | 433–480 | 557–608 |
| ccp-replicated (561,208; 51,535) | 1, 4096 | 18–27 | 18–27 | 18–27 |
| | 8, 4096 | 9–18 | 18–28 | 25–39 |
| | 1, default | 63–72 | 63–77 | 82–92 |
| | 8, default | 108–117 | 220–272 | 289–333 |

(Ranges are three runs; this kernel's 64 kB pages make RSS step in 9 MB units.)

- **Nothing is held per observation.** With small blocks the footprint is the table,
  and it is the same for 0.29 M and 8.6 M observations.
- **At the default block length the footprint is the blocks in flight**, not the table:
  up to 2 × `nproc` + 2 blocks of at most ~50 MB each (merge plan, Design). One copy of
  these fixtures has only 3 to 5 blocks, so it cannot reach that bound and 10× can.
  That is why the default rows rise from 1× to 10×. The bound for 8 threads is 0.9 GB.
- **The remaining rise from 10× to 30× is the allocator.** With glibc told to return
  freed blocks (`MALLOC_MMAP_THRESHOLD_=65536 MALLOC_ARENA_MAX=1`), one thread at the
  default block length gives 60, 96 and 91 MB for 1×, 10× and 30×.

So the packet's check ("RSS does not change when a fixture's input is given ten times
over") holds for the state and fails as worded at the default block length on inputs
this small, for a reason that does not grow with the input. Packet 8 measures the
in-flight memory at full size; reusing each worker's buffers would remove most of it.

Pass 1 ran at about 5 M observations per second per core here (ccp-replicated 10×:
5.6 M observations in 1.0 s on one thread, 0.21 s on eight), page cache warm.

### Findings

- **cctbx's σ dynamic range** (merge plan, Parity bar): `merge_equivalents` drops
  observations with σ ≤ 1e-6 of the group's largest. Not reproducible from sums;
  quicken counts the reflections affected and warns. None here.
- **The median cell is not bit-identical across platforms.** dxtbx takes a cell length
  as `sqrt(x² + y² + z²)`. The aarch64 build of DIALS used for packet 1 fuses the
  multiply-adds (`fma(z, z, fma(y, y, x·x))`), so 23 of ccp's 64 crystal cells differ
  by 1 ulp from the plain evaluation quicken (and an x86 DIALS) uses, and the median
  `a` differs by 1 ulp. d then agrees to ~5e-16, not exactly. No row or merged value
  depends on it without a resolution limit; a limit within 1 ulp of a reflection's d
  could. The xia2 captures pass `best_unit_cell`, where the cell is exact.
  **Superseded in packet 6**: French–Wilson does depend on it, so the merge now
  computes the crystals' cells as dxtbx does on the platform, and the median cell is
  bit-identical to DIALS' on every fixture.
- **Python's `sum` is compensated** (3.12 on): DIALS adds combined partialities with
  it. quicken does the same (Neumaier), since the result is compared with the
  threshold.
- **xia2's group tables store an empty `identifiers` attribute as float64** (h5py's
  type for an empty list). The reader takes an empty attribute as no identifiers.
- **DIALS-written `.refl` files chunk 2-D columns one column at a time** (`(rows, 1)`
  chunks for `miller_index`), and each column has its own chunk length. `TableReader`
  reads whichever chunks cover a row range.
- **Filter order matters for the counts only.** quicken reports each dropped row under
  the first DIALS filter that drops it (unassigned, bad for scaling, scale ≤ 0,
  variance ≤ 0, partiality not > 0, then partials combined, then below the threshold).
  The resolution limits are not part of the read filter (merge plan, Design).

## Packet 3: MTZ writer (2026-12-06)

`quicken_reflection::mtz` writes a merged MTZ from values it is given: the title,
history, cell, an `MtzSymmetry`, the datasets, the Miller indices and the columns. It
holds no merge logic; packet 7 fills it. DIALS writes its MTZ with gemmi, so the writer
follows gemmi 0.7.5's `Mtz::write_to_stream` record by record (formats §7).

Code: `crates/reflection/src/mtz.rs` (the writer), `mtz/stb.rs` (gemmi's number
formatting), `SpaceGroup::ccp4_symmetry` and `Op::triplet` in
`crates/index/src/symmetry.rs`, `crates/quicken/src/merging/mtz.rs` (Hall symbol to
`MtzSymmetry`), and the `mtz_rewrite` example.

### Check

```bash
pixi run build --example mtz_rewrite
$DIALS_PYTHON tools/parity/mtz_roundtrip.py $QUICKEN_PARITY_ROOT target/debug/examples/mtz_rewrite
```

(also a step of `verify_all.sh`). For each of the 18 DIALS `merged.mtz` files under
`fixtures/*/merge-1` (8 fixtures; the command, `combine-partials`, xia2's merge and its
cut merge), gemmi dumps the header values and the columns. `mtz_rewrite` writes them
back with the cell in full precision (the capture's `best_unit_cell`, else
`determine_best_unit_cell` on `run-1/scaled.expt`, as `dials.merge`) and the space group
as cctbx's Hall symbol. The script then checks:

- the bytes against DIALS' file;
- gemmi on the output: title, history, cell, space group, CCP4 number, number of
  operators, datasets (names, wavelength, cell), column labels, types, dataset ids and
  ranges, resolution range, every value (NaN-aware);
- iotbx on both files: crystals, datasets, wavelength, cell, space group, column labels
  and types, and every miller array's indices, data and σ.

### Results

**All 18 files are byte-identical to DIALS'** (104 to 143,552 reflections, 27 columns;
P 2₁2₁2₁, P m m m and P 3₁), and gemmi and iotbx read back the same everything. The
unit tests pin the records of a small file, the 80-byte head and the data layout.

### Findings

- **gemmi does not format numbers with the C library.** It uses its bundled
  `stb_sprintf`, which rounds an exact tie up (`SIGIHALF1`'s maximum 11509.8251953125
  is written `11509.825195313`; glibc writes `…312`) and prints `NaN`, not `nan`, for
  an all-missing column (ccp-centric's `I(-)`, `DANO` and others). Two of the 18 files
  have a tie and one an all-NaN column. `mtz/stb.rs` ports stb's `%f` exactly: its
  double-double scaling to an 18- or 19-digit integer, round half up, no rounding past
  24 digits. Checked against the C (gemmi 0.7.5's copy) on 3,000,000 random values
  (any double, any float, dyadic ties, cell-like values; precisions 0 to 12): all
  identical. The C built with fused multiply-adds gives the same on those values.
- **`SYMM` order is gemmi's generation order.** gemmi writes the operations of the
  first table setting with the group's operations, each primitive operation (in the
  order its Dimino closure produces them) for each centring vector. `quicken-index`
  sorts its operations, so `tools/gen_spacegroups.py` now records gemmi's order, CCP4
  number and point group per setting, and the index tests check all 564 settings
  against gemmi's `find_spacegroup_by_ops` result (several settings share operations:
  `C 2 2 -1ac` is written as `C m c e`'s first setting with CCP4 number 68, not 0).
- **`RESO` needs the full cell.** It is 1/d² of the extreme reflections from the
  double-precision cell (gemmi's reciprocal-cell formulas, ported), printed to 12
  decimals, so a cell read back from the `CELL` record (4 decimals) gives different
  bytes. The merge has the full cell.
- **The history line carries the program and date**, so a quicken MTZ will differ from
  DIALS' there (packet 7 writes its own line); the round trip passes DIALS' line through.
- **The MTZ cell must be the array's cell.** DIALS builds its merge arrays through
  `crystal.symmetry`, which replaces the cell by `average_unit_cell` (packet 4), so
  packet 7 writes `Cell::symmetrized`, not the median cell as given.

## Packet 4: merging statistics (2026-12-06)

`quicken::merging::statistics` computes iotbx's `dataset_statistics` as DIALS'
`ExtendedDatasetStatistics` uses it, normal and anomalous: 20 equal-volume shells, the
complete set per shell, every `merging_stats` value, the R factors from pass 2, the half
split's CC½, CCano, Rsplit and weighted statistics, and the half datasets for
IHALF/NHALF. Each definition is documented in the module (`statistics.rs`, with
`statistics/binning.rs` and `statistics/special.rs` for the shells, the complete set
and the t and normal quantiles). `quicken merge` logs the table and writes
`statistics.json` and `half_*.npy` with `output.checkpoints`.

New parameters: `merging.n_bins` (20), `merging.r_factors` (True), `merging.retain_limit`
(pass 2's memory bound, unset), `merging.split` (`balanced`; `crystal` is the
alternative, merge plan, Design), `merging.split_seed` (0; another fixed split) and
`output.additional_stats` (False, as DIALS).

### Check

`tools/parity/merge_parity.sh` (also a step of `verify_all.sh`) runs, per capture,
`tools/parity/compare_merge_stats.py`, with `output.additional_stats=True` as the
captures used:

- **Split-independent values**, every shell and overall, normal and anomalous: counts,
  d range, completeness, multiplicity, ⟨I⟩, ⟨I/σ⟩, Rmerge/Rmeas/Rpim, Ranom, σ-τ CC½ and
  its critical value, the anomalous completeness, signal, ⟨|ΔI|⟩/⟨σ(ΔI)⟩ and the
  probability plots: rtol 1e-10; counts and histograms identical.
- **Formulas**: the overall CC½, Rsplit, weighted Rsplit, weighted CC½ and its neff,
  recomputed from quicken's own half datasets by DIALS' and iotbx's definitions:
  rtol 1e-10. With these pinned, a gap between quicken and DIALS is the split.
- **Split-dependent values** against DIALS' 50 reseeded splits, the mean ± 4 sd
  (packet 1's rule), with the default split. Its CC½ pairs (`cc_one_half_n_refl`) must
  equal DIALS', every shell. A value outside the window is reported, not failed, in a
  shell with fewer than 20 pairs (packet 1) or fewer than 20 groups of three or more
  observations, and anywhere on ccp-replicated (`--copies`): Findings.
- **Half datasets**: one row per reflection with N ≥ 2, the same reflections as
  DIALS', NHALF1 + NHALF2 = N, Σ NHALF equal to DIALS', and the halves combining to
  IMEAN and SIGIMEAN within 1e-12.
- `merging.r_factors=False`: every other value of `statistics.json` unchanged (the R
  factors null), and `merging.retain_limit=0` (pass 2 re-reads the input):
  `statistics.json` byte-identical to the retained run.

### Results

**All 18 captures pass**: 1,281 to 1,479 checks each, with the largest
split-independent difference 2.6e-11 relative (a σ-τ CC½), and every capture's CC½
pairs equal to DIALS'. Reported rather than failed, and listed by the comparator:

- **Split-dependent values outside the window in small shells**: ccp (both entry
  points), normal shell 5's CCano, 17 Bijvoet pairs (z +5.2).
- **ccp-replicated** (both entry points): 11 weighted CC, Rsplit and weighted Rsplit
  values, overall and in the inner shells (z 4 to 10). Findings, "Pairs in input order".
- **One complete-set tie** (helsinki-error-fit-xia2, shell 19): 13,032 expected
  reflections against DIALS' 13,031 (26,064 against 26,062 anomalous). Below.

### Findings

- **cctbx's d*² rounds differently by platform.** `unit_cell::d_star_sq` is a plain sum
  of six products, and GCC contracts it into fused multiply-adds on linux-aarch64
  (verified on 200,000 indices), not on x86-64's baseline ISA. Reflections of one
  d-spacing then differ in the last bit, and that decides whether `complete_set()`
  keeps them at its limit (1 reflection in helsinki-error-fit's shell 19).
  `Cell::d_star_sq` follows the platform.
- **The shells span the unmerged indices' d*², not the ASU indices'.** cctbx sets up
  the binner on the unmerged array. With a cell whose symmetry is broken in the last
  bit, the two ranges differ by an ulp, and so do the limits. Pass 1 now keeps the
  observed range (`State::observed_d_star_sq`). Where resolution limits drop
  reflections, the ASU range of the rest stands in (not exact; no fixture shows it).
- **DIALS merges in a symmetrized cell.** `crystal.symmetry` defaults to
  `force_compatible_unit_cell=True` and replaces the cell by
  `space_group.average_unit_cell` (ΣRᵀGR/n over the tidied group's rotations). xia2's
  median cell has a and b an ulp apart in P 3₁; after averaging they are equal and γ is
  119.99999999999999. `Cell::symmetrized` ports it bit for bit, including the
  rotation order the sum is taken in: cctbx's `expand_smx` closure, then `make_tidy`'s
  sort (`SpaceGroup::cctbx_smx_rotations`, checked against cctbx for all 564 settings;
  the order changes the result in about 20% of cases). `quicken merge` applies it to
  `best_unit_cell` and to the median cell. Packet 2's checks still pass.
- **cctbx re-averages the cell on every `customized_copy`**, and the averaging is not
  idempotent in the last bit (a = …844 → …844 → …842 over three passes). Inside
  `dataset_statistics` the per-shell arrays are two copies on, so iotbx's complete sets
  use a cell a few ulps from the merged array's. That is the helsinki-error-fit-xia2
  tie. Following it would mean counting cctbx's copies, so the comparator reports a
  completeness off by exactly one expected reflection (two in the anomalous statistics)
  and fails anything more.
- **DIALS keeps the half-dataset means in single precision** (`split_unmerged` returns
  `float` arrays); quicken keeps them in f64. The CC½ values are unaffected within the
  window.
- **The split** (merge plan, Design, "Half split"). The first design sent each crystal
  to one half. On these fixtures (at most 192 crystals) that is a different, noisier
  estimator: quicken's spread over 50 seeds was 2 to 10 times DIALS', and its means
  differed by a few per cent (Rsplit 0.987 ± 0.005 against 1.025 ± 0.003 on
  ccp-error-fit-xia2), because a reflection seen by crystals of one half only drops
  out of CC½. Checking it took a window widened by quicken's own spread and an
  exception for values inside it, which could hide a real error. The balanced split
  is DIALS' estimator, and is checked against DIALS' window alone (it is now the
  default; `merging.split=crystal` keeps the first).
- **Alternating halves is not enough.** Strict alternation in input order (the
  balanced split's first form, with only the starting half hashed) is n/2 per group,
  but always isolates the middle observation of three. In shells where most groups
  are pairs, which always split one and one, the few larger groups decide CC½, and
  the structured partition fell outside the window (ccp anomalous shell 13, 8 groups
  of three or more of 108: CC½ 0.045 against DIALS' −0.011 ± 0.007; 4 in 10,000
  random balanced partitions go as far). Hashing which way each pair splits removed
  it; the comparator reports values outside the window in such shells (fewer than 20
  groups of three or more) rather than fails them. On ccp-replicated, alternation
  failed 53 checks.
- **Pairs in input order on ccp-replicated.** The fixture is four copies of every
  crystal appended one after another (packet 1), each with the same measured value
  plus noise, so a reflection's observations repeat with a fixed period and the copies
  of one measurement always fall in different pairs. The number of a measurement's
  copies in one half is then binomial rather than hypergeometric: over DIALS' filtered
  rows, its variance (as a fraction of the copies) is 0.0488 with pairs in input
  order, 0.0373 for a random subset, and 0.0371 for the same pairs on shuffled input.
  The halves are less alike, so the weighted CC values come out lower and Rsplit
  higher (anomalous weighted CC½ 0.475 ± 0.002 over quicken's seeds 1 to 10, DIALS'
  0.494 ± 0.002). It is the input's structure, not the code: real data repeats no
  measurement, and every other fixture is inside DIALS' window. The comparator takes
  `--copies` for this fixture and reports such values.

## Packet 5: resolution estimate (2026-12-06)

`quicken merge` fits CC½ after the merging statistics, as `dials.merge` does
(`resolution_cc_half(limit=0.3)`), and computes the statistics again at the limit when
it lies more than 0.005 Å inside the data (the cut statistics, from the same
per-reflection sums). The definitions are in `merging/resolution.rs`; the fit runs
MINPACK's `lmdif` (`merging/minpack.rs`, a line-for-line port of scipy 1.18's C) on
numpy's `tanh` (`merging/numpy_tanh.rs`). With `d_min` given, that is the limit and
nothing is fitted, as in DIALS (so no cut follows: the data end at it). In a centric
group there are no anomalous cut statistics. `statistics.json` gains `resolution`: how
the limit was chosen, the fit (or its error), the limit, and the cut statistics (or
`cut_error`).

New parameter: `merging.cut_d_min` (unset; expert): the limit for the cut statistics
instead of the fit, so they can be compared with DIALS' at DIALS' own limit.

### Check

- **The fit** (`tools/parity/compare_merge_resolution.py`, through the
  `merge_resolution` example): quicken's fit fed DIALS' per-shell CC½ and pairs. The
  cases are each capture's own fit, its 50 reseeded trials (the trial's CC½ on the same
  shells, against the trial's limit or fit error), and fits DIALS' `resolution_fit`
  makes on the spot: the anomalous and cut statistics' shells, and DIALS' shells with all
  but two shells' pairs set to 3, where the fit must fail. Same outcome (a limit, none,
  or a failed fit), the limit within rtol 1e-8 (the plan's bar).
- **End to end** (`compare_merge_stats.py`): the fit's shells' d*² within rtol 1e-10;
  the limit by packet 1's rule against DIALS' reseeded limits; with `d_min` given
  (xia2's second merge), no fit; cut statistics made exactly where quicken's limit lies
  more than 0.005 Å inside the data.
- **Cut statistics** (`--cut`): where DIALS suggested a limit, a run with
  `merging.cut_d_min` at it, its cut statistics against DIALS' second statistics call by
  packet 4's rules (split-dependent values reported: DIALS' seeds do not cover the cut).

### Results

**All 18 captures pass**, and **the fit agrees exactly**: 818 cases (330 limits, 473
fits that do not reach 0.3, 15 failed fits), every limit bit-identical to DIALS'.

End to end (the command entry point; xia2's gives the same verdicts):

| Fixture | quicken | DIALS | Reseeded: limits given, mean ± sd | z |
|---|---|---|---|---:|
| ccp, helsinki, ccp-partials, ccp-centric | none | none | 0 of 50 | – |
| ccp-error-fit | 3.886 Å | none | 41 of 50, 3.670 ± 0.157 | +1.38 |
| helsinki-error-fit | 3.563 Å | 3.558 Å | 50 of 50, 3.580 ± 0.073 | −0.22 |
| ccp-small | 25.63 Å | 33.21 Å | 39 of 50, 27.42 ± 2.81 | −0.63 |
| ccp-replicated | 2.393 Å | 2.402 Å | 47 of 50, 2.366 ± 0.028 | +0.94 |

The cut statistics at DIALS' limit pass packet 4's split-independent checks on
helsinki-error-fit and ccp-replicated (rtol 1e-10, about 1,270 checks each). On
ccp-small both programs fail them alike (Findings).

### Findings

- **DIALS' limit is not the optimum's.** `curve_fit` stops at scipy's default
  tolerances (`ftol = xtol = 1.49012e-8`), and on the fixtures DIALS' limit is 1e-7 to
  1.4e-5 relative from the converged fit's. Meeting rtol 1e-8 needs MINPACK's own
  iterates, so quicken ports `lmdif` (with `fdjac2`, `qrfac`, `lmpar`, `qrsolv`,
  `enorm`) as scipy 1.18 runs it: `mode = 1`, `factor = 100`, `epsfcn` = machine
  epsilon, `maxfev = 600`, residuals `(1/σ)·(f − y)`, and a failed fit for MINPACK codes
  other than 1 to 4 (`curve_fit`'s `RuntimeError`, which DIALS logs and goes on).
- **numpy's `tanh` is not glibc's.** numpy 2.x evaluates float64 `tanh` with its own
  kernel (Intel SVML's, through Highway: 16 intervals, a degree-16 polynomial by fused
  multiply-adds), for arrays and scalars alike. It differs from glibc's `tanh` by up
  to 2 ulp in 27% of arguments, and the forward-difference Jacobian divides by a step
  of √ε·|p|, so a last-bit difference in a residual becomes a 1e-8 relative difference
  in the step: with glibc's `tanh`, 103 of 408 cases missed rtol 1e-8 (one by 9e-5, one
  with a limit where DIALS had none). The port matches numpy 2.4.6 bit for bit on
  450,000 arguments. On a target without FMA numpy falls back to libm's `tanh`, so
  DIALS' own limit depends on the platform at this level.
- **The same sensitivity end to end.** The command and xia2 entry points give
  helsinki-error-fit the same CC½ in every shell but shell limits a few ulps apart
  (the median cell and `best_unit_cell` differ in the last bit), and limits 1.4e-7
  apart (3.5631479 and 3.5631474 Å). The plan's rtol 1e-8 therefore holds for the fit
  given DIALS' inputs, not for end-to-end runs, which packet 1's rule covers.
- **cctbx's shell limits use fused multiply-adds** on linux-aarch64, as its d*²
  (packet 4): `binning::init_limits` sums `volume_low + i·volume_per_bin`, which GCC
  contracts. Rebuilt from the same d range, cctbx's 21 limits match the fused
  arithmetic exactly and the plain one in 18. `Binning::new` follows the platform.
  The remaining ulps between quicken's shells and DIALS' come from cctbx re-averaging
  the cell on each copy (packet 4), which differs between the normal and anomalous
  arrays; the end-to-end check allows rtol 1e-10 there.
- **iotbx fails a statistics call with an empty shell.** `merging_stats` raises
  `StatisticsError` when a shell's complete set is empty ("No reflections within
  specified resolution range"), and DIALS goes on without those statistics. ccp-small's
  cut statistics hit it at both limits (28 observations at 33.2 Å). quicken's
  statistics now fail the same way (before, the shell's completeness was 0), and the
  cut's error is recorded as `cut_error`.
- **The cut's limit test.** cctbx keeps `√d*² ≤ 1/d_min` (inclusive, on d*); quicken's
  resolution limits keep `d > d_min`. They differ only for a reflection within rounding
  of a fitted limit; none of the fixtures has one.
- **`interpolate_value` can return `None`** when no pair of shells strictly straddles
  the limit although it lies within the fitted values' range (a fitted value exactly at
  0.3), and DIALS then fails on `1 / sqrt(None)`. quicken gives no limit. No fixture
  reaches it.

## Packet 6: French–Wilson amplitudes (2026-12-06)

`quicken merge` estimates amplitudes after the statistics, as `dials.merge`'s
`truncate`: DIALS' French–Wilson on the anomalous merged intensities (the normal ones
with `anomalous=False`), cctbx's flat-prior `enforce_positive_amplitudes` below
`french_wilson.min_reflections`, F by merging F⁺ and F⁻, and DANO/SIGDANO. The
definitions are in `merging/french_wilson.rs`, the posterior tables (generated from
cctbx) in `merging/french_wilson_tables.rs`. `output.checkpoints` writes `fw_F_*`,
`fw_Fanom_*` and `fw_dano_*`, and `checkpoints.json`'s `truncate` (method and counts).

New parameters, with DIALS' names and defaults: `truncate` (True),
`french_wilson.min_reflections` (200), `french_wilson.fallback_to_flat_prior` (True),
and `french_wilson.implementation` (`dials`; `cctbx` fails clearly, as the plan says).
With too few reflections and no fallback, quicken fails as DIALS does.

### Check

- **End to end** (`compare_merge.py`, every capture, both block lengths): the method,
  the rejected count, HKL sets of F, F(±) and DANO identical, values and σ within
  rtol 1e-10 with a floor of 1e-12 σ; the number of bit-identical values is printed.
- **On DIALS' own input** (`compare_merge_fw.py --exact`, through the
  `merge_french_wilson` example): each capture's captured `truncate` input with DIALS'
  cell, after checking that DIALS' `truncate` rerun on it reproduces the capture to the
  bit; also its normal merged intensities (the non-anomalous path) and its first 150
  rows (the flat prior, and with `fallback_to_flat_prior=False`, where both fail).
  Every value must be bit-identical.

Both run in `merge_parity.sh`.

### Results

**All 18 captures pass.** On DIALS' own input, all 72 cases (18 captures × 4) give
3,995,202 of 3,995,202 values bit-identical, and the same outcomes and rejected counts.

End to end, the rejected counts are identical everywhere (1 of 149 on ccp-small's flat
prior to 103,876 of 193,933 on helsinki-error-fit), and 2,506,038 of 2,868,716 values
(87%) are bit-identical. The rest differ by at most 2.8e-11 relative (a DANO near zero)
and 4.1e-12 σ: they inherit the merged intensities' last-bit differences (packet 2).
French–Wilson takes 0.6 s on helsinki-error-fit's 193,933 reflections (debug build).

### Findings

- **French–Wilson is discontinuous in the cell's last bit.** Its ⟨I⟩ comes from the
  median intensity of bins of equal counts in d*³. The bin edges are interpolated in
  the sorted d*³, and many reflections share a d exactly (in P 3₁, h k l and k h l are
  not equivalent), so a one-ulp change in the cell reorders tied d*³ values across a
  bin edge. On helsinki-error-fit, quicken's median cell (a and b 1 to 3 ulps from
  DIALS', the dxtbx finding of packet 2) moved ⟨I⟩ by up to 0.14% and moved reflections
  across h = −4 both ways: 5 more amplitudes than DIALS, net. The merge now computes
  each crystal's cell as dxtbx does on the platform (`dxtbx_unit_cell_from_vectors`:
  scitbx's dot product, fused on linux-aarch64). The median cell is then bit-identical
  to DIALS' on all eight fixtures, and every count matches. `quicken scale` keeps the
  plain sums (`unit_cell_from_vectors`); its parity was not rechecked here.
- **cctbx's arithmetic is fused on linux-aarch64 here too.** `merge_equivalents_obs`
  accumulates Σwx as `fma(x₂, w₂, x₁w₁)` and `additive_sigma` is `√fma(σ⁺, σ⁺, σ⁻²)`.
  Without the fused forms, 3% of the merged F and 8 to 10% of SIGDANO miss by one ulp
  (ccp, helsinki-error-fit). The pair is merged in cctbx's order, the lexicographically
  smaller of h and −h first (a stable sort of the anomalous array, itself in index
  order); with fused arithmetic the order matters.
- **numpy is not fused.** `np.interp` evaluates `slope·(x − xp[j]) + fp[j]` as two
  rounded operations (checked against fused arithmetic on 3,000 cases: 484 differ). The
  posterior moments are numpy expressions evaluated operation by operation, and the
  flat prior is one flex operation per step, so nothing there is fused either.
- **DIALS' expected intensity has no ε and mixes centric and acentric reflections.**
  Every input reflection, rejected ones included, goes into the bins, and the median
  is divided by ln 2 for both classes. quicken follows it.
- **scipy fails on a zero-width bin** ("The smallest edge difference is numerically
  0.", when ties fill a whole bin), and so does `dials.merge`. quicken fails the same
  way; `truncate=False` gets past it. No fixture reaches it.
- **cctbx's σ dynamic range applies to F⁺/F⁻** as to the intensities (a side whose σ
  is at most 1e-6 of the other's is left out). quicken follows it here: with two
  observations it costs nothing. No fixture reaches it.

## Packet 7: reports, Wilson B and R-free flags (2026-12-06)

`quicken merge` now writes what `dials.merge` writes, except the HTML report:

- **The log** (`merging/report.rs`): the per-shell table (`Merging statistics by
  resolution bin`), the `Resolution limit suggested from CC½ fit` line where there are
  cut statistics, and table 1 (`Summary of merging statistics`), each in DIALS' layout
  down to the column widths. The old one-line-per-shell table is gone.
- **`output.json`** (`merged.json`; default none, as `dials.merge`): one key, the
  wavelength as `"%.5f"`, holding `scaling_tables`, `merging_stats`,
  `merging_stats_anom` and `table_1_stats` in `dials.merge.json`'s layout, and
  quicken's additions under `quicken`: the resolution estimate, the cut statistics, the
  Wilson B (or why there is none), the R-free settings and counts, and the version.
  Not written: the plots, xtriage, unit-cell and orientation data, which only feed the
  HTML report.
- **`output.mtz`** (default `merged.mtz`; `None` for none): every column DIALS writes,
  FreeR_flag included (layout: [formats §7](formats.md#7-mtz-merged-written-by-quicken-merge)).
- **Wilson B** (`merging/wilson.rs`): mmtbx's `ml_iso_absolute_scaling` as
  `show_wilson_scaling_analysis` calls it, ported: the 0.008 ≤ d*² ≤ 0.69 range and
  positive intensities, `n_residues` (200) × the group's order of protein (H 8, C 5,
  N 1.5, O 1.2; the wk1995 form factors), ε, the `gamma_protein` Chebyshev table,
  and the two-parameter likelihood minimised by LBFGS from (0, 50). It uses the
  anomalous array with `anomalous`, as DIALS. None in a centric group and none with no
  data in range (DIALS logs mmtbx's `AttributeError` there), as DIALS.
- **R-free flags** (`merging/rfree.rs`): cctbx's `generate_r_free_flags` in the ccp4
  format, with DIALS' settings (`fraction` 0.05, `max_free` 2000, lattice symmetry
  within 5°, `relative_to_complete_set`, `d_eps`, `d_min`/`d_max`):
  flags 0 to `flag_max = round(1/f) − 1` with `f = min(n·fraction, max_free)/n`, one
  flag per lattice-symmetry class. The classes are cctbx's: the Niggli cell, the
  lattice two-folds within `max_delta` (cctbx's table of 81, grown into a group as
  `lattice_symmetry::group` does), and a reflection's class is the largest index of its
  orbit under those, the space group's rotations and −I. cctbx draws each class's flag
  with Python's `random`, unseeded; quicken hashes the class with
  `r_free_flags.seed` (default 0), so a run is reproducible and a reflection's flag
  does not depend on the other reflections. `use_dataman_shells` with the ccp4
  format fails as in cctbx; `r_free_flags.reference` and `extend` are rejected.

New parameters, with DIALS' names and defaults: `n_residues`, `r_free_flags.*`,
`output.mtz`, `output.json`, `output.project_name`, `output.crystal_names`,
`output.dataset_names`; quicken's own: `r_free_flags.seed`.

### Check

`compare_merge_outputs.py`, every capture (in `merge_parity.sh`), against the DIALS
outputs of the entry point (the command's, or xia2's `work/`):

- **Wilson B** within rtol 1e-6 (floor 1e-5 Å²), or none where DIALS has none.
- **The log's per-shell table**: same columns and rows; every word identical except
  r_splt, cc1/2 and cc_ano (the split's, reported).
- **Table 1**: same header and rows in the same order, each row's text identical
  except the split's rows (Rsplit, CC half, the anomalous correlations, σ-weighted or
  not; reported). Where DIALS suggested a limit, the table compared is from a run at
  DIALS' limit (`merging.cut_d_min`); quicken's own limit depends on its split
  (packet 5).
- **xia2's parse**: its regular expression finds the limit on table 1's second line
  in `merged.json` and in the log, with the suggested limit first and the full limit
  fourth when there is a "Suggested" column.
- **`scaling_tables`**: same rows, headers and summary keys, every cell identical
  except the split's; and the same wavelength key.
- **R-free**: one flag per class, flags 0 to `flag_max`; `flag_max` DIALS' largest
  FreeR_flag; quicken's classes the same partition as cctbx's, computed with cctbx on
  the same reflections; DIALS' flags constant on cctbx's classes (the control); and
  the test set, overall and in 20 equal-count shells, within 4 sd of its expectation
  (whole classes are free, so the variance is p(1 − p)Σ size²), for quicken and, as a
  control, for DIALS.

Then `compare_scale_merge.py` on `merged.mtz` and `merging_stats`/`merging_stats_anom`,
informational only for FreeR_flag, IHALF/SIGIHALF/NHALF, CC½, CCano and their
significance, Rsplit, and the completeness (packet 4's complete-set ties, ruled on by
`compare_merge_stats.py`).

### Results

**All 18 captures pass.**

- **Wilson B**: within 3.0e-7 to 8.2e-7 Å² of DIALS' on every capture with one (rel
  1.3e-8 to 1.4e-7), 2.2e-6 Å² on ccp-replicated's xia2 cut, and 2.9e-7 Å² on
  ccp-replicated's B of 0.079 Å² (rel 3.7e-6, the reason for the floor). None on
  ccp-centric and ccp-small, as DIALS.
- **Tables**: the per-shell table, table 1 and `scaling_tables` are identical outside
  the split's values on every capture; xia2's expression finds both limits (3.56 and
  1.44 Å on helsinki-error-fit, 2.40 and 1.45 Å on ccp-replicated).
- **R-free**: the classes are cctbx's on all 18 (104 to 55,238 classes; lattice orders
  4 and 12), `flag_max` is DIALS' everywhere (19 or 71), and the test set is within
  4 sd overall and per shell, for quicken (worst |z| 3.80, a shell of
  helsinki-error-fit's xia2 cut) and for DIALS (worst 2.56).
- **MTZ and `merging_stats`**: every non-informational column and statistic within
  compare_scale_merge.py's tolerances, the cell, space group, labels and HKL set exact.

### Findings

- **The LBFGS stops ~3e-7 Å² from scitbx's.** The Wilson fit is the same likelihood
  and gradient, but quicken's LBFGS (`quicken_index::lbfgs`) and scitbx's stop at
  slightly different points of a flat minimum. The difference is far below table 1's
  0.001.
- **DIALS mislabels a centric group's per-shell table in `merged.json`.** It inserts
  the R_split header two from the end, so with no CC_ano column it lands before R_anom
  while the values stay in order: the column headed R_anom holds R_split and the one
  headed R_split holds the (empty) R_anom. quicken copies it; the comparator maps the
  cells by what they hold.
- **DIALS stars a σ-weighted CC wherever the bin has a critical value**, not where the
  CC exceeds it. quicken copies it.
- **ccp-small**: quicken writes `merged.json` where DIALS crashes in xtriage (packet 1).
  It has no `scaling_tables` comparison, and its MTZ is compared alone.
- **The MTZ wavelength** is the crystals' common one, or their plain mean (xia2's);
  `dials.merge` weights each crystal by its reflections. The two agree whenever the
  wavelengths do, as on every fixture.

## Packet 8: full-size acceptance (2026-12-06)

**Status**: the synthetic 400k- and 2M-crystal runs are done (this machine: 72-core
aarch64, 573 GB), and so are full Helsinki and CcP on PAL against DIALS' standalone and
xia2's merges ("Results: full Helsinki", "Results: full CcP"). The wall-time budget moves
to packet 10.

### What changed in quicken

Packet 8's first measurement (400k crystals, 605M rows) found pass 1 at 84 s whatever
the thread count, against a 2.3 s read floor, and the read floor itself getting slower
with more threads. Three fixes, each in the plan's Design:

- **Chunk reads.** `quicken_h5io::chunk::read_chunk` asked HDF5 for each chunk's size
  with `H5Dget_chunk_info_by_coord`, which in HDF5 2.2 walks the dataset's whole chunk
  index: 0.002 ms a call at 45 chunks, 0.13 ms at 4,620, under the library lock. It now
  uses `H5Dget_chunk_storage_size` (constant time). And `TableReader` no longer calls
  HDF5 per chunk at all: each column lists its chunks once (`ChunkIndex`, one
  `H5Dchunk_iter` pass) and reads them with positional reads of the file, outside the
  lock. 400k read floor, 8 / 32 / 64 threads: 49 / 140 / 140 s → 6.3 / 2.3 / 2.9 s.
- **Pass 1 without a serial combiner.** Packets 2–7 reduced each block to partial sums
  and added them in one combiner thread. A 131k-row block of Helsinki-like data holds
  about one observation per reflection, so the reduction saved nothing and the combiner
  did one add per observation: ~7M observations/s, on one thread. Now workers only
  read, filter and map each observation to its ASU index and one of 64 shards (a hash
  of the index); each shard adds its parts of the blocks strictly in input order, the
  shards in parallel (merge plan, Design, "Parallel from the start"). Observations are
  added one by one in input order, so the result no longer depends on
  `merging.block_rows` either; `merge_parity.sh` now checks that the checkpoints are
  byte-identical across block lengths as well as thread counts. The sums are grouped
  differently from packets 2–7 (sequentially rather than per block), which changed
  results by rounding only: every packet 1–7 check passes as before (`merge_parity.sh`:
  "all captures match").
- **The `.expt` parse** reads the file into memory and parses from there:
  `serde_json::from_reader` took 2.0 s for the 400k `.expt` (0.70 GB), `from_slice`
  0.8 s.

The retained second-pass input is now exactly 12 bytes per observation (per shard:
slot and sign, intensity), with no per-block maps, and replays in well under a second.

### Synthetic inputs

`crates/quicken/examples/merge_synthetic.rs` copies a fixture's crystals under new
identifiers (`<id>-c<k>`), adds N(0, σ²) to `intensity.scale.value` (a hash of seed,
copy and row), and writes one `.refl` with only the merge columns and one `.expt` (the
per-experiment crystal, profile and scaling models copied, indented as dxtbx writes;
1.76 kB per experiment against the fixture's 2.4 kB). Source: helsinki-error-fit (192
crystals, 290,531 rows, 285,299 merged observations; full Helsinki has 1,631 rows per
crystal, the fixture 1,513).

| Input | Copies | Crystals | Rows | `.refl` | `.expt` | Generated in |
|---|---:|---:|---:|---:|---:|---:|
| syn400k | 2,084 | 400,128 | 605,466,604 | 18.2 GB | 0.70 GB | 71 s |
| syn2m | 10,417 | 2,000,064 | 3,026,461,427 | 90.6 GB | 3.52 GB | 352 s |

Merged over all copies, each reflection is the fixture's mean plus noise of variance
1/Σw, so `tools/parity/compare_merge_synthetic.py` checks N = copies × the fixture's,
σ = the fixture's / √copies, and (I − the fixture's I)/σ a standard normal, for IMEAN
and I(±). Neither input is in the parity bundle: regenerate with

```bash
F=$QUICKEN_PARITY_ROOT/fixtures/helsinki-error-fit/run-1
target/release/examples/merge_synthetic $F/scaled.expt $F/scaled.refl syn400k 2084
target/release/examples/merge_synthetic $F/scaled.expt $F/scaled.refl syn2m 10417
quicken merge $F/scaled.{expt,refl} partiality_threshold=0.25 combine_partials=False \
  output.mtz=fixture/merged.mtz
PY=~/dist/conda_base/bin/python tools/parity/merge_bench.sh syn400k fixture/merged.mtz bench400k 1 8 16 32 64
PY=~/dist/conda_base/bin/python tools/parity/merge_bench.sh syn2m fixture/merged.mtz bench2m 16 32 64
```

`merge_bench.sh` measures the read floor (`examples/merge_read_floor.rs`: the merge
columns of every block, read and decoded through `TableReader` on the same threads and
blocks, nothing else) and the merge with the R factors at each thread count, then
without them and with the second pass re-reading the input at the last, and checks
`merged.json` identical across thread counts and between the two second passes. Both
inputs fit in the page cache, and the script reads them once first, so these are
warm-cache numbers: the floor is decompression, not I/O.

### Results: synthetic inputs

`merge_bench.sh` logs: `bench400k.log`, `bench2m.log`. Settings as xia2
(`partiality_threshold=0.25 combine_partials=False`), R factors on unless stated.
"Merge" is the whole command less the `.expt` parse (which the budget counts
separately); "pass 1" is the first pass alone.

| Input | Threads | Read floor | Pass 1 | Merge | Merge / floor | `.expt` parse | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| syn400k | 1 | 48.1 s | 95.2 s | 97.2 s | 2.0 | 0.82 s | 7.7 GiB |
| | 8 | 6.40 s | 13.0 s | 14.1 s | 2.2 | 0.84 s | 8.2 GiB |
| | 16 | 3.60 s | 7.64 s | 8.60 s | 2.4 | 0.80 s | 8.3 GiB |
| | 32 | 2.71 s | 4.69 s | 5.64 s | 2.1 | 0.82 s | 8.7 GiB |
| | 64 | 2.85 s | 5.17 s | 6.11 s | 2.1 | 0.80 s | 9.6 GiB |
| | 64, no R factors | | 3.89 s | 4.68 s | 1.6 | 0.80 s | 2.5 GiB |
| | 64, pass 2 re-read | | 4.36 s | 10.96 s | 3.8 | 0.79 s | 5.0 GiB |
| syn2m | 16 | 16.3 s | 34.3 s | 36.9 s | 2.3 | 4.28 s | 36.0 GiB |
| | 32 | 9.73 s | 21.4 s | 23.9 s | 2.5 | 4.12 s | 35.9 GiB |
| | 64 | 8.52 s | 18.4 s | 20.7 s | 2.4 | 4.26 s | 38.5 GiB |
| | 64, no R factors | | 16.4 s | 18.4 s | 2.2 | 4.14 s | 3.8 GiB |
| | 64, pass 2 re-read | | 16.3 s | 38.4 s | 4.5 | 4.10 s | 6.0 GiB |

The other stages are small and do not grow with the input: opening the `.refl` 0.2 s
(400k) and 1.4 s (2M: the identifier map), pass 2 from the retained buffer 0.06–1.1 s
(400k) and 0.16–0.36 s (2M), statistics 0.2 s, French–Wilson 0.03 s, Wilson B, R-free
flags and the outputs 0.4 s.

- **Correctness.** `merged.json` is byte-identical across every thread count (1 to 64
  at 400k, 16 to 64 at 2M), and between the retained and re-read second passes. The
  merged intensities against the fixture's (`compare_merge_synthetic.py`): the same
  143,552 reflections (98,463 and 95,470 per Friedel sign); N exactly copies × the
  fixture's; σ the fixture's / √copies within 1.05e-7 (the MTZ's float32); the noise
  z-scores of IMEAN, I(+) and I(−) mean within ±0.004 and sd within 1 ± 0.0033 at both
  sizes. All pass.
- **The retained buffer is 12 bytes per observation exactly**: 7,134.8 MB for 594.6M
  observations, 35,663.5 MB for 2,972M. With it the peak is that plus 1–3 GB.
- **Without the R factors the peak is 2.5 GiB at 400k and 3.8 GiB at 2M**: under the
  8 GB budget, but not flat. Unattributed so far; the 2M `.expt` (3.5 GB, held whole
  while it is parsed, before pass 1) is the likely difference.
- **The wall-time budget (1.5× the read floor) is not met** at any thread count: the
  merge is 2.0–2.5× a warm-cache floor (1.6× without the R factors at 400k). The work
  beyond the read is mapping (~30–40 ns per observation) and adding to the shards
  (~25–35 ns), both parallel; at 32 and 64 threads the merge's own reads also cost
  ~1.5× the floor's per row (filtered rows and observations are copied twice more,
  competing for memory bandwidth). The floor here is decompression from the page
  cache (2–3 GB/s of compressed `.refl` at 32 threads); from production storage it
  would be I/O and the ratio smaller. In absolute terms the merge is far inside the
  plan's estimate (3 min at 400k and 15 min at 2M on 16 threads): 9.4 s and 41 s.
- **Thread scaling** stops at 32: neither the floor nor the merge is faster on 64.
- **The `.expt` parse** is 0.8 s at 400k and 4.2 s at 2M (0.85 GB/s): a sixth of the
  merge, not more.

### Results: full Helsinki (PAL, 2026-12-07)

Job `Helsinki-fbb0cc06` (72,856 crystals, 118,840,990 rows, 116,355,822 merged
observations; the scale parity doc's packet 7). PAL UI node `pal-ui-el7` (Xeon E5-2697 v4,
AVX2, 72 logical cores, 377 GB), quicken `scaling` at ceeaf3f plus the fixes below,
release, static HDF5 2.2.0, `NPROC=20` (xia2's nproc). DIALS 3.dev.1589-gd5815ff (PAL
experimental), the version xia2's merges also ran. Inputs: DIALS' `scaled.{expt,refl}` from
the job, and quicken scale's from the scale packet 7 run. Outputs in
`scratch/nickd/merge-packet8-full/` (`helsinki-dials/`, `helsinki-quicken/`, logs and
`*.cmp`); the standalone `dials.merge` runs in
`scratch/nickd/quicken-scale-packet7-helsinki/merge-{dials,quicken}/`.

```bash
export PY=$DIALS/conda_base/bin/python NPROC=20      # DIALS=software/dials/experimental
J=proc/reduce/nproc20-experimental-v1/Helsinki-fbb0cc06/all/data_reduction
H=scratch/nickd/quicken-scale-packet7-helsinki
tools/parity/merge_full.sh $F/helsinki-dials $J/scale/scaled.{expt,refl} $H/merge-dials $J/merge/all 1.75
tools/parity/merge_full.sh $F/helsinki-quicken $H/scaled.{expt,refl} $H/merge-quicken
```

xia2 cut at 1.75 Å (table 1's "Suggested"; the full range is 57.78–1.43 Å), so its merge
directory holds the cut (`merged.mtz`, `dials.merge.json`) and the full range
(`merged_full.mtz`, `dials.merge_full.json`). `merge_full.sh` compares quicken with xia2's
settings (`output.additional_stats=True`, R-free flags generated, xia2's
`best_unit_cell` from its log) against both, and quicken with the standalone runs'
settings (`r_free_flags.generate=False`, no additional statistics) against those.

| Merge of | Program | Wall | Peak RSS | Comparison | Result |
|---|---|---:|---:|---|---|
| DIALS' scale | `dials.merge` (standalone) | 9 h 43 min | 125.6 GiB | | |
| | xia2, in process (full, then cut) | 42.0 + 26.0 min | (job: 255 GB) | | |
| | quicken | 14.9 s | 2.6 GiB | vs `dials.merge` | 108 checks pass (11 informational) |
| | quicken, xia2's settings | 13.1 s | 2.5 GiB | vs xia2 `merged_full` | 119 pass (22 informational) |
| | quicken, xia2's settings, `d_min=1.75` | 11.8 s | 2.5 GiB | vs xia2 `merged` (cut) | 119 pass (17 informational) |
| quicken's scale | `dials.merge` (standalone) | 9 h 41 min | 125.6 GiB | | |
| | quicken | 13.0 s | 2.6 GiB | vs `dials.merge` | 108 pass (11 informational) |

quicken times are warm (page cache) and include the `.expt` parse; cold runs are below.
`dials.merge` held both 24–29 GB inputs whole; xia2's merges reused tables in memory.

- **Merged intensities and amplitudes are identical.** IMEAN, SIGIMEAN, N, I(±), SIGI(±),
  N(±), F, SIGF, F(±), SIGF(±), DANO, SIGDANO: zero difference in the MTZ (float32) on all
  five comparisons, full range and cut, 263,185 reflections (147,475 at the cut). Every
  split-independent statistic passes, every shell, normal and anomalous.
- **The informational items are the expected ones.** The split's CC½, CCano, their
  significance flags, Rsplit, IHALF/NHALF (a different split from DIALS', merge plan,
  Design), FreeR_flag (an unseeded random draw in DIALS), and the overall completeness:
  quicken's overall complete set has 269,138 reflections against iotbx's 269,136
  (538,276 against 538,272 anomalous), 7.3e-4 percentage points, with every shell's
  completeness identical. This is packet 4's complete-set tie at the overall limit
  (iotbx counts in a cell re-averaged a few ulps away), here two reflections rather
  than one; not traced reflection by reflection.
- **The suggested limit agrees.** quicken suggests 1.7476 Å, which prints as 1.75, as do
  DIALS and xia2 (DIALS' unrounded limit is not in its outputs). The overall column of
  table 1 matches xia2's except the split-dependent rows. The Suggested, Low and High
  columns are the cut statistics at the unrounded limit, so they differ slightly:
  quicken's limit lies a little further out (148,087 reflections at the cut against
  xia2's 147,863; the Low shell's edge 4.74 against 4.75 Å; the High shell's Rmerge
  −24.7 against −25.8, from a near-zero mean intensity).
- **The retained and re-read second passes** give byte-identical `merged.json` on both
  inputs.
- **Wilson B** is 5.900 Å² in both table 1s.

Stage times (`Time:` lines, warm, DIALS' scale with the standalone settings): `.expt`
parse 3.2 s on its first read (175 MB; 0.4–0.6 s once cached), first pass 4.2 s (summed
over 20 threads: reading 36 s, mapping 18 s, adding 25 s), second pass 0.2 s from the
1,396 MB retained buffer (3.0 s re-reading), statistics 2.0 s, French–Wilson 0.25 s,
Wilson B and outputs 3–5 s (8.4 s in one cold run: the outputs are written to Lustre).

**Read floor and cold reads.** `examples/merge_read_floor` on the same files, 20 threads.
The merge columns are 3.49 GB compressed in DIALS' `scaled.refl` (24.2 GB) and 3.55 GB in
quicken's (29.3 GB), 6.66 GB decoded. "Cold": the first read of the file in ~16 h, 0% in
the page cache (measured with `mincore`), or after evicting it with
`posix_fadvise(DONTNEED)` (which reproduces a first read: 12.4 s against 10.6 s, so the
Lustre servers' cache does not hold it). Both files are on Lustre with stripe count 1,
each on one OST (0 and 4).

| File | Floor, cold | Floor, warm | quicken merge, cold: first pass / total | warm: first pass / total |
|---|---:|---:|---:|---:|
| DIALS' `scaled.refl` | 10.6 s (330 MB/s, 11.2M rows/s); 12.4 s evicted | 1.6 s (74M rows/s) | 16.0 s / 24.7 s | 4.2 s / 14.8 s |
| quicken's `scaled.refl` | 20.9 s (170 MB/s, 5.7M rows/s) | 1.2–1.3 s (93–96M rows/s) | 16.7 s / 33.4 s | 4.1 s / 12.8 s |

Cold, the first pass is within about 1.5× the cold floor: the merge is I/O-bound on
production storage, and the CPU work (2.6–3.3× a warm floor) hides behind the read.
Repeated cold reads of one file vary by up to 2× (the OST's load, and the Lustre servers'
cache for a file read or written minutes before: quicken's merge read its file faster
than the floor had).

**quicken scale's output layout halves the cold read rate.** DIALS (h5py) writes each
column in one contiguous run; quicken's `TableWriter` streams one input pair at a time,
so each column lies in one run per pair (74 runs on Helsinki, 144–190 on CcP), spread
across the file. Copies of the two CcP `scaled.refl` files on the same OST (OST 5),
evicted before each read, three rounds: DIALS' layout 1.3–1.9 s, quicken's 2.8–3.3 s at 20
threads, and 5.9 s against 6.3 s on one thread. The page cache afterwards holds only the
merge columns' bytes in both, so the cost is the access pattern, not extra data. The layout stays:
it gives no real-world time gain, and writing each column contiguously (spooling the
compressed chunks) makes scaling ~40 s slower.

### Results: full CcP (PAL, 2026-12-07)

Job `CcP_Fe4_Compound_1-a728feb4` (21,160 crystals, 19,920,354 rows, 19,230,402 merged
observations, 77,422 unique), DIALS' `scaled.{expt,refl}` and quicken scale's from the scale
parity doc's packet 7 (full CcP). Same machine and settings as Helsinki. xia2's merges are
DIALS 3.dev.1587. No standalone `dials.merge` was run.

```bash
J=proc/reduce/nproc20-experimental-v1/CcP_Fe4_Compound_1-a728feb4/all/data_reduction
tools/parity/merge_full.sh $F/ccp-dials $J/scale/scaled.{expt,refl} "" $J/merge/all 1.59
tools/parity/merge_full.sh $F/ccp-quicken scratch/nickd/quicken-scale-packet7-ccp/scaled.{expt,refl}
```

| Merge of | Program | Wall | Peak RSS | Comparison | Result |
|---|---|---:|---:|---|---|
| DIALS' scale | xia2, in process (full, then cut) | 9.5 + 6.4 min | (job: 57.6 GB) | | |
| | quicken | 3.5 s | 0.9 GiB | | |
| | quicken, xia2's settings | 5.2 s | 0.9 GiB | vs xia2 `merged_full` | 119 pass (20 informational) |
| | quicken, xia2's settings, `d_min=1.59` | 2.7 s | 0.9 GiB | vs xia2 `merged` (cut) | 119 pass (19 informational) |
| quicken's scale | quicken | 2.8 s | 0.9 GiB | vs quicken of DIALS' scale | 17 of 108 fail (below) |

- **Against xia2: identical.** Every intensity and amplitude column of both MTZs (77,422
  and 58,558 reflections) has zero difference; every split-independent statistic passes;
  completeness is exact (no complete-set tie on CcP). Informational: only the split's
  items and FreeR_flag.
- **The suggested limit: quicken 1.596 Å ("1.60"), xia2 1.59.** Over 20 reseeded quicken
  splits (`merging.split_seed` 0–19, `ccp-dials/seeds/`) the limit is 1.5943 ± 0.0010 Å
  (1.5922–1.5967), across the 1.595 rounding boundary: 13 of 20 give "1.59". DIALS' limit,
  in [1.585, 1.595), lies inside that spread, so the difference is the split.
- **quicken's scale against DIALS' scale (both merged by quicken): 17 of 108 checks fail at
  rtol 1e-5.** IMEAN, I(±) and their σ, and per-shell ⟨I⟩, ⟨I/σ⟩, Rmerge, Rmeas and Rpim
  differ by ~1e-5 relative (⟨I⟩ in shell 0: 6287.071 against 6286.988; IMEAN up to 0.98
  absolute on near-zero intensities); the HKL set and N are identical. Cause: the full
  cold CcP scale is fixed by rounding at ~1e-6 (scale parity doc, "Packet 7: full CcP"),
  mostly through error-model b (3.2e-5), which reweights strong observations. Merging
  quicken's nproc=8 and nproc=7 scales (a summation-order change only) fails the same 17
  checks by the same amounts (IMEAN up to 1.09; ⟨I⟩ shell 0 6287.071 against 6286.986).
  Not a merge difference.
- **Retained and re-read second passes** byte-identical on both inputs.

Read floor and cold merges (merge columns 0.585 GB compressed in DIALS' file, 0.597 GB
in quicken's, 1.12 GB decoded; 20 threads; files on OSTs 8 and 7):

| File | Floor, cold | Floor, warm | quicken merge, cold: first pass / total | warm: first pass / total |
|---|---:|---:|---:|---:|
| DIALS' `scaled.refl` (4.1 GB) | 3.3 s (179 MB/s, 6.1M rows/s) | 0.28 s (71M rows/s) | 3.7 s / 7.4 s | 0.81 s / 3.4 s |
| quicken's `scaled.refl` (4.9 GB) | 6.8 s (88 MB/s, 2.9M rows/s) | 0.29 s (69M rows/s) | 3.1 s / 7.4 s | 0.80 s / 2.7 s |

Here the fixed costs dominate the warm merge: `.expt` parse 0.15 s, statistics 0.5 s,
Wilson B and outputs 1.1–3.3 s, against a 0.8 s first pass.

### xia2's group tables at full size (2026-12-07)

xia2 merges its own minimal table, `data_reduction/merge/all/group_0_0.{expt,refl}`, not
`scaled.refl`. `quicken merge` of those tables (xia2's settings and `best_unit_cell`, full
range and at the cut) against xia2's merges: all 119 checks pass on all four (Helsinki and
CcP, full and cut). Their `merged.json` is byte-identical to the merge of `scaled.refl`
with the same settings, half split included: the group tables hold the same filtered
observations in the same order. Helsinki's group table (2.7 GB) merges in 18.9 s (full)
and 9.0 s (cut), CcP's (0.45 GB) in 7.3 s and 2.4 s. Outputs in
`<job>-dials/group-{full,cut}/`.

### Not yet done

- **The wall-time budget**: merge plan packet 10 (lower bounds first, then the
  optimisations they justify, or a revised budget). The full runs add: on production
  storage the merge is I/O-bound (cold first pass ~1.1–1.5× the cold floor), and at full
  size the fixed costs (`.expt` parse, statistics, Wilson B, outputs: 2–10 s) are as large
  as or larger than the first pass's warm CPU time.

### Fixes

`tools/parity/merge_full.sh` had not been run before. Run as written it compared a quicken
merge without R-free flags or half datasets against xia2's MTZ, which has both, so the
column-label check would fail, and it never compared xia2's full-range merge. It now runs
quicken with xia2's settings and xia2's `best_unit_cell` for the xia2 comparisons, compares
the full range with `merged_full.mtz`/`dials.merge_full.json` and the cut with
`merged.mtz`/`dials.merge.json`, keeps the standalone settings for the `dials.merge`
comparison, and prints quicken's CC½ limit and table 1 limits. The checks are unchanged.

The x86-64 expectations of `merging::cell::tests::d_star_sq_bit_for_bit` had never been
run on x86-64 and were wrong for three of the four indices (`cargo test` failed on PAL).
They are now PAL's cctbx 2026.10 x86-64 values, which `Cell::d_star_sq`'s plain sum
already gave: the code was right, the test was not.

### 9XYK rotation merge (2026-12-17)

The 0.333 vs 0.334 Rmerge difference is in the **Suggested** column.
Overall Rmerge is 0.362 in both programs. Both remove 1,568 observations
and merge 1,232,717 into 176,312. The two CC½ splits give limits displayed
as 1.92 Å but retain 1,100,343 and 1,105,352 observations respectively.
To reproduce the DIALS subset without relying on rounded limits, sort
the DIALS merged.mtz d spacings descending, repeating each by column N.
Observations 1,105,352 and 1,105,353 bracket the cut at 1.9206454 and
1.920637 Å. In a separate output directory run

    quicken merge ../scaled.expt ../scaled.refl merging.cut_d_min=1.920641

This reproduces the DIALS suggested, low, high and overall counts
(1105352, 59338, 55661, 1232717), multiplicities (7.0, 7.2, 7.1, 7.0),
Rmerge (0.334, 0.109, 2.334, 0.362) and anomalous Rmerge
(0.309, 0.105, 2.148, 0.335). No change to partial combination or
cell handling was required. Use a common cut for scaler comparisons.

# Standalone `quicken merge` implementation plan

Merge `quicken scale` (or `dials.scale`) output as `dials.merge` does: merged intensities,
merging statistics, the CC½ resolution estimate, French–Wilson amplitudes and an MTZ.
[The DIALS reduction notes](dials-reduction.md) describe what DIALS does (§3.6 and §6),
what it costs (§7) and the feasibility assessment (§8.3 item 8). This plan turns that into
work packets. It follows the [scale plan](quicken-scale-plan.md)'s conventions: one packet
per model, each with a fixture, a command and a completion check.

## Why now

On the full Helsinki job (72,856 crystals), quicken's scale takes 26 min where DIALS' took
88.7 h ([parity doc](quicken-scale-parity.md), "Packet 7"). The two merges xia2 runs after it
take 68 min in-process (42 + 26), and a standalone `dials.merge` of that output took
9.7 h and 126 GiB (packet 8). Merging is now the larger cost of the two steps quicken
replaces, and its MTZ and table 1 are what users read.

## Command and scope

```bash
quicken merge scaled.expt scaled.refl \
  output.mtz=merged.mtz output.json=merged.json
```

- **Inputs**: one or more scaled `.expt`/`.refl` pairs, read streaming, as `quicken scale`
  reads them. Also the minimal `group_*` tables xia2's `_merge` writes (`intensity`,
  `sigma`, `miller_index`, `flags`, `d`; [reduction §3.6](dials-reduction.md#36-merging-_merge)),
  so xia2 can call it per merge group. Both are front ends to one observation stream
  (Design), so other sources can be added without touching the merge.
- **Size**: the normal case is 400k crystals or more, up to millions (~1,600 observations
  per crystal on Helsinki, so 0.65 to several billion observations). The merge itself
  holds nothing per observation. The only per-observation memory is the optional 12 B
  buffer for the R factors (Design), which can be turned off or bounded.
- **Parameters**: `dials.merge`'s names. Settings that change the numbers: `d_min`,
  `d_max`, `best_unit_cell` (default: median cell), `partiality_threshold` (default 0.4;
  xia2 passes 0.25), `combine_partials` (xia2: False), `anomalous` (True),
  `merging.n_bins` (20), `merging.use_internal_variance` (False), `truncate` (True),
  `french_wilson.*`, `r_free_flags.*`, `n_residues` (200, Wilson B),
  `output.additional_stats` (xia2: True). Several
  wavelengths are merged separately (Design, below). Fail clearly on `exclude_images`,
  `assess_space_group=True`, `r_free_flags.reference` and `french_wilson.implementation=cctbx`.
  `assess_space_group` defaults to False (`dials.merge`: True), so the default run works.
  A `dials.merge` parameter that no packet has implemented yet is rejected as known but
  unsupported, not ignored. quicken's own: `merging.block_rows` (Design).
- **Outputs**: the MTZ (same columns, types and order as DIALS,
  [reduction §6](dials-reduction.md#6-merging-merge--merge_scaled_array_to_mtz_with_report_collection)
  step 7), `merged.json` with the `scaling_tables`, `merging_stats`, `merging_stats_anom`
  and `table_1_stats` in `dials.merge.json`'s layout (quicken's additions, such as the
  cut statistics, under `quicken`), and the table-1 log text xia2 parses ("High
  resolution limit", "Suggested"). No HTML report, plots or xtriage.
- **Several wavelengths** (decided 2026-12-22): experiments are grouped by
  `wavelength_tolerance` and each group is merged on its own, as
  `dials.split_experiments` by wavelength then `dials.merge` on each part (own median
  cell and statistics). The R-free flags are the exception: one largest flag and one set of
  lattice-symmetry classes, from the groups' combined reflections and the median cell of
  all crystals, so a reflection is flagged alike in every file. This is not `dials.merge` on the whole input, which
  writes one MTZ with `_WAVEn` columns and one cell. A group's
  wavelength (to 5 decimals; two groups may not share it) names `<mtz stem>_<w>.mtz`,
  `<checkpoints>/<w>/` and its key in the one `output.json`. One `crystal_names` or
  `dataset_names` entry per group is taken in first-appearance order, as `dials.merge`;
  a single name serves all. Unassigned rows are counted in the shortest wavelength's
  group. Nothing is written until every group has merged. A `group_*`
  table has no crystal identifiers, so it cannot be split.
- **Out of scope**: multi-wavelength MTZ datasets, the space-group assessment, the HTML
  report, and the xia2 back end (a follow-on, [reduction §8.4](dials-reduction.md#84-order-and-benefit) step 3).

## Parity bar

The inputs to merging are fixed (a scaled `.refl`), and nothing in DIALS' merge is fitted
by an optimiser, so most of it can match to rounding. The random half-dataset split is the
exception: quicken chooses its own (decided 2026-12-06, see Design), so the quantities
built on it agree with DIALS only statistically.

| Output | Target |
|---|---|
| Filtered observations (after `filter_reflection_table`) | identical row set (fixture sizes: keys; full size: counts per file) |
| IMEAN, SIGIMEAN, N, I(±), SIGI(±), N(±) | identical HKL sets; values rtol 1e-12 |
| Merging statistics that don't use the split, every bin and overall (completeness, multiplicity, ⟨I/σ⟩, Rmerge/Rmeas/Rpim, Ranom, σ-τ CC½) | rtol 1e-10 |
| Random-half CC½, CCano (cctbx computes it from the same random halves), Rsplit, IHALF1/2, NHALF1/2 | **statistical**: a different split from DIALS'. Within the reseeded mean ± 4 sd of DIALS' values over 50 reseeded splits, per bin and overall (the rule and its exceptions: [parity record, packet 1](quicken-merge-parity.md#statistical-tolerances-reseeded-splits)); NHALF1 + NHALF2 = N for groups with N ≥ 2. σ-τ CC½ is the exact cross-check |
| CC½ resolution fit ("Suggested") | the fit itself: rtol 1e-8 when fed DIALS' per-bin CC½ values. End to end it uses quicken's split (`cc_half_method=half_dataset` is the default), so the limit is checked against the reseeded DIALS limits by the same rule, including whether a limit is suggested at all |
| F, SIGF, F(±), SIGF(±), DANO, SIGDANO | rtol 1e-10 |
| FreeR_flag | values not compared: DIALS draws them with Python `random`, unseeded; quicken hashes each class with `r_free_flags.seed`. The classes are cctbx's lattice-symmetry classes exactly, the largest flag DIALS', and the test set overall and in 20 shells within 4 sd of its expectation |
| Wilson B | ported (mmtbx ML isotropic fit): rtol 1e-6 |

Every relative tolerance has an absolute floor (1e-12 × the value's σ, or 1e-12 for
correlations and R factors), so a mean or a correlation near zero does not fail on rounding.

**One documented difference: cctbx's σ dynamic range.** cctbx's `merge_equivalents` leaves
out of a reflection's mean every observation whose σ is at most 1e-6 of the largest σ in
the group (`sigma_dynamic_range`), though it still counts it in the multiplicity. That
needs the group's largest σ before any observation is added, so the streaming sums
cannot apply it. quicken includes those observations, keeps the smallest and largest
weight per reflection, and warns with the number of reflections affected. None of the
fixtures has one.

Comparisons use DIALS' own `scaled.{expt,refl}` as input, so the crystal-vector ULPs that
make quicken-scaled Helsinki differ in the French–Wilson columns (parity doc, packet 6)
don't apply. `tools/parity/compare_scale_merge.py` already compares two `dials.merge`
outputs. Merge parity reuses it with the tolerances above, and with the split-dependent
columns informational.

## Design

DIALS holds every observation as a cctbx miller array and re-sorts and re-merges it for
each statistics pass ([reduction §8.3](dials-reduction.md#83-components) item 8). quicken
holds **no per-observation state**: it streams the input and keeps sums per unique
reflection, as `cctbx.xfel.merge` does. Memory is set by the number of unique reflections
(~300 MB per million: 256 B of sums, 16 B of weight range and the index each), whatever
the crystal count.

- **Observation stream.** The merge core consumes batches of
  (crystal key, Miller index, intensity, σ) that have already passed the filter. Readers
  for scaled `.refl` pairs and for `group_*` tables are the first two sources. A source
  must be re-readable only if pass 2 has to re-read it (R factors wanted and the retained
  buffer over its limit, below).
- **ASU table.** Each observation maps to its ASU index and Friedel sign (`quicken-index`
  space groups, the ASU map of `scaling::groups`). The table of unique reflections is a
  hash map keyed by ASU index that grows as indices are first seen. It is split into 64
  shards by a hash of the index (Parallel, below), each grown by one thread at a time in
  input order; at the end the reflections are put in the order of their first
  observation, so slot numbers are the same on every run. Nearly every unique
  reflection appears within the first few blocks, so growth is over almost at once. d,
  centric flags, epsilon, the complete set and the bins are computed after pass 1, from
  the d range of the observations that passed the filter, as DIALS does. Sizing the
  table up front from `d_min` or the detector geometry is not needed (packet 8: the
  adds cost ~35 ns per observation). `scaling::groups`' sorted observation index is not
  used: it is per-observation and `u32`.
- **Pass 1** accumulates, per unique reflection and Friedel sign, and for each half:
  n, Σw, ΣwI, Σw², ΣI, ΣI/σ, and the sums of squared deviations about the unweighted
  and the weighted means (Welford's and West's updates, observation by observation in
  input order; a plain ΣI² cancels at multiplicities in the thousands. The pairwise
  rules combine whole states, packet 9). Normal, anomalous and half-dataset merges and σ-τ CC½
  all come from these, so everything except the R factors needs one pass. Also, per
  reflection, the smallest and largest weight (Parity bar, σ dynamic range).
- **Pass 2, optional**, accumulates Σ|I − ⟨I⟩| against the normal and the anomalous means
  from pass 1, for Rmerge, Rmeas and Rpim only. `merging.r_factors=False` (a quicken
  parameter; default True, as DIALS reports them) skips the pass and leaves those entries
  empty in the JSON and table 1. They say little at multiplicities in the thousands.
  Pass 2 does not re-read the input: pass 1 keeps what it needs (per shard, the
  reflection's slot with the Friedel sign, and the intensity: 12 B per observation,
  ~7 GB at 400k crystals and ~36 GB at 2M) in memory, and pass 2 replays each shard's
  in parallel. Machines
  with 350 GB are in regular use, so this is the default. `merging.retain_limit` (bytes)
  bounds it. Above the limit pass 2 re-reads the input, with identical results.
- **Half split** (`merging.split`). DIALS draws a random n/2 subset of each group
  (cctbx `split_unmerged`, a default-seeded Mersenne twister per call), anew for the
  overall row, each bin and the cut, which needs every group's observations held in
  sorted order. quicken streams the same estimator, balanced halves, by default
  (`balanced`): within each reflection and Friedel sign the observations pair up in
  input order, (0, 1), (2, 3), …, and each pair splits one to each half, the way round
  a hash of its first observation (index, sign, I, σ, `merging.split_seed`) picks.
  Where both signs end on an unpaired observation in the same half, the minus one
  moves to the other at the end, so each sign has n/2 within one (the anomalous
  statistics' groups) and every reflection with two or more observations has both
  halves (the normal ones'). Each shard adds its observations in input order, so it
  places each one as it comes. The split depends on input order only, not on block
  length or thread count. One
  assignment serves the overall row, every bin, the cut statistics and IHALF/NHALF.
  `crystal` instead sends each crystal to the half a hash of its identifier picks
  (hash (file ordinal, row) where the input has no identifiers, as `group_*` tables),
  so the halves share no crystal; a reflection seen by crystals of one half then drops
  out of CC½.
- **Statistics once.** Every binned statistic, and the cut statistics at the suggested
  limit, are derived from the per-reflection sums by rebinning. Nothing re-reads the
  input for the cut.
- **Parallel from the start.** The unit of work is a block of rows, not a file:
  `quicken scale` writes one `scaled.refl`, so per-file parallelism would give none on
  the main input. Blocks are fixed row ranges of `merging.block_rows` rows (default
  131,072). Where partials are combined (`combine_partials`, on by default in
  `dials.merge`, and the file has `partiality` and `partial_id`), each block is extended
  to the end of its last crystal, so it holds all of a reflection's parts. The rows of a
  crystal must then be together and in `id` order, which is checked (packet 1 confirms
  it for scaled files). Workers read
  their blocks' chunks with positional reads of the file, from each column's chunk
  index (read once, `quicken_h5io::chunk::ChunkIndex`; no HDF5 call per chunk, so no
  HDF5 lock), decompress, filter, and map each observation to its ASU index, Friedel
  sign and shard. The table's 64 shards each take their part of every block strictly
  in input order: a worker queues its block's parts with every shard, then adds the
  ready parts of each shard that is free; a worker that may not start its next block
  yet adds other blocks' parts meanwhile. So every reflection's observations are added
  one by one in input order, as a single-threaded merge adds them: the result is
  identical for any thread count and any `merging.block_rows`, and differs from DIALS'
  (which sums in its own order) by rounding, which the tolerances allow. (Packets 2 to
  7 reduced each block to partial sums and added those in a serial combiner. On data
  like Helsinki a block holds about one observation per reflection, so the reduction
  saved nothing and the combiner did one add per observation on one thread: packet 8.)
  Counters are `u64`. Workers may run at most 2 × `nproc` + 2 blocks ahead of the
  last block every shard has added, which bounds the memory beyond the table: at the
  default block length a block in flight is ~20 MB (decoded columns, filtered and
  mapped observations), so ~0.7 GB at `nproc=16` (packet 8: 2.5 GiB peak at
  `nproc=64` without the R factors). An input file is open only while its blocks are being read
  (HDF5 holds megabytes per open file, and xia2 passes one group table per input).
- **Per-crystal data.** Only the unit cells (for the median cell), space groups and
  identifiers are kept from each `.expt`, parsed before pass 1 (the filter needs d from
  the median cell); the other models are skipped while parsing. Each file is read whole
  into memory and parsed from there, several times faster than from a stream, and freed
  before pass 1 (packet 8). Fail clearly if the space groups differ.
- **Merge state as a file (partial and incremental merges).** Pass 1's per-reflection
  sums are the whole merge state (~210 MB per million unique reflections, whatever the
  crystal count), and they combine exactly as workers' partials do. So packet 2 keeps
  them as a serialisable, versioned state rather than private to one run. Two uses
  follow. **Partial merges** split one input across jobs (a plain job array, no MPI),
  each writing a state that a `combine` step adds in job order. **Incremental merges**
  add new crystals to an existing state as a serial experiment proceeds, without
  re-reading earlier data; table 1 and the MTZ can be produced from any state. What
  the state must carry and fix:
  - **The cell, space group and anomalous setting.** d needs a cell fixed before any
    observation is added: the first merge's median cell (or `best_unit_cell`) is
    stored in the state and used by every later increment. Warn when an increment's
    own median drifts from it.
  - **No d cut at accumulation.** d depends only on the index and the stored cell,
    so `d_min`/`d_max` select reflections at statistics time, not observations at
    read time. The limits test the d of the ASU index (kept if `d_min < d < d_max`, as
    DIALS' filter), which equals the observation's d except in the last bit. The state keeps everything that passed the per-observation filters
    (flags, inverse scale, partiality), which are fixed when the observation is added.
  - **The crystal identifiers seen**, so a crystal added twice is refused. The half
    split hashes the identifier, so increments need no shared split state.
  - **R factors** need the global ⟨I⟩, so a partial or incremental merge either runs
    without them (`merging.r_factors=False`), or reruns pass 2 over every input once the
    sums are final (a second job array, or a re-read for an incremental state).
  - **Rounding.** Results match a single-run merge within the parity tolerances, not
    bit for bit: the sums are grouped differently. Exact accumulation (fixed point or
    an exact-sum algorithm) would remove this if it is ever needed.

  Increments must be on a common scale. Separately scaled batches are not, so this
  needs scaling against a reference (the current merged state, or a fixed reference
  set) on the [scale plan](quicken-scale-plan.md) side. That is a scaling question,
  not a merge one, but incremental merging is only useful once it is answered.

## Budgets

Agreed 2026-12-06. Every step except reading costs little per observation: filtering,
the ASU map, the hash lookup and the adds take ~10–50 ns per observation (about half
a core-minute at 400k crystals). The per-reflection statistics, French–Wilson and the
MTZ are O(unique reflections), and the pass-2 replay is one sweep of the retained
buffer. So the limit is one streaming read of the input, plus the `.expt` parse.

- **Wall time.** At most **1.5× the read floor**, with the R factors on, plus the
  `.expt` parse. The read floor is a bare read and decompress of the same merge columns
  (Miller index, intensity, variance, inverse scale, flags, partiality, id; ~50 B per
  observation uncompressed, not the whole row), from the same files at the same `nproc`.
  Packet 8 measures it. As a rough absolute check, quicken scale's prepare step read
  ~1.5M rows per second per core on full Helsinki, which puts a 400k merge at about
  3 min and a 2M merge at about 15 min at `nproc=16`.
- **`.expt` parse.** Measured separately in packet 8. If it rivals the read, skip the
  scaling models while parsing or parallelise it (Risks).
- **Peak RSS.** Under 8 GB at any size with `merging.r_factors=False`, plus 12 B per
  observation for the retained pass-2 buffer with them (bounded by
  `merging.retain_limit`).

## Work packets

| Packet | Deliverable | Completion check |
|---|---|---|
| **1. Capture DIALS baselines** (done 2026-12-06, [parity record](quicken-merge-parity.md)) | Extend `tools/parity/scale_pal.py` (or a sibling `merge_pal.py`) to run `dials.merge` with recorded parameters on each fixture's DIALS `run-1/scaled.{expt,refl}` and dump checkpoints: the filtered rows (keys), the merged normal and anomalous arrays with redundancies, every merging-statistics bin, the CC½ fit with its input values, and the French–Wilson outputs. Capture both entry points, the `dials.merge` command and xia2's in-process `merge_scaled_array_to_mtz_with_report_collection` on `group_*` tables. Re-run the statistics with ~50 reseeded half splits and record the spread of per-bin CC½, Rsplit and the suggested limit: these are the statistical tolerances. Record the cctbx version. Agree the wall-time and RSS budgets for 400k and 2M crystals (done 2026-12-06: [Budgets](#budgets)). | Run twice: everything except the R-free flags is identical. Fixtures: the five scaling fixtures (ccp, helsinki, the two error-fit fixtures, ccp-partials), plus one with a centric space group and one small enough (<200 unique reflections) to take the flat-prior French–Wilson fallback. |
| **2. Input and merged intensities** (done 2026-12-06, [parity record](quicken-merge-parity.md#packet-2-input-and-merged-intensities-2026-12-06)) | The observation stream and its two readers. `quicken merge` takes the median cell, recomputes d, applies `filter_reflection_table(intensity_choice=scale)` (scaled, not bad, not outliers, inverse scale > 0, partiality ≥ threshold, d limits; `combine_partials` both ways), and runs pass 1 in parallel over row blocks: weighted mean, σ = (Σw)^-½, redundancy, normal and anomalous. The pass-1 sums are a self-contained state (cell, space group and settings included) that later packets read, ready for packet 9 to serialise. | Row keys identical to packet 1's filtered rows. Merged arrays and redundancies within rtol 1e-12 on every fixture. Bit-identical output for `nproc` 1, 2 and 8. RSS does not change when a fixture's input is given ten times over. |
| **3. MTZ writer** (done 2026-12-06, [parity record](quicken-merge-parity.md#packet-3-mtz-writer-2026-12-06)) | A minimal MTZ writer (header records, column types, one crystal/dataset at the mean wavelength, symmetry operators, cell; missing values as MTZ NaN), in its own module with no merge logic. Independent of packet 2, so it can run alongside. | Round trip through gemmi and iotbx: header, cell, space group, column labels and types match DIALS' `merged.mtz`. Write DIALS' own columns back out and compare value by value. |
| **4. Merging statistics** (done 2026-12-06, [parity record](quicken-merge-parity.md#packet-4-merging-statistics-2026-12-06)) | iotbx `dataset_statistics` as `ExtendedDatasetStatistics` uses it: equal-volume binning (20 bins), complete set per bin (absences, ASU, centrics), every statistic in `merging_stats` and `merging_stats_anom`, with the optional pass 2 for the R factors (`merging.r_factors`), the hashed half split for CC½ and Rsplit, and the `additional_stats` set. IHALF1/2 and NHALF1/2 into the MTZ. | Split-independent statistics within rtol 1e-10, every bin and overall. With `merging.r_factors=False` the input is read once and every other value is unchanged bit for bit. CC½, Rsplit within packet 1's reseeded spread. IHALF/NHALF consistent with IMEAN/N. Document each definition (singletons in Rmerge, which σ, CC½ significance, the split) next to the code. |
| **5. Resolution estimate** (done 2026-12-06, [parity record](quicken-merge-parity.md#packet-5-resolution-estimate-2026-12-06)) | `resolution_cc_half(limit=0.3)` (DIALS `util/resolution_analysis.py`) and the cut statistics at the suggested limit when it is > 0.005 Å inside the data, rebinned from the per-reflection sums. | Fed DIALS' per-bin CC½, the suggested d_min is within rtol 1e-8. End to end, within packet 1's spread. Cut statistics as in packet 4, and a fixture where the fit fails (DIALS logs and omits the column). |
| **6. French–Wilson and DANO** (done 2026-12-06, [parity record](quicken-merge-parity.md#packet-6-frenchwilson-amplitudes-2026-12-06)) | DIALS' `french_wilson` (`algorithms/merging/french_wilson.py`): binning, expected intensities, acentric and centric posterior moments, the < 200-reflection flat-prior fallback, and the anomalous path (F± → F by merging, DANO/SIGDANO). | F, SIGF, F±, SIGF±, DANO, SIGDANO within rtol 1e-10, the rejected-reflection count identical, on every fixture including the centric and fallback ones. |
| **7. Reports and remaining columns** (done 2026-12-06, [parity record](quicken-merge-parity.md#packet-7-reports-wilson-b-and-r-free-flags-2026-12-06)) | `merged.json`, the table-1 text in DIALS' layout, R-free flags (seeded; `fraction`, `max_free`, `n_shells`, lattice symmetry, relative to the complete set), and a decision on Wilson B: port mmtbx `wilson_scaling` (n_residues 200) or report a documented, simpler estimate. | `compare_scale_merge.py` passes on DIALS-scaled input for every fixture, with only FreeR_flag, the split-dependent columns (and Wilson B, if not ported) informational. xia2's regular expressions find both limits in the log. The free fraction and shell distribution match DIALS' to statistical tolerance. |
| **8. Full-size acceptance** (done: synthetic 2026-12-06, full Helsinki and CcP on PAL 2026-12-07. Intensities and amplitudes identical to `dials.merge`'s and xia2's on DIALS' scales; Helsinki 13–15 s and 2.6 GiB against 9.7 h and 126 GiB. The wall-time budget moved to packet 10: [parity record](quicken-merge-parity.md#packet-8-full-size-acceptance-2026-12-06)) | Merge the full Helsinki `scaled.refl` (DIALS' and quicken's) and the full CcP output, against both DIALS' standalone `dials.merge` and xia2's in-process merges. Then synthetic 400k- and 2M-crystal inputs: a fixture's crystals replicated with new identifiers and noise, generated as a stream or as files. Report wall time, peak RSS, stage times and scaling with `nproc`, with and without the R-factor pass. | Helsinki and CcP: the parity checks at full size. Synthetic: within the [budgets](#budgets), with the read floor and the `.expt` parse measured on the same files, RSS flat between 400k and 2M without the R factors and 12 B per observation above that with them, the retained and re-read pass 2 bit-identical, merged intensities consistent with the source fixture's. Recorded in the parity doc. |
| **9. Partial and incremental merges** (follow-on) | The merge state file (Design), `quicken merge` writing and reading it (`output.state=`, `input.state=`), and a `combine` step for job-array partials. Incremental adds are checked against the stored cell, space group and identifiers. | A fixture split into k parts and combined, and the same fixture added in k increments, both match the single-run merge within the parity tolerances (R factors off, or rerun as a second pass). A repeated crystal is refused. The state's size does not grow with the crystal count beyond its identifier list. |
| **10. Throughput** (follow-on) | Packet 8 measured the merge at 2.0–2.5× a page-cache read floor (budget 1.5×; [parity record, packet 8](quicken-merge-parity.md#packet-8-full-size-acceptance-2026-12-06)). Per row on one thread (400k synthetic): the floor 80 ns, the merge's extra reading 12 ns, mapping 31 ns, adding 36 ns. First measure the lower bounds, then optimise what they show to matter. **Measure**: microbenchmarks of LZ4 decode alone, bit-unshuffle of 8-byte elements, the `pread` and byte-to-typed copies, ASU mapping and the sums update, each per row; why the read floor stops scaling at ~32 threads (2.7 s at 32, 2.9 s at 64 for 400k, ~30 GB/s, far below memory bandwidth: page-cache contention on one file is the guess; compare `pread` with `mmap` and several files); and the read rate of the merge columns from production storage (PAL), which may bound the merge before the CPU does. **Candidates**: (1) a NEON/AVX2 bit-unshuffle for 8-byte elements (only 2 and 4 bytes have one; every merge column but `id` and `miller_index` is 8 bytes); (2) decode chunks straight into typed buffers; (3) fuse filtering into the shard parts, without the row and observation copies; (4) compute 1/σ² once in mapping, in a vectorisable loop, and halve the divisions in `Sums::add`; (5) split the 304-byte table entry into hot sums and cold fields, and batch or prefetch the shard lookups; (6) cheaper mapping: a cache of index → ASU index and sign, or batched symmetry operators, and the d*² range from the reflections rather than per observation (if it gives the same range); (7) the fixed costs at 400k (~1.6 s of 6.5 s on 32 threads: the `.expt` parse, opening, statistics, outputs). Items 1 and 2 speed up the floor as well, so they improve the absolute time but not the ratio. **Production storage (PAL Lustre, measured in packet 8, 20 threads)**: a cold read of the merge columns (Helsinki 3.5 GB compressed of a 24–29 GB `scaled.refl`, CcP 0.6 GB of 4–5 GB; files have stripe count 1, so one OST serves each) runs at 180–330 MB/s (6–11M rows/s) from DIALS' files and 90–170 MB/s (3–6M rows/s) from quicken scale's, whose column layout halves the rate (kept: [parity record, packet 8](quicken-merge-parity.md#packet-8-full-size-acceptance-2026-12-06)); warm, 69–96M rows/s. Cold, quicken's first pass is about 1.1–1.5× that floor, so there the merge is I/O-bound and the CPU items below change little; the budget's 1.5× holds against a cold floor, and the CPU work matters for warm (page-cache) reruns. At full size the fixed costs (`.expt` parse, statistics, Wilson B, outputs: 2–10 s) are as large as the warm first pass, so item 7 matters as much as the per-row items. Striping the inputs over several OSTs might raise the floor (not measured). Each change keeps the outputs byte-identical (`merge_parity.sh`, `merge_bench.sh`), and every SIMD kernel has its scalar reference with bit-identical tests (CLAUDE.md). | The lower bounds and the scaling limit recorded in the parity doc. Then, on syn400k and syn2m, the merge within 1.5× the floor at 8 to 32 threads, or the budget revised with the measurements that justify it. Production-storage read rates recorded, and the budget restated against them if they bound the merge. |

Packets 2 and 3 can run in parallel. Packet 4 needs 2. Packets 5 and 6 need 4 (5 reuses
its sums, 6 its binning). Packet 7 needs all of them. Packet 9 needs 7. Packet 2 already
keeps the state serialisable, so packet 9 adds only I/O, `combine` and the checks. Packet 10 needs 8's
benchmarks and is independent of 9.

## Risks

- **Reading is the cost.** With the arithmetic reduced to sums, time is decompressing and
  filtering the input: ~160 GB of `scaled.refl` at 400k crystals. Read only the merge columns
  and parallelise by row block. The input is read once: pass 2 replays the retained buffer
  unless that exceeds `merging.retain_limit`. Packet 8 measured both paths, and found the
  HDF5 chunk lookup, not decompression, limiting the read (parity record, packet 8).
- **The `.expt` at millions of crystals.** A scaled `.expt` carries a scaling model per
  crystal, so at 2M crystals it is many GB of JSON read before any reflection. Packet 8:
  parsed from memory at ~0.9 GB/s, the models skipped; under a fifth of the merge at
  400k and 2M crystals.
- **The combiner** (resolved in packet 8). It was serial and, where a block has few
  repeats of each reflection, did nearly one add per observation: ~7M observations per
  second whatever the thread count. The table is now split by a hash of the ASU index
  and the shards add in parallel (Design, Parallel).
- **iotbx definitions.** The statistics have many small conventions (bins at the edges,
  centric handling in CCano, which σ ⟨I/σ⟩ uses, which mean Rmerge uses). Port each from
  the source, not from descriptions, and pin each with a fixture value.
- **Pairs in input order.** The balanced split is DIALS' estimator only while input
  order carries no structure that lines up with the pairs. Input that repeats
  measurements in a fixed period (the synthetic ccp-replicated) splits a measurement's
  copies less evenly than a random subset, and CC½ comes out lower (parity record,
  packet 4). Real data has no repeated measurements.
- **Wilson B.** An mmtbx ML fit with a composition model. Ported in packet 7 (decided
  2026-12-06: small, a 2-parameter LBFGS fit with one Chebyshev table), so table 1's
  Wilson B row is DIALS'.

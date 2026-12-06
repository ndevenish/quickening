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
  quicken must not fail here: packet 7 decides what `merged.json` holds for it.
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
- quicken splits by crystal, not within each group (merge plan, Design), so its spread
  can exceed DIALS' at low multiplicity. A value outside the window on the small
  fixtures is examined against `cc_one_half_n_refl` before it is called a failure
  (merge plan, Risks, "Split by crystal").

### Bundle

New in the parity bundle (2026-12-06): `fixtures/{ccp-centric,ccp-small,ccp-replicated}/`
(`run-1/scaled.{expt,refl}`, `derived.json`) and `fixtures/*/merge-{1,2}/` for all eight
fixtures (~400 MB per capture; `merge-2` only for re-checking repeatability).

# How xia2.ssx_reduce reduces serial data

Research for a possible quicken back end to `xia2.ssx_reduce`, the data-reduction step
of xia2.ssx (PLAN §9, M14). This describes xia2 and DIALS, and §8 assesses what a quicken
port of each part would take.

Sources: xia2 `cli/ssx_reduce.py` and `Modules/SSX/{xia2_ssx_reduce,data_reduction_*,
yml_handling,batch_cosym}.py` at xia2 `7602eea7` (2026-11-29); DIALS
`algorithms/scaling/` (`algorithm.py`, `scaler.py`, `scaler_factory.py`,
`model/model.py`, `target_function.py`, `reflection_selection.py`,
`outlier_rejection.py`, `combine_intensities.py`, `error_model/`),
`algorithms/merging/merge.py`, `util/reference.py` at DIALS `9d87d99cd`; cctbx
`iotbx/merging_statistics.py`. Measurements in §7 come from the DIALS build in
`/Users/nickd/dials/dist`.

---

## 1. Entry points and input

`xia2.ssx_reduce directory=batch_1 directory=batch_2` (or `reflections=`/`experiments=`
pairs, or bare `.expt`/`.refl` arguments). xia2.ssx runs the same reducer in-process after
integration, on its batch directories, with `steps = scale merge`.

Input: the `integrated*.expt`/`integrated*.refl` pairs that `dials.ssx_integrate` writes
([dials-integration §1](dials-integration.md#1-what-xia2ssx-runs)), matched by sorted
filename. Reduction reads from the `.expt` only the crystals (cell, space group) and
identifiers, and from the `.refl`: `miller_index`, `id`, `flags`, `intensity.sum.*`,
`partiality`, `lp`, `qe`, `d`.

Every DIALS program is called **in-process**, through its Python classes
(`ScalingAlgorithm`, `cosym`, `merge_scaled_array_to_mtz_with_report_collection`), not
through its command line. Independent jobs run in a `ProcessPoolExecutor(nproc)`.

`get_reducer` picks one of three drivers:

| Driver | When | Scaling |
|---|---|---|
| `BaseDataReduction` | `steps=merge` | none: merges already-scaled data (§6) |
| `SimpleDataReduction` | no `reference` (the default) | one `dials.scale` job over all crystals |
| `DataReductionWithReference` | `reference=` model or data file | one job per batch, against the reference, in parallel |

## 2. Parameters that matter

The defaults xia2 uses (its `ReductionParams` dataclass has different defaults, but the PHIL
values always override them):

- `d_min`, `d_max`: `None` (no cut).
- `partiality_threshold = 0.25`: used by every stage (I/σ filter, scaling, cosym, merging).
- `clustering.threshold = None` (no `dials.cluster_unit_cell`), `absolute_angle_tolerance
  = 1.0`, `absolute_length_tolerance = 1.0`, `central_unit_cell = None`.
- `filtering.method`: neither choice is selected by default (the PHIL lists
  `deltacchalf Isigma` without `*`). So **there is no ΔCC½ and no I/σ filter** unless asked
  for. `stdcutoff = 4.0`, `mean_i_over_sigma_threshold = 0.5`.
- `remove_filtered_reflections = True`: drops reflections that are not `integrated_sum`
  or have partiality ≤ 0.25, before scaling and cosym.
- `reduction_batch_size = 1000`; `symmetry.space_group = None` (taken from the data);
  `lattice_symmetry_max_delta = 0.5`; `scaling.anomalous = False`.
- `reference = None`; `reference_model.k_sol = 0.35`, `b_sol = 46`.
- `grouping`, `dose_series_repeat`, `series_repeat`: `None`.
- `symmetry.phil`, `scaling.phil`: user PHIL files layered between xia2's extra defaults
  and xia2's own settings.

## 3. Workflow (`BaseDataReduction.run`)

### 3.1 Filter (`filter_`)

1. Load the crystals of every input `.expt`. With `filtering.method=Isigma`, also each
   crystal's mean I/σ over `integrated_sum` reflections with partiality > threshold and
   variance > 0.
2. All crystals must share one space group (by number), else stop.
3. Cell filter, the first that applies:
   - `clustering.threshold` set: `dials.cluster_unit_cell` (`do_cluster_analysis`:
     Andrews–Bernstein NCDist between cells and hierarchical clustering, cut at the
     threshold), then keep the largest cluster;
   - `central_unit_cell` set: keep crystals whose cell is within the absolute tolerances of
     it (`unit_cell.is_similar_to`);
   - otherwise (**the default**): the same test against the per-parameter **median cell**
     (each crystal's `recalculated_unit_cell` if set, else its cell).
4. Optional I/σ filter: keep crystals with mean I/σ > `mean_i_over_sigma_threshold`.
5. The median cell of the survivors is the *best cell*. It sets every `d` from here on.

### 3.2 Indexing ambiguity check (`assess_for_indexing_ambiguities`)

Reduce the best cell to the minimum (Niggli) cell, then compare orders:

- the exact lattice group (`lattice_symmetry_group`, `max_delta = 0`) above the space
  group's point group: a true (merohedral) ambiguity;
- the lattice group within `lattice_symmetry_max_delta` above the exact one: a
  pseudo-symmetric cell that can be misindexed.

Either one sends the data through cosym (§3.4). Otherwise the batches go straight to
scaling. For example, P2₁2₁2₁ with distinct edges skips cosym, but I23 (lattice m-3m) and
P1 with a pseudo-cubic cell (as albion is when indexed without a cell, §7) both go through it.

### 3.3 Batches (`split_filtered_data`)

The surviving crystals are cut, in input order, into `max(⌊n / reduction_batch_size⌋, 1)`
batches of near-equal size (so between 1000 and 2000 crystals each). A batch is a list of
file pairs, each with the identifiers to keep from that file. A file can be split across
two batches.

### 3.4 Reindexing (`_reindex`, only when §3.2 says so)

1. **`dials.cosym` on each batch in parallel** (`individual_cosym`): `space_group` fixed
   to the data's, `min_i_mean_over_sigma_mean = 0.5`, `unit_cell_clustering.threshold =
   None`, `cc_weights = sigma`, `weights = count`, `minimization.engine = scipy`,
   `partiality_threshold`, `d_min`. This writes `processed_N.{expt,refl}`.
2. With more than one batch: **scale each batch in parallel** (§4, no ΔCC½), average the
   batches' CC½-fitted resolution limits as a temporary `d_min`, then **`BatchCosym`**
   across batches. Each batch is merged and treated as one dataset, so the batches are
   reindexed consistently with each other, or against the `reference` if one is given.
3. With one batch and a `reference`: scale the batch, then `dials.reindex`-style
   `change_of_basis_op_against_reference` against the reference intensities.

### 3.5 Scaling

- **No reference** (`SimpleDataReduction._scale`): **one** `ScalingAlgorithm` over all
  batches together (`scaling_options.nproc = 8`), or `ScaleAndFilterAlgorithm` with
  `filtering.method=deltacchalf`. It writes `scaled.{expt,refl}`. This step does not
  parallelise across batches.
- **With a reference** (`DataReductionWithReference._scale`): a `ScalingAlgorithm` per
  batch, in parallel, each against the reference (`TargetScaler`), then optionally one
  ΔCC½ pass (`CCHalfFromDials`, no rescale). It writes `scaled_batchN.{expt,refl}`.

Before scaling, each batch is assembled by `combined_files_for_batch`: select the batch's
identifiers, apply `remove_filtered_reflections`, `reset_ids`, and concatenate.

The scaling itself: §4.

### 3.6 Merging (`_merge`)

1. Best cell = median of the scaled crystals' cells; space group from the last crystal.
2. Split into merge groups if `grouping`/`dose_series_repeat`/`series_repeat` gives a
   `merge_by` grouping (§5). Otherwise there is one group, `merged`.
3. For each scaled file, in a pool (`save_scaled_array_for_merge`): check that some
   reflections are `scaled`, keep only `miller_index, inverse_scale_factor,
   intensity.scale.*, flags, id, partiality, partial_id, d, qe, dqe, lp`, recompute `d` from
   the best cell, then `filter_reflection_table(intensity_choice=scale, d_min,
   partiality_threshold, combine_partials=False)`. That keeps reflections that are
   `scaled`, not `bad_for_scaling`, and not outliers, with inverse scale > 0. It writes
   a minimal table (`intensity`, `sigma`, `miller_index`, `flags`, `d`) as
   `group_G_F.{expt,refl}`.
4. Build one cctbx `miller.array` per group (best cell, the space group, non-anomalous)
   and merge each group in a pool (§6).
5. If a group's table 1 shows a "Suggested" resolution limit (the CC½ fit at 0.3 falls
   inside the data), rename its outputs `*_full.*` and merge again at that limit.

Outputs: `DataFiles/{scaled.expt, scaled.refl, merged.mtz[, merged_full.mtz]}`,
`LogFiles/` (`dials.cosym.N.{log,html}`, `dials.scale.log`, `dials.merge.{log,json,html}`),
and the table-1 summary in `xia2.ssx_reduce.log`.

## 4. Scaling as xia2 runs it (`ScalingAlgorithm`)

xia2's extra defaults, on top of `dials.scale`'s: `model = KB`,
`scaling_options.full_matrix = False`, `weighting.error_model.reset_error_model = True`,
`outlier_rejection = simple`, `outlier_zmax = 4.0`, `reflection_selection.intensity_choice
= sum`, `reflection_selection.method = intensity_ranges`, `Isigma_range = 2.0, 0.0`,
`output.additional_stats = True`. Then xia2 sets: `anomalous`,
`reflection_selection.min_partiality` and `cut_data.partiality_cutoff` to
`partiality_threshold`, `cut_data.d_min/d_max`, and `reflection_selection.best_unit_cell`.

**Preparation** (`prepare_input`, per crystal in `SingleScalerFactory`):

- unset `bad_for_scaling` and `scaled`; flag `user_excluded_in_scaling` for d (from the best
  cell) outside the cuts and for partiality < 0.25;
- `filter_bad_reflections`: keep `integrated_sum` reflections with partiality ≥ the cutoff
  and I/σ ≥ −5 (`min_isigi`); flag the rest `excluded_for_scaling`;
- the intensity used is **I = I_sum · lp / qe / partiality**, with variance
  **V = V_sum · (lp / qe / partiality)²** (`prescaling_correction`, then
  `combine_intensities` with `Imid = 1`, sum only);
- the KB model per crystal: inverse scale **g = k · exp(B / (2d²))**, two parameters,
  starting at k = 1, B = 0; a KB model on a single crystal is refused.
- Per-crystal E² normalisation is skipped (fewer than 10 000 reflections). The selection
  method is `intensity_ranges`, so there is no random subset: the reflections used to
  determine the scales are those with I/σ > 2 and partiality > `min_partiality`.

**The Ih table.** Reflections are grouped by their symmetry-equivalent index in the
asymmetric unit (non-anomalous unless `anomalous=True`), across all crystals. For each group,
Ih = Σ wgI / Σ wg², with w = 1/V (after the error model).

**The target.** Weighted least squares: Σ w (I − g·Ih)², with gradients through Ih
(`calc_dIh_by_dpi`, C++). It is minimised by scitbx `lbfgs` (`SimpleLBFGS`), which
stops when the relative RMSD change is < 1e-4 or the RMSD no longer decreases. All crystals'
k and B are refined together (2N parameters). One crystal's parameters are not fixed.

**The sequence** (`scaling_algorithm`), as in albion's log:

1. LBFGS round (albion: 21 steps).
2. Expand scales to all reflections, then **outlier rejection** (`simple`): a reflection
   whose normalised deviation from the weighted mean of the *other* members of its
   group exceeds `zmax = 4` is flagged, in one pass.
3. LBFGS round (3 steps), then expand and reject outliers again.
4. **Error model** (`basic`, combined over all crystals): σ'² = a²(σ² + (bI)²), starting
   at a = 1, b = 0.02. `individual` minimisation fits a and b in turn to the binned
   normalised deviations (10 intensity bins, min Ih 25, min I/σ, stills filtering on
   partiality). Albion: a = 0.950, b = 0.011.
5. LBFGS round (3 steps), expand, outlier rejection, error model again
   (a = 0.952, b = 0.009), and apply it to the variances.
6. `inverse_scale_factor_variance` is 0: there is no full-matrix round, so there is no
   parameter covariance.

**Output.** `intensity.scale.value = I / g`, `intensity.scale.variance = σ'² / g²`, flags
`scaled`, `outlier_in_scaling`, `excluded_for_scaling`. Each experiment gains a
`scaling_model` (`{"__id__": "KB", "scale": {...}, "decay": {...},
"configuration_parameters": {"corrections": ["decay", "scale"], "error_model_type":
"BasicErrorModel", "error_model_parameters": [a, b]}}`). Merging statistics are computed
(iotbx `dataset_statistics`), and `resolution_cc_half(limit=0.3)` gives the d_min that
§3.4 averages.

**ΔCC½ filtering** (opt-in, `ScaleAndFilterAlgorithm`, `mode = dataset`): repeat {scale;
compute each crystal's ΔCC½ (`CCHalfFromDials`); remove crystals more than `stdcutoff`
standard deviations below the mean} until nothing is removed or `max_cycles` is reached.

**Against a reference** (`TargetScaler`): the reference intensities are one extra
"dataset" that is fixed. From a data file (MTZ or mmCIF intensities) they are read
directly. From a model (PDB or mmCIF), they are computed with mmtbx `fmodel`
(`k_sol`, `b_sol` bulk solvent) at the data's wavelength and d_min. Each crystal is
scaled to the reference's Ih (no shared Ih between crystals), with outlier rejection and
the error model, then `cut_data.small_scale_cutoff` (`Auto`: 1e-5 / (⟨I_ref⟩/⟨I_data⟩)).

## 5. Grouping (dose series, series repeats, `grouping.yml`)

`dials.util.image_grouping.ParsedYAML` parses a YAML of `metadata` (per image file:
a constant, a `repeat=N` modulo, or values read from an HDF5 dataset) and `grouping`
(here only `merge_by`). `dose_series_repeat=N` or `series_repeat=a,b,c` writes such a YAML
itself (`repeat=N` on every image file). Each experiment's image index then picks its
group, and each group is filtered, written and merged separately (§3.6), as `dose_1.mtz`,
`group_0.mtz` or the given names. Scaling is unaffected: all groups are scaled together
first.

## 6. Merging (`merge` → `merge_scaled_array_to_mtz_with_report_collection`)

xia2 passes: `d_min`, `best_unit_cell`, `partiality_threshold`,
`output.additional_stats = True`, `assess_space_group = False`, `combine_partials =
False`. Other `dials.merge` defaults that apply: `anomalous = True`, `truncate = True`
(`french_wilson.implementation = dials`), `r_free_flags.generate = True`,
`merging.n_bins = 20`, `use_internal_variance = False`.

1. **Merge equivalents** (cctbx `merge_equivalents`), non-anomalous and anomalous:
   the inverse-variance weighted mean per unique index, σ = (Σ w)^-½, and the multiplicity.
2. **Merging statistics** (`merging_stats_from_scaled_array` → iotbx `dataset_statistics`,
   20 bins of equal reciprocal volume): completeness against the complete set to d_min,
   multiplicity, ⟨I/σ⟩, Rmerge/Rmeas/Rpim (both I and I±), CC½ from a **random** half-
   dataset split and the σ-τ CC½, CCano, and with `additional_stats` Rsplit (both
   kinds). The half datasets also go to the MTZ.
3. **Resolution**: `resolution_cc_half(limit=0.3)` fits CC½ against d. If that limit is
   more than 0.005 Å inside the data, the statistics are recomputed at it (the "Suggested"
   column of table 1, §3.6 step 5).
4. **French–Wilson** (DIALS' implementation): posterior ⟨F⟩, σF for acentric and centric
   reflections, with ⟨I⟩ per resolution bin as the prior, for the normal and anomalous
   arrays; F(+), F(−), DANO, SIGDANO. Below 200 reflections, a flat positive prior.
5. **Wilson B** (mmtbx `data_statistics.wilson_scaling`, `n_residues = 200`): reported
   only (albion: −1.8 Å²).
6. **R-free flags** (cctbx `generate_r_free_flags`, random, 5 %).
7. **MTZ**: `H K L FreeR_flag IMEAN SIGIMEAN N F SIGF I(+) SIGI(+) I(-) SIGI(-) N(+) N(-)
   F(+) SIGF(+) F(-) SIGF(-) DANO SIGDANO IHALF1 SIGIHALF1 IHALF2 SIGIHALF2 NHALF1 NHALF2`,
   one dataset at the mean wavelength.
8. **Reports**: `dials.merge.json` (all the statistics and plots), `dials.merge.html`
   (Plotly), and the table-1 text that xia2 searches with regular expressions for
   "High resolution limit" and "Suggested".

## 7. Cost

All with `nproc` at its default (12 cores, M3 Pro), DIALS `9d87d99cd`.

| Data | Crystals (kept) | cosym | scale | merge | Total |
|---|---|---|---|---|---|
| dtpb (`dtpb_serial_processed`, P2₁2₁2₁) | 35 (24) | — | — | — | 30 s (12 s xia2 processing) |
| albion, `dials.ssx_index` without a cell (P1, pseudo-cubic) | 246 (232) | 177 s | 4.4 s | 1.4 s | 189 s |
| albion, the same, `symmetry.space_group=I23` | 246 (232) | 2.1 s | 6.4 s | 0.7 s | 13 s |
| dtpb ×100, synthetic (below) | 3500 (2400) | — | 172 s | 14.5 s | 201 s, 4.2 GB RSS |

The albion input is `dials.ssx_integrate` at defaults on `quicken_ref/albion_ssx`'s
`indexed.{expt,refl}` (246 of 268 crystals integrate, 2 min on 12 cores).

- **cosym's cost is set by the ambiguity operators.** albion's P1 cells have lattice
  symmetry I m-3m within 0.5°, so cosym works over 24 operators per crystal (a
  5568 × 5568 correlation matrix for 232 crystals) and chooses 8 dimensions: 94 % of
  the time. Given I23, there are 2 operators and cosym takes 2.1 s. The correlation matrix
  grows as (crystals × operators)², so a full 1000–2000-crystal batch in I23 is of order
  a minute. Batches run in parallel.
- Scaling albion (P1): 15 219 reflections in the scaling subset, three LBFGS rounds of
  0.8 + 0.2 + 0.2 s, and 2.8 s in total inside `ScalingAlgorithm.run`.
- The synthetic set is dtpb's 35 crystals written 100 times with new identifiers, a
  random log-normal scale (σ = 0.3) per crystal and Gaussian noise of the integration σ
  added to each intensity (script `replicate.py`, kept with the study's scratch files;
  not in the repository). It shows how the single `dials.scale` job grows with the
  number of crystals; its merging statistics are meaningless. 320 400 reflections are in
  the scaling subset (I/σ > 2, partiality > 0.25). The LBFGS rounds take 22.9 + 7.3 +
  13.4 s, and `ScalingAlgorithm.run` takes 115 s in all, after ~57 s of loading, per-crystal
  setup and writing. The job runs in one process (12 cores, 161 s user time for the
  whole run).
- cProfile of that scaling job (`scale_on_batches`, 195 s under the profiler): **building
  Ih tables, 93 s** (2406 builds, each adding every crystal block by block through
  `pandas.concat`: 67 200 calls, 44 s of it in pandas). The **LBFGS rounds take 46 s**
  over 175 function evaluations, almost all in per-crystal Python: 1.6 M calls to the KB
  basis functions, ~10 µs each. The **error model takes 47 s**, mostly rebuilding Ih
  tables. **Per-crystal setup** (`SingleScaler` and its filters for each of 2400 crystals)
  takes 49 s. The arithmetic itself (sums over 320 400 reflections per evaluation) is a
  negligible part of this: the cost is per-crystal Python overhead, which grows linearly
  with the crystal count.

### 7.1 Production runs (all with indexing ambiguity, so on the §3.4 path)

Wall time per xia2 step, from the facility's timing reports:

| Step | Gyeongju: 33k crystals, nproc 20, 81 min | Fe³⁺ TDO: 115k, nproc 8, 200 min | Fe³⁺ Gains: 23k, nproc 40, 44 min |
|---|---|---|---|
| `dials.cosym` per batch (parallel) | 21.6 m (27 %) | 39 m (20 %) | 12.2 m (28 %) |
| `dials.scale` per batch (parallel) | 12.0 m | 26.5 m | 4.1 m |
| `cosym_reindex` (one process) | 11.6 m | 26.3 m | 7.4 m |
| `dials.scale`, all crystals | 10.5 m | 34.6 m | 5.2 m |
| `dials.merge`, full range | 14.2 m | 42.6 m | 8.3 m |
| `dials.merge` again, at the suggested limit | 8.2 m | 23.0 m | 4.7 m |
| xia2 bookkeeping between steps | ~2 m | ~6 m | ~1.5 m |

- The two merges take 28–33 % of the run, and the two scaling passes 23–30 %. Together,
  the steps `quicken scale` and `quicken merge` would replace are 51–63 % of the run.
- After those, the work left on this path is the per-batch cosym (20–28 % today) and
  `cosym_reindex` (13–17 %). That is about 33, 65 and 20 minutes respectively.
- `cosym_reindex` is also where these runs most often run out of memory (reported by
  the facility). See the profile below.

**`cosym_reindex` profile** (`BatchCosym`, §3.4 step 2): the 2400-crystal synthetic set,
written as three batch files.

| Phase | Time |
|---|---|
| Load the batch `.expt` files, serially | 2.8 s |
| Load the batch `.refl` files, serially | 1.4 s |
| Per-batch preparation: cell reduction, systematic absences, change of basis, filtering, merging each batch to one dataset | 2.0 s |
| `CosymAnalysis.run` over the 3 merged datasets | 0.2 s |
| Write every batch back, serially | 3.0 s |

- The analysis itself is 2 % of the step. One process reads and rewrites every batch's
  full scaled tables (all columns) and every crystal model.
- Memory: 1.31 GB resident after loading and 1.86 GB peak, about 0.8 MB per crystal.
  Everything is held at once, so peak memory grows with the whole dataset: roughly 25 GB
  at 33k crystals and 90 GB at 115k, on these tables. That fits it being the step that
  falls over.
- Scaled linearly to 33k crystals this would be ~2 min, against 11.6 min measured. Real
  data has more reflections per crystal than dtpb, and shared filesystems and memory
  pressure plausibly account for the rest. This is not measured.
- The cross-batch decision needs only one merged, non-anomalous array per batch. A
  streaming version would load one batch, merge it, and drop it, keeping only those
  arrays. It would then apply each operator file by file, rewriting only `miller_index`.
  Its memory would be bounded by one batch. This is a xia2/DIALS fix too, not only a
  quicken one.

**Merge profile** (`merge_scaled_array_to_mtz_with_report_collection`): the same synthetic
set, 2.35 M observations after filtering, 12.9 s in one process, 1.2 GB peak.

| Part | Time | Notes |
|---|---|---|
| `merge_scaled_array` | 6.3 s | iotbx `merging_statistics` built three times (53 bin objects); xtriage and Wilson 2.4 s |
| JSON and HTML report | 6.0 s | merging-statistics plots 5.3 s, which rebuild the statistics again |
| Writing the MTZ | negligible | |

- The arithmetic is the cctbx miller-array machinery: sort permutations (3.1 s),
  `select` (2.0 s), `map_to_asu` (2.6 s) and `merge_equivalents` (3.0 s, 245 calls).
  These are repeated for every statistics pass and every half-dataset.
- The re-merge at the suggested limit repeats all of this from the files.
- Merge runs one process per merge group (§3.6), so without grouping it does not
  parallelise.

## 8. What a quicken port needs, and how hard it is

### 8.1 How quicken would plug in

xia2.ssx_reduce calls DIALS in-process at a few well-defined points. A quicken back end
replaces the call at each point with a subprocess, as the existing `quicken-backend` branch
of xia2 does for spotfinding and indexing ([validation](validation.md), "Inside xia2.ssx"):

| xia2 call site | DIALS used | quicken replacement |
|---|---|---|
| `filter_` (`load_crystal_data_from_new_expts`, `select_crystals_close_to`, `run_uc_cluster`, `mean_I_over_sigma`) | dxtbx, cctbx `uctbx`, `dials.cluster_unit_cell` | `quicken reduce`'s filter stage, or leave in Python |
| `assess_for_indexing_ambiguities` | cctbx `lattice_symmetry_group` | leave in Python (cheap), or quicken's Le Page code |
| `parallel_cosym`, `cosym_reindex` (`BatchCosym`), `scale_reindex_single` | `dials.cosym`, `dials.reindex` | **deferred** (§8.3, item 9) |
| `scale_on_batches`, `scale_parallel_batches` | `ScalingAlgorithm`, `ScaleAndFilterAlgorithm`, `resolution_cc_half` | `quicken scale` |
| `scale_against_reference` | `ScalingAlgorithm` (`TargetScaler`), `CCHalfFromDials`, `util.reference` | `quicken scale reference=` |
| `apply_scaled_array_to_all_files`, `yml_to_merged_filesdict` | `filter_reflection_table`, `image_grouping` | `quicken merge` input stage |
| `merge` (with the resolution re-merge) | `dials.merge` internals, cctbx/mmtbx | `quicken merge` |

What xia2 reads back: from scaling, the files and the CC½ resolution estimate (now taken
from `scaler.merging_statistics_result`); from merging, the MTZ, the logs, and the table-1
text. A `quicken scale` must therefore also write its CC½ d_min (in a JSON summary), and
`quicken merge` must write table 1 in DIALS' layout or the numbers in JSON, so xia2 can stop
parsing text. The alternative is to replace the whole of `xia2.ssx_reduce` with one
`quicken reduce`. That is simpler to run, but it duplicates xia2's orchestration (batches,
grouping, file layout), and cosym would still need DIALS. Two commands, `quicken scale`
and `quicken merge`, mirroring `dials.scale` and `dials.merge`, fit the existing backend
pattern and leave cosym, grouping and file management in xia2.

quicken already has: `.expt`/`.refl` reading and writing for stills; space groups in
every setting, from Hall symbols, with absences (`quicken-index`); unit cells and d; Le Page
lattice symmetry (`highest_lattice_symmetry`); an L-BFGS minimiser (`quicken-index`
`lbfgs.rs`); and the integrated `.refl` columns that reduction reads (`quicken integrate`).

### 8.2 The parity bar

Bit-identical output is not reachable, nor needed. LBFGS convergence depends on
floating-point order, and two of DIALS' outputs are random by design (the CC½ half split
and the R-free flags). The useful comparisons, on albion (with its cell) and dtpb:

- crystals kept by the filter, and the reflections selected, rejected as outliers and
  scaled: identical sets;
- per-crystal k and B, and the error-model a and b: agreement to optimiser tolerance
  (~1e-4 relative);
- `intensity.scale.value`/`variance`: agreement to ~1e-4 relative;
- merged IMEAN/SIGIMEAN, N, F/SIGF, I±, DANO: agreement to ~1e-4 relative for the same
  reflections;
- table 1: identical completeness, multiplicity, R-factors to the printed precision; CC½
  within the half-split noise, with σ-τ CC½ (which is deterministic) compared tightly.

### 8.3 Components

Each item: what it does, its size in DIALS, and an assessment.

1. **Cell filter (median cell and tolerances)** — §3.1 step 3, default path. Trivial:
   medians and an `is_similar_to` on cell parameters. **Easy.**

2. **Mean I/σ filter** — §3.1 step 4, opt-in. Trivial. **Easy.**

3. **`dials.cluster_unit_cell`** — opt-in (`clustering.threshold`). cctbx
   `xfel.clustering`: the Andrews–Bernstein NCDist (G6 space, boundary-aware, ~1000 lines of
   C++ in `cctbx/uctbx/determine_unit_cell/NCDist.h`) between all pairs of cells, then
   hierarchical clustering. The distance matrix is O(N²): for 10⁴ crystals that is
   5·10⁷ NCDist calls, minutes in DIALS. NCDist is fiddly but self-contained, and the
   pairs are embarrassingly parallel. **Moderate**, for an option that is off by default.

4. **Ambiguity assessment** — §3.2. Needs the Niggli reduction and cctbx's
   `lattice_symmetry_group` order at δ = 0 and δ = 0.5. quicken's Le Page search does the
   second; the order of the group at δ = 0 is the same search with a zero tolerance (a
   small numerical ε). It only matters once cosym is ported. Until then xia2 can keep doing
   it. **Easy.**

5. **Batch splitting and file assembly** — §3.3 and `combined_files_for_batch`:
   bookkeeping, already in xia2. Needed only for a whole-pipeline `quicken reduce`.
   **Easy.**

6. **`quicken scale`: KB scaling of stills** — §4. This is the core. It needs:
   - the reflection preparation (flags, the lp/qe/partiality correction, cuts): small;
   - the **reciprocal-space asymmetric unit**, to map every index to its group: a lookup
     per Laue class (11, plus the anomalous variants), as cctbx `sgtbx.reciprocal_space_asu`
     and gemmi `ReciprocalAsu` do. quicken's space-group table comes from gemmi, so
     gemmi's ASU definitions can be tested against it in the same way. Small to moderate;
     it is also needed by merging;
   - the Ih table as a sort by (group, crystal), with group sums: small. With 10⁴
     crystals × 100–1000 reflections, it is 10⁶–10⁷ rows, which is fine in memory;
   - the target and its gradient for k and B, including the dIh/dp term: closed form,
     small;
   - L-BFGS: quicken has one. To match DIALS' iterations, it should follow scitbx's
     line search and DIALS' stopping rules (RMSD change < 1e-4, or not decreasing), so
     a port of scitbx `lbfgs` may be worth it. Small to moderate;
   - outlier rejection (`simple` normalised deviations, with the outlier-weight limit):
     small;
   - the basic error model with `individual` minimisation (binning, a and b fitted in
     turn, the stills filters): moderate. It is ~700 lines of DIALS, and the variances
     and therefore the merged σ depend on it, so it must be ported exactly;
   - the cycle of §4 and the outputs (`scaled.expt` with the KB `scaling_model` JSON,
     `scaled.refl` columns and flags): small;
   - merging statistics, for the CC½ resolution estimate: shared with item 8.

   About 2–3k lines of Rust. DIALS' scaling package is ~15k lines, but most of it is
   rotation-data models (physical, array), full-matrix refinement, free sets, plots and
   generality that the stills path doesn't use (rotation data: [quicken-scale-rotation-plan.md](quicken-scale-rotation-plan.md)). **Moderate.** Speed: DIALS' cost is
   per-crystal Python overhead (Ih-table rebuilds through pandas, per-crystal basis
   functions; §7), not arithmetic. One evaluation is a few sums over ~10⁵–10⁶
   reflections, so a Rust port with one flat Ih table should take the 2400-crystal job
   from ~170 s to a few seconds (well over 20×). It parallelises over groups, and its
   memory falls from 4.2 GB to the size of the columns it uses. That matters because xia2
   runs this as **one** job over all crystals (§3.5).

7. **ΔCC½ filtering** — opt-in. Per crystal, CC½ (σ-τ, from the merged groups) with that
   crystal removed. Removal can be done incrementally from group sums, so it is O(N) per
   cycle, not O(N²). Then the cut, and rescaling in a loop. **Easy to moderate**, once 6
   and 8 exist.

8. **`quicken merge`** — §6 (work packets: [merge plan](quicken-merge-plan.md)). It needs:
   - the merge-input stage (§3.6 step 3: trim, d from the best cell, filter): small;
   - merging equivalents, normal and anomalous: small, given the ASU of item 6;
   - iotbx merging statistics: equal-volume binning, the complete set per bin
     (index generation within d limits, absences, ASU, centric flags), and each
     statistic's definition. This needs care: iotbx has many conventions (how Rmerge
     treats singletons, the CC½ half split, σ-τ CC½, I/σ per bin). Moderate;
   - the resolution fit (`resolution_cc_half`: a tanh-type fit of CC½ against 1/d²,
     DIALS `util/resolution_analysis.py`): small;
   - French–Wilson (DIALS' version, ~250 lines of Python with tabulated integrals):
     small to moderate;
   - Wilson B: an mmtbx ML fit with a 200-residue composition model. It is only
     reported (log, JSON). A simpler Wilson-plot fit would differ in value. Matching
     mmtbx exactly is **hard**: either port its fit or report a different, documented
     estimate;
   - R-free flags: random with a fraction of 5 %. Matching cctbx's sequence would need its
     RNG; the flags are new either way, so a deterministic, seeded generator with the
     same fraction (and lattice-symmetry option) is enough. Small;
   - an **MTZ writer**: header records, the column types above, one dataset and the
     symmetry operations. No maintained Rust crate does this; gemmi's C++ writer is the
     reference to test against. Small to moderate;
   - `dials.merge.json`, and the table-1 text xia2 parses; the HTML report is optional
     (it could render from the JSON later).

   **Moderate.** At a few hundred crystals merging is cheap (1.4 s for albion). At
   production scale it is the largest DIALS step: the two merges take 22–66 min, 28–33 %
   of the run (§7.1). The time goes to recomputing statistics through cctbx several
   times over, and to the report.

   A port would work differently: stream the observations into sums per unique
   reflection, holding none of them, and derive every statistic (the cut at the
   suggested limit included) from those sums. It chooses its own half split, so the
   random-half CC½ agrees with DIALS statistically, not numerically. The design is in
   the [merge plan](quicken-merge-plan.md#design).

9. **cosym** (deferred) — `dials.cosym` per batch, `BatchCosym` across batches, and
   reindexing against a reference. It needs pairwise correlations between all crystals ×
   ambiguity operators, a low-dimensional embedding by minimisation (scipy L-BFGS), the
   choice of dimensions, and clustering into consistent settings; also Laue-group scoring
   for its symmetry determination, which xia2 skips by fixing the space group. It is the
   largest single piece, with randomness (seeds, initial positions), so it has no exact
   parity target. Its cost depends on the operators. With the true space group and one
   twinning operator it is small (albion in I23: 2.1 s, §7). With a pseudo-symmetric
   cell in P1 it dominates (albion: 177 s, 94 %). Most samples have no ambiguity and skip
   it (§3.2), so deferring it costs nothing for them. With ambiguity, xia2 can keep
   calling DIALS cosym, and quicken's scale and merge then work on its `processed_N` files
   unchanged.

   This item has two parts, with very different costs (§7.1):
   - **Per-batch `dials.cosym`:** the algorithm above, 20–28 % of the production runs.
     It is the deferred part.
   - **`cosym_reindex`:** the cross-batch step, 13–17 % of those runs and their usual
     memory failure. It is not algorithmic work: CosymAnalysis on one merged array per
     batch is 2 % of it. The rest is loading, rewriting and per-crystal Python.

   The second part can be fixed without porting cosym, by streaming it as described in
   §7.1. It could be done in xia2, or by `quicken merge` producing the merged batch
   arrays and a small `quicken reindex` applying the operators file by file, with
   DIALS' CosymAnalysis still choosing them. **Easy to moderate**, and worth doing early
   for the samples with ambiguity.

10. **Scaling against a reference** — `reference=`. Targeted scaling itself is a small
    change to item 6: Ih fixed from the reference, each crystal independent, so each one
    is a 2-parameter fit. The reference intensities are not small:
    - from a **data file**: MTZ (needs an MTZ reader, the mirror of item 8's writer) or
      mmCIF intensities: **moderate**;
    - from a **model**: atomic structure factors with mmtbx `fmodel`: form factors,
      ADPs, a solvent mask and the flat bulk-solvent model (k_sol, b_sol). gemmi has all
      of these in C++. A Rust port, or an FFI binding, is a project in its own right:
      **hard**. An alternative is to have xia2 (or a one-off `phenix.fmodel`/gemmi step)
      write the model's intensities to an MTZ and pass that as a data reference.

11. **Grouping** — §5. YAML parsing, per-image metadata (constants, `repeat=` modulo,
    values from HDF5 datasets read with `quicken-h5io`), and mapping each experiment to
    its image index. Bookkeeping, needed only if quicken does the grouping. In the
    two-command design xia2 keeps it and calls `quicken merge` once per group. **Easy to
    moderate.**

12. **`steps=merge`** — merging already-scaled files: item 8's input stage, accepting
    the minimal `group_*` tables (§3.6 step 3) too. **Easy.**

13. **Reports** — `dials.scale.html`, `dials.merge.html`, `dials.cosym.html`. Not needed
    for the data. The JSON is enough for xia2's summary. **Optional.**

### 8.4 Order and benefit

1. `quicken merge` (item 8, with the ASU and the MTZ writer), validated on DIALS' own
   `scaled.refl`. This is self-contained and gives the comparison harness for everything
   after it.
2. `quicken scale` (item 6), validated on albion (with its cell: I23, which goes through
   DIALS cosym first) and dtpb (no cosym), and by merging both scalings with
   `quicken merge`.
3. The xia2 back end (`reduction.backend=quicken`): both call sites, plus the d_min
   summary. Both call sites done 2026-12-07, as `scaling.backend` and `merging.backend`
   ([validation](validation.md), "Reduction backends"). The CC½ d_min summary
   from scaling is not done; scaling against a model reference is (scale plan packet
   8c, 2026-12-09), and xia2's targeted workflow uses it.
4. A streaming `cosym_reindex` (item 9, second part): xia2-side or as a quicken step. It
   addresses the memory failures, which matter more than its time.
5. Then by demand: ΔCC½ (7), the reference path from a data file (10), clustering (3),
   grouping (11), per-batch cosym (9), and the reference from a model (10).

On the production runs (§7.1), items 1–3 replace 51–63 % of the wall time. Item 4
removes a further 13–17 % and the usual out-of-memory failure. Per-batch cosym is then
most of what remains.

The benefit grows with the number of crystals. At a few hundred crystals, reduction
with the space group given takes seconds (albion in I23: 13 s), and a port saves little.
At thousands, the single all-crystal `dials.scale` job dominates. At 2400 crystals it is
172 s of 201 s, mostly in one process, with 4.2 GB resident. At tens of thousands the two
merges cost as much as the scaling (§7.1). It grows with the number of
reflections, so it is the serial bottleneck of xia2.ssx once spotfinding, indexing and
integration run in quicken. A pseudo-symmetric cell indexed in too low a symmetry (P1
here) makes cosym dominate instead. The fix for that is giving xia2.ssx the space group,
not a faster reduction.

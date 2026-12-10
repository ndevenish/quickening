# DIALS parity record for `quicken scale`

This file records the contract quicken scale is checked against (inputs, DIALS settings,
checkpoints, tolerances), how to rerun the checks, and the current results for each packet
of the [plan](quicken-scale-plan.md). The implementation of each part is described in its
module docs (`crates/quicken/src/scaling/`, `crates/quicken/src/reference/`).

The reference is DIALS **3.dev.1587-g9d87d99cd** (Python 3.14.10) and xia2 **`ca4dce5d`**,
the PAL experimental installation at `software/dials/experimental`. The packet 8 captures
come from the development machine's DIALS conda build (aarch64, `/home/nickd/dist`), and
some later fixture references from a local DIALS build. Where that matters it is noted.

## Inputs

### PAL jobs

Paths are relative to `/pal/data/dls/ue_261126_SFX`. Each job directory under
`proc/reduce/nproc20-experimental-v1` has `job.sh` (the command: only the integrated inputs
and `nproc=20`), `all/xia2.ssx_reduce.log` (the expanded inputs and filtering) and
`all/data_reduction/scale/dials.scale.log` (the final scale's PHIL diff and dataset count).

| Job | Integrated inputs | Input to the final scale |
| --- | --- | --- |
| **Helsinki**, `Helsinki-ff06e06e` (fixtures) and `Helsinki-fbb0cc06` (full size, [packet 7](#packet-7-full-helsinki)) | Runs 776–787, 121 file pairs, 79,537 crystals. Median-cell filtering keeps 72,856; P 31 with an indexing ambiguity. | The 72 pairs `all/data_reduction/reindex/processed_{0..71}.{expt,refl}` in numeric order: the final BatchCosym outputs, which carry the KB models, inverse scales and scaling columns from the per-batch scales (warm). |
| **CcP Fe⁴⁺ Compound 1**, `CcP_Fe4_Compound_1-a728feb4` | Runs 670–674, 696–700, 719–723, 743–747, 754–758, 788–792; 287 file pairs, 28,493 crystals. Median-cell filtering keeps 21,160; P 2₁2₁2₁, no ambiguity. | 305 ordered slices rebuilt with xia2's `filter_` then `split_integrated_data` (a file can give several). Each keeps its listed identifiers and has xia2's integrated-sum and partiality > 0.25 prefilter applied (cold). |

For Helsinki, `BaseDataReduction._reindex` runs cosym per batch, scales each batch, and
calls `cosym_reindex` at the mean of the per-batch CC½ limits, restoring the user resolution
before the final scale. With `overwrite_existing_models=False` DIALS keeps the fitted KB
parameters and resets the error model. Both jobs take the joint `MultiScaler` path.

The CcP jobs `811dd884`, `fe99dfe4`, `634fde60`, `6f79ad46` and `eb5c5751` scale against
`reference=…/proc/pdb/CcP.pdb` (the targeted workflow, packet 8).

### Effective settings

The DIALS path is `xia2.Modules.SSX.data_reduction_programs.scale_on_batches` →
`_extract_scaling_params(final_scale=True)` → `ScalingAlgorithm(params, experiments,
tables)`, which the capture script calls directly. These are quicken scale's defaults;
`validate()` refuses other values of the ones it doesn't implement.

- `model=KB`, `anomalous=False`, `overwrite_existing_models=False`; no free set, no ΔCC½
  filter. Cold KB models start at k=1, B=0.
- `reflection_selection`: `intensity_choice=sum`, `method=intensity_ranges`,
  `Isigma_range=2,0` (0 disables the upper bound), `min_partiality=0.25`,
  `E2_range=0.8,5`. At ≤10,000 suitable rows per crystal DIALS sets E² to 1 and skips the
  range check.
- `cut_data`: `partiality_cutoff=0.25`, `min_isigi=-5`, no `d_min`/`d_max`;
  `small_scale_cutoff=Auto` resolves to 0.001 for joint scaling. Without a resolution cut
  `prepare_input` keeps the input `d` column.
- `scaling_options.nproc=8` is DIALS' Ih-table block count (xia2's own `nproc=20` is not
  passed down). The fixtures use 8 blocks, with BLAS and OpenMP at one thread.
- `full_matrix=False`, `outlier_rejection=simple`, `outlier_zmax=4`, `emax=10`; concurrent
  `SimpleLBFGS`, `rmsd_tolerance=0.0001`, no iteration cap.
- `weighting_scheme=invvar`; basic error model with reset, `individual` minimisation,
  10 bins, min Ih 25, stills min I/σ 2, min multiplicity 4.

### Fixtures

Each fixture is two input pairs from one job, with the same identifiers in both
implementations, so it keeps the job's indexing and warm or cold state:

| Fixture | From | Crystals | Rows | Error-model fits |
| --- | --- | ---: | ---: | --- |
| `ccp` | first two CcP slices, 32 crystals each | 64 | 46,912 | both fail (81 < 250 eligible) |
| `helsinki` | first two reindexed pairs | 64 | 94,860 | both fail (42 < 250) |
| `ccp-error-fit` | as `ccp`, 96 per slice | 192 | 142,686 | both succeed |
| `helsinki-error-fit` | as `helsinki`, 96 per pair | 192 | 290,531 | both succeed |
| `ccp-partials` | synthetic, from `ccp` ([below](#combined-partials)) | 64 | | |

The fixtures and captures form a relocatable bundle, `$QUICKEN_PARITY_ROOT/fixtures/<case>/`
and `captures/cap5b-*`. A fixture holds `input-{0,1}.{expt,refl}` (with `parity_pair` and
`parity_source_row` columns), `subset.json` (sources, identifiers, row counts), DIALS'
`run-1/` (checkpoints, `scaled.{expt,refl}`, `merged.mtz`, `merge.json`, `scale.log`), and
the pass captures `cap5a/` and `capfits/`. Packet 8 captures are under `reference/`.

Recapturing needs the PAL inputs and DIALS build. From the repo root:

```bash
pal=/pal/data/dls/ue_261126_SFX
jobs=$pal/proc/reduce/nproc20-experimental-v1
bin=$pal/software/dials/experimental/dialsbin
out=$pal/scratch/nickd/quicken-scale-parity-replay
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$bin/cctbx.python tools/parity/scale_pal.py prepare $jobs/Helsinki-ff06e06e $out/helsinki --reindexed 72
$bin/cctbx.python tools/parity/scale_pal.py prepare $jobs/CcP_Fe4_Compound_1-a728feb4 $out/ccp
# error-fit fixtures: the same with --crystals-per-pair 96 and their own output directory
for d in ccp helsinki; do
  $bin/cctbx.python tools/parity/scale_pal.py run $out/$d $out/$d/run-1
  (cd $out/$d/run-1 && $bin/dials.merge scaled.expt scaled.refl \
    partiality_threshold=0.25 combine_partials=False r_free_flags.generate=False \
    output.mtz=merged.mtz output.html=None output.json=merge.json)
done
```

`scale_pal.py capture5a`, `capture5b` and `capturefits` record the outlier rounds, the
error-model fits and the refinement passes; `scale_pal.py materialise <prepare-dir> <out>`
writes every slice of a full job as xia2's `scale_on_batches` loads it, as
`input-N.{expt,refl}`. `scaling-inputs.json` and `integrated.json` in a prepare directory
record the full job's ordered sources and retained identifiers.

## Checkpoints and tolerances

A row is identified by experiment identifier, input pair and zero-based source row
(`parity_pair`, `parity_source_row`), a group by its ASU Miller index. Dataset numbers, Ih
block numbers and group offsets are local to a run. A combined partial is identified by its
representative row.

| Packet | DIALS capture point | Compared |
| --- | --- | --- |
| 2, preparation | `SingleScalerFactory.create` after `filter_bad_reflections`, `sum_partial_reflections`, `choose_initial_scaling_intensities`, `quasi_normalisation` (`prepared.npz`) | identifiers, row keys, HKL, flags, suitability, fit selection, corrected I and variance, d, E², input inverse scale, starting k/B |
| 3, groups | `_create_global_Ih_table`, `_create_Ih_table` before the first fit (`groups-{global,fit}.npy`) | membership `(pair, source_row, h, k, l)` as multisets; each group's multiplicity and members |
| 4a, objective | `compute_functional_gradients_and_curvatures` at the starting vector and a fixed perturbation | per-row g, w, Ih, residual, w·r²; per-group ΣwgI, Σwg²; f, gradient, ‖g‖ |
| 4b, refinement | the refinery journal of each `perform_scaling` (`capfits/`) | steps, stop reason, per-step objective, rmsd and parameters; fitted predictions |
| 5a, outliers | each cold-start pass and `expand_and_do_outlier_rejection` (`cap5a/`) | norm-dev, E², union, subset, active and emptied-group masks |
| 5b, error model | each `perform_error_optimisation`, and the output adjustment (`cap5b-*`) | status, a/b, filtered rows and group ids, bins, sorted deviations, adjusted variances |
| 6, outputs | `ScalingAlgorithm.run`/`finish`, then `dials.merge` | row keys, flags, every column; MTZ columns by HKL; merging statistics overall and per shell |

The perturbed vector for 4a: at dataset position `j`, `s = (j % 5) − 2`,
`k' = k·(1 + 0.01s)`, `B' = B + 0.2s`, with fit membership and weights frozen.

Identities, counts, masks and flags must match exactly. Floating-point values use
`|a − e| ≤ atol + rtol·|e|`:

| Quantity | rtol | atol |
| --- | ---: | ---: |
| prepared columns; per-pass weights | 1e-12 | 1e-12 |
| objective, gradient and group sums at a fixed vector | 1e-9 | 1e-8 |
| fitted k/B and predictions, error-model a/b, adjusted variances, scaled columns | 1e-5 | 1e-7 |
| MTZ intensities and σ | 1e-5 | 1e-5 |
| merging statistics (in reported units) | | 1e-4 |

The 1e-5 fitted-value budget holds on every fixture and on full warm Helsinki. A full cold
scale (CcP) is fixed by rounding only to ~1e-6, and quicken differs from itself by as much
when only the summation order changes ([packet 7](#packet-7-full-ccp)).

Resource targets on a PAL 20-CPU worker, from input load through writing:
**Helsinki ≤ 45 min / 64 GiB**, **CcP ≤ 15 min / 24 GiB**. Both are met.

## Running the checks

```bash
export QUICKEN_PARITY_ROOT=<bundle> DIALS_PYTHON=<dialsbin>/cctbx.python
tools/parity/verify_all.sh            # BUILD=env to use plain cargo instead of pixi
```

It builds the checkpoint examples (`crates/quicken/examples/scale_*.rs`), runs each against
its comparator on every fixture, then `quicken scale` end to end, `dials.merge` on its
output, every packet 8 reference capture, and the merge parity checks. It ends with
`ALL COMPARATORS RAN`. A full run takes over 10 minutes.

| Step | Example | Comparator | DIALS data |
| --- | --- | --- | --- |
| 2 | `scale_prepared` | `compare_scale_prepared.py` | `run-1/prepared.npz` |
| 3 | `scale_groups` | `compare_scale_groups.py` | `run-1/groups-*.npy` |
| 4a | `scale_objective` (`--drop-mask` from `cold_mask.py`) | `compare_scale_objective.py` | `run-1/` |
| 4b | `scale_refine` | `compare_scale_refine.py` | `run-1/` |
| 5a | `scale_outlier` | `compare_scale_outlier.py` | `cap5a/` |
| 5b | `scale_error` | `compare_scale_error_model.py` | `captures/cap5b-*` |
| end to end | `quicken scale output.checkpoints=` | `compare_scale_pipeline.py` | `cap5a/`, `capfits/`, `run-1/` |
| 6 | `dials.merge` | `compare_scale_merge.py` | `run-1/merged.mtz`, `merge.json` |
| 8 | `quicken scale scaling_options.reference=` | `compare_scale_full.py`, `compare_scale_reference.py` | `reference/<run>-1/` |
| full size | `quicken scale` | `compare_scale_full.py` | DIALS' `scaled.{expt,refl}` |

## Results

### Packet 2: preparation

All four fixtures match: identifiers, rows, k/B, HKLs, flags, suitability and fit
membership exactly, and corrected intensity, variance, d and inverse scale bit for bit on
every row (row counts in the fixture table).

On cold input the DIALS constructor runs a group outlier pass before the first fit, so
`prepared.npz` and `groups-fit.npy` already lack those rows. The packet 2–4 comparators
drop the captured `initial_outlier` rows (`cold_mask.py`) from quicken's fit candidates;
packet 5a reproduces the pass itself.

### Packet 3: symmetry groups

`quicken_index::scale_asu` is checked against DIALS' `map_to_asu` for all 564 settings on
a (−3..3)³ grid by its unit test (oracle `crates/index/tests/data/scale_asu_oracle.raw`,
from `tools/parity/gen_scale_asu.py`). Grouping matches exactly on all four fixtures:

| Fixture | Global rows | Global groups | Fit rows | Fit groups | Cold outliers dropped |
| --- | ---: | ---: | ---: | ---: | ---: |
| CcP | 46,197 | 30,322 | 16,758 | 12,626 | 2 |
| Helsinki | 93,180 | 71,477 | 23,184 | 19,509 | 0 |
| CcP error-fit | 140,305 | 51,535 | 48,432 | 24,739 | 6 |
| Helsinki error-fit | 285,313 | 143,557 | 69,219 | 45,245 | 0 |

The error-model input uses the anomalous groups: DIALS' error-model Ih table is always
anomalous.

### Packet 4a: objective

All eight comparisons (four fixtures, two vectors) pass at rtol 1e-9:

| Fixture | f (initial) | ‖g‖ (initial) | f (perturbed) | ‖g‖ (perturbed) |
| --- | ---: | ---: | ---: | ---: |
| CcP | 562827.249216 | 55481.318156 | 561478.744713 | 55321.113648 |
| Helsinki | 353024.932707 | 22496.346096 | 352795.829144 | 22359.317201 |
| CcP error-fit | 2558584.460638 | 153563.846835 | 2556934.544057 | 153566.408524 |
| Helsinki error-fit | 1918586.865912 | 55393.578987 | 1920197.426909 | 55744.647392 |

### Packet 4b: refinement

All four pass with the same step counts and stop reason (`RMSD no longer decreasing`, then
`lbfgs minimizer stop: callback_after_step is True`):

| Fixture | Steps | Objective, first → last step |
| --- | ---: | ---: |
| CcP | 16 | 513744.28 → 387996.72 |
| Helsinki | 10 | 335246.67 → 321780.25 |
| CcP error-fit | 17 | 2416971.01 → 1878486.83 |
| Helsinki error-fit | 6 | 1873164.04 → 1834291.31 |

The joint objective is invariant under one common `k → c·k`, so the comparator fits that
gauge (`c = exp(mean(log k_quicken − log k_dials))`, 1.000000 on every fixture) before
comparing k and g. The capture snapshots the parameters in `callback_after_step`, because
DIALS' journal `parameter_vector` cells alias the live vector and all hold the final one.

### Packet 5a: outlier rejection

Every mask matches on every round of every fixture:

| Fixture | Rounds | Captured rejections: norm-dev / E² / union |
| --- | ---: | --- |
| CcP | 67 | 3 / 6 / 9 |
| Helsinki | 3 | 0 / 18 / 18 |
| CcP error-fit | 195 | 20 / 24 / 41 |
| Helsinki error-fit | 3 | 0 / 44 / 44 |

Cold fixtures have one cold-start round per crystal plus the three joint rounds. The
outlier mask DIALS records is the union of the norm-dev and E² (`emax`) rejections. The E²
chain (symmetry-averaged cell, quasi-normalisation, binning, epsilons, interpolation) was
established bit-exact against cctbx; its spec and verifier scripts are in
[`tools/parity/e2spec/`](../tools/parity/e2spec/README.md).

### Packet 5b: error model

| Fixture | Fits | Checks |
| --- | --- | ---: |
| CcP | 2 failed (81 < 250) | 68/68 |
| Helsinki | 2 failed (42 < 250) | 68/68 |
| CcP error-fit | 2 ok | 219/219 |
| Helsinki error-fit | 2 ok | 219/219 |

A failed fit reproduces DIALS' `Insufficient reflections (N < 250) to perform error
modelling.` byte for byte. The captures' outlier-flag echo differs on a few rows (2, 6, 3
and 14) because DIALS' `_set_outliers` re-sets them after the adjustment; the masks are
checked in 5a, so this is informational.

### End to end

`quicken scale output.checkpoints=<dir>` writes every refinement pass, outlier round and
error-model fit (`commands/scale_checkpoint.rs`), and against a reference also the reference
table (`reference.json`: indices, intensities, variances, and a model's d_min and
wavelength). `compare_scale_pipeline.py` checks them in
pipeline order against `cap5a/` (row keys, weights, g, masks), `capfits/` (fit rows and
weights in Ih-table order, starting vector, steps, stop reason, every step's objective and
parameters) and `run-1/` (row keys and flags exactly, then every column of `scaled.refl`).
The `capfits` captures come from a local DIALS build that reproduces every
`run-1/scaled.refl` to ≤ 1e-13. All fixtures pass:

| Fixture | Checks | `inverse_scale_factor` | `intensity.scale.variance` | Final (a, b) |
| --- | ---: | ---: | ---: | ---: |
| CcP | 411 | 2.4e-13 | exact | exact (default model) |
| Helsinki | 85 | 9.7e-16 | exact | exact (default model) |
| CcP error-fit | 1057 | 1.1e-12 | 1.0e-13 | 6.3e-14 |
| Helsinki error-fit | 82 | 6.0e-14 | 3.5e-14 | 1.8e-14 |
| CcP partials | 415 | pass | pass | pass |

Two DIALS behaviours only the end-to-end check can show, because the per-packet checks
feed each step DIALS' own input:

- **Warm input outlier flags.** `prepare_input` (algorithm.py:148) clears
  `bad_for_scaling`, `outlier_in_scaling` included, on every input row, so a warm model
  starts with no outliers. Keeping them drops 6 Helsinki rows (14 error-fit) from the
  first fit.
- **Third-round weights after a failed error fit.** DIALS reweights with the scaling
  model's error model even when the fit failed, i.e. the default a=1, b=0.02, which DIALS
  hard-codes. Pinned by the `pipeline` test
  `third_round_uses_default_error_model_after_a_failed_fit`.

#### Combined partials

The PAL stills have no `partial_id`, so DIALS' `sum_partial_reflections` never runs on
them. `ccp-partials` (`tools/parity/make_partials_fixture.py`, from `ccp`) adds a unique
`partial_id` and synthetic `intensity.prf.*`, and splits rows into two- and three-part
groups. It covers parts that aren't combined (variance −1, profile variance 0, partiality
0.995, another experiment), parts or representatives below the 0.25 cut, and all-zero
profile intensities. Its DIALS references come from the local build. What DIALS writes,
and quicken matches:

- Absorbed rows are deleted. The representative (the group's first row in input order)
  carries the summed `intensity.sum.*` and `partiality`, and `intensity.prf.*` weighted
  by (I/σ)²; when the weights sum to zero, intensity 0 and the summed variance.
- `original_index` is the row's position before combination (numbered in
  `filter_bad_reflections`), so it has gaps.
- Every input column is kept, `partial_id` and unread columns included. quicken rewrites
  only `flags`, `id`, `imageset_id`, `original_index` and the scaled columns; `shoebox`
  is not copied.

### Packet 6: merging the outputs

`compare_scale_merge.py` compares `dials.merge` of quicken's outputs with `run-1`'s:
`merged.mtz` columns by HKL, the cell and space group, and `merge.json`'s statistics.

| Fixture | merged.mtz | merge.json |
| --- | --- | --- |
| CcP, CcP error-fit, CcP partials | all columns pass | pass |
| Helsinki, Helsinki error-fit | intensity columns pass; F/SIGF/DANO differ | completeness differs in 2 shells |

The Helsinki differences come from the crystal model, not from scaling. quicken passes
`real_space_a/b/c` through verbatim; DIALS re-derives them in `Crystal.to_dict`
(`A = sqr(get_A()).inverse()`), changing them by ≤ 2e-14 relative. Reflections at a shell
boundary then change shell, which moves French-Wilson F/SIGF/DANO (up to ~8%) and shell
completeness (≤ 3e-3 points). Evidence: quicken's `scaled.refl` with DIALS' `scaled.expt`
matches in every check; DIALS' `scaled.refl` with quicken's crystal vectors reproduces all
the differences; and two DIALS versions merging the same `run-1` differ in the same items
by a similar amount. Matching one DIALS version's re-derivation would only fix one version,
so the vectors stay verbatim and `verify_all.sh` passes
`--informational F,SIGF,F(+),SIGF(+),F(-),SIGF(-),DANO,SIGDANO,completeness`. CcP's vectors
differ by ULPs too, but no CcP reflection is close enough to a boundary to move.

The output variance is DIALS' `a²(v + (bI)²)` with no fractional-error term: `SimpleLBFGS`
never calls `calculate_esds`, so the variance-covariance matrix is empty.

### Packet 7: full Helsinki

Run 2026-12-06 at `43aed0f` (release, static HDF5 2.2.0, AVX2, PAL node `pal-ui-el7`).
Report, commands and outputs: `scratch/nickd/quicken-scale-packet7-helsinki/REPORT.md`.

- **Job.** `Helsinki-ff06e06e` was evicted 4.5 h into its final scale. The completed job is
  `Helsinki-fbb0cc06`: the same command on re-integrated runs 776–787, 72,856 crystals,
  inputs its 72 `reindex/processed_{0..71}` pairs. Its PHIL diff equals quicken's defaults.
- **Result.** `compare_scale_full.py`: no hard failure. Identifiers (72,856), row keys
  (118,840,990) and every flag match (outlier_in_scaling 270,642, excluded_for_scaling
  2,214,527, scaled 116,355,822). Relative `inverse_scale_factor`: median 1.6e-10,
  max 1.5e-6 (at k = 0.004). Error-model a/b to 6.5e-11 and 1.0e-10;
  `intensity.scale.variance` by a uniform 1.2–1.3e-10; `intensity.scale.value` identical.
- **Time and memory.** quicken: **25 min 44 s, 28.5 GiB**, one core (~251 B per
  observation). Stages: prepare 77 s, grouping 242 s, passes 152/154/170 s, outlier rounds
  45–48 s, error fits 129/87 s, writing 380 s. DIALS: **5,322.7 min** on 20 CPUs, ~209 GB
  sampled RSS; of its `run()` (183,915 s) refinement was 6,503 s. Profiles on 1–4 pairs put
  most of DIALS' time (78% at 4 pairs) in `Ih_table.__init__`, which appends each dataset
  to a growing pandas block, superlinear in crystals.
- **Merge.** `dials.merge` of DIALS' and quicken's outputs agree in all 108 checks, the
  informational items included (no reflection changes shell here). Largest MTZ
  differences: IMEAN 1.4e-4 relative (float32), SIGIMEAN, F, SIGF 1.2e-7, DANO 9.5e-7
  absolute. Both suggest 1.75 Å. Each merge took ~9.7 h and 125.6 GiB; `quicken merge`
  agrees the same way in 13–15 s ([merge parity, packet 8](quicken-merge-parity.md)).

### Packet 7: full CcP

Run 2026-12-07 at `ecb3bc0` (same build and node). Report, commands and outputs:
`scratch/nickd/quicken-scale-packet7-ccp/REPORT.md`.

- **Job.** `CcP_Fe4_Compound_1-a728feb4`. DIALS' scaled inputs are not on disk:
  `scale_pal.py prepare` rebuilds the 305 slices (21,160 crystals) and `materialise` writes
  them (19,920,354 rows), with DIALS' `scaled.expt` identifiers in the same order. The
  regenerated PHIL diff is identical to `dials.scale.log`'s and equals quicken's defaults.
- **Result.** No hard failure. Identifiers, row keys and every flag match
  (outlier_in_scaling 1,028, excluded_for_scaling 688,924, scaled 19,230,402; 1,193 rows
  below inverse scale 0.001 in both); `intensity.scale.value` identical. k differs by a
  median 5.1e-7 relative (max 3.5e-4, k near 0), B by ≤ 3.8e-6 Å², error-model a by
  3.75e-6 and b by 3.2e-5, the output variance by 7e-6 to 5.6e-5. Beyond the 1e-5 budget:
  k for 35 crystals, B for 296 (median |B| 0.018 Å², where a relative budget means little),
  b, and the variance on 1.7M rows.
- **The differences are rounding.** quicken with `scaling_options.nproc=7` (only the
  summation order changes) differs from its own default run by the same amounts, with
  identical flags, and its error model is closer to DIALS'. The first error fit agrees
  between the two to 2.5e-10; the spread grows in pass 3 (27 LBFGS steps in DIALS, 22 and
  13 in the two quicken runs) and the second error fit, where b (0.073) is weakly
  determined.
- **Time and memory.** quicken: **4 min 11 s, 5.0 GiB**, one core (~265 B per
  observation). Stages: prepare 10 s, grouping 23 s, passes 34/19/38 s, outlier rounds
  6–7 s, error fits 25/22 s, writing 58 s. DIALS: **353.5 min** on 20 CPUs, ~34 GB;
  `run()` 13,373 s, refinement 2,464 s.
- **Merge.** `quicken merge` of DIALS' scale matches xia2's merges in every intensity and
  amplitude column ([merge parity, packet 8](quicken-merge-parity.md)). Merges of quicken's
  and DIALS' scales differ in IMEAN, I(±), their σ and the split-independent ⟨I⟩, ⟨I/σ⟩
  and R factors by ~1e-5 (17 of 108 checks at rtol 1e-5), and quicken's nproc=8 and
  nproc=7 scales differ from each other in the same 17 by the same amounts.

### Packet 8b: scaling against a data reference

`tools/parity/scale_reference.py capture` runs `ScalingAlgorithm` with xia2's reference
settings ([plan](quicken-scale-plan.md#packet-8-scaling-against-a-reference)) on the
development machine's DIALS; captures are in `fixtures/<case>/reference/<run>-1/`.
`compare_scale_reference.py` checks the resolved `small_scale_cutoff`, every per-crystal
fit (crystal, rows, intensities, reference Ih and basic weights exactly; error-model
weights and parameters to 1e-5), the cold-start masks, the three rounds against the
reference and the error models.

| Case | Crystals | Cutoff | Fit rows | Outlier rounds | Final flags | max rel k / B |
| --- | ---: | --- | --- | --- | --- | --- |
| CcP vs merged MTZ (I(±) → mean) | 64 | exact | exact | exact | exact | 9e-12 / 9e-10 |
| CcP vs IMEAN | 64 | exact | exact | exact | exact | 2e-10 / 2.5e-7 |
| CcP vs F (as F²) | 64 | exact | exact | exact | exact | 1e-12 / 2e-11 |
| CcP vs anomalous MTZ | 64 | exact | exact | exact | exact | 9e-12 / 9e-10 |
| CcP error-fit vs merged | 192 | exact | exact | exact but 1 cold-start row | exact | 4e-12 / 1.4e-10 |
| Helsinki vs merged | 64 | exact | exact | exact | exact | 5e-11 / 4.6e-8 |
| Helsinki error-fit vs merged | 192 | exact | exact | exact | exact | 1e-12 / 2e-11 |

Fitted error models agree to 2e-13. The per-crystal fits run on `nproc` threads; the
outputs are identical for 1 and 7.

The reference table is bit-exact (all four CcP files and Helsinki) because of two details:

- DIALS squares σ with `flex.double ** 2`, i.e. libm `pow(σ, 2)`, which glibc rounds
  differently from `σ·σ` for some σ. quicken calls `powf` with an opaque exponent (LLVM
  otherwise rewrites it to a multiply).
- cctbx's `merge_equivalents_obs` (the mean of I(+)/I(−)) is compiled with fused
  multiply-adds on aarch64: `af::sum_sq` of the weights and the `Σv·w` accumulation are
  FMAs, the squared deviations and the variance denominator are not. quicken uses
  `mul_add` there. An x86-64 DIALS build without FMA differs in the last bit.

The cold-start row (CcP error-fit, crystal 67, row (0, 118793)) is an E² decision on a
lone-member group. quicken flags it, as DIALS does on PAL (x86-64, `cap5a` round 67); this
machine's DIALS does not. `compare_scale_reference.py` reports it as a failed cold-start
check. The final flags are unaffected.

### Packet 8c: scaling against a model reference (PDB)

The same captures and comparators as 8b, for `2cyp-reset.pdb` (PDB 2CYP, resting CcP,
re-set to the fixture's axes). The model path is checked in parts, then end to end:

| Part | Check | Result |
| --- | --- | --- |
| PDB reading (`reference::pdb`) | `compare_reference_structure.py` vs `xray_structure_simple()` + Sasaki | 2CYP (2609 atoms) and six synthetic files (special positions in P2, C2, P6₁22, H3; ANISOU; SCALEn with and without translation; charges; H/D; blank elements): types and multiplicities exact, sites ≤ 2e-16 |
| F_calc (`reference::fcalc`) | `gen_fcalc_oracle.py` vs mmtbx `f_calc` | grid, u_base/u_extra, ρ cutoff and every sampling box identical; ΔF/max\|F\| ≤ 9e-16 on 2CYP and 12 synthetic cases |
| F_mask (`reference::mask`) | `gen_fmask_oracle.py` vs mmtbx `f_mask()` | grid and every point's solvent/protein assignment identical; ΔF/max\|F\| ≤ 1.5e-15 on 2CYP and 6 synthetic cases |
| F_model, I | `scale_reference.py intensities` | `k_mask = k_sol·exp(−b_sol·s²)`, `I = \|F_calc + k_mask·F_mask\|²` to 8e-16 |
| d_min, wavelength | log vs capture | identical (1.4508163512635606 Å, 1.3041856288909912 Å); 75,947 reference rows |

| Case | Crystals | Cutoff | Reference Ih | Outlier rounds | Final flags | max rel k / B |
| --- | ---: | --- | --- | --- | --- | --- |
| CcP vs 2CYP | 64 | exact | ≤ 1e-9 | exact | exact | 7e-11 / 6e-11 |
| CcP error-fit vs 2CYP | 192 | exact | ≤ 1e-9 | exact but the 8b cold-start row | exact | 2e-10 / 9e-9 |

The model Ih is not bit-exact (cctbx's aarch64 build fuses multiply-adds in the samplers),
so it is compared to 1e-9. The error-fit `b` parameters are ~1e-11, at the noise floor, and
agree to 3e-17 absolute. A run, model intensities included, takes 0.4 s (64 crystals) and
0.8 s (192) in release.

quicken follows cctbx master as of late November 2026, which these captures used. Two
changes there alter a model's intensities: the F_calc exponent table is interpolated
linearly since 64044c9514 (2026-11-20; older builds take the nearest entry and differ from
quicken by ~1e-5 of max|F|), and mmtbx's default mask radii are 0.95/0.70 Å since
5b2ab8d625 (2026-11-16; were `solvent_radius` 1.1, `shrink_truncation_radius` 0.9). PAL's
DIALS uses conda `cctbx-base` 2026.10, which has neither: on it `gen_fcalc_oracle.py` and
`gen_fmask_oracle.py` fail (every mask case differs in thousands of grid points). See the
next section for what this does to the PAL jobs.

### Packet 8 at full size: the targeted PAL jobs

Run 2026-12-10 on PAL (`pal-ui-el7`). The five CcP jobs that scale against
`proc/pdb/CcP.pdb` (`CcP_Fe4_Compound_1-{811dd884,fe99dfe4,634fde60,6f79ad46,eb5c5751}`)
scale 58 batches of about 1,000–1,900 crystals each, each on its own against the model
(xia2's `DataReductionWithReference`). Outputs, per job and batch:
`scratch/nickd/quicken-scale-reference-full/` (`run_batch.sh`, `summarise.py`).

- **Inputs.** `scale_reference_full.py prepare <job> <out>` repeats xia2's `filter_`,
  `split_integrated_data` and `combined_files_for_batch` with the installed xia2 and takes
  each batch's PHIL diff from its `dials.scale.scaled_batchN.log` (`reference`,
  `best_unit_cell`). Every batch's crystals equal those of DIALS' `scaled_batchN.expt`.
- **Against DIALS' production output: not comparable.** That run computed the model
  intensities with cctbx 2026.10. quicken's reference table has the same 62,033 indices
  (811dd884) but intensities that differ by a median 0.2% beyond 2 Å and up to 200× in a
  few low-resolution reflections, where the mask contributes, and the Auto cutoff by 4e-5.
  Over all 58 batches: k differs by a median 1.8–2.5% per batch, and 400,304 of 61,093,013
  rows (0.66%) have different outlier flags (11,898,004 outliers in DIALS, 11,894,604 in
  quicken). This difference comes from the cctbx version, not from quicken's scaling.
- **With the same reference intensities: parity.** `scale_reference.py capture
  --reference-intensities <quicken's reference.json>` makes DIALS use quicken's model
  intensities in place of its own (same symmetry, no sigmas, the d_min and wavelength
  checked). Then, on all 58 batches (61,637 crystals, 61.1M rows), the cutoff, every fit's
  rows, intensities and basic weights, the cold-start mask and all three outlier rounds
  are exact, and the final flags match on every row. `compare_scale_reference.py` passes
  on 54 batches: the largest final-parameter difference in a batch is 5e-9 at the median, 1.3e-6 at worst.
- **The four that fail the step check** (634fde60 batches 10 and 17, 6f79ad46 and
  eb5c5751 batch 10) all contain crystal `e2f6a6bc…`, a 37–63-row crystal whose fit runs
  to k ≈ 3e-4, B ≈ 36 Å² along a flat valley. Its first step's k already differs by 2e-3
  from an identical start, and DIALS stops after 10 steps where quicken takes 11. Its rows
  enter the error-model fit, which then differs by up to 3e-5 (eb5c5751 batch 10; ≤ 2e-6
  in the other three). Pass 3's weights then differ by about 1e-5, and a weakly
  determined crystal (`525e66c6…`, 189 rows) ends 3e-3 apart. In the outputs this gives
  25,392 values beyond the 1e-5 budget, all in those batches (k max 1.4e-3, B 3.2e-3).
  It is the rounding sensitivity seen in packet 7's cold CcP, set off by one
  ill-conditioned fit. Not yet shown, as packet 7 did, by perturbing the summation order.
- **Time.** quicken on a 1,873-crystal batch (1.5M rows) with the model computed: 8.6 s
  at 20 threads, 1.6 GB; DIALS' capture of it: 5 min 24 s.

## Timing and memory

`output.timing=<file>` writes a JSON timing report (schema
`quicken-scale-timing.v1.schema.json`, `commands/scale_timing.rs`): machine, build, SIMD
level, input counts, wall time, peak RSS (Linux `VmHWM`, else null) and each stage (load,
prepare, cold-start, the three passes and outlier rounds, the two error fits, output build,
writing). `tools/parity/compare_scale_timing.py <fixtures-dir> <timing-dir>` sets the
reports beside each fixture's `run-1.time` and `run-1/scale.log`. Compare quicken's wall
time with DIALS' internal "Total time taken", not its process wall time, which includes
interpreter start-up and checkpoint dumping; the DIALS fixture runs were on a PAL worker, so
the comparison is across machines.

quicken reads each `.expt` once, prepares and writes one `.refl` at a time, decodes only
the columns it uses, and streams the output through `refl::TableWriter`. Peak RSS in
release on the development machine:

| Fixture | Peak RSS | DIALS max RSS (PAL) |
| --- | ---: | ---: |
| CcP | 45 MB | 387 MB |
| Helsinki | 81 MB | 506 MB |
| CcP error-fit | 107 MB | 594 MB |
| Helsinki error-fit | 180 MB | 955 MB |

Helsinki error-fit takes 0.86 s (median of three; DIALS' internal total 17.1 s). That is
about 520 B per observation on these two-pair fixtures, where per-pair buffers weigh most;
the full runs use 251 B (Helsinki) and 265 B (CcP).

### Threads

Since 2026-12-10 every stage runs on the top-level `nproc` threads, and the output does
not depend on the thread count: it is bit-identical to the one-thread run, which is
bit-identical to the unthreaded code (`a2128bf`). Each sum that sets a result keeps its
serial order, and only the work around it is parallel:

- preparation and output writing, over input pairs (in order, at most 8 pairs in
  flight while writing; each pair's columns are read through `refl::TableReader`,
  outside the HDF5 lock, and the writer compresses every column's chunks in parallel);
- grouping, by parallel sorts on distinct keys;
- the objective, per row (`g`, `Ih`, residuals), per group (the `Ih` sums and the
  prefactor sums, in member order) and per crystal (the gradient, in row order, then
  group by group, as DIALS' C++ adds it); the fit table is assembled in parallel;
- the outlier rounds, per group and per row; E² per row;
- the error model: its input, per anomalous group; the stills filter, sigmaprime and
  the deviations, per row; the bins, one per thread; the sorts.

Still serial: the objective `f` over all fit rows, the E² bin means, each
error-model bin's sums, and the `a` target over the sorted deviations. These are
the candidates for fixed-chunk summation if a profile of real data shows them.

Checks: `verify_all.sh` as before (one cold-start row of CcP error-fit against a
reference differs from this machine's DIALS, as recorded in packet 8b); every
fixture, `ccp-partials` and both CcP error-fit reference runs at 1, 8 and 72 threads,
byte for byte against the unthreaded build; the pipeline unit test
`results_do_not_depend_on_the_thread_count` (1, 2, 4 and 7 threads).

**Full size.** The PAL inputs are not available off-site, so the measurement uses a
synthetic Helsinki: 72 copies of Helsinki-fbb0cc06's `reindex/processed_0` pair
(1,011 crystals, 1.57M rows) under new identifiers, copy K > 0 with N(0, σ²) noise on
`intensity.sum.value` (`tools/parity/scale_copies.py`, seeded): 72,792 crystals and
113,210,856 observations, against the real job's 72,856 and 118,840,990. It is not a
parity fixture: its warm models make the refinement converge in a few steps (0.8 s a
pass here against 150 s on PAL for the real job), so the passes weigh less than they
will on real data. Release build, Neoverse-V2 (72 cores, `bl24i-sc-gh-01`), page cache
warm, output to a local disk that writes 1.7 GB/s (the 23.5 GB `scaled.refl` takes
14 s at that rate):

| Stage (s) | unthreaded | 1 thread | 8 threads | 20 threads | 72 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| prepare | 20.0 | 20.5 | 2.8 | 1.6 | 2.1 |
| grouping (`cold-start`) | 41.4 | 59.3 | 10.4 | 6.1 | 4.9 |
| passes 1–3 | 39.2 | 34.3 | 6.0 | 3.5 | 2.4 |
| outlier rounds 1–3 | 34.7 | 57.3 | 10.2 | 6.6 | 5.4 |
| error fits 1–2 | 142.5 | 141.5 | 26.5 | 18.8 | 15.7 |
| write outputs | 153.2 | 156.5 | 31.4 | 19.6 | 14.6 |
| **wall** | **433** | **472** | **90** | **59** | **47** |
| peak RSS (GB) | 26.0 | 25.7 | 25.7 | 27.2 | 33.3 |

One thread is 9% slower than the unthreaded code: grouping and the outlier rounds
build their group indices by sorting, which parallelises, where the serial code used
counting passes. Writing at 72 threads is near the disk's rate.

**The real jobs** (PAL `pal-ui-el7`, 2026-12-10, `5eda3b9`, release, `nproc=20`, the
packet 7 commands with `nproc=20` added; outputs in
`scratch/nickd/quicken-scale-threads-{helsinki,ccp}/`). Both outputs are identical, value
for value, to packet 7's one-thread outputs (`compare_scale_full.py` against them: every
k, B, error model, flag and fitted column has a zero difference; the files differ only
in the provenance string and, for Helsinki, packet 7's pre-item-12 vector chunking). So
the comparison with DIALS is packet 7's: Helsinki k median 1.6e-10, max 1.5e-6, flags
exact; CcP at the rounding level recorded there.

| Job | packet 7, one thread | `nproc=20` | Peak RSS |
| --- | ---: | ---: | ---: |
| Helsinki (72,856 crystals, 118.8M rows) | 25 min 41 s | **4 min 01 s** | 30.1 GB (28.5) |
| CcP (21,160 crystals, 19.9M rows) | 4 min 11 s | **1 min 11 s** | 5.1 GB (5.0) |

Helsinki's stages at 20 threads (s): load 4.5, prepare 23.1, grouping 25.3, passes 5.5 /
5.1 / 8.6, outlier rounds 10.0 / 9.1 / 13.0, error fits 21.3 / 18.4, output build 10.5,
writing 82.5 (packet 7: 1.5, 77.3, 242.4, 151.5 / 154.0 / 170.0, 48.5 / 44.8 / 48.4,
128.6 / 86.6, 7.1, 379.9). Writing a 29 GB `scaled.refl` to Lustre is now a third of the
run. The CcP time is from its run inside xia2 (validation doc, "Reduction backends");
run alongside the Helsinki job it took 2 min 22 s.

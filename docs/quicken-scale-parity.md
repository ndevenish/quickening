# DIALS parity checkpoints for `quicken scale`

Use DIALS **3.dev.1587-g9d87d99cd** (Python 3.14.10, source `9d87d99cd`) and xia2 **`ca4dce5d`** from the PAL experimental installation at `software/dials/experimental`. The saved scale logs report DIALS `3.dev.1587-g9d87d99`. The xia2 source revision identifies the installed code used to reconstruct the workflow. The jobs' scripts load the PAL experimental module.

## PAL replay inputs

Paths below are relative to `/pal/data/dls/ue_261126_SFX`. In each job directory under `proc/reduce/nproc20-experimental-v1`, `job.sh` records the original command, `all/xia2.ssx_reduce.log` records the expanded input arguments and filtering, and `all/data_reduction/scale/dials.scale.log` records the final joint scaler's PHIL diff and dataset count. Each selected job passed only the integrated input paths and `nproc=20` to `xia2.ssx_reduce`.

| Joint replay | Integrated inputs | Boundary for standalone scale |
| --- | --- | --- |
| **Helsinki**, `Helsinki-ff06e06e` (fixtures; for the full-size comparison use `Helsinki-fbb0cc06`, see "Packet 7: full Helsinki (PAL)") | Runs 776–787, 121 file pairs, 79,537 integrated crystals. Median-cell filtering selected 72,856, with space group P 31 and an indexing ambiguity. | Use the 72 pairs `all/data_reduction/reindex/processed_{0..71}.{expt,refl}` in numeric order. These are the **final** BatchCosym outputs. They carry the KB models, inverse scale factors and scaling columns from the preliminary batch scales. |
| **CcP Fe⁴⁺ Compound 1**, `CcP_Fe4_Compound_1-a728feb4` | Runs 670–674, 696–700, 719–723, 743–747, 754–758 and 788–792, 287 file pairs, 28,493 integrated crystals. Median-cell filtering selected 21,160, with P 2₁2₁2₁ and no indexing ambiguity. | Use the 305 ordered file slices reconstructed with xia2's `filter_` then `split_integrated_data`. A file can supply more than one slice. For each slice keep the listed identifiers and apply xia2's integrated-sum and strict partiality > 0.25 prefilter before calling DIALS. |

The earlier CcP joint job `2ba2a461` used the same PHIL with the run list ending at 788 and selected 19,486 of 24,400 crystals. The `811dd884`, `fe99dfe4`, `634fde60`, `6f79ad46` and `eb5c5751` CcP jobs specify `reference=.../proc/pdb/CcP.pdb`; their scaled files belong to the targeted workflow.

For Helsinki, `BaseDataReduction._reindex` runs individual cosym, scales each batch, and calls `cosym_reindex` with the temporary mean of the available per-batch CC½ resolution limits. It restores the user resolution setting before final scaling. `BatchCosym` writes the final `processed_N` pairs over the individual cosym names. The per-batch `scaled.batchNN` files are inputs to this second reindexing step. Preserve the final files' indexing and existing model state. With `overwrite_existing_models=False`, DIALS reuses fitted KB parameters while resetting the error model. Both all-scaled Helsinki and all-unscaled CcP take the joint `MultiScaler` path.

## Effective settings at the scale boundary

The reference path is `xia2.Modules.SSX.data_reduction_programs.scale_on_batches` → `_extract_scaling_params(final_scale=True)` → `ScalingAlgorithm(params, experiments, tables)`. The same call is used by the capture script.

- `model=KB`, `anomalous=False`, `overwrite_existing_models=False`, no reference, no free set, no ΔCC½ filter, and no further indexing check. Cold KB models start at k=1, B=0.
- `reflection_selection.intensity_choice=sum`, `method=intensity_ranges`, `Isigma_range=2,0`, `min_partiality=0.25`, `E2_range=0.8,5`. The zero I/σ upper bound disables that bound. At ≤10,000 suitable rows per crystal DIALS sets E² to one and skips its range check.
- `cut_data.partiality_cutoff=0.25`, `min_isigi=-5`, `d_min=d_max=None`. Joint scaling resolves `small_scale_cutoff=Auto` to 0.001. `reflection_selection.best_unit_cell=None` lets DIALS derive the median cell for cuts/statistics. With no resolution cut, `prepare_input` leaves the input `d` column in place. Inspect the KB decay component's actual `1/(2d²)` argument when comparing the model.
- `scaling_options.nproc=8` sets the refinement block count. xia2's outer `nproc=20` controls the parallel reduction work. Use eight DIALS blocks for these fixtures, with BLAS and OpenMP each limited to one thread.
- `scaling_options.full_matrix=False`, `outlier_rejection=simple`, `outlier_zmax=4`, `emax=10`. Refinement uses concurrent `SimpleLBFGS`, `rmsd_tolerance=0.0001`, and `max_iterations=None`.
- `weighting.weighting_scheme=invvar`, basic combined error model with reset enabled. Fit by `individual` minimisation, with 10 bins, minimum Ih 25, stills minimum I/σ 2 and minimum multiplicity 4. `output.additional_stats=True`.

The generated `effective.phil` records the expanded PHIL before runtime resolutions such as `small_scale_cutoff`. The generated `scale.phil` is the narrower diff used to replay it. Settle the Quickening CLI on the repo's existing PHIL convention, with algorithm settings and named outputs as PHIL arguments and `--nproc` for the worker cap. A Quickening input pair is at the boundary described above. The future command form is:

```bash
quicken scale input-0.expt input-0.refl input-1.expt input-1.refl \
  output.experiments=scaled.expt output.reflections=scaled.refl
```

Accept repeated pairs in argument order and a PHIL file for overrides. Validate identifier maps and reject unsupported scaling choices clearly. For the first milestone, use the supported settings above by default.

## Capture and replay

The small case is the 64-crystal CcP subset. Each small subset uses 32 eligible crystals from each of the first two selected file slices in stored order. The Helsinki subset comes from the first two final reindexed pairs. Compare both implementations on the same subset files and identifiers per case. These small slices preserve the input indexing and warm/cold model state of their respective full jobs.

Run from the repo root. The commands use a new output root so the original inputs and captured baselines are preserved.

```bash
pal=/pal/data/dls/ue_261126_SFX
jobs="$pal/proc/reduce/nproc20-experimental-v1"
bin="$pal/software/dials/experimental/dialsbin"
out="$pal/scratch/nickd/quicken-scale-parity-replay"
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

"$bin/cctbx.python" tools/parity/scale_pal.py prepare \
  "$jobs/Helsinki-ff06e06e" "$out/helsinki" --reindexed 72
"$bin/cctbx.python" tools/parity/scale_pal.py prepare \
  "$jobs/CcP_Fe4_Compound_1-a728feb4" "$out/ccp"

for dataset in ccp helsinki; do
  for repeat in 1 2; do
    run="$out/$dataset/run-$repeat"
    /usr/bin/time -v -o "$run.time" "$bin/cctbx.python" tools/parity/scale_pal.py run \
      "$out/$dataset" "$run"
    (cd "$run" && "$bin/dials.merge" scaled.expt scaled.refl \
      partiality_threshold=0.25 combine_partials=False r_free_flags.generate=False \
      output.mtz=merged.mtz output.html=None output.json=merge.json)
  done
  "$bin/cctbx.python" tools/parity/scale_pal.py compare \
    "$out/$dataset/run-1" "$out/$dataset/run-2"
done
```

For the error-model fit fixtures, repeat each `prepare` command with a separate output directory and `--crystals-per-pair 96`, then run scale and merge once on each. Use the 64-crystal fixtures to check the insufficient-observation path.

`integrated.json` records the ordered job input pairs. `scaling-inputs.json` records the ordered full scale-boundary source pairs and retained identifiers. For the full CcP input, `scale_pal.py materialise <prepare-dir> <out>` writes every slice as xia2's `scale_on_batches` loads it (identifier selection, then the integrated-sum and partiality prefilter), as `input-N.{expt,refl}` in order. `subset.json` records the exact subset source paths, retained identifiers, and row counts. Bulk data and run products live outside Git.

## Compare in checkpoint order

Identify a row by experiment identifier, input pair ordinal, and zero-based source row. The subset reflection files carry the last two as `parity_pair` and `parity_source_row`. Resolve the identifier using the input table's ID map. At every checkpoint record missing identifiers and row keys explicitly. A combined partial needs a list of contributing rows and DIALS's representative row. Numeric dataset IDs, Ih block numbers and group offsets are local to a run.

| Packet | Where to capture in DIALS | Compare |
| --- | --- | --- |
| **2, preparation** | `algorithm.prepare_input` for input flags/cuts. `SingleScalerFactory.create` after `filter_bad_reflections`, `sum_partial_reflections`, `choose_initial_scaling_intensities` and `quasi_normalisation` for the prepared rows. The harness writes the retained single-scaler tables and masks to `prepared.npz` immediately after the `ScalingAlgorithm` constructor. | Identifiers and row keys, original HKL, full flags and named exclusion reasons, suitability, raw summed intensity/variance, partiality, lp, qe or dqe, prescaling correction, corrected intensity/variance, stored d, E², input inverse scale, initial outlier, and fit selection. Missing crystals are found by comparing `datasets.json` with `subset.json`. Compare the starting models in `initial-models.json`. |
| **3, symmetry groups** | `MultiScalerBase._create_global_Ih_table` and `_create_Ih_table`. The harness dumps both tables before the first fit. Recover source rows via each block's `dataset_id` and `loc_indices` into the single scaler's **suitable-row** list. Use the block's `asu_miller_index`. | Compare sorted membership tuples `(pair, source_row, h_asu, k_asu, l_asu)` from `groups-global.npy` and `groups-fit.npy`. Check the exact HKL set and each group's multiplicity and member keys. After masks change, compare projected active membership and count emptied groups. Exercise anomalous lookup on Friedel mates separately. |
| **4a, objective** | `ScalingSimpleLBFGS.compute_functional_gradients_and_curvatures` in `scaling_refiner.py` (the LBFGS refinery) after updating model predictions, with the per-block calculation in `ScalingTarget.compute_functional_gradients` and `IhTableBlock.calc_Ih`. | Record the parameter vector and parameter-slot map by experiment and component at the initial vector and one fixed nontrivial perturbation. Compare per-row g, w, Ih, residual and weighted squared residual, per-group sums ΣwgI and Σwg², total objective and gradient in the same parameter order. Verify the derivative with central finite differences. |
| **4b, refinement** | Before and after each `perform_scaling` in `algorithm.scaling_algorithm`, using the refinery journal and expanded predictions. | Starting/ending k and B, objective, RMSD history, step count, stop reason, active keys and inverse-scale predictions. For two solutions differing by a single global scale, fit one offset in log g and compare the remaining per-row differences. A shared B shift is a gauge only when the decay argument is common within each group. Use native predictions for the output checkpoint. |
| **5a, outliers** | Initial `SingleScaler.__init__` (cold input) or imported outlier flags (warm input), then each `expand_and_do_outlier_rejection`, before and after `make_ready_for_scaling`. | Pass index, per-row prior and new outlier masks, leave-one-out score and threshold where defined, fit/suitable masks, active group members and any removed datasets. |
| **5b, error model** | `do_error_analysis` → `MultiScalerBase.perform_error_optimisation`, and `prepare_reflection_tables_for_output`. | Each fit's population by row/group, bin edges, counts and deviations, a/b and fit status, per-row adjusted variances and weights, and final variance after any scale-uncertainty adjustment. DIALS runs fit → expand/reject → reselect → fit → expand/reject → error-fit/reselect → fit → expand/reject → final error fit → output adjustment. |
| **6, outputs and merge** | `ScalingAlgorithm.run` then `finish`. Run `dials.merge` on the paired outputs as above. | Experiment identifiers, crystal symmetry/cell, model data, row identities and named flags, g and its variance, `intensity.scale.value` and `intensity.scale.variance`, and the actual merge inputs I/g and V/g². Compare MTZ I and σ(I), including anomalous mates if present, by HKL and column label. Compare overall and per-shell observation/unique counts, completeness, multiplicity, mean I/σ, Rmerge, Rmeas, Rpim and CC½ with identical merge PHIL. |

Preparation uses DIALS's `calculate_prescaling_correction` (lp and inverse positive qe/dqe where supplied) and `choose_initial_scaling_intensities` (inverse positive partiality for summed observations). Apply the squared correction to variance. The xia2 prefilter and the DIALS flagging/fit selection are separate stages. In particular, the fit's I/σ > 2 cut does not shrink the global Ih table.

For the fixed-vector check, take the parameters from `initial-models.json`. At zero-based dataset position `j` in `datasets.json`, set `s = (j % 5) - 2` and evaluate a second vector with `k' = k * (1 + 0.01*s)` and `B' = B + 0.2*s`. Keep fit membership and weights frozen and recompute g and Ih at each evaluation. Take central differences with `h = 1e-5 * max(1, abs(p))` for each parameter `p`.

## Acceptance and repeatability

The recorded artifacts are under `scratch/nickd/quicken-scale-parity-v1`. Both 64-crystal cases completed scale and merge twice. Source-keyed prepared columns, global/fit group membership, initial and final model data, scaled columns and MTZ values matched exactly in the repeat checks. The merge JSON reports also matched.

| Small case | Input and output rows | Scale capture time, repeats 1 and 2 | Peak RSS, repeats 1 and 2 |
| --- | ---: | ---: | ---: |
| CcP | 46,912 | 19.23 s / 18.28 s | 396,524 / 399,552 KiB |
| Helsinki | 94,860 | 21.55 s / 21.70 s | 518,268 / 518,260 KiB |

Times include interpreter startup, checkpoint dumping and scaled-file writing. Both error-model passes in each small replay reached the minimum-size check with 81 eligible observations for CcP and 42 for Helsinki, below the DIALS minimum of 250.

The 192-crystal `ccp-error-fit` and `helsinki-error-fit` fixtures each completed scaling and merging with both error-model fits. The CcP scale log reports `(a,b) = (2.68153, 0.03005)` then `(2.61886, 0.03340)`. Helsinki reports `(2.70816, 0.02842)` then `(2.63565, 0.03855)`. Use the full-precision model values in the scaled experiments for the final pass.

Require exact row and HKL membership, identifier sets, counts, masks, and deterministic flags. For implementation parity, use `abs(actual - expected) <= atol + rtol * abs(expected)` for finite numbers. The initial budgets below are engineering targets for the first port. Record the worst discrepancy and its key at the first failing checkpoint.

- Prepared double columns: `rtol=1e-12, atol=1e-12`. Objective, gradient and block reductions at fixed vectors: `rtol=1e-9, atol=1e-8`, also record the gradient norm. Use the same objective convention and parameter order.
- Fitted per-row predictions, error parameters, adjusted variances and final scaled columns: `rtol=1e-5, atol=1e-7`. MTZ intensities and uncertainties: `rtol=1e-5, atol=1e-5`. Headline merging statistics: `atol=1e-4` in their reported units before table formatting. Report threshold-adjacent rows if a discrete decision differs.
- Treat timestamps, report timings and container bytes as metadata. Compare MTZ columns and numeric values, and reflection columns after source-row sorting.
- Proposed full Quickening worker targets on a PAL 20-CPU worker, measured from boundary input load through scaled-file writing: **Helsinki ≤45 min / 64 GiB peak RSS**, **CcP ≤15 min / 24 GiB peak RSS**. Phase 7 should also run DIALS merge and time it separately. These targets are provisional. The original jobs requested 20 CPUs and 250G memory. Their scheduler logs show roughly 141 GiB (Helsinki) and 25 GiB (CcP) sampled RSS during final scaling. Full numerical acceptance uses completed subset baselines until the full joint DIALS jobs produce scaled outputs.

## Packet 2 verification

`quicken::scaling::prepare_pairs` reads the scale-boundary pairs in order and
returns the compact observations and starting KB parameters. An observation's
row offset is relative to the paired reflection file. The checker translates that
offset through `parity_source_row` for the subset fixtures. For combined partials,
the first contributing row is the representative and the dataset records the
additional source offsets. The API uses the PAL cut and fit settings above and
reports an error for crystals that would require E² normalisation.

Build the checkpoint example in the Rust build environment and compare the saved 64- and 192-crystal cases:

```bash
set -o pipefail
pal=/pal/data/dls/ue_261126_SFX
bin="$pal/software/dials/experimental/dialsbin"
root="$pal/scratch/nickd/quicken-scale-parity-v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pixi run cargo test -p quicken --lib
pixi run cargo build -p quicken --example scale_prepared
for dataset in ccp helsinki ccp-error-fit helsinki-error-fit; do
  f="$root/$dataset"
  target/debug/examples/scale_prepared "$f"/input-{0.expt,0.refl,1.expt,1.refl} |
    "$bin/cctbx.python" tools/parity/compare_scale_prepared.py "$f" "$f/run-1" -
done
```

The comparator checks identifier and row membership, starting k and B, HKLs,
full flags, suitability, fit membership, corrected intensities and variances,
stored d and initial inverse scales. The saved CcP checkpoint already includes
the cold-start group-based outlier pass. The checker applies that captured mask
to Quickening's cold fit candidates before comparing membership. Reproducing
that mask belongs to packet 5a. Helsinki compares the warm-start masks directly.
The Rust test exercises cuts before partial combination, representative-row
provenance, and the strict fit partiality boundary.

All four comparisons passed. Corrected intensity, corrected variance, stored d
and inverse scale matched exactly on every row.

| Fixture | Crystals | Matched rows |
| --- | ---: | ---: |
| CcP | 64 | 46,912 |
| Helsinki | 64 | 94,860 |
| CcP error-fit subset | 192 | 142,686 |
| Helsinki error-fit subset | 192 | 290,531 |

## Packet 3 verification

`quicken_index::scale_asu` maps a Miller index to the asymmetric-unit
representative, matching DIALS' `miller.set.map_to_asu`. The per-setting
parameters (reference-ASU predicate, centricity, the doubled
`cb_op().c_inv().r()` change of basis, and the Laue-group rotation coset) are
tabulated in `crates/index/src/data/scale_asu.txt` for all 564 settings and
captured by `tools/parity/gen_scale_asu.py`. The `scale_asu` unit test compares
every setting's mapping against the captured oracle
(`crates/index/tests/data/scale_asu_oracle.{npy,raw}`) on a (−3..=3)³ probe
grid, so the mapping is verified against DIALS on all 564 settings, not just
the fixture space groups.

`quicken::scaling::groups::build` groups the prepared observations by their ASU
Miller index, once per run. The global table spans every suitable observation;
the fit table spans the fit observations (`selected && !outlier`). A group's id
is its position in the sorted unique ASU index of the suitable set, and the
suitable set never changes, so the ids hold for the whole run. Each pass takes
its rows as a subset and renumbers the groups it uses in id order
(`groups::compact`), which is that subset's own sorted ASU order:

- the fit table (`KbObjective::from_groups`), each fit pass, from each
  dataset's suitable rows presorted by group (the stable ASU sort DIALS'
  `IhTable` does), with the blocks split by group id;
- the cold-start round of one dataset (`pipeline::Run::dataset_round`);
- the joint outlier rounds, which use the global ids directly;
- the error-model input, from the anomalous ids built alongside
  (`anomalous_group`), as DIALS' error-model Ih table is always anomalous.

`Counts` reports the file, crystal, observation, suitable, fit, group, and
fit-group numbers at construction.

Because the DIALS constructor runs a group-based outlier pass on cold inputs
before the first fit, `groups-fit.npy` omits the rejected rows while Quickening
still lists them as fit candidates (that mask is packet 5a). The checker drops
the captured `initial_outlier` rows from the fit table before comparing,
mirroring the packet 2 prepared comparison.

Build the checkpoint example in the Rust build environment and compare the
saved 64- and 192-crystal cases:

```bash
set -o pipefail
pal=/pal/data/dls/ue_261126_SFX
bin="$pal/software/dials/experimental/dialsbin"
root="$pal/scratch/nickd/quicken-scale-parity-v1"
pixi run cargo test -p quicken-index scale_asu
pixi run cargo build -p quicken --example scale_groups
for dataset in ccp helsinki ccp-error-fit helsinki-error-fit; do
  f="$root/$dataset"
  target/debug/examples/scale_groups "$f"/input-{0.expt,0.refl,1.expt,1.refl} |
    "$bin/cctbx.python" tools/parity/compare_scale_groups.py "$f" "$f/run-1" -
done
```

The comparator multiset-compares the sorted membership tuples
`(pair, source_row, h_asu, k_asu, l_asu)` against `groups-global.npy` and
`groups-fit.npy`, checks each group's multiplicity and member keys, and
asserts the reported counts agree with the checkpoint row counts. All four
comparisons matched exactly.

| Fixture | Crystals | Global rows | Global groups | Fit rows | Fit groups | Cold outliers dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CcP | 64 | 46,197 | 30,322 | 16,758 | 12,626 | 2 |
| Helsinki | 64 | 93,180 | 71,477 | 23,184 | 19,509 | 0 |
| CcP error-fit subset | 192 | 140,305 | 51,535 | 48,432 | 24,739 | 6 |
| Helsinki error-fit subset | 192 | 285,313 | 143,557 | 69,219 | 45,245 | 0 |

The unit tests exercise repeated observations and Friedel mates (shared group
non-anomalous, separate anomalous), groups emptied by filtering, and mapping
stability when the fit set changes. Grouping on the 64-crystal subsets (debug
build): CcP 115 ms / 18,104 KiB peak RSS, Helsinki 319 ms / 31,628 KiB peak
RSS.

## Packet 4a verification

`quicken::scaling::objective::KbObjective` builds the DIALS fit table from the
prepared observations: the fit rows are the suitable, scaling-selected
observations; each dataset's fit rows are stably sorted by ASU index; the joint
unique ASU list is lexicographically sorted; with `nblocks = min(nproc,
n_unique)` the per-ASU block boundaries come from DIALS' scan (boundaries at
`U[bounds[j]]` plus a terminal sentinel), and each block holds the per-dataset
fit-row positions. Rows carry `g = k·exp(B/(2d²))`, weight
`w = 1/(variance + (0.02·I)²)`, the group's Ih `Σ(gIw)/Σ(g²w)`, and residual
`I − Ih·g`. `evaluate` returns the total `Σ w·resid²` and the gradient in
DIALS' operation order (the per-row term in row order, then the Ih-derivative
term in block order with its touched-parameter tracking). The unit tests
compare the analytic gradient against central finite differences and check that
exact data (generated from the model itself) gives zero objective and gradient
at arbitrary relative scales.

The DIALS constructor's cold-start group-outlier pass removes rows before the
first fit, so the objective checkpoint includes those rows as dropped.
`tools/parity/cold_mask.py` lists the `suitable && initial_outlier` rows of
`run-1/prepared.npz` in refl-file coordinates, and the example's `--drop-mask`
flag applies that list. `--x <file>` evaluates at an arbitrary parameter
vector (JSON array) instead of the fixed-vector rule of the table above; the
rule's perturbation is applied through `run-1/slots.json` global indices.

Build the checkpoint example in the Rust build environment and compare the
saved 64- and 192-crystal cases:

```bash
set -o pipefail
pal=/pal/data/dls/ue_261126_SFX
bin="$pal/software/dials/experimental/dialsbin"
root="$pal/scratch/nickd/quicken-scale-parity-v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pixi run cargo test -p quicken --lib scaling::objective
pixi run cargo build -p quicken --example scale_objective
for dataset in ccp helsinki ccp-error-fit helsinki-error-fit; do
  f="$root/$dataset"
  mask="/tmp/$dataset-cold-mask.txt"
  "$bin/cctbx.python" tools/parity/cold_mask.py "$f" --out "$mask"
  for tag in initial perturbed; do
    extra=()
    [ -s "$mask" ] && extra+=(--drop-mask "$mask")
    target/debug/examples/scale_objective \
      "$f"/input-{0.expt,0.refl,1.expt,1.refl} \
      "$f"/run-1/initial-models.json "$f"/run-1/slots.json "$tag" "${extra[@]}" |
      "$bin/cctbx.python" tools/parity/compare_scale_objective.py "$f" "$f/run-1" "$tag" -
  done
done
```

The comparator compares in capture order — per-row `intensity, g, w, Ih,
residual, w·resid²` in Ih-table order, then per-group `Σ(gIw)` and `Σ(g²w)` in
joint ASU order — with exact HKLs, plus the header's `f`, gradient, gradient
norm and parameter vector, at `rtol=1e-9, atol=1e-8`. All eight comparisons
passed.

| Fixture | Fit rows | Groups | f (initial) | ‖g‖ (initial) | f (perturbed) | ‖g‖ (perturbed) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CcP | 16,758 | 12,626 | 562827.249216 | 55481.318156 | 561478.744713 | 55321.113648 |
| Helsinki | 23,184 | 19,509 | 353024.932707 | 22496.346096 | 352795.829144 | 22359.317201 |
| CcP error-fit subset | 48,432 | 24,739 | 2558584.460638 | 153563.846835 | 2556934.544057 | 153566.408524 |
| Helsinki error-fit subset | 69,219 | 45,245 | 1918586.865912 | 55393.578987 | 1920197.426909 | 55744.647392 |

## Packet 4b verification

`quicken::scaling::refinery::refine` wires the verified objective into
`quicken_index::lbfgs::minimise` — the scitbx LBFGS port, extended with a
per-accepted-step callback and scitbx' exact post-step order (callback,
traditional test, max-iterations, max-calls) — and matches the supported DIALS
stopping rules. After each accepted step the callback records a journal row
(`num_reflections`, `rmsd = √(f/n)`, objective, and the accepted parameter
vector) and then tests RMSD convergence, `|rmsdₙ₋₁ − rmsdₙ| / rmsdₙ <
0.0001` (DIALS' `rmsd_tolerance`; fewer than two rows never converges); the
traditional test (`‖g‖ ≤ 1e-5·max(1, ‖x‖)`, `min_iterations=0`) and the
iteration/call caps (unset in DIALS' settings) can also stop the run. The
journal row is recorded before the termination tests, so the last row is the
stopping step. The recorded stop reason is compared as an exact string.

The joint objective is exactly invariant under `k → c·k` for all datasets at
once (Ih scales as `1/c`, residuals are unchanged); B is gauge-invariant. The
refinery's gauge is pinned only by the optimizer path from the initial vector,
so the comparator fits the gauge `c = exp(mean(log k_quicken − log k_dials))`
across datasets and compares `k/(c·k_dials)` against 1, B directly, and the
per-row gauge-corrected `g` against 1.

The DIALS checkpoint's per-step parameter vectors needed a capture fix: the
multi-dataset APM's `set_param_vals` stores the refinery's live `x` flex by
reference, so the journal's `parameter_vector` cell aliased the live vector and
every saved row held the final vector (the immutable objective and rmsd cells
were unaffected). The capture now snapshots `x` inside
`callback_after_step`, which fires once per journal row, in order, at the
accepted point, and asserts one snapshot per row. With the fixed capture, a
live instrumented DIALS run of the CcP case reproduced the refinery's exact
trajectory — every step's objective and parameter vector, 16 steps, agreeing
to ~1e-6.

Build the checkpoint example in the Rust build environment and compare the
saved 64- and 192-crystal cases:

```bash
set -o pipefail
pal=/pal/data/dls/ue_261126_SFX
bin="$pal/software/dials/experimental/dialsbin"
root="$pal/scratch/nickd/quicken-scale-parity-v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pixi run cargo test -p quicken-index lbfgs
pixi run cargo test -p quicken --lib scaling::refinery
pixi run cargo build -p quicken --example scale_refine
for dataset in ccp helsinki ccp-error-fit helsinki-error-fit; do
  f="$root/$dataset"
  extra=()
  [ -s "/tmp/$dataset-cold-mask.txt" ] && extra+=(--drop-mask "/tmp/$dataset-cold-mask.txt")
  target/debug/examples/scale_refine \
    "$f"/input-{0.expt,0.refl,1.expt,1.refl} "$f"/run-1/initial-models.json "${extra[@]}" |
    "$bin/cctbx.python" tools/parity/compare_scale_refine.py "$f" "$f/run-1" -
done
```

The comparator asserts the step count and stop reason exactly, the row count
against DIALS' first journal row, and the initial parameter vector; per step
it checks `num_reflections` exactly and the objective, rmsd and parameter
vector at `rtol=1e-5, atol=1e-7`; finally the fitted predictions as described
above, in capture order. All four comparisons passed with gauge `c = 1.000000`
(the shared initial vector and deterministic LBFGS give the same trajectory),
and the stop reason in every case was
`RMSD no longer decreasing` followed by
`lbfgs minimizer stop: callback_after_step is True`.

| Fixture | Steps | Objective, first step → final step |
| --- | ---: | ---: |
| CcP | 16 | 513744.28 → 387996.72 |
| Helsinki | 10 | 335246.67 → 321780.25 |
| CcP error-fit subset | 17 | 2416971.01 → 1878486.83 |
| Helsinki error-fit subset | 6 | 1873164.04 → 1834291.31 |

## Packet 5a verification (norm-dev and E² rejection)

`quicken::scaling::outlier` ports the "simple" normalised-deviation rejection
— `SimpleNormDevOutlierRejection` (outlier_rejection.py:289) and its
weight-clamp helper `limit_outlier_weights` (scaling_helper.h:130). All three
entry points operate on the rows of an Ih-table-like table (`intensity`,
`g` the model scale, `weight`), with the symmetry groups given as a CSR whose
members are row indices in ascending order — the order DIALS accumulates the
group sums in.

`build_row_csr` builds that CSR from a row-to-group map, emitting each group's
members in ascending row order. `limit_outlier_weights` clamps each group's
member weights to `10.0 *` the group median, where the median is the scitbx
order statistic (the central value for odd group size, the mean of the two
central values for even) and the comparison is strict (`>`).
`norm_dev_outliers` runs the "simple" pass: per group it sums `w·g·I` and
`w·g²` over **all** members including the test row (this is what distinguishes
"simple" from the leave-one-out "standard" method), then per row computes
`(I − g·ΣwgI/Σwg²) / √(1/w + (g/Σwg²)²)`, sets it to 1000 where `Σwg²` is zero,
and marks a row an outlier when `|·| > zmax`. The six unit tests cover the
CSR member order, even/odd medians, per-group strict clamping, the lone-member
case, and an obvious deviant.

The cold-start pass applies per cold dataset (`cold_start_mode=dataset`, the
default): one pass per cold dataset over that dataset's own suitable rows, with
that dataset's own unit cell and ASU entry — DIALS' `SingleScaler` semantics. An
E² failure for a dataset keeps that dataset's norm-dev mask rather than
aborting the run (mirroring `determine_Esq_outlier_index_arrays`). The
alternative, `cold_start_mode=joint`, runs one pass over all suitable rows
(quicken's previous behaviour, all-cold input only); it exists as the A/B
vehicle for the two cold-start modes (issue #2). Warm datasets get no
cold-start pass either way (and start with no outliers; see the end-to-end
section).

The weight is the raw Ih-table weight at each pass: the cold-start single pass
applies the basic error model first (`w = 1/(var + (0.02·I)²)`); the joint
multi passes before the error-model fit use `w = 1/var`. The capture
(`scale_pal.py capture5a`) records, per rejection round, the Ih-table state —
row keys, group id, intensity, `g`, weight, variance, `zmax`, `emax`, scope —
to `outlier-pass-N-input.json`, and DIALS' own norm-dev, E², union, subset,
active and groups-emptied masks to `outlier-pass-N.json`. The comparison runs
the `scale_outlier` example on each input and set-compares the emitted mask
against the DIALS mask.

This subdivision reproduces the **norm-dev** component. The per-pass
outlier mask DIALS records is the **union** of the norm-dev and the E²
(`emax`) rejections; the E² component and the derived active/groups-emptied
masks were the remaining 5a work, and are now done (see "Remaining
work" below).

Build the checkpoint example in the Rust build environment and compare the
saved 64- and 192-crystal cases:

```bash
set -o pipefail
pal=/pal/data/dls/ue_261126_SFX
bin="$pal/software/dials/experimental/dialsbin"
root="$pal/scratch/nickd/quicken-scale-parity-v1"
pixi run cargo test -p quicken --lib scaling::outlier
pixi run cargo build -p quicken --example scale_outlier
for dataset in ccp helsinki ccp-error-fit helsinki-error-fit; do
  "$bin/cctbx.python" tools/parity/compare_scale_outlier.py \
    "$root/$dataset/cap5a" target/debug/examples/scale_outlier
done
```

The comparator set-compares the emitted `norm_dev`, `e2`, `union`, `subset`,
`active` and `groups_emptied` masks against DIALS' on every captured
rejection round (cold-start single per dataset for cold inputs, and the
joint multi passes). All matched exactly — every mask on every pass, all
four fixtures:

| Fixture | Rejection rounds | norm-dev | E² | union | subset | active | groups-emptied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CcP | 67 | 67 | 67 | 67 | 67 | 67 | 67 |
| Helsinki | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| CcP error-fit subset | 195 | 195 | 195 | 195 | 195 | 195 | 195 |
| Helsinki error-fit subset | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

One implementation note: the E² path builds the miller array from the
**unscaled** Ih-table intensities — `as_miller_array` divides the table
`intensity` by the model scale (`inverse_scale_factor`), so the Rust
`e2` entry point takes `intensity / g` per row, exactly as
`Ih_table._reflection_table_to_iobs` does (Ih_table.py:851).

## Packet 5b verification (error model)

`quicken::scaling::error_model` ports the DIALS basic error model
(`BasicErrorModel`, `ErrorModelBinner`, `calculate_sorted_deviations`,
`ErrorModelRefinery` and `update_variances`) for the stills path:

- **Stills filter** (`filter_unsuitable_reflections_stills`): partiality
  `> min_partiality` (strict) → I/√variance `>= min_Isigma` (strict) →
  `Ih * g * partiality > min_Ih` (strict) → `|delta_hl| < 6.0` (strict, using
  sigmaprime `[1.0, 0.0]` and post-stage-3 multiplicities) → multiplicity
  `>= min_multiplicity` (recomputed over survivors, strict) → the 250-reflection
  minimum, whose failure message is reproduced exactly:
  `Insufficient reflections (N < 250) to perform error modelling.` The final
  table carries the per-row multiplicity and internal group id (position in
  the sorted unique original group ids).
- **Binner** (`ErrorModelBinner`): scaled `Ih` (`ih * g * partiality`),
  log-spaced bin bounds on ln(ih) with the same nudge rule for sparse bins and
  deletion of bins with fewer than `min_per_bin - 5` members; the post-nudge
  means (or, when bins are deleted, the means recomputed over the new bounds)
  and `bin_variances` at the current a/b. `calc_bin_variances` uses
  `sum(delta^2)/n - sum(delta)^2/n^2`.
- **Refinement** (`ErrorModelRefinery`): `calculate_sorted_deviations` cuts
  the central bulk with `norm_cdf(±1.5)`, ceiling the bin count at `n_bins`;
  then 50 cycles of refine-a → refine-b with `avals` convergence at 1%, then
  (when converged and the final a is > 0.4) an extra a-refine, else the fixed
  `[1.0, 0.02]` fallback with a fresh b-refine. Each LBFGS run mirrors DIALS'
  `SimpleLBFGS` stopping rules — including the descent-direction swallow
  (`crates/index/src/lbfgs.rs`: `Failure::Other` whose message is the descent
  direction message is treated as a soft stop when `traditional(&x_min, &g,
  1e-5)` passes). The normal CDF/PPF are `libm::erfc` and Acklam's rational
  approximation with one Newton refinement (~1e-12 vs scipy). `update_variances`
  is `a^2 * (var + (b*I)^2)`; the output side additionally multiplies by
  `1 + sqrt(isfv)/g` when the crystal's variance-covariance matrix is non-zero.
- **Global weights** (the `global_Ih_table.update_weights` call): `1 /
  sigmaprime` per row, with the same model.

The capture (`scale_pal.py capture5b`) records, per `perform_error_optimisation`
pass, the fresh Ih-table input (per-row key, group id, intensity, variance, `g`,
`ih`, partiality, min_partiality, `use_stills_filtering`, `n_bins`, `min_Isigma`,
`min_multiplicity`, `min_Ih` and the initial a/b) to `error-pass-N-input.json`,
and DIALS' post-fit state — final a/b, n_filtered, binned outputs, sortedx/sortedy
and the filtered-row keys (via the filtered table's retained `loc_indices`,
mapped back per dataset) — to `error-pass-N.json` / `.npz`. The output-side
state (per-scaler intensity, variance before/after, inverse-scale-factor
variance, `g`, outlier flags, var-cov non-zero count and the final error
model) is recorded to `error-output-input.json` / `.npz`. `scale_error.rs`
consumes the capture: `fit` runs the input through the Rust error model and
prints the same checkpoint as JSON; `output` re-applies the final model to the
captured per-scaler variances and global weights.

The comparator (`tools/parity/compare_scale_error_model.py`) compares, for
every pass with status `ok`: status, final a/b (`rtol=1e-5, atol=1e-7`),
n_filtered, bin boundaries/counts/means/variances/initial variances,
sortedx/sortedy (`rtol=1e-5`), and the filtered row keys and internal group
ids (exact match). Failed passes are compared on status and the exact error
message. The output side compares the per-scaler adjusted variances for every
scaler (`rtol=1e-5, atol=1e-7`) and, when present, the global weights. The
echoed outlier-after flags are reported informationally — the output-side
masks are not reconstructed by the example (they are compared exactly in
packet 5a).

Two capture-side bugs were fixed while landing this packet: `_record_pass`
indexed the input keys with the filtered table's `loc_indices` — which are
per-dataset local indices, not block-row positions — so the recorded keys for
non-first-dataset rows were wrong; and the comparator read sortedx/sortedy —
which live in the per-pass npz, not the pass JSON — from the wrong source.

Build the checkpoint example in the Rust build environment and compare the saved
64- and 192-crystal cases:

```bash
set -o pipefail
pal=/pal/data/dls/ue_261126_SFX
bin="$pal/software/dials/experimental/dialsbin"
pixi run cargo test -p quicken --lib scaling::error_model
pixi run cargo build -p quicken --example scale_error
for cap in /tmp/cap5b-ccp /tmp/cap5b-helsinki \
           /tmp/cap5b-ccp-error-fit-fixed2 /tmp/cap5b-helsinki-error-fit-fixed2; do
  "$bin/cctbx.python" tools/parity/compare_scale_error_model.py \
    "$cap" target/debug/examples/scale_error
done
```

All four fixtures pass:

| Fixture | Fits | checks |
| --- | ---: | ---: |
| CcP error-fit subset | 2 ok | 219/219 |
| Helsinki error-fit subset | 2 ok | 219/219 |
| CcP | 2 failed (81 < 250) | 68/68 |
| Helsinki | 2 failed (42 < 250) | 68/68 |

The failing-fit fixtures record DIALS' exact `ValueError`
(`Insufficient reflections (N < 250) to perform error modelling.`) and match
it byte-for-byte, along with every output-side adjusted variance for the 64
scalers each. The outlier-flag echo diverges informationally on a handful of
rows (2/46,912 CcP, 6/94,860 Helsinki, 3/142,686 CcP error-fit,
14/290,531 Helsinki error-fit — DIALS' own `_set_outliers` re-sets
suitable∩outliers after the adjustment; masks are compared exactly in
packet 5a).

## End-to-end pipeline verification

`quicken::scaling::pipeline::scale` runs the pass sequence; `quicken scale`
wraps it with input and output. `output.checkpoints=<dir>` writes every
refinement pass, outlier round and error-model fit as JSON
(`crates/quicken/src/commands/scale_checkpoint.rs`).
`tools/parity/compare_scale_pipeline.py <fixture> <out>` compares them, in
pipeline order, with the DIALS captures of the same full run:

- `cap5a/` (`scale_pal.py capture5a`): every outlier round. Checks the scope,
  row keys (exact), weights (rtol 1e-12), g, and the outlier mask (exact).
- `capfits/` (`scale_pal.py capturefits`): every joint refinement pass. Checks
  the fit rows in Ih-table order (exact) and their weights (rtol 1e-12), the
  starting vector, the step count and stop reason (exact), each step's
  objective and parameters, and the final vector.
- `run-1/`: the final error model and `scaled.refl`. Checks row keys and
  flags (exact), then `inverse_scale_factor` and
  `intensity.scale.value/variance`, then the column set (exact) and every
  other column (rtol 1e-12; integer columns and NaN patterns exact).

Fitted values use rtol 1e-5 / atol 1e-7. `tools/parity/verify_all.sh` runs
this as its last step. The `capfits` captures came from a local DIALS build
that reproduces every `run-1/scaled.refl` to ≤1e-13 relative.

All five fixtures pass every check (2026-12-05). The worst relative
differences in the scaled outputs:

| Fixture | Checks | `inverse_scale_factor` | `intensity.scale.variance` | Final (a, b) |
| --- | ---: | ---: | ---: | ---: |
| CcP | 411 | 2.4e-13 | exact | exact (fits failed: default model) |
| Helsinki | 85 | 9.7e-16 | exact | exact (fits failed: default model) |
| CcP error-fit | 1057 | 1.1e-12 | 1.0e-13 | 6.3e-14 |
| Helsinki error-fit | 82 | 6.0e-14 | 3.5e-14 | 1.8e-14 |
| CcP partials | 415 | passes | passes | passes |

### Combined partials

The PAL stills have no `partial_id`, so DIALS' `sum_partial_reflections`
never runs on them. `ccp-partials` is a synthetic fixture made from `ccp` by
`tools/parity/make_partials_fixture.py`. It adds a unique `partial_id` and
synthetic `intensity.prf.*` columns, then splits rows into 2 or 3 parts that
share an id. The cases are: plain two- and three-part groups; parts not combined
(variance −1, profile variance 0, partiality 0.995, or another experiment);
parts or representatives below the 0.25 partiality cut; and profile
intensities that are all zero. `verify_all.sh` runs its preparation, grouping,
end-to-end and merge checks. Its DIALS references (`run-1`, `cap5a`,
`capfits`, the merge) come from the local DIALS build.

What DIALS writes, and quicken now matches:

- Absorbed rows are deleted. The representative (the group's first row in
  input order) carries the summed `intensity.sum.*` and `partiality`, and
  `intensity.prf.*` weighted by (I/σ)². When the weights sum to zero, it gets
  intensity 0 and the summed variance.
- `original_index` is the row's position in its experiment's table *before*
  combination: DIALS numbers the rows in `filter_bad_reflections` and keeps
  the numbers after deleting absorbed rows. So `original_index` has gaps.
- Every input column is kept (`clean_reflection_table` keeps the scaler's
  initial keys), including `partial_id` and any column quicken doesn't read.
  quicken only rewrites `flags`, `id`, `imageset_id`, `original_index` and the
  scaled columns. A `shoebox` column is not copied.

Two pipeline faults surfaced in this check. Neither shows up in the
per-packet comparators, because those feed each packet DIALS' own inputs.

- **Warm input outlier flags.** DIALS' `prepare_input` (algorithm.py:148)
  unsets `bad_for_scaling`, including `outlier_in_scaling`, on every input row,
  so a scaled (warm) model starts with no outliers. Commit `ed08561` had made
  quicken keep the input flags. That dropped 6 Helsinki rows (14 in the
  error-fit fixture) from the first fit, broke the packet 2 and 4b Helsinki
  checks, and caused the error-fit inverse-scale gap of up to 1.8e-4 that was
  earlier put down to summation order.
- **Third-round weights after a failed error fit.** DIALS reweights the global
  Ih table with the scaling model's error model even when the fit fails
  (then it is the reset default, a=1, b=0.02). quicken used inverse-variance
  weights. CcP and Helsinki fail the fit and have the same masks either way.
  The `pipeline` unit test
  `third_round_uses_default_error_model_after_a_failed_fit` pins it.

## Packet 6 verification (outputs and merge)

`verify_all.sh` runs `dials.merge` on each fixture's quicken outputs with
`combine_partials=False`, `partiality_threshold=0.25` and
`r_free_flags.generate=False`, as in the replay commands above. Then
`tools/parity/compare_scale_merge.py <run-1> <out>` compares the result with
`run-1`. It matches `merged.mtz` columns by HKL (rtol/atol 1e-5, exact NaN
pattern), and checks the cell and space group exactly. It compares
`merge.json`'s `merging_stats` and `merging_stats_anom` per shell and overall
(atol 1e-4). The `scaled.refl`/`scaled.expt` side is the end-to-end check
above.

Results on 2026-12-05, with the local DIALS build, after the end-to-end
fixes. Every check marked "pass" is strict:

| Fixture | merged.mtz | merge.json |
| --- | --- | --- |
| CcP | pass (all columns) | pass |
| CcP error-fit | pass (all columns) | pass |
| CcP partials | pass (all columns) | pass |
| Helsinki | intensity columns pass; F/SIGF/DANO columns differ | completeness differs in 2 shells; the rest pass |
| Helsinki error-fit | intensity columns pass; F/SIGF/DANO columns differ | completeness differs in 2 shells; the rest pass |

"Intensity columns" means IMEAN, SIGIMEAN, I(±), SIGI(±), N, N(±). The
Helsinki differences come entirely from the crystal model in the `.expt`, not
from scaling. quicken passes the input `real_space_a/b/c` through verbatim.
DIALS re-derives them in `Crystal.to_dict` (`A = sqr(get_A()).inverse()`),
which changes them by a few ULPs (≤2e-14 relative on Helsinki error-fit).
`dials.merge` amplifies that: reflections at resolution-shell boundaries change
shell, which shifts the French-Wilson F/SIGF/DANO (up to ~8% relative) and
shell completeness (≤3e-3 percentage points). The evidence, on both Helsinki
fixtures:

- `dials.merge` of quicken's `scaled.refl` with DIALS' `scaled.expt` matches
  the same-version DIALS merge of `run-1` in all 107 checks.
- DIALS' own `scaled.refl` with only the crystal vectors swapped for quicken's
  reproduces the full set of differences.
- The same columns and shells differ between DIALS versions. The local build
  merging `run-1`'s own outputs differs from `run-1`'s 3.dev.1587 merge in the
  same way and by a similar amount (F up to 7.0e-2 relative on Helsinki
  error-fit).

`verify_all.sh` therefore passes
`--informational F,SIGF,F(+),SIGF(+),F(-),SIGF(-),DANO,SIGDANO,completeness`.
These items are still printed, but they do not fail the run. Reproducing
DIALS' re-derivation in quicken's writer would only match one DIALS version's
arithmetic, so the vectors stay verbatim. The CcP crystal vectors differ by
ULPs as well (548 of 576 vectors, ≤1.2e-14 relative on CcP error-fit). No CcP
reflection lands close enough to a shell boundary to flip, so the CcP merges
match exactly.

- The output variance adjustment is DIALS' `a²(v + (bI)²)` with no
  fractional-error term: `SimpleLBFGS` never calls `calculate_esds`, so the
  variance-covariance matrix is empty.
- The expt-level scaling-model comparison covers only `scale`/`decay`; the
  error model lives in `configuration_parameters`, which the end-to-end check
  compares.

## Packet 7: full Helsinki (PAL)

Run on 2026-12-06 at `43aed0f` (release, static HDF5 2.2.0, AVX2, PAL UI node
`pal-ui-el7`). The full report, every command and the outputs are in
`scratch/nickd/quicken-scale-packet7-helsinki/` (`REPORT.md`).

- **Job.** `Helsinki-ff06e06e` (the table at the top) was evicted 4.5 h into its final
  scale and has no scaled output. The completed job is **`Helsinki-fbb0cc06`**: the same
  xia2 command on re-integrated runs 776–787, with 72,856 crystals and DIALS
  3.dev.1587-g9d87d99. Inputs are its 72 `reindex/processed_{0..71}` pairs in numeric order.
- **Settings.** The final scale's PHIL diff matches quicken's defaults. There is no
  resolution cut and nproc=8. No command-line parameter is needed.
- **Result.** `compare_scale_full.py` finds no hard failure. The identifier set (72,856)
  and the row keys (118,840,990) match exactly, and flags match on every row
  (outlier_in_scaling 270,642, excluded_for_scaling 2,214,527, scaled 116,355,822). The
  fitted values have none beyond budget. Medians: relative `inverse_scale_factor` 1.6e-10,
  maximum 1.5e-6 (k = 0.004; absolute |Δk| ≤ ~1e-8). Error-model a/b differ by 6.5e-11 and
  1.0e-10. `intensity.scale.variance` differs by a uniform 1.2–1.3e-10, and
  `intensity.scale.value` is identical.
- **Time and memory.** quicken took **25 min 44 s wall and 28.5 GiB peak RSS** on one
  core: ~251 B per observation, against ~520 B/obs on the two-pair fixtures. The
  provisional ≤45 min / 64 GiB target is met. DIALS' step 5 took **5,322.7 min** on a
  20-CPU worker, with the job's sampled RSS reaching ~209 GB. Its internal `run()` was
  183,915 s, of which the three refinement passes took 6,503 s (3.5%).
  quicken stages: prepare 77 s, grouping ("cold-start" label) 242 s, passes 152/154/170 s,
  outlier rounds 45–48 s, error fits 129/87 s, writing outputs 380 s.
- **Where DIALS spends it.** Profiles on 1, 2 and 4 pairs show that Ih-table construction
  dominates: `Ih_table.__init__` concatenates each dataset's rows onto the growing pandas
  block, which is superlinear in the number of crystals. It is 78% of DIALS' time at 4
  pairs. LBFGS, outlier rejection and per-crystal setup grow linearly.
- **Output size.** quicken's `scaled.refl` is 29.3 GB against DIALS' 24.2 GB, with the same
  columns. quicken chunks vector columns `(n, 3)` and DIALS `(n, 1)`, and the interleaved
  components compress worse (since fixed: scale plan, item 12). Each column is also stored
  in one run per input pair rather than contiguously, which halves cold parallel reads of
  the merge columns (merge parity doc, packet 8; scale plan, item 12).
- **Merge: pass.** `dials.merge` (3.dev.1589, `partiality_threshold=0.25
  combine_partials=False r_free_flags.generate=False`) of DIALS' and of quicken's output
  (`merge-dials/`, `merge-quicken/`), compared by `compare_scale_merge.py merge-dials
  merge-quicken --informational F,SIGF,F(+),SIGF(+),F(-),SIGF(-),DANO,SIGDANO,completeness`:
  all 108 checks pass, and none of the informational items differs. Unlike the Helsinki
  fixtures (packet 6), no reflection changes shell, so F/SIGF/DANO and completeness match
  too. Largest MTZ differences: IMEAN 1.4e-4 relative (9.8e-4 absolute, float32 rounding),
  SIGIMEAN, F and SIGF 1.2e-7, DANO 9.5e-7 absolute. Both suggest 1.75 Å. Each merge took
  ~9.7 h and 125.6 GiB. `quicken merge` of the two outputs agrees the same way (108
  checks, the split-dependent statistics informational) in 13–15 s each: merge parity
  doc, packet 8.

## Packet 7: full CcP (PAL)

Run on 2026-12-07 at `ecb3bc0` (release, static HDF5 2.2.0, AVX2, PAL UI node
`pal-ui-el7`). The full report, every command and the outputs are in
`scratch/nickd/quicken-scale-packet7-ccp/` (`REPORT.md`).

- **Job.** `CcP_Fe4_Compound_1-a728feb4` (table at the top), DIALS 3.dev.1587-g9d87d99.
  The inputs DIALS scaled are not on disk. `scale_pal.py prepare` reconstructs the 305
  slices (21,160 crystals) and `scale_pal.py materialise` writes them (19,920,354 rows).
  Their identifiers are DIALS' `scaled.expt` identifiers in the same order.
- **Settings.** The regenerated PHIL diff is identical to the one in `dials.scale.log`,
  and equals quicken's defaults. No command-line parameter is needed.
- **Result.** `compare_scale_full.py` finds no hard failure. Identifiers, row keys and
  every flag match (outlier_in_scaling 1,028, excluded_for_scaling 688,924, scaled
  19,230,402), `intensity.scale.value` is identical, and 1,193 rows are excluded below
  inverse scale 0.001 in both. The fitted values differ more than on Helsinki: k by a
  median 5.1e-7 relative (max 3.5e-4, k near 0), B by ≤ 3.8e-6 Å² absolute, error-model
  a by 3.75e-6 and b by 3.2e-5, the output variance by 7e-6 to 5.6e-5. Beyond the fixture
  budget: k for 35 crystals, B for 296 (|B| median 0.018 Å², where rtol 1e-5 is
  meaningless), b, and the variance on 1.7M rows.
- **The differences are rounding.** quicken with `scaling_options.nproc=7` (a different
  block split of the Ih table, so a different summation order and nothing else) differs
  from quicken's default run by the same amounts: k median 6.0e-7 (max 4.1e-4, 38 beyond
  budget), a 3.8e-6, b 3.2e-5, variance on 1.7M rows; flags identical. Its final error
  model is closer to DIALS' than the default run's. The first error fit agrees between
  the two runs to 2.5e-10, so the spread grows in pass 3 (DIALS: 27 LBFGS steps, against 22
  and 13) and the second error fit, where b (0.073) is weakly determined. A full cold
  scale is therefore fixed by rounding at ~1e-6; the 192-crystal cold fixture agrees to
  1.1e-12 and warm Helsinki to 1e-10.
- **Time and memory.** quicken took **4 min 11 s wall and 5.0 GiB peak RSS** on one core
  (~265 B per observation). DIALS' step took **353.5 min** on a 20-CPU worker (`run()`
  13,373 s, of which refinement 2,464 s), with ~34 GB sampled RSS. quicken stages:
  prepare 10 s, grouping 23 s, passes 34/19/38 s, outlier rounds 6–7 s, error fits 25/22
  s, writing outputs 58 s.
- **Merge.** quicken merge of DIALS' scale matches xia2's full and cut merges in every
  intensity and amplitude column (merge parity doc, packet 8). Merges of quicken's and
  DIALS' scales differ in IMEAN, I(±), their σ and the split-independent ⟨I⟩, ⟨I/σ⟩ and R
  factors by ~1e-5 relative (17 of 108 checks at rtol 1e-5). Merges of quicken's
  nproc=8 and nproc=7 scales fail the same 17 checks by the same amounts, so this too is
  the scale's rounding spread. No standalone `dials.merge` was run for CcP.

## Packet 8b: scaling against a data reference

Captured on the development machine (aarch64 Linux, DIALS conda build in `/home/nickd/dist`) with
`tools/parity/scale_reference.py capture`, which runs `ScalingAlgorithm` with
xia2's reference settings (see the [plan](quicken-scale-plan.md#packet-8-scaling-against-a-reference)).
Fixtures are under `$QUICKEN_PARITY_ROOT/fixtures/<case>/reference/<run>-1/`.
quicken is run on the same `input-{0,1}` pairs with
`scaling_options.reference=<file> output.checkpoints=<dir>`, then:

```bash
source /home/nickd/dist/dials
cctbx.python tools/parity/compare_scale_full.py $fixture/reference/$run-1 $out
cctbx.python tools/parity/compare_scale_reference.py $fixture/reference/$run-1 $out/ck
```

`compare_scale_reference.py` checks the resolved `small_scale_cutoff`, every
per-crystal fit (crystal, rows, intensities, reference Ih and BASIC weights exact;
error-model weights and parameters to rtol 1e-5), the cold-start masks, the three
rounds against the reference and the error models.

| Case | Crystals | Cutoff | Fit rows | Outlier rounds | Final flags | max rel k / B |
| --- | ---: | --- | --- | --- | --- | --- |
| CcP vs merged MTZ (I(±) → mean) | 64 | exact | exact | exact | exact | 9e-12 / 9e-10 |
| CcP vs IMEAN | 64 | exact | exact | exact | exact | 2e-10 / 2.5e-7 |
| CcP vs F (as F²) | 64 | exact | exact | exact | exact | 1e-12 / 2e-11 |
| CcP vs anomalous MTZ | 64 | exact | exact | exact | exact | 9e-12 / 9e-10 |
| CcP error-fit vs merged | 192 | exact | exact | exact (1 cold-start row, below) | exact | 4e-12 / 1.4e-10 |
| Helsinki vs merged | 64 | exact | exact | exact | exact | 5e-11 / 4.6e-8 |
| Helsinki error-fit vs merged | 192 | exact | exact | exact | exact | 1e-12 / 2e-11 |

Fitted error models agree to 2e-13. Against a reference the per-crystal fits run on
`--nproc` threads, and the outputs are identical for 1 and 7 threads. (Joint scaling
is still single-threaded; it warns when `nproc > 1`.)

What it took to make the reference table bit-exact (checked against the captured
`reference.npz`, all four CcP files and Helsinki):

- DIALS squares σ with `flex.double ** 2`, i.e. libm `pow(σ, 2)`, which glibc
  rounds differently from `σ·σ` for some σ. quicken calls `powf` with an opaque
  exponent (LLVM otherwise rewrites it to a multiply).
- cctbx's `merge_equivalents_obs` (mean of I(+)/I(−)) is compiled with fused
  multiply-adds on aarch64 (GCC and clang contract by default): `af::sum_sq` of the
  weights and the `Σv·w` accumulation are FMAs, the squared deviations and the
  variance denominator are not. quicken uses `mul_add` there. An x86-64 DIALS build
  without FMA differs from these captures in the last bit.

The one cold-start difference (CcP error-fit, crystal 67, row (0, 118793)) is an E²
(`emax`) decision on a lone-member group. quicken flags it, as DIALS does on PAL
(x86-64, `cap5a` pass 67); this machine's DIALS does not. The joint path is the same
code. It does not change the final flags.

## Packet 8c: scaling against a model reference (PDB)

The same captures and comparators as 8b, for `2cyp-reset.pdb` (PDB 2CYP re-set to the
fixture's axes). `verify_all.sh` runs them all. The model path is checked in parts and
then end to end:

| Part | Check | Result |
| --- | --- | --- |
| PDB reading (`reference::pdb`) | `compare_reference_structure.py` vs `xray_structure_simple()` + Sasaki | 2CYP (2609 atoms) and six synthetic files (special positions in P2, C2, P6₁22, H3; ANISOU; SCALEn with and without translation; charges; H/D; blank elements): types and multiplicities exact, sites ≤ 2e-16 |
| F_calc (`reference::fcalc`) | `gen_fcalc_oracle.py` vs mmtbx `f_calc` | grid, u_base/u_extra, ρ cutoff and every sampling box identical; ΔF/max\|F\| ≤ 9e-16 on 2CYP and 12 synthetic cases |
| F_mask (`reference::mask`) | `gen_fmask_oracle.py` vs mmtbx `f_mask()` | mask grid and every grid point's solvent/protein assignment identical; ΔF/max\|F\| ≤ 1.5e-15 on 2CYP and 6 synthetic cases |
| F_model, I | `scale_reference.py intensities` | `k_mask = k_sol·exp(−b_sol·s²)`, `I = \|F_calc + k_mask·F_mask\|²` to 8e-16 |
| d_min, wavelength | log vs capture | identical (1.4508163512635606 Å, 1.3041856288909912 Å); 75 947 reference rows, as DIALS |

End to end (`compare_scale_full.py`, `compare_scale_reference.py`):

| Case | Crystals | Cutoff | Reference Ih (rtol) | Outlier rounds | Final flags | max rel k / B |
| --- | ---: | --- | --- | --- | --- | --- |
| CcP vs 2CYP | 64 | exact | ≤ 1e-9 | exact | exact | 7e-11 / 6e-11 |
| CcP error-fit vs 2CYP | 192 | exact | ≤ 1e-9 | exact (the 8b cold-start row) | exact | 2e-10 / 9e-9 |

The model Ih is not bit-exact (cctbx's aarch64 build fuses multiply-adds in the
samplers), so the comparator takes it to rtol 1e-9. The error-fit model's `b`
parameters are ~1e-11 (at the noise floor) and agree to 3e-17 absolute. A run,
model intensities included, takes 0.4 s (64 crystals) and 0.8 s (192) in release.

Version note: cctbx interpolates the F_calc exponent table linearly only since
commit 64044c9514 (2026-11-19). Older cctbx builds use the nearest table entry and
differ from quicken by about 1e-5 in F_calc.

## Remaining work

The norm-dev, E² (emax) rejections and the error model above are complete
and verified. What is **not** yet done, in dependency order.

### 5a — E² (`emax`) rejection (done)

The per-pass mask DIALS records is the **union** of the norm-dev and the E²
rejections. Across the four fixtures the captured per-pass totals are:

| Fixture | norm-dev | E² | union |
| --- | ---: | ---: | ---: |
| CcP | 3 | 6 | 9 |
| Helsinki | 0 | 18 | 18 |
| CcP error-fit | 20 | 24 | 41 |
| Helsinki error-fit | 0 | 44 | 44 |

For the Helsinki cases the norm-dev pass rejects **nothing** — every outlier
is an E² rejection. Both components are now reproduced and match DIALS
exactly (see the Packet 5a table above).

The E² path is DIALS' `determine_Esq_outlier_index_arrays`
(outlier_rejection.py:80): `as_miller_array(unit_cell)` →
`quasi_normalisation` → reject rows where the quasi-normalised E² `> emax²`
(strictly; emax=10 → 100). The full chain below was reimplemented in Python
and compared **bit-exactly** (==, not ≈) against compiled cctbx-base 2026.10
with 0 mismatches (the ULP checklist at the end is the porting reference).

- **Unit cell (the hard part).** `as_miller_array`
  (Ih_table.py:836, `_reflection_table_to_iobs`) builds a `miller.set` from
  the table's **`asu_miller_index` column** (the packet-3 ASU map — the same
  one `quicken_index::scale_asu` reproduces) with
  `anomalous_flag=False`, under
  `crystal.symmetry(unit_cell, space_group,
  assert_is_compatible_unit_cell=False)`. `crystal.symmetry` is a Python
  class whose default `force_compatible_unit_cell=True` replaces the cell
  with `space_group().average_unit_cell(unit_cell)` — the
  **symmetry-averaged** cell, *not* the input cell (e.g. an orthorhombic
  group averages the angle cosines to exactly 0). Every downstream
  `d_star_sq` — the bin limits' padded range *and* the interpolation x —
  uses this averaged cell, so the Rust needs the **per-crystal unit cell**
  (from the expt) and the space group, and must reproduce the averaging
  chain (bit-exact):
  `G_avg = Σ_{op in smx_ order} tensor_transpose_transform(G, R)` (R the exact
  ±1/0 rotation; each of the 9 `ctt` terms a left-to-right 3-term dot) then a
  single `/n_ops`; `a=sqrt(G[0])`…, `alpha = acos((G[5]/b)/c)/pi_180` (note
  the `(G[5]/b)/c` division order); the **reciprocal** metric is built from
  reciprocal **parameters** (Kleber) with `r_cos = cos(acos(raw))` applied to
  the radian value (not `rad_as_deg`); `pi_180 = atan(1.)/45`,
  `rad_as_deg = x/pi_180`. Then
  `d_star_sq(h,k,l) = h²r[0]+k²r[1]+l²r[2]+2hk·r[3]+2hl·r[4]+2kl·r[5]`
  (left-to-right; = 1/d²).
- **`quasi_normalisation`** (dials/util/normalisation.py:7):
  `work = intensities.deep_copy()`; `work.data[work.data<0] = 0`;
  `n_refl_shells` = 20 if size>20000, 15 if >15000, else 10;
  `q = work.d_star_sq().data()` (from the averaged cell);
  `qmax,qmin = max,min`; `span=qmax-qmin`; `qmax += span*1e-6`;
  `qmin -= span*1e-6`; `step=(qmax-qmin)/n_refl_shells`;
  `setup_binner_d_star_sq_step(d_min=d_star_sq_as_d(qmin),
  d_max=d_star_sq_as_d(qmax), step, auto_binning=False)`;
  `N = intensity_quasi_normalisations()`; return `intensities.data()/N` —
  the division is on the **original** intensities, not `work`;
  `d_star_sq_as_d(q) = 1/sqrt(q)`.
- **binning** (cctbx/miller/bins.cpp:90): `qmin = 1/(d_max²)`,
  `qmax = 1/(d_min²)` (with `d_min/d_max` the padded d-values); limits are
  `qmin + k*step` for `k = 0,1,2,…` (recomputed per k, not accumulated) until
  `>= qmax`. A limit is `1/(d*d)` with `d = 1/sqrt(padded_q)`, so it can be
  **1 ULP off** from the padded q. A reflection with value q goes to bin 0 if
  `q < limits[0]`, else the smallest `i≥1` with `q < limits[i]`, else
  overflow; the 1e-6 padding guarantees 0 overflow.
- **`intensity_quasi_normalisations`** (cctbx/miller/__init__.py:3986, power 1):
  `epsilons = space_group().epsilon(indices)` — a **pure integer** count
  (sgtbx/miller.cpp:132) over the smx_ table: `1 + #{i ≥ 1 : op_i maps
  h→h, or (centric) h→−h}`. Two traps: (1) the C++ applies
  `miller_index * smx_[i].r()` with the index a **row vector**, i.e. the
  operation applied to `h` is **Rᵀ** — `hr[j] = Σ_k h[k]·R[k][j]`; for
  groups whose rotations are all symmetric (P1, D2, D2h) this coincides
  with R, but for e.g. hexagonal groups it differs (R3₂ (100): the row
  convention gives 1, the naive R convention gives 2); (2) the smx_ table
  holds the **representative** rotation matrices (`n_smx =
  order_z/(n_ltr·f_inv)` — for centric groups one of each Friedel pair,
  which is why the centric `h→−h` branch exists); Python's `sg.smx()` is
  exactly that table. For each real bin `i` in `1..n_bins_used`
  **inclusive** (empty or not): `v[i] = mean(I[i]/epsilons[i])` where
  `flex.mean(x) = (x[0]+…+x[n-1]) * (1.0/n)` (sequential sum, then
  **multiply by the reciprocal**, not divide), and `0.0` for an empty bin;
  then `N = binner().interpolate(v, 1)`.
- **`interpolate`** (cctbx/miller/bins.h:193, power 1) — **in `sqrt(q) = 1/d`
  space, not q-space** (`d_star_to_the(q,1) = sqrt(q)`). It runs over the
  **binner's own** `miller_indices_` (the set's ASU indices) and
  `unit_cell_` (the averaged cell): `x = sqrt(d_star_sq(unit_cell_,
  miller_indices_[i]))`; `i_bin` is the **precomputed** `bin_indices_[i]`
  (bins.cpp:144: built at setup by `get_i_bin` on the set's own d_star_sq —
  *not* an on-demand re-binning of the raw hkl); `c = centre[i_bin-1]`
  (0-based); `l_bin = max(i_bin-1, 1) if x < c else i_bin`; `s_bin =
  min(l_bin+1, n_bins_used)`; `l_bin = s_bin-1`; `N[i] =
  linear_interpolation(x, ctr[l_bin-1], ctr[s_bin-1], v[l_bin-1],
  v[s_bin-1])`. Bin centres: `a = sqrt(limits[0])`; per bin `b =
  sqrt(limits[i])`, `centre = a + (b-a)/2` (**`a+(b-a)/2`, not `(a+b)/2`**),
  then `a = b`.
- **`linear_interpolation(x,x1,x2,y1,y2)`** (scitbx/math/linear_interpolation.h:11):
  `dx = x2-x1; dy = y2-y1; return y1 + dy*(x-x1)/dx`.

**Threshold note.** The outlier decision is a **strict `> 100.0`** boolean,
and 100 is not tight on these fixtures, so the Rust does not need bit-exact E²
values — it needs them close enough that no reflection's decision flips. cos/sin
go through the same libm, so on a given machine `f64::cos`/`f64::sin` are
bit-identical to cctbx. Aim for the full chain above; if a shortcut is taken,
record any threshold-adjacent rows.

**Platform note (1 ULP).** The chain is bit-exact **on the machine the goldens
were verified on** (x86_64, compiled cctbx-base 2026.10) — `f64::cos`/`sin`/
`atan` and FMA codegen differ across machines, so elsewhere the same chain
differs by ~1 ULP in the near-zero reciprocal-metric components (the
decision-relevant components are bit-identical). The Rust
`e2_unit_cell_averaging_chain_is_bit_exact` test therefore asserts `==` on
x86_64 and a tolerance of 64 ULPs of the largest component elsewhere (never a
silent pass — a real regression still fails). The outlier masks themselves are
compared as sets (packet 5a), which is insensitive to this.

**Verification (vs compiled cctbx-base 2026.10):** the Python reference
reimplementations live in `tools/parity/e2spec/` (one script per stage; each
exits non-zero on any mismatch or if nothing was verified; run them with the
DIALS conda python, see that dir's README). As of this writing all report 0
mismatches: unit-cell averaging — 0 across P1, P2₁2₁2₁, P2₁/c, P4, P4₂2,
I4₁32, including a genuine ULP accumulation artifact; epsilons — 0 over 17
space groups × 14 reflections (the hexagonal cases are what catch the
row-vector convention); bin limits, `get_i_bin`, `bin_indices` and
`interpolate` — 0 (281 reflections + boundary probes); the full
`quasi_normalisation` reimplementation — 0 (P2₁2₁2₁/P1/P2₁/c × 400 random
reflections), with the `d_star_sq` polynomial bit-exact vs
`unit_cell.d_star_sq`. The cited C++ is the cctbx/cctbx_project tag
v2026.10 source (a scratch copy is at `/tmp/e2src/dl/cctbx_project-2026.10`).

Rust work (done): the **unit cell** (per-crystal, from the expt — reconstructed
from the crystal's `real_space_a/b/c` vectors, matching dxtbx's
`set_unit_cell` bit-for-bit) and the space group are on `Prepared`; the
symmetry-averaging chain (averaged cell, G-matrix averaging, reciprocal metric
rebuild) is reproduced in `crates/index::scale_asu`; `quasi_normalisation`
(binning, integer epsilons, per-bin `mean(I/ε)`, the `1/d`-space interpolation)
is the `e2` entry point in `crates/quicken/src/scaling/outlier.rs`. The example
(`scale_outlier.rs`) emits `e2` and `union = norm_dev | e2`, plus the derived
`active` (`subset ∩ ¬union`) and `groups_emptied`; `compare_scale_outlier.py`
set-compares all six masks against the capture. The miller array has
**one row per Ih row** — `miller.set` preserves the duplicate ASU indices (one
per row, the group's ASU index), so the per-bin means sum `I/ε` over **all**
rows (each group member contributes its own intensity with the group's ε), and
the E² value is per row, constant within a group; the `> 100` selection maps
back to Ih rows (loc_indices) directly. One detail the spec does not spell
out and that is easy to miss: the E² path builds the miller array from the
**unscaled** Ih-table intensities — `Ih_table.as_miller_array` divides the
table `intensity` by the model scale (`inverse_scale_factor`), so the Rust
`e2` entry point consumes `intensity / g` per row (the example computes that
division; the input JSON still carries the raw scaled values and `g`).

### 5b — error model (done)

`do_error_analysis` → `perform_error_optimisation` (the a/b combined-error
fit, binned per the parity table) plus the
`prepare_reflection_tables_for_output` variance/weight updates, reusing the
groups as the weights change. This completes the joint pass sequence:
fit → expand/reject → reselect → fit → expand/reject → error-fit/reselect →
fit → expand/reject → final error fit → output. Compare the fitted a/b, the
adjusted variances/weights, and the final scaled intensities against the
baseline. Verified — see the Packet 5b verification section above. The
final scaled intensities themselves are verified end-to-end by the Packet 6
verification above (usable, not bit-exact — see the variance/ISF rows there
and the crystal-serialization note for the Helsinki merged-table diffs; the
scaling itself is bit-exact where the error model does not bite).

## Timing and memory

`quicken scale` writes an optional JSON timing report — `output.timing=<file>`
(empty = no report). The report (schema
`quicken-scale-timing.v1.schema.json`) carries the machine and build details,
SIMD level, input counts, total wall time, peak RSS and a per-stage breakdown
(load → prepare → cold-start → pass 1 → outliers 1 → pass 2 → outliers 2 →
error-fit 1 → pass 3 → outliers 3 → error-fit 2 → output-build →
write-outputs). Peak RSS is Linux-only (`/proc/self/status` VmHWM); null
elsewhere. See `crates/quicken/src/commands/scale_timing.rs`.

To compare a run against the DIALS reference, run quicken with `output.timing=`
set and feed both the quicken reports and the bundle's run-1 artifacts to the
side-by-side comparison:

```bash
quicken scale <fixture>/scale.phil <inputs...> output.timing=timing.json
python3 tools/parity/compare_scale_timing.py <fixtures-dir> <timing-dir>
```

`compare_scale_timing.py` reads each quicken `timing.json` alongside the
fixture's `run-1.time` (`/usr/bin/time -v` output: wall, max RSS, user/sys)
and `run-1/scale.log` ("Total time taken" and the per-refinement times) and
prints a table. Honest caveats, carried in its output:

- DIALS wall wraps the `scale_pal.py run` harness (interpreter startup plus
  checkpoint dumping), so the like-for-like comparison for quicken wall is
  DIALS' **internal** "Total time taken" (the refinement times are a subset of
  it, not additive).
- DIALS ran on a PAL 20-CPU worker (see the top of this document); quicken
  ran on this machine. Speeds are indicative across machines, not a controlled
  measurement.

### Measured on this machine (2026-12-05)

quicken vs DIALS on the four fixtures, same inputs, same subsets. quicken:
aarch64 (ARM arch 8 part 0xd4f), 72 logical cores, neon (no AVX-512),
rustc 1.100.1, dev profile (`target/debug`, optimized dependencies), HDF5 2.2.0
static. DIALS: PAL 20-CPU worker, DIALS 3.dev.1587, Python 3.14.10.

| Fixture | quicken wall | DIALS wall (harness) | DIALS internal total | quicken RSS | DIALS max RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| CcP (64 crystals, 46 912 obs) | 2.39 s | 19.23 s | 5.51 s | 72 MB | 387 MB |
| Helsinki (64 crystals, 94 860 obs) | 4.18 s | 21.55 s | 6.82 s | 144 MB | 506 MB |
| CcP error-fit (192 crystals, 142 686 obs) | 7.32 s | 32.89 s | 15.09 s | 207 MB | 594 MB |
| Helsinki error-fit (192 crystals, 290 531 obs) | 12.48 s | 38.73 s | 17.07 s | 423 MB | 955 MB |

On the internal total, quicken is **~0.4–0.7× DIALS** (fastest on the small
CcP subset, slowest on the larger Helsinki error-fit); against the raw wall it
is ~0.1–0.3×. quicken's peak RSS is ~0.2–0.5× DIALS'. The split (from the
`timing.json` reports) shows the hot stages by share of stage time:
output-build (~18–23 %), write-outputs (~15–16 %), prepare (~12–16 %), and
error-fits (~8–9 % each) dominate; the three pass-1/2/3 and outlier rejects
are each a few percent. Error-fit and pass costs scale roughly linearly with
observations (CcP→Helsinki ≈ 2×, Helsinki→error-fit cases ≈ 2–3×).

### Streaming I/O (2026-12-05)

`quicken scale` reads each `.expt` once. Preparation decodes only
`scaling::PREPARE_COLUMNS` of each `.refl`, one pair at a time. The output
re-reads one pair at a time, decoding only the kept columns, and appends its
rows to `refl::TableWriter`, which writes chunk by chunk. No input table and no
whole output table is held in memory. The outputs are column-for-column
identical to the earlier whole-table writer. Peak RSS (`/usr/bin/time`),
release build, same machine:

| Fixture | Before | After |
| --- | ---: | ---: |
| CcP | 63 MB | 45 MB |
| Helsinki | 126 MB | 81 MB |
| CcP error-fit | 180 MB | 107 MB |
| Helsinki error-fit | 381 MB | 180 MB |

Wall time on Helsinki error-fit fell from 1.22 s to 0.86 s (median of three).

Across the fixtures the marginal cost falls from about 1,340 to about 520 bytes
per observation. These fixtures have two pairs, so one pair is half the data
and per-pair buffers are still a large share of that figure. With the 72
Helsinki or 305 CcP pairs, the per-pair share becomes small. Measure the real
figure in packet 7 (done: see "Packet 7: full Helsinki (PAL)").


# Plan for `quicken refine`

Proposed 2026-12-18. Target the default monochromatic still and rotation workflows
and common configurations of [dials.refine](https://dials.github.io/documentation/programs/dials_refine.html).
Reference checkout `../dist/modules/dials` at `f35ecd4b7`, paths relative to
`src/dials`. Capture full PHIL and revision with each fixture.
See also [rotation indexing](indexing.md#45-rotation-indexing).

## Implementation status

Build standalone static refinement with `cargo build --release -p quicken`.
Stills default to this path. For rotation data request it explicitly.

```sh
quicken refine indexed.expt indexed.refl scan_varying=False --nproc 8
```

The executable reads the models and reflection table, selects observations,
rejects outliers, fits the shared parameters and writes predictions in Rust.
It evaluates analytic derivatives and accumulates packed normal equations
with runtime SIMD dispatch. Fixed blocks merge in observation order across
thread counts. The command reports read, fit and output wall times.

Use one experiment file and one combined HDF5 reflection table. The native
solver supports monochromatic single-panel models without scan points, up to
512 free parameters per connected set, and fixed multi-axis goniometers.
Group freezes and parameter lists, static macrocycles, sampling, outlier
controls and selected weights and convergence settings are available.
Constraints, restraints and other unsupported settings return errors.
History JSON records each cycle's experiments, parameter names, observation
count, objective and RMSDs. Its schema differs from DIALS history.

Rotation indexing runs natively for the [supported inputs](indexing.md#45-rotation-indexing)
and rejects other inputs as not implemented. Rotation refinement with `scan_varying=Auto`
(static macrocycles then one scan-varying cycle) and `scan_varying=True` also
runs in Rust when only the crystal varies (the default `force_static` for beam,
detector and goniometer), with `compose_model_per=block`, fixed or absolute
smoother intervals, single-panel detectors and one crystal per experiment.
Other settings (Auto interval widths from centroid analysis, varying beam,
detector or goniometer, per-image composition, `set_scan_varying_errors`,
multi-panel detectors) are rejected with a "Not implemented" error naming the
setting; quicken never hands refinement to DIALS.

Scan-varying refinement composes one model per 1° block at
`floor(block_centre)` with DIALS' rounding, smooths each free crystal
parameter over `max(int(range/36°), 1)` intervals with the Gaussian smoother
(`crates/index/src/smoother.rs`), chains derivatives to the contributing
samples, trims scans to the observations, and writes `A_at_scan_points` at all
N+1 image boundaries while the static crystal keeps its static parameters.
Between macrocycles the predicted s₁ replaces the input s₁, as in DIALS'
re-read table. In `tools/refinement/check.py` the `auto` and `varying` cases
match DIALS to 10⁻⁸ relative, scan points included (0.1 s against 2.5–2.9 s).
On dials_data `insulin_processed` (DIALS-indexed, default Auto), all 46 scan
points agree to 1.1 × 10⁻¹⁵ relative, static bases and detector to 10⁻¹³,
`xyzcal.px` to 5 × 10⁻¹² px, with the same 19,383 reflections used; 0.59 s
against DIALS' 9.45 s.
One deliberate difference: DIALS' `calculate_model_state_uncertainties` skips
the covariance offset after a scan-varying parameterisation, so with a varying
orientation and `unit_cell.force_static=True` its static `B_covariance` comes
from the orientation samples' block. quicken writes the correct covariance.

The Python adapter that ran `dials.refine` with Rust normal equations has been
removed (2026-12-20). Run
`python tools/refinement/check.py target/release/quicken` for synthetic parity.
The static comparisons run quicken with an empty executable search path.
Use one combined reflection table for refinement. The multi-pair input handling in §1 remains a design goal.

### Reference checks

`tools/refinement/check.py` generates a P1 crystal, a 30° sweep and a still
with noisy observations. The sweep has 5,946 observations. Indexing starts
without a crystal. The static and explicit varying cases start with an
orientation offset of 0.02°. Auto refinement starts from the indexing output.
Check the experiment models and each reflection column, allowing new history
and indexing UUIDs. Check the table identifiers against their experiments.
Ignore calculated coordinates of unassigned rows because DIALS leaves them
undefined. Verify that both varying fits produce 301 crystal scan points.

The still cases cover the standalone defaults, a crystal-only fit and two
crystals sharing an instrument, with a PHIL file fixing the cell and detector
position. On Linux with GNU time the script prints peak RSS and wall time,
including process start and imports, for each invocation. These small cases
are correctness tests. Benchmark large sweeps separately as in §4.

Historical adapter baseline on 2026-12-18 with AVX-512 dispatch and DIALS `f35ecd4b7`.
All seven comparisons passed. Single invocations including Python startup
gave the following results. These measurements predate native static refinement.

| Case | DIALS s | quicken s | DIALS peak KiB | quicken peak KiB |
|---|---:|---:|---:|---:|
| Still, crystal only | 1.47 | 1.56 | 155164 | 156008 |
| Still, defaults | 1.46 | 1.47 | 154836 | 155904 |
| Static rotation | 1.88 | 1.91 | 178356 | 179172 |
| Rotation indexing | 6.72 | 6.04 | 828656 | 694500 |
| Auto rotation | 2.56 | 2.61 | 219028 | 219800 |
| Varying only | 2.20 | 2.36 | 198608 | 199400 |
| Joint stills | 1.36 | 1.41 | 154844 | 156196 |

### Native static benchmark on HDRMX

The target is at least **10×** faster than `dials.refine` on each HDRMX
dataset with the same CPU allocation. Measure from command startup through writing
both output files. The comparison starts with the archived indexed pair.
It excludes indexing, scan-varying refinement and integration.

Run the following in a DIALS environment on Linux after building the
release executable. DIALS and Python are used for the reference and
comparison only. Set `HDR_DATA` to the HDRMX root and adjust the CPU
list if needed. Keep the thread counts equal to the number of CPUs.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
q=$PWD/target/release/quicken
for id in 1VQR 8BXT 9XYK 36GK 9S04; do
    work=("$HDR_DATA"/results/runs/*-"$id"-base/work)
    test "${#work[@]}" -eq 1
    w=$(realpath "${work[0]}")
    inputs=("$w/indexed.expt" "$w/indexed.refl" scan_varying=False)
    out=$PWD/target/refinement/static/$id
    mkdir -p "$out"/{dials,quicken}
    (
        cd "$out/dials"
        /usr/bin/time -f '%e %M %x' -o time taskset -c 0-7 dials.refine \
            "${inputs[@]}" refinement.reflections.outlier.nproc=8 >run.log 2>&1
    )
    (
        cd "$out/quicken"
        /usr/bin/time -f '%e %M %x' -o time taskset -c 0-7 env PATH=/nonexistent \
            "$q" refine "${inputs[@]}" --nproc 8 output.history=history.json >run.log 2>&1
    )
    python tools/refinement/compare_hdrmx.py "$out/dials" "$out/quicken" refined --static
done
```

The static check allows floating-point differences in models (relative
tolerance 1e-8, absolute 1e-10) and predictions (relative 1e-8, absolute
1e-9). It checks flags, assignment, row order and other columns exactly.

On 2026-12-19 all five pairs passed the comparison against DIALS
`f35ecd4b7`. These are single runs per program on CPUs 0–7 with the
reference runs first. Cache state and filesystem load were uncontrolled.
The ratio divides DIALS wall seconds by quicken wall seconds.

| Dataset | Used reflections | DIALS s | quicken s | Speedup | DIALS peak KiB | quicken peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| 1VQR | 40,719 | 5.22 | 1.6 | 0.51 | 10.2× | 0.4 |
| 8BXT | 175,102 | 13.82 | 3.2 | 0.96 | 14.4× | 1.1 |
| 9XYK | 43,325 | 4.99 | 1.7 | 0.48 | 10.4× | 0.4 |
| 36GK | 569,770 | 58.88 | 8.2 | 6.03 | 9.8× | 5.1 |
| 9S04 | 789,825 | 77.05 | 7.3 | 6.77 | 11.4× | 5.6 |

Four of five datasets met the 10× target in this run. On 36GK, the
58.88 s reference gives a budget of 5.888 s, about 0.14 s below the
measured 6.03 s. Repeat paired runs to check the gap against I/O variability.

For 9S04 quicken spent 1.94 s reading, 1.32 s fitting and predicting,
and 3.47 s preparing and writing output. Reducing reflection table I/O
is the next opportunity. Peak RSS on 36GK exceeded the 50% goal in §4.

### HDRMX validation on 2026-12-20

Native indexing and refinement, release build at `6d97659`, against the
HDRMX `*-base/work` runs archived by DIALS `ac15cbd8d` (no indexing or
refinement changes from `f35ecd4b7`). Each stage starts from the archived
inputs: `imported.expt` + `strong.refl` for indexing, `indexed.*` for
refinement (default `scan_varying=Auto`), with Python unavailable. In an
activated DIALS environment:

```bash
tools/indexing/run_hdrmx.sh "$CARGO_TARGET_DIR/release/quicken" "$HDR_DATA" "$OUT"
```

Indexing passed the rotation gates on all 15 datasets (hkl agreement 1, same
basis, IoU ≥ 0.9949 per sweep, including the 2-, 4- and 7-sweep sets).
Refinement reproduced DIALS on 14 of 15: every model, scan point and
reflection column, and all flags except DIALS' stale `excluded_for_refinement`
(below). 9PBX differs by one reflection in the scan-varying cycle's MCD
outlier rejection (132,540 used against 132,539); the models then differ
slightly. Its static cycle matches to 10⁻¹⁶ and the cycle's MCD inputs to
2 × 10⁻¹³ mm in the same order, and quicken's MCD gives DIALS' decisions on
DIALS' own inputs: the block holds a near tie that last-bit prediction
differences decide. This is accepted as roundoff.

DIALS' reflection manager never clears `excluded_for_refinement`, so a row
excluded in an early macrocycle keeps the flag after a later cycle uses it or
rejects it as an outlier (an upstream fix is drafted). quicken writes the
final cycle's state; `tools/refinement/compare_hdrmx.py` allows exactly this.

Wall seconds, quicken on 8 cores (`taskset -c 0-7`) against the archived
DIALS run on the same host (14 CPUs allowed; `dials.index` effectively
single-threaded), file I/O included. "Before" is `6d97659`, before any
performance work; "now" is `0d6415f`, with the same parity results:

| Dataset | DIALS index | quicken index before | now | DIALS refine | quicken refine before | now |
|---|---:|---:|---:|---:|---:|---:|
| 1VQR | 19.2 | 1.9 | 1.6 | 20.2 | 0.5 | 0.4 |
| 8BXT | 67.6 | 5.7 | 3.2 | 92.7 | 1.8 | 1.1 |
| 9XYK | 34.8 | 2.5 | 1.7 | 30.1 | 0.7 | 0.4 |
| 36GK | 165.4 | 14.9 | 8.2 | 362.8 | 10.4 | 5.1 |
| 9S04 | 97.9 | 14.5 | 7.3 | 498.9 | 11.6 | 5.6 |
| 6DKM | 12.3 | 0.8 | 0.7 | 8.2 | 0.2 | 0.1 |
| 9RP2 | 17.6 | 1.3 | 1.0 | 11.3 | 0.2 | 0.2 |
| 7PD5 | 31.9 | 3.2 | 1.8 | 28.4 | 1.1 | 0.6 |
| 5SP6 | 33.5 | 3.7 | 2.2 | 61.2 | 2.2 | 1.1 |
| 9CN2 | 85.3 | 7.4 | 4.1 | 186.5 | 3.4 | 1.9 |
| 5K7M | 121.4 | 14.6 | 7.1 | 332.3 | 7.0 | 3.6 |
| 9PBX | 79.6 | 7.2 | 3.8 | 81.6 | 3.7 | 1.5 |
| 9HG3 | 57.0 | 5.4 | 3.0 | 73.9 | 2.3 | 1.1 |
| 3OUT | 157.0 | 18.3 | 9.8 | 540.1 | 13.7 | 7.7 |
| 6NKQ | 327.1 | 26.2 | 15.2 | 204.9 | 11.8 | 5.4 |
| Total | 1,308 | 127 (10×) | 70.8 (18×) | 2,533 | 70 (36×) | 35.9 (70×) |

Peak RSS was 2–5× lower than DIALS' throughout. The performance work
regrouped refinement's normal equations into compact per-state blocks with
AVX2/AVX-512 row updates, computed each smoother parameter's derivative once
per prediction, decoded table chunks in parallel and copied columns as byte
runs, and removed per-hkl allocations and runtime divisions from indexing.
Refinement sums are regrouped, so results may move by an ulp; the parity
results above are unchanged.

#### Remaining performance work

Profiled on 9S04 (8 cores, after `0d6415f`):

- **Serial stages.** Refinement uses about half of its 8 cores. Parts of
  selection and the non-shoebox columns' I/O run on one thread; overlapping
  output with the last cycle remains. Indexing still decodes and re-encodes
  shoeboxes once, at output, to put them in its output order.
- **Done: shoebox pass-through.** Refinement and indexing read tables without
  the `shoebox` group (`refl::read_deferring`). Refinement, whose output rows
  are its input rows in order, copies the group to the output as stored
  (`H5Ocopy`, no decompression); a reordered or reduced output decodes it and
  selects rows. On 9S04 refinement read fell from 0.82 s to 0.24 s, output
  from 0.98 s to 0.57 s, total from 5.6 s to 4.1 s and peak RSS from 1.9 to
  0.76 GB; on 9PBX from 1.5 s to 0.8 s and 1.0 to 0.15 GB.
- **Prediction**, about 35% of refinement CPU: scalar `sin`/`cos`/`hypot`
  per reflection and a 3×3 chain per derivative. Folding `d_inv · rot` once
  per reflection and batching reflections for SIMD remain.
- **Normal equations**, about 30%: one observation's three rows per pass
  over the block. Buffering more observations per pass and fused
  multiply-adds (with the scalar reference changed to match) remain.
- **Indexing**: `memmove` and `malloc`/`free` from per-candidate vectors,
  prediction in `refine_shells`, k-d tree search and sorting.

## 1. Contract

```sh
quicken refine indexed.expt indexed.refl
quicken refine indexed.expt indexed.refl scan_varying=False beam.fix=all detector.fix=all
quicken refine indexed.expt indexed.refl crystal.fix=cell detector.fix=distance
quicken refine indexed.expt indexed.refl beam.fix=wavelength detector.fix_list=Tau2,Tau3
quicken refine indexed.expt indexed.refl scan_varying=True crystal.unit_cell.force_static=True
```

Fit the supplied Miller indices. Keep assignments, identifiers, panels and observed
centroids intact. No lattice search, reassignment, Nave fit or integration profile
fit. Accept indexed pairs from both tools, including multiple pairs with local IDs.
Normalize IDs and model references together, retain unassigned rows separately,
validate identifiers, panel indices, observations and variances before fitting.
Use mm and radians internally. Derive frame coordinates from the scan if missing.

Follow `command_line/refine.py` and `algorithms/refinement/refiner.py`.

1. Build the experiment graph by shared model identity. For Auto or True split
   crystals shared across distinct scans first. Fit connected components jointly,
   separating independent sets by default. Respect `separate_independent_sets=False`.
   Preserve original order when scattering predictions and models back.
2. Within a fit use stills equations for no scan or a single zero-width image.
   A one-image wedge is rotation unless `treat_single_image_as_still=True`.
   Reject mixed equation types within a fit and multi-image zero-width scans.
   Verify SSX single-image scan slices and DIALS still ImageSet inputs explicitly.
   Add a metadata-only reader for unsupported image containers if necessary.
3. Default `scan_varying=Auto` runs `n_static_macrocycles=1` static fit then one
   varying fit for scans. False runs only the static loop. True starts varying
   immediately in the loop. Stills always run static. Rebuild selection, weights,
   parameterisations and solver state on each pass using the previous models.
4. Write `refined.expt` and `refined.refl`. Repredict all possible input rows,
   including unused observations. Refresh existing prediction fields and add
   `s1`, `xyzcal.mm`, `xyzcal.px`, `entering` and where applicable `delpsical.rad`.
   Replace only the predicted, used_in_refinement, excluded_for_refinement and
   centroid_outlier flag bits. Preserve other columns including shoeboxes. Keep
   unused rows unless `output.include_unused_reflections=False`. Support output
   paths, history JSON, matches, centroids and parameter table. Compare diagnostics
   against DIALS including last-cycle history and units.

## 2. Parameter selection is part of the first milestone

Generate a PHIL path inventory as for index. Accept full
`refinement.parameterisation.*` paths, unambiguous shorter forms above, parameter
files and CLI overrides. Test omitted, explicit None, multi-choice replacement
and repeated settings against resolved DIALS PHIL. Reject ambiguous paths and
unimplemented settings with the full path. Never silently keep a default.

Use `algorithms/refinement/parameterisation/configure.py` and
`refinement_helpers.string_sel` as the oracle. The table describes standalone
refinement. The indexing callers supply their own settings.

| Scope | Frozen by default | Supported settings and effect |
|---|---|---|
| beam.fix | in_spindle_plane and wavelength | Multi-choice. These freeze Mu1 and nu respectively, leaving Mu2 free. out_spindle_plane freezes Mu2. all freezes all three. |
| detector.fix | None | position freezes Dist, Shift1, Shift2. orientation freezes all Tau. distance freezes Dist, Tau2 and Tau3. all freezes the detector. |
| crystal.fix | None | cell freezes the independent reciprocal metric components, orientation freezes Phi1–3, all freezes both. |
| goniometer.fix | all | Multi-choice. in_beam_plane freezes Gamma1, out_beam_plane freezes Gamma2. None frees both setting angles where applicable. |

* Support `fix_list` under beam, detector, goniometer, crystal.orientation and
  crystal.unit_cell. Resolve against ordered names **before** dropping fixed
  parameters. Handle zero-based indices, comma or space lists, brackets and
  case-sensitive substring matches including model prefixes. Strip sample suffixes
  and deduplicate in order so a freeze applies across the entire trajectory.
  Report unmatched selectors and the resolved free and fixed names per model.
* Mirror the reference call order. Beam, detector and goniometer append named
  group selections to explicit lists. Whole-group masks such as all and crystal
  cell/orientation are set first. A subsequent nonempty list for that block
  calls `set_fixed` again, replacing its mask. Test combinations against the
  actual parameter names, including all plus a list and multiple detectors.
* `force_static` keeps one value across the scan and still permits refinement.
  Default True for beam, detector and goniometer, False for crystal orientation
  and unit cell separately. Exercise every switch independently. Support detector
  `panels=automatic|single|multiple|hierarchical` and `hierarchy_level=0` by
  default, checking incompatible varying configurations as DIALS does.
* Eliminate fixed columns before derivative evaluation, support counting, solve
  and covariance. Keep frozen values in model composition. Diagnose empty fits,
  rank deficiency and insufficient observations. Default auto_reduction uses
  `min_nref_per_parameter=5`, `action=fail`. Implement fix and remove with
  repeated support checks. Never re-enable explicitly fixed parameters.

## 3. Implementation sequence

The steps below describe the full native design. R1 runs in Rust for the
[configurations listed above](#implementation-status), including joint
static fits, and [rotation indexing](indexing.md#45-rotation-indexing) uses it for
candidate and shell fits. R2 runs natively for crystal-only scan variation
(see above); Auto interval widths and varying instrument models remain.

**R0 — Reference and models.** Record resolved settings, parameter names, selected
row IDs, predictions, derivatives, objectives, steps and outputs with a Python
harness around DIALS. In dx2rs add typed access to the current JSON crystal
records while preserving unknown fields, basis, symmetry and sharing. Build a
shared refinement module in quicken-index alongside the existing stills fitter.
Keep PHIL and file handling in crates/quicken. Integration already depends on
index, so move common geometry down if needed. Retain the SSX path until its
regressions pass.

**R1 — Static library and command.** Implement §2 masks together with rigid panel
translations and rotations, beam direction and wavenumber, setting angles,
ordered crystal rotations in mrad and symmetry-independent reciprocal metric
parameters scaled as in DIALS. Start with single panels then panel groups.
Use the existing stills ray predictor for X,Y,Δψ and test spherical_relp_model.
For scans solve the Ewald crossing for the assigned hkl on the observed entering
or exiting branch, unwrap φ near the observation, intersect the observed panel
and transform mm to px with its parallax strategy. Test tangencies, failed rays,
offset scans and repeated turns. Integration's boundary interpolation enumerates
crossings and cannot substitute for this observed-reflection predictor.

Port reflection_manager, target, outlier_detection and engine in that order.

- Trace eligibility, spindle cutoff (0.02), prediction, residual analysis,
  rejection and sampling separately. Support outlier.algorithm auto, null,
  mcd, tukey and sauter_poon, block widths and grouping. Auto uses Sauter–Poon
  for stills and MCD for rotations. Match random seeds and sample order.
  reflections_per_degree Auto normally uses all suitable rows through one
  turn. Test longer scans, explicit limits, None and minimum_sample_size=1000.
- Default inverse variance weights on X,Y and scan φ, constant 10⁶ on still
  Δψ. Support constant weights and still Δψ override. Compare residual sign,
  per-axis RMSDs and weighted objective before fitting.
- Implement LevMar with analytic derivatives checked against central differences,
  damping, rejected-step rollback, target cutoffs, convergence and iteration
  limits. Expose max_iterations and target settings. Propagate final covariance
  to B, cell and volume uncertainties where available. Release the static API
  to indexing once short candidate fits and complete static fits agree.

**R2 — Scan varying and joint fits.** Match scan trimming, centroid analysis
for Auto interval widths, global and model smoother overrides, Gaussian sample
weights and boundary behaviour. Compose by block (1° default) or image. Apply
the chain rule only to contributing samples. Write scan-point models at all
N+1 boundaries of the resulting scan in dxtbx conventions, including varying
beam, setting and detector where supported. Test input already containing scan
points, nonzero array origins and optional set_scan_varying_errors (False by
default). Validate shared instruments with distinct crystals and disjoint jobs.
Keep the existing Auto default when moving both passes to Rust.

**R3 — Broader compatibility.** Track coverage against the PHIL inventory.
Add cross-experiment constraints and restraints with graph links before
splitting jobs, alternative optimisers and diagnostic plots separately.
Laue and time-of-flight require different observation models and are outside
this monochromatic plan.

## 4. Performance and acceptance

Budget by measured phase. Record single-core and fixed-core wall time, peak RSS,
rows/s, accepted and rejected steps and time in selection, prediction, gradients,
normal equations, solve and I/O. Compare release builds with the pinned DIALS
on identical inputs and CPU allocations. Target ≥10× end-to-end speedup on
each HDRMX static refinement benchmark. Also track ≥3× single-core
speed and ≤50% peak RSS on large fits, reporting small-job latency separately.
Establish baselines at R0 and benchmark each milestone.

- Pack hot f64 columns by experiment, panel, branch and composition block, retaining
  row offsets. Cache invariant transforms and reuse scratch across steps. Keep
  shoeboxes out of work buffers. Recompose only changed models.
- Provide scalar and runtime-dispatched AVX2/FMA and AVX-512 kernels where
  supported. Batch reciprocal transforms, dot products, ray intersections,
  residual weighting, derivative propagation and packed normal-equation updates.
  Mask invalid rays, handle tails and use scalar exceptional paths for grazing
  crossings or unreliable angle calculations. Benchmark vector maths accuracy.
- Accumulate tiled JᵀWJ and JᵀWr without a global dense Jacobian. Use dense
  solves for small fits, block sparse systems for local scan samples and shared
  instruments, eliminating independent crystal blocks where profitable.
  Parallelise independent fits or fixed row chunks with deterministic reductions
  and one thread budget. Benchmark scalar versus SIMD and thread scaling separately.

Gate each stage on identical indexed inputs before testing upstream indexing.
Use albion stills, simulated perturbed truth, thaumatin_i03_rotation, 8BXT,
9S04, 9XYK and multi-sweep 1VQR and 36GK. Include P1 and constrained cells,
shared beams, multiple panels, sparse failures and every §2 setting. Compare
free names and counts exactly, frozen parameter values unchanged, and verify
that free parameters recover injected errors. Check masks on each cycle,
including static versus varying, with no dependence on thread count or ISA.

Proposed initial gates on well-conditioned fixed-selection fixtures are relative
Jacobian error ≤10⁻⁵ with absolute tolerance 10⁻⁸ near zero, final per-axis RMSDs
within 0.1% (absolute floors 10⁻⁶ mm and 10⁻⁸ rad), identical row identities,
flags and model links. On full defaults report every selection difference,
require ≥99.9% used-set agreement by intersection over union and ≤1% RMSD
difference, inspect model shifts against uncertainties and compare predictions
on common rows. Calibrate against repeated reference runs. Test both readers
and run both integrators on the outputs against the
[rotation integration criteria](quicken-integrate-rotation-plan.md#4-parity-bar).

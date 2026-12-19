# Rotation scaling checks

Reference revision efc16a8bdeb5d6ec472ec23b9714373116445625, DIALS
3.dev.1591, aarch64. Run in separate empty directories containing the
symmetrized input pair, using the DIALS environment. Keep the large outputs
outside the repository. Generate inputs with
`dials.symmetry integrated.expt integrated.refl nproc=24`.

    taskset -c 2 cctbx.python "$repo/tools/parity/rotation_benchmark.py" dials.scale symmetrized.expt symmetrized.refl d_min=auto > baseline.json 2> scale.log
    dials.merge scaled.expt scaled.refl
    # Separate directory, same inputs
    cctbx.python "$repo/tools/parity/rotation_capture.py" --seed 42
    # Only on 9XYK
    cctbx.python "$repo/tools/parity/rotation_capture.py" --fixture > "$repo/crates/quicken/src/scaling/rotation_fixture.json"

The benchmark sums process-tree PSS every 100 ms. The capture records the
suitable rows with input indices and fit masks, Ih blocks and models before
and after each optimisation. It adds substantial I/O, so time only the plain
command. For component comparisons use absolute tolerance 1e-12 on
normalised weights and 1e-10 on harmonics. Use a relative standard deviation
below 1e-8 for the near-constant scale exception. See the merge parity
record for the 9XYK common-cut check.

## Input SHA-256

    b1f67102a3f07887361792330b40422e2bf21f470f785a31d48368d1496928c9  8BXT/symmetrized.expt
    f111c95ed9bea65b52c3023cf09ed3f295eed4f3270bf3e8ff2c8338be179935  8BXT/symmetrized.refl
    d22b1c628b883aa07788033cd6e53f28dae81d77b8b4e2d528aeefbd5cf45604  9XYK/symmetrized.expt
    a692e2f0c89826bd866fcb4d2d88990458867c02736c6fd4db8358f325050aac  9XYK/symmetrized.refl

## Model

`pixi run cargo test -p quicken --lib scaling::rotation` passes the DIALS
weight and harmonic comparisons, span and scattering thresholds and central
differences (step 1e-6, absolute tolerance 1e-8). The local model stores only
two three-entry stencils per fit observation. The caller supplies the harmonic
slice, empty when disabled.

## Preparation and selection

The single-core observations (one run each with other jobs on the host)
were 101.63 s and 8,116,115,456 bytes PSS for 8BXT and 117.34 s and
10,240,362,496 bytes for 9XYK. Use 812 MB and 1,024 MB decimal as the
respective memory targets. The standalone merge_parity.sh passed all captures.

Run `pixi run cargo run -p quicken --example rotation_prepared -- CAPTURE_DIR`.
On 9XYK there are 3,307,883 rows after combining 31,490 partials, 3,270,142
suitable rows and 9,125 sampled groups. Probe all suitable row indices,
intensities, variances and d (1e-10 absolute and relative tolerance).
The selection comparison applies the captured initial outlier mask to
isolate sampling. DIALS skips the variance cut for an unintegrated channel.

The 9XYK initial selection matches at every suitable row after applying
the captured initial outlier mask. The joint solver test
`pixi run cargo test -p quicken --lib scaling::rotation::fit` checks the
gradient by central differences, a nonzero cross-sweep normal block,
descent and covariance after fixing a reference pair of parameters.

## Population passes

`pixi run cargo test -p quicken --lib scaling::` passed 34 tests after adding
the rotation error filter and intensity/outlier rounds. The rejection test
covers recomputation after removing the largest standardised residual and
the minimum multiplicity. Population comparisons still require the complete
pipeline and are distinct from the frozen selection check above.

## Rotation command

Use `quicken scale symmetrized.expt symmetrized.refl d_min=auto nproc=16`
in a separate output directory and `cctbx.python tools/parity/compare_rotation_scale.py DIALS_DIR QUICKEN_DIR`.
The comparison reads both models with dxtbx, matches original rows, and
reports flag differences and both variance fields. The first uncut
8BXT and 9XYK runs matched Imid and came within 0.2% on both error
parameters, but exposed an incorrect normal matrix damping scheme.
The solver now adds the same damping to every free diagonal, keeps it
for covariance inversion and uses the suitable-row smoother origin
throughout. The absorption frame maps x to z before lookup.

9S04 used dials.refine and dials.integrate nproc=24 on its indexed pair,
then symmetry as above. Baseline 175.14 s, 13,286,381,568 bytes PSS,
memory target 1,329 MB.

    3caf52996bd7c41885e5ffdc18119356c8ae85d8249509a92ee619eb51806baf  9S04/symmetrized.expt
    c90f0d6e6eeb51891f939cf33509e3a843274bf6f4c91698092d4776e22d5e79  9S04/symmetrized.refl

9S04 uses the Hall spelling `P 2 2ab (y,z,x)`. Verified with
`cctbx.sgtbx.space_group` that it is equivalent to `P 2ac 2ac` in these
axes. The inverse cyclic permutation is `P 2bc 2`. Run
`pixi run cargo test -p quicken-index --lib alternate_hall_settings`.
DIALS assigns SCALED before making the automatic resolution cut, so a
row can have both SCALED and USER_EXCLUDED_IN_SCALING set.

`output.timing=<file>` also works for rotation sweeps, with the stages of
`scaling::rotation::pipeline::scale` (groups, selection, each refinement,
expansion and outlier round, combination, both error fits, resolution) and
writing. `data.n_observations` counts the prepared rows.

Rotation output reads 65,536 input rows at a time. The five columns
required to combine partials remain available across chunk boundaries.
Original indices are computed by merging the sorted absorbed row numbers
with representative row numbers within each dataset.

## Multiple sweeps

Selection first covers the least represented sweep with the most connected
available group in each of 20 resolution bins. Within-sweep and global
random draws then share a single flex generator. Run
`pixi run cargo test -p quicken --lib scaling::rotation::selection` for the
seed and connected coverage checks.

1VQR uses the two 90-frame series 12547_5 and 12547_6. The cctbx
operations for its `C 2y (x,y,-x+z)` setting equal those for `I 2y`.
The dispatched normal matrix kernel matches the scalar triangular update
for 1–140 parameters including masked entries and vector tails. Large sweeps
share a half-degree lookup table instead of storing a full harmonic basis.

### 1VQR

The upstream archive contained all 180 benchmark images matching their
hdrbench hashes. The downloader unpacked and removed a nested archive
that its manifest also lists, giving 191/192 files. Run dials.import on
`12547_[56]_*.img`, omitting eight test shots. Use the standard hdrbench
rotation sequence with joint_indexing=False and nproc=24. The baseline
was 48.31 s and 1,134,938,112 bytes of PSS, memory target 113 MB.

    3d0c840127e076ee12346442ed8f61775bcbde315e18d15a9090eecd876cb742  1VQR/symmetrized.expt
    dda0037f18a53ef3d83199568f78c269074a5b2243a3d4a007c639962ee406a1  1VQR/symmetrized.refl

The first fit selects 27,972 and 24,513 rows before removing outliers.
Both masks and initial per-sweep outliers match the captures. DIALS
first rejects within sweeps. It uses raw inverse variance for the first
joint rejection, includes partiality in the shared error-model bins,
and stops fixing parameters after the first physical model. With these
steps the final outlier sets are identical. The median relative scale
difference is 5.8e-11. Both choose sum and a 2.13 Å limit.

### 36GK

The two 1800-image CLS Eiger series (`CLS-0074_5-1`, `CLS-0074_5-3`) were
unpacked from the proteindiffraction archive with indexed_bzip2 and all 43
files matched the hdrbench manifest. `/tmp/qr-data/full.sh full36` ran the
standard sequence (find_spots, integrate and symmetry with nproc=24). The
baseline was 292.45 s and 22,615,929,856 bytes of PSS, memory target
2,262 MB.

    d69e6e549064c5d2aede44671ace15828df316ae0e04b1796353be4bc5a14774  36GK/symmetrized.expt
    3957d20da071cc125bb931046cafb15afc35310b21cfb3ef00fad5211711b47e  36GK/symmetrized.refl

The first Quicken run matched both sweeps' Imid (sum), outlier and SCALED
sets and error models. The median relative scale difference is 5.9e-12.
The resolution estimates are 2.08999 Å for Quicken and 2.09458 Å for DIALS,
read from the cut in best-cell d, so DIALS excludes 23,694 more rows.
dials.merge on both outputs gives overall Rmerge 0.178 and 3,698,541
against 3,722,137 observations. The suggested limits are 2.16 and 2.15 Å.

## x86-64

On the Xeon W-2275 (ws448) the inputs are the hdrbench runs of 2026-12-17 in
`/scratch2/mep23677/hdrmx/results/runs/*-ws448-<sweep>-base/work`
(DIALS 3.dev.1590-gac15cbd8d, the standard hdrbench rotation sequence; their
`scaled.*` are the references below).

    6c25f67b5101d56060394ea71b4a699db18d697e68a992ba1ee93e143323bb4d  1VQR/symmetrized.expt
    55b40c02539d97ed491985cb1fdf6cbc8e31b9c6cacfa716aceb6eaf52d7a671  1VQR/symmetrized.refl
    e1d2d1d7655ea48dcc28d100a2775570b2380a1ef08635eaeb83707cb9c0859e  8BXT/symmetrized.expt
    00d78668ada2681dbc80314470546d60d01eb62b5af7f49211168a61e0e63748  8BXT/symmetrized.refl
    4ca7a6c3123347c24a6febfbf51dbd455bc111b1c0441f0bd59a353392c10b8a  9XYK/symmetrized.expt
    f09e5155312e5ba3a1b6022ce30c62240f379faac6c30093a01836952edeb5fe  9XYK/symmetrized.refl
    129ec48a49e3491b55e49d0b0aecdf166b32165c43f52c4a9f71245f068be46a  9S04/symmetrized.expt
    83fa0a172538a265761934570118563a38f6eafdf5262a7b7128fa27e3573599  9S04/symmetrized.refl
    e5a8cad145e780f96d3f7931898914ab2e73103e6e0963fb0535a0d241f7612d  36GK/symmetrized.expt
    eaaaa4ec741efae05c1e7687130495cfd89da00cd15de564b6b0c20546a1d58e  36GK/symmetrized.refl

At ecd4fb9, `QUICKEN_SIMD=scalar`, `avx2` and `avx512`, each at `nproc=1`
and 28, gave byte-identical HDF5 datasets for all five sweeps. Against the
DIALS references (`tools/parity/compare_rotation_scale.py`) all five pass: the
same Imid, error models within 1e-14, identical outlier and SCALED sets,
median relative differences of 2e-14 to 3e-13 in `inverse_scale_factor` and 4e-13
to 4e-10 in its variance. The user-excluded sets differ by the independent
CC½ split as above (DIALS only: 146, 6,725 and 28,670 rows on 1VQR, 8BXT and
36GK; Quicken only: 2,929 and 1,574 on 9XYK and 9S04). Timings are in
[validation](validation.md#rotation-scaling-on-x86-64-2026-12-18).

## Checkpoint

The three single sweeps matched Imid, SCALED and outlier masks. Median
relative scale differences on 8BXT, 9XYK and 9S04 were 6.4e-9, 9.9e-13
and 1.3e-11. The estimates were 1.46493, 1.85122 and 1.42164 Å, within
0.02 Å of the references. The independent CC½ splits excluded an extra
12,771, 1,174 and 4,726 rows respectively. Both mergers accepted these
outputs and agreed on overall observation counts (2,105,774, 1,231,549,
3,859,242) and displayed overall Rmerge (0.317, 0.362, 0.068).
dials.export also produced MTZ files.

The stills verify_all.sh and merge_parity.sh runs passed. All five PAL
pairs matched the baseline at the HDF5 dataset byte level. HDF5 object
timestamps and checksums differ. Experiment JSON matched after removing
the last history entry, which contains the timestamp and build revision.
After grouping Wilson normalisation, 1VQR again matched, and
`pixi run cargo test -p quicken --lib --bin quicken` passed all 191 tests.
The release build at 0a0e7a6 then reproduced every single sweep value
above and dials.merge logs identical apart from the timestamp. The five
PAL pairs gave identical HDF5 datasets and experiment JSON from the 21:24
pre-1VQR build and 0a0e7a6, with each fixture's scale.phil.
verify_all.sh and merge_parity.sh also passed at 0a0e7a6. After the
optimisations, f18b691 reproduced the q6 outputs dataset for dataset on all
five sweeps, the PAL pairs again matched and both stills scripts passed.

Remaining work includes weak or disconnected sweep cases, short rotation
end-to-end fixtures, independent frozen solver replay, model
re-evaluation and ESD checks, seed and split noise estimates, thread
comparisons, and meeting the performance goals on both architectures. See
[validation](validation.md#rotation-scaling-checkpoint-2026-12-17).

The local working directory is /tmp/qr-data. Single sweep references
are in the named directories, with q5 for Quicken at 0a0e7a6 (q4 before
the Wilson change), guard2 for the stills pairs and b1/b72 for timing.
1VQR/full contains the two-sweep reference and debug the Quicken output.
full36 holds 36GK and its DIALS reference run, q8 the Quicken output at
f18b691 for every dataset and bench the timing runs below.

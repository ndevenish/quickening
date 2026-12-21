# `quicken xia2` comparisons · 2026-12-21

The xia2 baselines for [M20](quicken-xia2-plan.md#5-validation) and, as packets land,
`quicken xia2` against them. How xia2 decides is in [dials-xia2.md](dials-xia2.md).

## Baselines (packet 1)

```sh
MODES="default p1 p1only" tools/xia2/run_baselines.sh "$out" 8     # DIALS env
python tools/xia2/extract.py "$out"/*-*                             # DIALS env
```

xia2 3.9.dev284+g7b05f01b, DIALS 3.dev.1591-gefc16a8bd, Python 3.14.10, on a
72-core Neoverse-V2 (aarch64); each run `pipeline=dials nproc=8` on its own 8 CPUs
(`taskset`), four at a time, `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`. Three modes:

- `default`: xia2's defaults.
- `p1`: `integrate_p1=True`. xia2 then still re-indexes, re-refines and
  re-integrates in the lattice `dials.symmetry` accepts, because
  `reintegrate_correct_lattice` defaults to True (dials-xia2 §3).
- `p1only`: `integrate_p1=True reintegrate_correct_lattice=False`. Integration in P1
  only, as quicken does (plan §2.1): **the like-for-like comparison.**

The test host has no CCP4. xia2 checks `CCP4`/`CCP4_SCR` at start-up and needs CCP4
programs only to write the final MTZ files, so the runner points them at an empty stub.
Every run then completes through `dials.merge` and stops at `freerflag` (exit status
1), after every decision the comparison uses. Wall times therefore leave out the
final MTZ steps (seconds). 36GK is excluded (pre-NXmx Eiger, plan §5); the dials.data
rotation sets are not run yet. 1VQR is two ADSC sweeps (`12547_5`, `12547_6`).

### Decisions

| Run | Space group | Cell | d_min per sweep (Å) | Blank regions | Search moved (px) | Index method | Wall (s) | Peak RSS (GB) |
|---|---|---|---|---|---|---|---:|---:|
| 1VQR-default | C 1 2 1 | 122.97 122.00 96.83 90 120.58 90 | 2.16, 2.51 | none | 14.84, 14.03 | fft3d | 283 | 1.2 |
| 1VQR-p1 | C 1 2 1 | 122.98 122.01 96.84 90 120.58 90 | 2.16, 2.51 | none | 14.84, 14.03 | fft3d, twice | 380 | 1.2 |
| 1VQR-p1only | C 1 2 1 | 122.94 121.96 96.80 90 120.58 90 | 2.16, 2.51 | none | 14.84, 14.03 | fft3d | 319 | 1.2 |
| 8BXT-default | P 61 | 133.72 133.72 58.53 90 90 120 | 1.47 | none | 0.23 | fft3d | 877 | 8.3 |
| 8BXT-p1 | P 61 | 133.73 133.73 58.53 90 90 120 | 1.47 | none | 0.23 | fft3d, twice | 1178 | 8.3 |
| 8BXT-p1only | P 61 | 133.61 133.61 58.48 90 90 120 | 1.48 | none | 0.23 | fft3d | 778 | 8.3 |
| 9S04-default | P 21 2 21 | 88.00 116.89 163.71 90 90 90 | 1.44 | none | 4.44 | fft3d | 1422 | 14.3 |
| 9S04-p1 | P 21 2 21 | 88.00 116.90 163.72 90 90 90 | 1.44 | none | 4.44 | fft3d, twice | 2063 | 14.3 |
| 9S04-p1only | P 21 2 21 | 87.98 116.87 163.69 90 90 90 | 1.44 | none | 4.44 | fft3d | 1480 | 14.3 |
| 9XYK-default | P 1 21 1 | 104.17 66.72 157.24 90 102.02 90 | 1.96 | none | 0.44 | fft3d | 1111 | 10.4 |
| 9XYK-p1 | P 1 21 1 | 104.19 66.73 157.27 90 102.02 90 | 1.97 | none | 0.44 | fft3d, twice | 1636 | 10.4 |
| 9XYK-p1only | P 1 21 1 | 103.66 66.39 156.47 90 102.02 90 | 1.94 | none | 0.44 | fft3d | 1029 | 10.4 |

What the baselines settle:

- **Space group:** the same in all three modes on every dataset, so integrating in P1
  changes no decision here.
- **Indexing:** xia2 ran fft3d alone every time (its PHIL sets the method), so
  plan §2.2's fft1d question is closed: no port.
- **Blanks:** none found on any dataset, so packet 5 needs a sim sweep with a blank
  block, as the plan says.
- **Beam centre:** `dials.search_beam_position` moved 1VQR's centre by 14 px and
  9S04's by 4.4 px. For these two, `trust_beam_centre=True` would not reproduce xia2;
  M19's search finds the same centres (to ≤ 0.08 px of the refined ones, M19 parity).
- **P1 cell:** in `p1only` the cell is the P1 refinement's, symmetrised only in the
  merge. It differs from the re-integrated runs by up to 0.5% (9XYK a: 103.66 against
  104.17 Å). The cell bar (0.1%) applies against `p1only`.

### Table 1

Overall / outer shell, from `dials.merge`:

| Run | d_min | CC½ | Completeness (%) | Multiplicity | I/σ | Rpim(I) |
|---|---|---|---|---|---|---|
| 1VQR-default | 2.16 | 0.981 / 0.490 | 94.9 / 62.6 | 3.1 / 2.0 | 24.3 / 0.6 | 0.046 / 0.724 |
| 1VQR-p1 | 2.16 | 0.982 / 0.492 | 94.8 / 62.8 | 3.1 / 2.0 | 24.1 / 0.6 | 0.046 / 0.718 |
| 1VQR-p1only | 2.16 | 0.981 / 0.496 | 94.8 / 62.1 | 3.1 / 2.0 | 24.4 / 0.6 | 0.045 / 0.706 |
| 8BXT-default | 1.47 | 0.998 / 0.328 | 100 / 100 | 20.6 / 17.3 | 7.5 / 0.5 | 0.071 / 1.094 |
| 8BXT-p1 | 1.47 | 0.998 / 0.322 | 100 / 99.8 | 20.6 / 17.3 | 7.5 / 0.5 | 0.071 / 1.094 |
| 8BXT-p1only | 1.48 | 0.998 / 0.322 | 100 / 100 | 20.7 / 18.2 | 7.6 / 0.5 | 0.070 / 1.036 |
| 9S04-default | 1.44 | 1.000 / 0.325 | 99.3 / 91.3 | 12.6 / 7.0 | 14.9 / 0.3 | 0.019 / 1.129 |
| 9S04-p1 | 1.44 | 0.999 / 0.318 | 99.3 / 91.1 | 12.6 / 7.0 | 14.9 / 0.3 | 0.019 / 1.121 |
| 9S04-p1only | 1.44 | 0.999 / 0.322 | 99.3 / 91.4 | 12.6 / 7.0 | 15.1 / 0.3 | 0.019 / 1.156 |
| 9XYK-default | 1.97 | 0.982 / 0.345 | 99.8 / 95.5 | 7.0 / 7.0 | 4.9 / 0.7 | 0.129 / 0.837 |
| 9XYK-p1 | 1.98 | 0.982 / 0.355 | 99.8 / 94.9 | 7.0 / 7.0 | 5.0 / 0.7 | 0.129 / 0.807 |
| 9XYK-p1only | 1.94 | 0.982 / 0.305 | 99.8 / 95.2 | 7.0 / 7.1 | 4.9 / 0.7 | 0.132 / 0.840 |

The three modes agree within 0.04 Å in resolution and closely in table 1, so the
plan's 0.05 Å bar is about as tight as xia2's own mode-to-mode spread.

### Proposed for agreement

Packet 1 is to agree these; they are the plan's proposals (§2.6, §5), adopted for
packets 2–7 until changed:

- **Keys:** `image=`, `space_group=`, `unit_cell=`, `d_min=`, `anomalous=`,
  `trust_beam_centre=`, `remove_blanks=`, `nproc=`.
- **Outputs:** `DataFiles/` (merged MTZ with free-R flags, scaled unmerged MTZ); one
  working directory per stage with its `.expt`, `.refl` and log; `quicken-xia2.json`
  (every decision with its inputs, table 1, per-stage wall time and peak RSS); a
  table-1 summary on stdout.
- **Speed target:** at least 5× xia2 `p1only` end to end, on the same 8 CPUs:

| Dataset | xia2 `p1only` (s) | Target (s) |
|---|---:|---:|
| 1VQR | 319 | 64 |
| 8BXT | 778 | 156 |
| 9S04 | 1480 | 296 |
| 9XYK | 1029 | 206 |

## Driver, one sweep (packet 2)

```sh
quicken xia2 image=<master> trust_beam_centre=True nproc=8    # taskset -c <8 CPUs>
```

Same host and CPU sets as the baselines, three runs at a time; quicken at the commit
that adds this section. Against xia2 `p1only`:

| Dataset | Space group (xia2) | d_min, Å (xia2) | Cell (Å, °) | Wall (s), xia2 / quicken | Speed-up | Peak RSS (GB), xia2 / quicken |
|---|---|---|---|---|---:|---|
| 8BXT | P 61 (P 61) | 1.48 (1.48) | 133.68 133.68 58.51 90 90 120 | 778 / 58.8 | 13.2× | 8.3 / 2.1 |
| 9XYK | P 1 21 1 (P 1 21 1) | 1.94 (1.94) | 103.42 66.21 156.02 90 102.12 90 | 1029 / 106.2 | 9.7× | 10.4 / 8.4 |
| 9S04 | P 21 2 21 (P 21 2 21) | 1.44 (1.44) | 87.96 116.80 163.64 90 90 90 | 1480 / 123.6 | 12.0× | 14.3 / 2.9 |

The gate (same space group, resolution within 0.05 Å) passes on all three. The CC½
estimates before rounding: 1.4828, 1.9359 and 1.4385 Å.

Table 1, overall / outer shell (`quicken merge`), with xia2 `p1only` in brackets:

| Dataset | CC½ | Completeness (%) | Multiplicity | I/σ | Rpim(I) |
|---|---|---|---|---|---|
| 8BXT | 0.998 / 0.325 (0.998 / 0.322) | 100 / 100 (100 / 100) | 20.7 / 18.2 (20.7 / 18.2) | 7.6 / 0.5 (7.6 / 0.5) | 0.070 / 1.039 (0.070 / 1.036) |
| 9XYK | 0.981 / 0.307 (0.982 / 0.305) | 100 / 100 (99.8 / 95.2) | 7.0 / 7.1 (7.0 / 7.1) | 4.8 / 0.7 (4.9 / 0.7) | 0.131 / 0.842 (0.132 / 0.840) |
| 9S04 | 1.000 / 0.330 (0.999 / 0.322) | 99.4 / 91.9 (99.3 / 91.4) | 12.6 / 7.0 (12.6 / 7.0) | 15.1 / 0.3 (15.1 / 0.3) | 0.019 / 1.155 (0.019 / 1.156) |

Integration is the longest stage (24.8, 68.3 and 56.7 s), then spot finding (13.3,
17.7, 33.0 s); every other stage takes under 8 s.

Known differences from xia2's stages, for packet 3 to measure or close:

- **Cell:** xia2 refines the final cell with `dials.two_theta_refine`; the driver
  reports the median cell of the scan-varying P1 refinement. On 9XYK this cell is
  0.23% shorter in a and 0.29% in c (above the 0.1% bar). That probably also explains
  the outer-shell completeness (100% against 95.2%): a smaller cell predicts fewer
  reflections per shell. 8BXT (0.05%) and 9S04 (≤ 0.06%) are within the bar.
- **Space group:** chosen by `quicken symmetry` on the P1 data (Laue group, then its
  screw-axis tests), not by an absences-only pass on the scaled data.
- **Resolution estimate:** from `quicken merge` statistics on 100 volume shells, not
  `dials.estimate_resolution`'s 100 `counting_sorted` shells. It matched xia2's limit
  on all three datasets.
- **Second scale:** from the symmetrized data with `d_min`; xia2 scales again from
  the first scale's output.
- **Stage parameters not ported:** the hot-pixel mask from spot finding into
  integration; integration's `d_max` (xia2: 1.05 × the lowest indexed resolution);
  `cut_data.partiality_cutoff=0.4` (quicken implements 0.25); the reindex into the P1
  Bravais setting (a change of basis only).
- **Peak RSS:** the stages' maximum, from `VmHWM` reset before each stage. Because of
  that reset, `/usr/bin/time` shows only the last stage's peak.

## Header verification in the one-sweep driver (packet 6)

On 2026-12-21, ran the packet 2 images with the default
`trust_beam_centre=False`, eight CPUs each (0–7, 8–15, 16–23 respectively).
All three returned `header_verified` and reused the full index. Space group,
unit cell, resolution estimate and cutoff, and every table 1 field matched
the archived explicit-trust reports exactly. Times compare separate runs,
so the differences include run-to-run variation.

| Dataset | Verification | Index (s), trust / default | Default wall (s) | Peak RSS (GB) |
|---|---|---:|---:|---:|
| 8BXT | Friedel | 4.20 / 4.29 | 60.8 | 2.15 |
| 9XYK | Friedel | 2.26 / 2.39 | 108.9 | 8.46 |
| 9S04 | Friedel and point symmetry | 7.51 / 9.30 | 128.7 | 4.64 |

9S04 triggered the large-correction check. Its refined centre was 0.31 px
from the point-symmetry estimate. The separate ignored regression test
`reindex_after_beam_search` passed on the 8BXT 8 mm perturbation at 0°.
It exercises the driver's index stage through fallback and checks that the
result contains the full sweep and more indexed spots than the trial subset.

### Robustness of header-first processing

**A correct final indexing can hide an incorrect header decision.** In the
first header-first run, all 320 real cases passed after fresh indexing. Yet
one of the 97 sweeps accepted directly from the header disagreed with the
independent point-symmetry estimate. On the second sweep of 36GK `r1_90`,
50.3% indexed at 0.82 px RMSD. Friedel CC was 0.943 over 87,528 pairs and
the best offset scored 0.365. The centre still missed point symmetry by
1.758 px, beyond the 1.561 px limit. The error against the refined reference
was 2.053 px, compared with at most 0.178 px on the other 96. The second
indexing recovered. The driver would have reused the first fit. Friedel
correlation is good evidence for the indexing origin but cannot by itself
establish accurate detector geometry. The driver now checks large corrections
against point symmetry where available.

**An erroneous header can also compromise recovery.** Sharing the header's
full-list max_cell unconditionally lost the `px_as_mm` case on all five real
datasets and the 20° simulation. On 9S04 the estimated limit rose from
217.7 to 3277 Å, leaving FFT3D with zero spots even at the corrected centre.
An off-panel header therefore disables reuse of that estimate. The search
still tries the candidate geometries and fits a fresh crystal before refinement.

**Treat unverified results as provisional.** A narrow sweep can absorb a
wrong centre into a distorted cell with small residuals. The driver continues
when indexing passes without independent evidence below 20°, emits a warning
and records `beam_centre.confidence = unverified`. Consumers requiring verified
geometry should exclude these results. A failed search stops the driver.
Explicit trust bypasses verification and provides no evidence of correctness.

The three end-to-end comparisons above cover ordinary one-sweep inputs.
The perturbation corpus exercises the shared decision and standalone search
followed by fresh indexing. It does not measure merged intensities for every
perturbation. These repeated perturbations of five datasets are regression
tests, not independent estimates of the error rate on new crystals.

**Final real-data check.** All 320 perturbed cases indexed correctly with
zero false accepts, including all five off-panel unit errors. Of 448 sweeps,
96 reused the header decision in the shared algorithm. Seven needed Friedel
alone and 89 also passed point symmetry. All 96 agreed with the archived
point-symmetry estimates, and their centres were within 0.178 px of the
refined reference **before** fresh indexing. The other 352 required fallback.
Both 36GK `r1_90` sweeps used fallback and ended within 0.34 px of point
symmetry. This supports the guarded shortcut on the tested data. The corpus
deliberately perturbs headers, so 96/448 does not predict the frequency
of reuse on routine collections.

**Final simulation check.** All 64 verified cases were correct, all at 20°.
Of 128 shorter sweeps, 69 failed and 59 were unverified. Only 26 of the 59
unverified results met the reference criteria. The headline 90/192 downstream
successes therefore include 26 cases where the driver cannot establish
correctness. Zero false accepts applies only to verified decisions.
See the [per-bin comparison](quicken-beam-search-parity.md#header-first-validation-2026-12-21).

### Narrow sweeps after M19 packet 6

The [local Sauter–Poon fallback](quicken-beam-search-parity.md#local-sauterpoon-fallback-packet-6)
improved the shared search from 90 to 99 correct downstream indexings in
192 simulations, retaining every previous success. On 5° and 10° sweeps it
verified 32 centres, all correct. Another 32 remained unverified and only
three of those indexed correctly. The remaining 64 failed. All 64 cases
at 20° still passed. All 448 real sweeps resolved before the new stage.

Two disjoint spot sets sometimes favour the same incorrect lattice row.
The additional rotation residual limit removed the false accepts observed
during development. These results cover the shared search followed by
fresh indexing. The limit remains provisional outside the tested 0.1°
images and simulated crystal. Keep treating unverified results as provisional.

### Final cell (packet 3a)

Ran DIALS and the native fit on the same packet 2 final scaled files. Counts
agree exactly. The largest differences from DIALS were below 0.000001 Å
and 0.000001°. All three cells also pass §5 against the separate xia2
`p1only` runs. The table gives the native fit and outer-shell completeness
from re-merging those files at the original resolution with `best_unit_cell`.
Checked the CELL record of each merged MTZ.

| Dataset | Spots | a, b, c (Å) | α, β, γ (°) | Outer completeness (xia2) |
|---|---:|---|---|---|
| 8BXT | 168638 | 133.60756 133.60756 58.47900 | 90 90 120 | 100.0% (100.0%) |
| 9XYK | 42329 | 103.63032 66.37521 156.42397 | 90 102.02323 90 | 95.2% (95.2%) |
| 9S04 | 759674 | 87.98444 116.86901 163.68813 | 90 90 90 | 91.4% (91.4%) |

This closes the 9XYK completeness discrepancy above. These are stage
comparisons using archived outputs. Packet 2 timings exclude the fit.

The driver writes `two_theta_refine/cell.json` and includes the fit in
`quicken-xia2.json`. Uncertainties use the residual variance and full
inverse normal matrix propagated through the reciprocal metric. Volume
standard deviations differ from DIALS on 8BXT (1.707 vs 1.493 Å³) and
9XYK (10.921 vs 12.352 Å³). The cubic test checks the correlated case
against σ(V) = 3a²σ(a). The current selection assumes the driver's single
panel and both profile and summation integration.

To reproduce, put each pair of scaled files in `$root/<dataset>/` and run
the following from the repository in a DIALS environment.

```sh
for name in 8BXT 9XYK 9S04; do
    (cd "$root/$name" && dials.two_theta_refine scaled.expt scaled.refl)
done
TWO_THETA_DATA="$root" cargo test -p quicken --lib --bins two_theta -- --include-ignored
```

#### Standalone command and performance

`quicken two_theta_refine scaled.expt scaled.refl` writes
`refined_cell.expt`. The [terminal capture](quicken-two-theta-refine.ansi)
uses 9XYK with `COLUMNS=80`, `--colour=always` and `output.json=cell.json`.
The terminal shows the initial and final angular residuals in degrees.
The JSON includes each step in radians. The initial cell is the
symmetry-compatible starting point. Δ is refined minus initial.

On 8BXT's integrated P1 inputs, both commands selected 168695 reflections
and all six parameters agreed within 0.000001 Å or degrees. dxtbx read the
recalculated cell from the native output.

Medians of three invocations per program on the packet 2 scaled data,
including process startup, reading the HDF5 table and writing the experiment
file. All three datasets ran concurrently on disjoint CPU sets (0–7 for
8BXT, 8–15 for 9XYK, 16–23 for 9S04), with OpenBLAS and OpenMP limited to
one thread. GNU time measured elapsed time and maximum RSS. The native
build used the release profile. Both commands wrote terminal output to files.

| Dataset | DIALS (s) | quicken (s) | Speed-up | DIALS RSS (MiB) | quicken RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| 8BXT | 8.10 | 0.20 | 40.5× | 3261 | 62 |
| 9XYK | 7.23 | 0.24 | 30.1× | 4017 | 52 |
| 9S04 | 17.44 | 0.35 | 49.8× | 5392 | 72 |

The standalone stage took 0.23–0.34% of the corresponding packet 2
end-to-end quicken time. This ratio estimates the extra cost. The driver
runs the fit in process and writes JSON instead of a separate experiment.

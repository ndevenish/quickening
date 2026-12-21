# Beam-centre search comparisons · 2026-12-21

`quicken search_beam_position` against `dials.search_beam_position` on the perturbation
corpus of the [plan](quicken-beam-search-plan.md#4-validation). Each case is a header
model moved in its own plane, searched, then indexed from the search's output, and
scored by `tools/beam_search/score.py`. A case succeeds if the indexing matches the
reference cell, has no hkl offset against the reference indexing, and its refined
centre is within 0.5 px of the reference. False accepts are cases the search accepted
(quicken: confidence not `failed`; DIALS: exit status 0) that fail that test. Honest
failures are cases where the search reported failure. A case can be both an honest
failure and a success, when indexing from the kept header works.

```sh
python tools/beam_search/perturb.py "$corpus" "$runs"/*-base     # DIALS Python
tools/beam_search/run_corpus.sh dials "$corpus" 32 40
OUT_NAME=quicken tools/beam_search/run_corpus.sh quicken "$corpus" 32 40 "$quicken"
python tools/beam_search/score.py "$corpus" quicken --json quicken-score.json
```

Every run: one CPU per case (`taskset`, `nproc=1`), 32 cases at a time on a 72-core
Neoverse-V2 (aarch64). DIALS 3.dev.1591-gefc16a8bd; `dials.search_beam_position` and
`dials.index` with default settings (`joint_indexing=False` on both sides); quicken at
the commit that adds this record. Bulk outputs stay outside Git.

## Corpus

64 cases per dataset: the control (the reference centre), radial shifts of 0.5, 1, 2,
4, 8, 16 and 32 mm in 8 directions, and the 7 header errors of plan §2.1 applied to the
reference centre (`swap`, `mirror_x`, `mirror_y`, `mirror_xy`, `midpoint`, `mm_as_px`,
`px_as_mm`).

| Dataset | Sweeps | Pixel (mm) | Reference centre (px) | Header to reference (px) |
|---|---:|---:|---|---|
| 1VQR | 2 | 0.1024 | (1528.12, 1540.68), (1528.00, 1540.19) | 14.42, 13.92 |
| 36GK | 2 | 0.075 | (1542.10, 1577.99), (1542.25, 1577.95) | 5.67, 5.70 |
| 8BXT | 1 | 0.075 | (2137.56, 2221.18) | 0.26 |
| 9S04 | 1 | 0.075 | (2093.57, 2120.00) | 4.92 |
| 9XYK | 1 | 0.075 | (1569.45, 1555.90) | 0.46 |
| SIMW05 | 1 | 0.075 | (1009.00, 1106.00) | 0 |
| SIMW10 | 1 | 0.075 | (1009.00, 1106.00) | 0 |
| SIMW20 | 1 | 0.075 | (1009.00, 1106.00) | 0 |

The HDRMX references are the archived `dials.refine` runs (`work/refined.expt`); only
these five are archived on the test machine, so the other ten of plan §4.1 are not in
the corpus. The SIMW sets are `quicken sim` sweeps of proteinase K (`2id8.pdb` from
dials.data `multi_crystal_proteinase_k`) on an Eiger2 4M at 200 mm, 0.1° images over 5°,
10° and 20°, `structure.d_min=1.6 intensity.scale=1e-4` (2302, 4534 and 8839 strong
spots). Their reference is the true model (`sim.expt`). The calibrated scale
(5.07 × 10⁻⁶, CC½ = 0.3 at 2 Å over 180°) gives under 300 spots on these sweeps, too few
to index.

## DIALS baseline

HDRMX: 106/320, 22 false accepts, 200 honest failures.

| Bin | 1VQR | 36GK | 8BXT | 9S04 | 9XYK | All |
|---|---:|---:|---:|---:|---:|---:|
| control | 1/1 (0, 0) | 1/1 (0, 0) | 1/1 (0, 0) | 1/1 (0, 0) | 1/1 (0, 0) | 5/5 (0, 0) |
| 0.5 mm | 8/8 (0, 0) | 8/8 (0, 2) | 8/8 (0, 0) | 8/8 (0, 1) | 7/8 (0, 6) | 39/40 (0, 9) |
| 1 mm | 8/8 (0, 0) | 7/8 (1, 0) | 6/8 (0, 2) | 8/8 (0, 0) | 2/8 (0, 6) | 31/40 (1, 8) |
| 2 mm | 8/8 (0, 0) | 2/8 (0, 6) | 2/8 (0, 6) | 2/8 (0, 6) | 1/8 (1, 6) | 15/40 (1, 24) |
| 4 mm | 8/8 (0, 0) | 2/8 (0, 6) | 0/8 (1, 7) | 0/8 (1, 7) | 0/8 (0, 8) | 10/40 (2, 28) |
| 8 mm | 0/8 (8, 0) | 0/8 (0, 8) | 0/8 (0, 8) | 0/8 (0, 8) | 0/8 (0, 8) | 0/40 (8, 32) |
| 16 mm | 0/8 (7, 1) | 0/8 (0, 8) | 0/8 (0, 8) | 0/8 (0, 8) | 0/8 (0, 8) | 0/40 (7, 33) |
| 32 mm | 0/8 (2, 6) | 0/8 (0, 8) | 0/8 (0, 8) | 0/8 (0, 8) | 0/8 (0, 8) | 0/40 (2, 38) |
| metadata | 5/7 (0, 2) | 1/7 (0, 6) | 0/7 (0, 7) | 0/7 (0, 7) | 0/7 (1, 6) | 6/35 (1, 28) |

Cells are successes / cases (false accepts, honest failures). Search wall time: median
12.3 s, max 68.9 s; `dials.index` median 32.6 s.

Narrow sim sweeps: 67/192, 111 false accepts, 14 honest failures.

| Bin | SIMW05 | SIMW10 | SIMW20 | All |
|---|---:|---:|---:|---:|
| control | 1/1 (0, 0) | 1/1 (0, 0) | 1/1 (0, 0) | 3/3 (0, 0) |
| 0.5 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 24/24 (0, 0) |
| 1 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 24/24 (0, 0) |
| 2 mm | 4/8 (4, 0) | 5/8 (3, 0) | 6/8 (2, 0) | 15/24 (9, 0) |
| 4 mm | 0/8 (8, 0) | 0/8 (8, 0) | 0/8 (8, 0) | 0/24 (24, 0) |
| 8 mm | 0/8 (8, 0) | 0/8 (8, 0) | 0/8 (8, 0) | 0/24 (24, 0) |
| 16 mm | 0/8 (8, 0) | 0/8 (8, 0) | 0/8 (8, 0) | 0/24 (24, 0) |
| 32 mm | 0/8 (8, 0) | 0/8 (6, 2) | 0/8 (2, 6) | 0/24 (16, 8) |
| metadata | 0/7 (5, 2) | 0/7 (5, 2) | 1/7 (4, 2) | 1/21 (14, 6) |

## quicken

HDRMX: **320/320, no false accepts, no honest failures.** Refined centres are within
0.08 px of the reference (median 0.046 px; DIALS' successes: median 0.057 px).

| Bin | 1VQR | 36GK | 8BXT | 9S04 | 9XYK | All |
|---|---:|---:|---:|---:|---:|---:|
| control | 1/1 (0, 0) | 1/1 (0, 0) | 1/1 (0, 0) | 1/1 (0, 0) | 1/1 (0, 0) | 5/5 (0, 0) |
| 0.5 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 40/40 (0, 0) |
| 1 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 40/40 (0, 0) |
| 2 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 40/40 (0, 0) |
| 4 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 40/40 (0, 0) |
| 8 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 40/40 (0, 0) |
| 16 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 40/40 (0, 0) |
| 32 mm | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 8/8 (0, 0) | 40/40 (0, 0) |
| metadata | 7/7 (0, 0) | 7/7 (0, 0) | 7/7 (0, 0) | 7/7 (0, 0) | 7/7 (0, 0) | 35/35 (0, 0) |

Search wall time on one CPU: median 11.8 s, max 22.6 s; peak RSS median 523 MB, max
732 MB. `quicken index` from its output: median 5.6 s. Every accepted sweep passed the
Friedel check, and all but 7 the point-symmetry check (there it was not available: the
`px_as_mm` case of each dataset, whose header lies near a detector corner, where the
wide map found no maximum). Point symmetry
produced the chosen centre for 375 of 448 sweeps, the header for 59, header and point
symmetry together for 7, and the `pixels_as_mm` and `midpoint` variants for the
remaining 7. No sweep needed the grid. Confidence: 52 cases `agreed`, 268 `single`.

Narrow sim sweeps: **90/192, no false accepts**, 128 honest failures.

| Bin | SIMW05 | SIMW10 | SIMW20 | All |
|---|---:|---:|---:|---:|
| control | 1/1 (0, 1) | 1/1 (0, 1) | 1/1 (0, 0) | 3/3 (0, 2) |
| 0.5 mm | 7/8 (0, 8) | 7/8 (0, 8) | 8/8 (0, 0) | 22/24 (0, 16) |
| 1 mm | 5/8 (0, 8) | 5/8 (0, 8) | 8/8 (0, 0) | 18/24 (0, 16) |
| 2 mm | 0/8 (0, 8) | 0/8 (0, 8) | 8/8 (0, 0) | 8/24 (0, 16) |
| 4 mm | 0/8 (0, 8) | 0/8 (0, 8) | 8/8 (0, 0) | 8/24 (0, 16) |
| 8 mm | 0/8 (0, 8) | 0/8 (0, 8) | 8/8 (0, 0) | 8/24 (0, 16) |
| 16 mm | 0/8 (0, 8) | 0/8 (0, 8) | 8/8 (0, 0) | 8/24 (0, 16) |
| 32 mm | 0/8 (0, 8) | 0/8 (0, 8) | 8/8 (0, 0) | 8/24 (0, 16) |
| metadata | 0/7 (0, 7) | 0/7 (0, 7) | 7/7 (0, 0) | 7/21 (0, 14) |

Search median 2.5 s, max 319 s (a 5° sweep 32 mm off, which checks all 600 grid points
on one CPU before failing).

On the 5° and 10° sweeps every case fails honestly. Point symmetry declines below 20°,
the sweeps have too few Friedel pairs (under 100), and indexing alone does not identify
the centre: a header 4 mm off on the 10° sweep indexes 98.4% of the spots at 0.32 px,
with a triclinic cell. The successes in those columns come from `quicken index`
refining the kept header. DIALS' 9 successes at 2 mm there sit beside 7 false accepts,
with nothing to tell them apart.

### How the narrow sweeps changed the rules

The first full run on the sim sweeps (before the checks were tightened) had 89 false
accepts. Two changes fixed that, neither of which changes a real-corpus result:

- A centre needs one independent check passing, not just none failing.
- The Friedel check needs 100 pairs (was 50) and a margin of 0.25 over every ±1
  offset (was 0.1). On the corpus, correct indexings won by at least 0.35 (lowest CC
  0.52); the four wrong ones that passed won by 0.11–0.17 over 53–246 pairs.

A rounding bug also declined point symmetry on the 20° sweep (200 × 0.1° summed to
just under 20°); with it fixed SIMW20 succeeds everywhere.

## Off-by-one check

`friedel_check_on_real_indexings` (ignored test; `QUICKEN_FRIEDEL_REFL` lists the
archived `indexed.refl` files) shifts every reference indexing by one row along each
axis and in each direction. The Friedel check passes all 7 reference sweeps and refuses
all 42 shifted indexings:

| Sweep | Reference CC (pairs) | Best ±1 offset CC | Shifted indexings: CC at the shift, at most |
|---|---|---:|---:|
| 9S04 | 0.975 (385) | 0.586 | 0.586 |
| 1VQR sweep 1 | 0.956 (4668) | 0.310 | 0.310 |
| 1VQR sweep 2 | 0.943 (5848) | 0.366 | 0.366 |
| 36GK sweep 1 | 0.921 (969) | 0.390 | 0.390 |
| 36GK sweep 2 | 0.929 (908) | 0.362 | 0.362 |
| 8BXT | 0.834 (1439) | 0.303 | 0.303 |
| 9XYK | 0.789 (3889) | 0.269 | 0.269 |

In the corpus the check refused one real off-by-one: 1VQR `r4_180`, sweep 2, where the
header indexed 80.1% at 0.35 px with Friedel CC −0.236 against 0.942 one row over.
Ranking near-best candidates by RMSD now picks the right one first.

## Cost

Common case (the controls), best of 3, on 8 CPUs (`taskset -c 0-7`):

| Dataset | Search (s) | Search RSS (MB) | `quicken index` (s) | Ratio |
|---|---:|---:|---:|---:|
| 1VQR | 2.49 | 876 | 2.00 | 1.25 |
| 8BXT | 2.61 | 600 | 3.90 | 0.67 |
| 9XYK | 1.37 | 411 | 2.49 | 0.55 |
| 36GK | 3.99 | 948 | 9.01 | 0.44 |
| 9S04 | 2.56 | 893 | 7.79 | 0.33 |

The plan's target, under 10% of full indexing, is not met. One check by indexing (up to
20,000 spots) takes 1.0–1.4 s on its own, a third or more of a full indexing, and every
result is verified that way. Point symmetry takes about 1 s more on a 16M detector
(2.3 s before the scoring loop and the blur were reworked). See the plan's §2.2.

## Header-first validation, 2026-12-21

The preceding sections describe the original M19 search. Reran both manifests
with 32 one-CPU jobs pinned to CPUs 40–71. The same reference cells, Miller
indices and refined centres were used throughout. Report downstream successes
separately from verification. A retained header can index correctly after a
refusal, and reindexing can correct a bad initial fit.

| Variant | Real successes | Simulated successes | Downstream false accepts, real / sim |
|---|---:|---:|---:|
| DIALS baseline | 106/320 | 67/192 | 22 / 111 |
| Original M19 | 320/320 | 90/192 | 0 / 0 |
| Header first, original fallback (`qbeam-a`) | 320/320 | 90/192 | 0 / 0 |
| Share max_cell even off panel (`qbeam-b`) | 315/320 | 89/192 | 0 / 0 |
| Guard large shifts and off-panel estimates, all-spot Friedel (`qbeam-c`) | 320/320 | 90/192 | 0 / 0 |

The last run combines the two guards with all-spot assignment, so its timing
does not isolate the cost of assignment. See the [driver robustness analysis](quicken-xia2-parity.md#robustness-of-header-first-processing)
for the failures that motivated the guards. To repeat the independent audit,
add `--audit-against quicken-v2` (real) or `--audit-against quicken-v3` (sim)
to `score.py` with the final run. All 96 real and 16 simulated verified headers
agreed with archived point symmetry. Before fresh indexing the maximum errors
against the reference were 0.177 and 0.019 px respectively.

| Sweep decision | Real | Simulated |
|---|---:|---:|
| Header, Friedel only | 7 | 1 |
| Header, Friedel and point symmetry | 89 | 15 |
| Header, point symmetry alone | 0 | 0 |
| Fallback, single source | 349 | 48 |
| Fallback, converged sources | 3 | 0 |
| Unverified | 0 | 59 |
| Failed | 0 | 69 |

Each entry below gives downstream successes / false accepts / failures /
unverified cases. The first count can overlap the last two.

| Real | Cases | DIALS | M19 | Header first |
|---|---:|---:|---:|---:|
| control | 5 | 5/0/0/0 | 5/0/0/0 | 5/0/0/0 |
| 0.5 mm | 40 | 39/0/9/0 | 40/0/0/0 | 40/0/0/0 |
| 1 mm | 40 | 31/1/8/0 | 40/0/0/0 | 40/0/0/0 |
| 2 mm | 40 | 15/1/24/0 | 40/0/0/0 | 40/0/0/0 |
| 4 mm | 40 | 10/2/28/0 | 40/0/0/0 | 40/0/0/0 |
| 8 mm | 40 | 0/8/32/0 | 40/0/0/0 | 40/0/0/0 |
| 16 mm | 40 | 0/7/33/0 | 40/0/0/0 | 40/0/0/0 |
| 32 mm | 40 | 0/2/38/0 | 40/0/0/0 | 40/0/0/0 |
| metadata | 35 | 6/1/28/0 | 35/0/0/0 | 35/0/0/0 |

| Simulated | Cases | DIALS | M19 | Header first |
|---|---:|---:|---:|---:|
| control | 3 | 3/0/0/0 | 3/0/2/0 | 3/0/0/2 |
| 0.5 mm | 24 | 24/0/0/0 | 22/0/16/0 | 22/0/2/14 |
| 1 mm | 24 | 24/0/0/0 | 18/0/16/0 | 18/0/5/11 |
| 2 mm | 24 | 15/9/0/0 | 8/0/16/0 | 8/0/10/6 |
| 4 mm | 24 | 0/24/0/0 | 8/0/16/0 | 8/0/6/10 |
| 8 mm | 24 | 0/24/0/0 | 8/0/16/0 | 8/0/10/6 |
| 16 mm | 24 | 0/24/0/0 | 8/0/16/0 | 8/0/14/2 |
| 32 mm | 24 | 0/16/8/0 | 8/0/16/0 | 8/0/14/2 |
| metadata | 21 | 1/14/6/0 | 7/0/14/0 | 7/0/8/6 |

Standalone search on eight CPUs (0–7), one run per real control, took
1.82 s on 1VQR, 3.63 s on 8BXT, 2.17 s on 9XYK, 12.12 s on 36GK and
6.56 s on 9S04. It pays full indexing cost and was slower than M19 on
four of five controls. The driver avoids that duplication. In the single-CPU
corpus jobs the median / maximum search times were 12.7 / 31.8 s real and
2.4 / 203.8 s simulated. Peak search RSS reached 1334 and 319 MB respectively.

## Local Sauter–Poon fallback (packet 6)

The [phase search](quicken-beam-search-plan.md#local-phase-search) targets
the short sweeps for which neither Friedel pairs nor point symmetry supplied
a check. DIALS recovered 17 cases missed by the initial header-first run,
all within 2 mm. In eight of those, an existing quicken candidate had already
refined within 0.021 px of the reference but lacked independent support.

### Calibration and checks

The first trial used two disjoint sets of spots and required the phase
maxima to agree within 1 px and be within 1.5 px of the refined centre.
There were four false accepts. On the 5° mirrored-both case, the two peaks
were only 0.08 px apart but the chosen centre missed by 73 px. Both halves
can select the same wrong lattice row.

Among trial fits passing the indexing limits, correct centres had rotation
RMSDs of 0.012–0.014° on 0.1° images. The incorrect centres in the initial
trial had at least 0.038°. The final rule adds a quarter-frame rotation
limit capped at 0.025° and allows 3 px of phase uncertainty. This calibration
uses the original simulation corpus. It needs validation on different
crystals, spot densities, rotation widths and mosaicities.

With the wide grid disabled to isolate the new stage, the final thresholds
gave 99/192 downstream successes, nine gains and no losses against the
header-first baseline. All 96 accepted cases were correct, including 32
verified by Sauter–Poon. The largest error in the latter 32 centres before
reindexing was 0.015 px or less.

Separately repeated the 5° and 10° radial tests on the same strong spots
at 22.5° + 45° × k for k = 0…7, using all seven shift sizes and no grid.
These 112 additional perturbations were held out of threshold selection.
All 32 accepted solutions passed the downstream checks. Another 3 of
25 unverified cases indexed correctly and 55 failed. These probe new
directions on the same two sweeps and do not establish a general false
accept rate.

### Default order and cost

The default run (`qsp-final`) used the same 32 single-CPU workers on CPUs
40–71 as the header-first run. The corpus executable used release optimisation
with ThinLTO. All 320 real cases passed without false accepts. The 448 sweeps
retained exactly the previous confidence decisions and none ran Sauter–Poon.
The existing methods resolved the large shifts and metadata errors first.

A separate eight-thread smoke test with the normal release build on CPUs 0–7
confirmed that the 20° control, 32 mm shift at 0° and pixel-as-mm error all
skipped the phase search. For the 5° 1 mm shift at 0°, enabling it changed the
result from an unverified header 13.33 px off to a verified centre within
0.003 px. That search took 1.30 s against 0.31 s disabled in single runs.
The fallback adds cost to unresolved sweeps and does not guarantee recovery
beyond its local range.

Enabling the grid gave the same success and confidence for every simulated
case as the isolated run. Median search time was 3.6 s and the maximum was
206.1 s. All earlier successes were retained.

| Sweep | DIALS correct (false accepts) | Header first correct | Packet 6 correct | Verified | Unverified | Failed |
|---|---:|---:|---:|---:|---:|---:|
| 5° | 21 (41) | 13 | 18 | 16 | 18 | 30 |
| 10° | 22 (38) | 13 | 17 | 16 | 14 | 34 |
| 20° | 24 (32) | 64 | 64 | 64 | 0 | 0 |
| All | 67 (111) | 90 | 99 | 96 | 32 | 64 |

Both quicken variants had zero false accepts. Relative to the preceding
per-bin table, the downstream success counts changed only at 0.5 mm (22 to
23), 1 mm (18 to 21) and 2 mm (8 to 13).

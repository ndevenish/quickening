# M19 · Robust beam-centre search for rotation sweeps

Find a beam centre that indexes correctly from a header that may be badly wrong, more
reliably than `dials.search_beam_position`. This is the first prerequisite of a
xia2-style driver: xia2 runs the search after `find_spots` and `detect_blanks`, unless
`trust_beam_centre` is set.

```sh
quicken search_beam_position imported.expt strong.refl nproc=8
quicken index optimised.expt strong.refl
```

The deliverable is a Rust command that runs without Python. It reads `find_spots`'
output and never decodes images again. It writes an `.expt` with the chosen centre
and a JSON report: the candidates, how each was checked and the confidence.
It is a quicken algorithm, so it is judged by usefulness metrics
([validation §3](validation.md#3-usefulness-metrics)), not by parity with DIALS.

**Status (2026-12-21): packets 1–6 implemented**
([parity record](quicken-beam-search-parity.md)). On the five local HDRMX sets: 320/320
cases, no false accepts (DIALS: 106/320, 22 false accepts). On narrow sim sweeps before packet 6: 90/192,
no false accepts (DIALS: 67/192, 111). The header-first revision changes
the narrow-sweep and timing gates (§5).

Packet 6 adds a local Sauter–Poon fallback for unresolved sweeps. The
motivation was the 17 small perturbations on 5° and 10° simulations that
DIALS recovered and the header-first command missed.

Scope: single-panel rotation sweeps, the inputs native rotation indexing accepts
([indexing §4.5](indexing.md#45-rotation-indexing)). Stills are out of scope:
`screen`'s estimates already serve them, and `dials.search_beam_position` refuses a
still sequence (validation §3).

## 1. Why the DIALS search fails

The default method (`dials/algorithms/beam_position/labelit_method.py`, after
Sauter & Poon 2010):

1. It takes a random subset of 10,000 spots (`seed=42`), maps them to reciprocal
   space **at the header geometry**, and runs one 1D-FFT (DPS) search for basis
   directions.
2. It scores trial origin offsets on a grid of ±`mm_search_scope` (4 mm). The score is
   how well the trial reciprocal-lattice points fit **those fixed directions**
   (`_sum_score_detail`). The directions are never searched again at a trial centre.
3. Among the grid scores above 90% of the maximum, it picks the one **closest to the
   header**, then refines it with a simplex.

So it fails in predictable ways:

- **Header errors outside ±4 mm** are never reached.
- **Directions found at a wrong centre** are themselves wrong, so the score surface
  around the true centre is degraded exactly when the search matters.
- **A flat or multi-modal score surface** (few spots, ice, a second lattice) resolves
  towards the header by the 90% rule.
- **No check:** it returns its best point whether or not it indexes, and has no
  confidence measure.
- It sets the goniometer's fixed rotation to identity while scoring. This is harmless
  for single-axis sweeps; whether it matters on multi-axis goniometers has not been
  checked.

These are read from the code. §4 measures how often they happen.

## 2. Design

The search only needs to land inside indexing's convergence basin. Static refinement
with the beam free then finishes the job. So robustness comes from diverse candidates
and a direct check, not from a more precise single estimator.

### 2.1 Candidates

All cheap; all from `strong.refl` and the models, except where noted:

| Source | Notes |
|---|---|
| Header | As imported. |
| Header metadata errors | Fast and slow swapped; mirrored about the detector centre (each axis, and both); the detector midpoint; the value scaled by the pixel size (unit mix-up). These catch header bugs that no local search reaches. |
| Point symmetry | `screen`'s method 3 ([spotfinding §4](spotfinding.md#4-quicken-screen-rapid-feedback)) on the deduplicated sweep spots. Independent of indexing. Declines below 20° of rotation and above 30% recurring spots. Measured on rotation data: 9S04 0.33 px, 9XYK 0.12 px and 8BXT (shifted) 0.45 px from the refined centre (validation §3). As built (`beam::point_symmetry_wide`), the window covers the whole detector: a coarse map of the spot density's self-convolution by FFT, on bins of ⌈max(w, h)/1400⌉ px (at least 2) from all spots, normalised by the usable-pixel mask's; its `point_symmetry.peaks` (2) highest local maxima, at least 4 bins apart, are each refined by `screen`'s fine search on up to 200,000 spots. The mask is the NXmx static mask or, failing that, the Eiger filewriter's `detectorSpecific/pixel_mask`, which dxtbx does not read: without it the module gaps pulled the estimate off on 8BXT and 9S04. An estimate whose σ is above 1 px is still a candidate but does not check one (§2.3). |
| Coarse wide grid | Only if no earlier candidate passes: trial centres spaced `grid.spacing` (1.5 mm) within `grid.max_shift` (40 mm) of the header, on the detector, nearest first, at most `grid.max_trials` (600), checked in batches of the thread count. |
| Sauter–Poon | A local ±4 mm search after metadata corrections and before the grid (§2.3). |

Not used on rotation data: the virtual powder (7.6 px off on 8BXT), and the average
background unless Bragg spots are masked first (on 9S04 it took accumulated spots for
19 "rings", ± 5.8 px). Both stay in `screen`.

Candidates within 1 px of each other are merged.

### 2.2 Check by indexing

First index every strong spot from the header. Require the absolute indexed
fraction and RMSD limits in §2.3. A passing Friedel check gives
`header_verified`. On sweeps of at least 20°, also check point symmetry if
refinement moves the centre more than the minimum agreement limit (1.56 px).
A disagreement vetoes the header. If Friedel evidence is unavailable on such
a sweep, require agreement with point symmetry regardless of movement.
Below 20°, when indexing passes and Friedel evidence is unavailable, try
metadata corrections and Sauter–Poon before retaining an `unverified` header.
A failed check, poor indexing or insufficient evidence on a wider sweep
starts the fallback search.

Use the full header indexing's max_cell estimate throughout the fallback when
available and the header centre is on the panel. Off the panel, estimate from
each candidate as before because a unit error can corrupt the shared value.
The subset alone can underestimate the longest axis (8BXT, 134 Å,
estimates of 76 Å at 5k and 68 Å at 2k). Keep the 20,000 default for messy data
even when fewer spots work on the clean corpus.

For each merged fallback candidate, in parallel:

1. Move the detector origin in its plane so the beam meets the candidate, as
   `dials.import fast_slow_beam_centre` does (`screen`'s override in
   `commands/screen.rs` already does this).
2. Index a subset of the spots with native FFT3D indexing: at most about 20,000 spots,
   spread over the whole sweep.
3. Refine statically with the beam and detector free.
4. Score by indexed fraction and positional RMSD. Record the refined centre.
5. For passing fits, assign all strong spots with the refined crystal, using
   native rotation indexing's tolerance and duplicate rejection. Compute the
   Friedel check from these assignments without repeating the crystal search.

Check the header and wide point symmetry first, then header variants. Stop
on verified success. For unresolved sweeps with an on-panel header and an
available max_cell, try Sauter–Poon next. A header that already passed indexing
without independent evidence on a short sweep skips the repeated header trial
and the grid. Only run grid batches if no candidate passed the indexing limits.
Stop at the first batch that meets those limits. `sauter_poon=False` restores
the earlier search order and acceptance rules.

Among those that pass, the smallest RMSD comes first: all are within the
indexed-fraction tolerance of the best, and a centre one row off can index as many
spots but fits them worse (1VQR, 80.1% at 0.35 px against 79.7% at 0.24 px). The first
of them that §2.3's checks do not refuse is chosen. If refinement from candidates of
two source families (header and its variants, point symmetry, Sauter–Poon, grid) converges within
0.5 px on that centre, the report says so (`agreed`).

For a Friedel-verified header within 1.56 px the driver should perform exactly one full
indexing, zero point-symmetry searches and zero subset fits. Measure the
incremental time against explicit trust. Time the standalone command separately
as it pays for full indexing even if its caller indexes again.

### 2.3 Acceptance and the off-by-one check

A centre that is wrong by one reciprocal-lattice row can still index well, with an
hkl offset (the error xia2's `check_indexing_symmetry` looks for). Two independent
checks:

- **Point-symmetry agreement:** the refined centre must lie within 3σ of the point
  symmetry estimate (with σ floored at 0.25 px, as in `screen`'s consensus).
  Disagreement is flagged, not silently resolved.
- **Friedel correlation:** for the strong-spot intensities, the correlation between
  I(hkl) and I(−h−k−l) at the chosen indexing against its ±1 offsets in each
  direction. The chosen indexing must be the clear maximum.

Acceptance rule, as built: indexed fraction ≥ 0.5 and within 0.1 of the best
candidate's; positional RMSD ≤ 1 px and ≤ 1.5 × the best RMSD among the candidates
within that tolerance. Require at least one independent check to pass.
A failed point-symmetry or Friedel check always vetoes the candidate.
Below 20°, the split phase test below can supply missing evidence. The limits come from the reference indexings (fraction 0.67–0.99, RMSD ≤ 0.53
px). The requirement that a check pass was added in packet 4: on narrow sim sweeps a
wrong centre indexes as well as the right one, with a distorted cell, so indexing
alone accepted wrong centres. If no candidate passes, the command keeps the header and
reports failure. It does not guess.

The checks' limits: the refined centre within 3·√(max(σ, 0.25)² + 0.25²) + 0.5 px of
the point-symmetry estimate (σ ≤ 1 px, else not available); the Friedel rank
correlation of mean intensities, over at least 100 pairs, beating every measurable ±1 offset by
at least 0.25. On the corpus correct indexings won by at least 0.35 and wrong ones by
at most 0.17; the first thresholds (50 pairs, 0.1) let four wrong ones through.

#### Local phase search

The native implementation in `crates/index/src/fft1d/origin.rs` uses the
Sauter–Poon phase score with quicken's DPS implementation. It is an adaptation.
Split at most 10,000 spots spread over the sweep into two interleaved halves.
Each half needs at least 100 spots. Independently find up to 20 DPS directions
at the header geometry, preserving the sweep rotations. Skip the search outside
the supported 3–1000 Å max_cell range.

For each half, shift the panel in its own plane over ±4 mm at 0.2 mm spacing.
Use up to 512 spots for this grid. Reproject at each trial and sum the cosines
of the phases at reciprocal zero for directions with a peak at channel ≥11
and amplitude above a quarter of the spot count. Among trials above 90% of
the best score, start nearest the header. Refine on the full half with five
successively halved steps starting at 0.1 mm. Each on-panel maximum can seed
indexing. Recheck existing fits if a maximum coincides with an earlier seed.

On a sweep below 20°, both peaks must be within 3 px of each other and of
the refined centre. Each needs at least five contributing directions and
a mean cosine ≥0.75. Also require rotation RMSD ≤¼ frame and ≤0.025°.
The two halves can pick the same wrong lattice row. The rotation bound
addresses this observed failure, and needs testing on new crystals and
oscillation widths. On wider sweeps the phase search only proposes candidates.

### 2.4 Output

- `optimised.expt`: the refined models of the accepted candidate, or the header models
  on failure or when unverified.
- `output.json` (schema in `schemas/`): every candidate with its source, the indexing
  score, the refined centre and each check's result, including the split
  `sauter_poon` peaks and `verified_by_sauter_poon`; the chosen one; a confidence
  (`header_verified` or `unverified` as above, `agreed` when two or more independent sources converge, `single` when one source
  passes alone, `failed`). The types are the command's own
  (`commands/beam_search_file.rs`): `screen`'s `Consensus` describes agreeing
  estimates, not checked candidates, so it did not fit.

### 2.5 Where the code lives

- Point symmetry and the header variants move from `commands/beam_centre.rs` into the
  `quicken-screen` crate's `beam` module, so `screen` and the new command share them.
  `screen` keeps its estimates and does not check by indexing: it has to stay fast.
- The check by indexing and the command live in `crates/quicken/src/commands/`, next
  to `rotation_index.rs`.
- A xia2-style driver calls the same library function. It does not shell out.

## 3. What a beam-centre change does not change

With DIALS' and xia2's default `find_spots` settings, the strong spots do not depend on
the beam centre. Thresholding and labelling work in pixel space; `xyzobs.mm` and `rlp`
are derived from the geometry and recomputed. The exceptions are resolution-dependent
filters (`d_min`, `d_max`, ice-ring filtering, resolution-range masks). With those set,
a new centre needs the spot list re-filtered. quicken, like DIALS, applies them as a
pixel mask before thresholding, not after labelling (answered in packet 1), so with
them set a new centre means running `find_spots` again. Neither `quicken xia2` nor
xia2 sets them by default.

## 4. Validation

### 4.1 Ground truth

The refined beam centres from the archived HDRMX `dials.refine` runs, used for the
[native refinement validation](quicken-refine-plan.md#hdrmx-validation-on-2026-12-20):
1VQR, 8BXT, 9XYK, 36GK, 9S04, 6DKM, 9RP2, 7PD5, 5SP6, 9CN2, 5K7M, 9PBX, 9HG3, 3OUT and
6NKQ. Also the dials.data rotation sets. The archive holds `imported.expt` and
`strong.refl` for each, so the corpus needs no new spot finding: only the detector
model is perturbed.

### 4.2 Perturbation corpus

Every dataset with:

- **Radial shifts** of 0.5, 1, 2, 4, 8, 16 and 32 mm in 8 directions (56 cases).
  DIALS' ±4 mm scope sits in the middle, so the corpus shows the cliff on both sides.
- **Metadata errors**: the header variants of §2.1 applied to the true centre.
- **Unshifted**, as a control.

As run: the five HDRMX sets archived on the test machine (1VQR, 36GK, 8BXT, 9S04,
9XYK), and sim sweeps of 5°, 10° and 20°. Low signal, ice rings and the dials.data sets
are not yet in the corpus.

`quicken sim` for conditions the real data does not cover, where sim can produce them
([sim §2](sim.md#2-model)): sweeps of 5°, 10° and 20° (point symmetry declines below
20°, so the grid is the fallback), low signal (few spots), and ice rings. Multiple
lattices are not modelled by sim yet ([sim §6](sim.md#6-validation-and-open-points)),
so they are not covered.

### 4.3 Scoring

A case succeeds if the chosen centre indexes to the reference cell, with no hkl offset
against the reference indexing, and the refined centre is within 0.5 px of the
reference. Reported per dataset, per shift size and per case type:

- success rate;
- false accepts (an accepted centre that fails the success test): the critical number,
  which should be zero;
- unverified headers, with their downstream success count reported separately;
- honest failures (`failed` reported, header kept);
- wall time and peak RSS.

### 4.4 Baseline

`dials.search_beam_position` (default method, default settings) on the same perturbed
inputs, then `dials.index` from its output, scored by the same rule. This also
measures how often the DIALS search fails, which has not been written down.

Tooling under `tools/beam_search/`: a perturbation script writing the corpus manifest
(dataset, case, true and perturbed centre), runners for both commands and a scorer.
Bulk outputs stay outside Git; the manifest and a summary table go in the parity
record.

## 5. Implementation order

| Packet | Work | Gate |
|---|---|---|
| 1 ✅ | Corpus tooling and the DIALS baseline on all HDRMX sets. Confirm §3's filter question. Freeze the acceptance thresholds of §2.3 from the unshifted controls. | Baseline table committed in a parity record (`docs/quicken-beam-search-parity.md`). |
| 2 ✅ | Move point symmetry and the header variants into `quicken-screen`; `screen` output unchanged. | `screen` tests and the validation §3 numbers reproduce. |
| 3 ✅ | `quicken search_beam_position` with header, header variants and point symmetry as candidates, the check by indexing, and the report. | Beats the baseline's success rate on the radial shifts within ±4 mm, with zero false accepts. |
| 4 ✅ (narrow-sweep successes partial) | The wide grid, and the wide point-symmetry map. | Success on the 8–32 mm shifts and on the narrow sim sweeps, zero false accepts. |
| 5 ✅ | The Friedel off-by-one check. | Catches deliberately offset indexings (one reciprocal-lattice row shift) on every HDRMX set. |
| 6 ✅ | Sauter–Poon local fallback and narrow-sweep verification. | Improve narrow recovery with zero false accepts. |

Release gate for header-first processing: **zero false accepts**, at least
320/320 real and 90/192 simulated downstream successes. Report each bin against
DIALS and M19. Allow explicit abstention on narrow sweeps. Record verified
coverage and correctness separately so retained headers cannot inflate it.

## 6. Open questions

- Multi-sweep inputs: search per sweep, or jointly when sweeps share a detector
  position. Start per sweep.
- Multi-panel detectors wait for multi-panel native indexing.
- Whether the beam-free static refinement needs the distance fixed on narrow sweeps,
  where beam and distance correlate.
- Can metric symmetry distinguish the remaining narrow-sweep ambiguities
  without assuming the lattice type in advance?
- With the header far outside the panel (`px_as_mm`), the wide point-symmetry map
  finds no maximum; the header variants cover that case.
- When nothing passes, the grid's 600 checks take up to 5 minutes on one CPU.

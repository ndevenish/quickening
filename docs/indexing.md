# Indexing: candidate cells in `screen`, and `quicken index`

Detailed design for deciding which of a few candidate unit cells a serial dataset has
(in `quicken screen`), and for `quicken index`. The top-level plan is
[PLAN.md](../PLAN.md); the spots these use come from `screen`
([spotfinding §4](spotfinding.md#4-quicken-screen-rapid-feedback)); how the results are
judged is [validation.md](validation.md).

Status as of 2026-12-20. §2 is implemented (M10) in `quicken-index` and `screen`, except
where marked *not yet*. §4.1 and the DIALS-equivalent part of §4.2 are implemented
(M11): `quicken index` without a cell, and with a known cell and space group. §4.3 is
implemented (M12). Rotation indexing (§4.5) runs natively for single-panel sweeps; other inputs are rejected as not implemented. §3, the rest of §4.2, and §4.4 are design only.

---

## 1. Scope and names

The problem that starts this: a large serial (XFEL) dataset whose crystals have one of a
few candidate unit cells (in practice at most about three, usually very different from
each other), and one cell for the whole dataset. Decide which cell it is, allowing for a
stated uncertainty in the geometry and for per-shot wavelength jitter.

| Piece | Home |
|---|---|
| Cell and symmetry models, predicted reflection lists, the powder likelihood (§2), the pair test (§3), orientation search and indexing (§4) | Library crate `crates/index` (`quicken-index`), created at M10 |
| Choosing between candidate cells | `quicken screen`, `cell.candidates=…` (§2) |
| Finding a cell with no prior knowledge; indexing with a known cell | `quicken index` (§4) |
| A cell suggestion during screening | `screen`, opt-in, by indexing a sample of hits with the `index` library (§4.3) |

**Names (decided 2026-11-27):** `index` is the full indexing process. With no cell it
starts from no prior knowledge (the default). Candidate cells are an optional prior, as in
`dials.index`'s `known_symmetry`. Choosing between candidates from pooled spots is not
indexing and lives in `screen`: it is a whole-dataset summary of spots `screen` already
finds, and approximations are acceptable there
([validation §3](validation.md#3-usefulness-metrics)).

---

## 2. Candidate cells in `screen`: the powder likelihood

### 2.1 Idea

Every strong spot's reciprocal-space length q = |s₁ − s₀| = 1/d is known from the geometry
without indexing. Pooled over many randomly oriented stills, the q values of Bragg spots
cluster on the lines of the cell's reflection list (a "virtual powder"), and the q values
of everything else (noise, ice, salt, edge artefacts) form a smooth background. Each
candidate predicts a different set of lines; the data say which set fits.

This needs no indexing, uses every hit, and costs a table lookup per spot per candidate.
It uses line **positions** only, not intensities, so preferred orientation (albion,
[validation §3](validation.md#3-usefulness-metrics)) does not bias it, though it does make
spots non-independent (§2.5).

### 2.2 Model

For candidate k (cell and space group):

- **Lines:** the unique q_j of all reflections allowed by the space group (systematic
  absences applied, so centring matters), with multiplicity m_j, up to the data's q_max.
- **Comb:** `C_k(q) = Σ_j m_j · N(q; q_j, σ(q)) / ρ̄_k(q)`, where ρ̄_k is the same sum
  averaged over ±3σ(q) (a box; 1 where there are no lines). C_k has a local mean of 1
  on the scale of a few line widths: it carries the line *structure* and none of the
  envelope. **Decided 2026-11-27, after the first PAL runs:** the design normalised by
  the lines' smooth density (4πq²V) instead, which left C_k with structure on the
  scale of the background's smoothing; with wide σ and w → 1 every candidate (and the
  decoy) then fitted the slow variations of the spot density that b misses (masked
  strips, gaps, the beamstop edge), and the wrong cell won on 2 of 4 runs. The
  high-pass comb can only gain from spots concentrated on lines relative to their
  immediate neighbourhood.
- **Background:** b(q), the density of observed spots smoothed on the same wide scale.
  It absorbs everything smooth that is common to all hypotheses: the Lorentz factor,
  intensity fall-off, detector coverage, the beamstop and the noise spots.
- **Spot density under k:** `p_k(q) = b(q) · (1 + w_k · (C_k(q) − 1))`, where w_k ∈ [0, 1]
  is the fraction of spots that sit on lines. w = 0 is the null model (no lattice).

Since b is common to all hypotheses, it cancels in every likelihood ratio. The
log-likelihood ratio of candidate k against the null, per spot, is

```
ℓ_ik = log(1 + w_k · (C_k(q_i) − 1))
```

**Occam's razor comes for free.** Where a cell's lines are closer together than σ, its
comb is flat (C ≈ 1), so ℓ ≈ 0: a big or low-symmetry cell, or any cell at high
resolution, gains nothing from "explaining" spots. A supercell can't win by having more
lines; it wins only if the data show the extra lines. So all candidates use one common q
window (from the beamstop edge to the detector's corner resolution); the unresolved part
contributes nothing by itself.

**Line width** σ(q) combines the spot-centroid error (from `screen`'s spot sizes), the
beam-centre and distance uncertainty that remains after fitting (§2.3), and the bandwidth
within one shot: σ² = σ_spot² + (q · Δλ/λ)². Fitted per candidate within
[0.22, 2.7] × its start (0.3 px of centroid error, converted to q at the median spot).
The true cells on PAL data fit at 0.4–0.75 px; wider caps (4.5×, 33×) let sparse wrong
combs widen their lines over clusters of spots (§5).

### 2.3 Geometry: global nuisances and per-shot jitter

- **Global (per dataset, per candidate):** beam centre (x, y), and one q scale s. The
  detector distance and the mean wavelength are almost degenerate (both scale q at low
  angle), so they are fitted together as s and reported as an equivalent distance. Also
  w_k and σ. Gaussian priors from `geometry.uncertainty` (§2.6) on the offset and
  ln s, centred on the header geometry (centring them on `screen`'s beam-centre
  estimate: *not yet*); σ is bounded (§2.2) and w has a flat prior. The beam-centre offset is linear in each spot's q
  (`q + ∂q/∂x·dx + ∂q/∂y·dy`, the gradients stored per spot).
- **Fitting** (`Model::fit`): a grid over (dx, dy, ln s) within ±2σ / ±3σ of the priors,
  scored on the pooled q histogram of a subsample of `cell.search_frames` frames with
  the lines 4× wider and widened by the jitter (so the frames can be pooled and the steps
  coarse); Nelder–Mead on the full per-frame model from the two best distinct grid
  points on that subsample; a final Nelder–Mead on up to 4× as many frames; then the
  per-frame terms on all frames. The scale is the multimodal direction (the comb
  aliases), which is why the grid comes first. The lines are merged into bins of 1/8 of
  the narrowest allowed line width once per candidate, so a big cell's comb costs no
  more to rebuild than a small one's.
- **Comparison:** candidates are ranked by the maximised log posterior (they have the
  same 5 parameters, so a Laplace correction would mostly cancel; not done). Against
  the null (no parameters) the log line warns when the best ln LR is below
  (5/2)·ln(frames), a BIC-style penalty.
- **Per shot:** each frame f has its own q scale κ_f = λ̄ / λ_f from wavelength jitter,
  with prior κ_f ~ N(1, σ_λ). It is integrated out per frame, on a grid over ±3σ_λ
  fine enough that a line at q_max moves by at most σ/2 between points (3–31 points):

  ```
  L_fk = ∫ p(κ) · Π_i (1 + w_k (C_k(κ · s · q_i) − 1)) dκ
  ```

  A frame has tens to hundreds of spots, so κ is weakly determined per frame. Integrating
  it out (rather than fitting it) is what keeps sparse frames from overfitting.
- Jitter blurs lines in proportion to q, so the low-resolution lines carry most of the
  evidence. Where spots per frame are many and q_max is high, κ_f is well determined and
  its posterior is a useful per-shot wavelength estimate (a later table column).

### 2.4 Output

- Per candidate: total log Bayes factor against the null and against each other
  candidate, posterior probability, fitted geometry (beam centre, equivalent distance,
  σ, w), and the bootstrap interval (§2.5).
- Per frame (table columns, *not yet*): `cell_llr_<k>`, the log-likelihood ratio of each
  candidate against the null. That's the per-frame cell assignment if a dataset ever
  turns out to be a mixture, at no extra cost.
- **`output.cells` (JSON) is how a calling program gets the result** (decided
  2026-11-28). It is written whenever it is asked for, whatever the outcome; it needs at
  least one `cell.candidate`. Schema version 1 (`schema_version`, bumped on an
  incompatible change; adding a field is compatible).

  Its JSON Schema, `schemas/quicken-screen-cells.v1.schema.json`
  ([formats §6](formats.md#6-quickens-own-json-outputs-and-their-schemas); types in
  `crates/quicken/src/commands/cells_file.rs`), is the authoritative field list, types
  and nullability; the table below is an overview. **Stage fields are always present and `null` when the
  analysis stopped before that stage** (`rings_found_d` … `candidates`; `status` says
  where it stopped), so a reader never needs a key check; only `histogram` is omitted
  unless asked for.

  | Field | Meaning |
  |---|---|
  | `status` | `decisive`, `not_decisive`, `no_fit`, `too_few_frames` or `no_spots` |
  | `summary` | one line for a person, e.g. `TDO_31 (P 31 2 1, ≈ 117.2 117.2 100.6 90 90 120): decisive, ln B 1291 over hewl (bootstrap 5%: 1205); 4622 frames`; also the last `Cell:` log line |
  | `warnings` | `[{code, message}]`: `similar_lines`, `no_candidate_fits`, `decoy_competitive` (the best does not stand out from its decoys) |
  | `best`, `runner_up` | candidate names (null before fitting; `runner_up` also null with one candidate) |
  | `ln_bayes_factor`, `ln_bayes_factor_bootstrap_5pct`, `decisive_threshold` | best over runner-up and its frame-bootstrap 5th percentile (null without a runner-up), and `cell.decisive` |
  | `best_decoy`, `ln_bayes_factor_over_decoys`, `ln_bayes_factor_over_decoys_bootstrap_5pct` | the calibration (§2.5): the best candidate's highest-scoring decoy, and the best's ln B over it with its frame-bootstrap 5th percentile (negative: the decoy scores better); null without decoys or a fit (added 2026-11-28, schema still v1) |
  | `candidates[]` | per candidate, then the best candidate's decoys (`decoy: true`, named `<best>~<n>`): `name`, `unit_cell`, `space_group`, `ln_lr` (against no lattice), `log_prior`, `posterior` (null for the decoy), `implied_unit_cell` (edges × the fitted scale, which also carries any distance or mean-wavelength error), `beam_offset_px`, `beam_centre_px` (absolute, first file), `scale`, `w`, `sigma` |
  | `frames_screened`, `frames_with_min_spots`, `frames`, `spots`, `spots_left_out` | how much data went in, and what the ring, hot-pixel and recurrence filters removed |
  | `d_range`, `d_excluded`, `rings_found_d` | the window, every excluded d range (given, ice, found), and the dataset rings found (§2.5) |
  | `inputs`, `header_beam_centre_px`, `parameters`, `program`, `quicken_version` | provenance: the files, the `cell` and `geometry.uncertainty` parameters |
  | `histogram` | only with `cell.histogram=True` (MBs): the pooled q histogram at the best fit's geometry, its background, the exclusions and each candidate's lines, for `tools/plot_cells.py` |

  `decisive` needs all of: a runner-up beaten by `cell.decisive` in 95% of the frame
  bootstrap, a best candidate that fits better than no lattice (ln LR ≥ (5/2)·ln
  frames), and, with `cell.decoy`, a best candidate that beats its best decoy by
  `cell.decisive` in 95% of the bootstrap (§2.5). The exit
  code is 0 for every status; an error (an unreadable candidate, an empty resolution
  window from `cell.d_min`/`d_max`) stops `screen` as any parameter error does.
- Log lines at the end of screening (a running total during screening: *not yet*): a
  table of the candidates, the warnings, and `Cell: <summary>`.

### 2.5 Streaming, independence and failure modes

- **Streaming (*not yet*):** with the global nuisances fixed, each frame adds `log L_fk`
  per candidate and the totals just add up. Refit the global nuisances on a growing pool
  (e.g. after 200, 1000, 5000 hits, then every 5000), then re-sum. Each C_k is already
  tabulated on a fine q grid, so a spot costs a lookup. Now the spots are gathered while
  screening (frames with ≥ `cell.min_spots`, a reservoir sample of `cell.max_frames`)
  and fitted at the end.
- **Fixed-pattern spots** (found on PAL data, 2026-11-27): a spot that recurs at the same
  pixel has a constant q, which looks like a powder line to every candidate. Before
  fitting, spots on or next to a hot pixel (`hot_pixels.fraction`, counted during the
  same screening) are left out, then spots in 2×2-pixel cells (with their 8 neighbours)
  that hold spots on ≥ `cell.max_recurrence` (2%) of the frames, then frames left with
  fewer than `cell.min_spots`. Preferred orientation also repeats Bragg spots, so the
  second filter can cost real evidence: 0.02 removed 66% of a hewl run's spots, so it
  is off by default (`cell.max_recurrence`).
- **Rings** (found on PAL data, 2026-11-27) put many spots at one d on a frame, and
  every candidate gains from them: before ring rejection the wrong cells scored ln LR
  in the thousands and the wrong cell won on 2 of 4 runs. Three layers:
  - *Per frame*, as each frame is gathered: a frame's spots within 2 px (of q) of each
    other, at least `cell.ring_spots` (6) of them and 4× the frame's mean density, are
    left out. One crystal puts at most a few spots on a powder line per frame. On the
    PAL runs this removes 30–58% of spots (ring-noisy samples).
  - *Across the dataset*, after collation (no second pass over the images): the
    per-frame ring finder of `screen` ([spotfinding §4](spotfinding.md#4-quicken-screen-rapid-feedback))
    runs on every frame, misses included; its rings' d are collected, binned at 2 px of
    q, and bins found on ≥ `cell.min_ring_frames` (1%) of the frames and ≥ 3× the bins
    2–6 away are left out with a bin either side. This finds rings too weak to see on
    most frames; on PAL CcP run 200 it finds the 4.40–4.55 Å ring that the beamtime's
    integration excluded by hand, and 3.8 and 2.06 Å. Without the local-peak test it
    merged scattered detections into broad bands (10–25 Å).
  - *Known rings*: ice by default (`cell.exclude_ice`), others with
    `cell.exclude_resolution_range`.
- **Centroid bias near the beamstop:** `screen`'s centroids are not background
  subtracted, and the background rising towards the beam pulls them inward. On PAL
  hewl run 100 the d 36 and 23 Å peaks sat ~0.8 px inside their lines while lines past
  d 12 Å matched to 1e-4 Å⁻¹; the low-resolution peaks then pulled the scale fit. So
  `cell.d_max` defaults to 15 Å.
- **Candidate cells are approximate:** a cryo cell against room-temperature data, or a
  cell from another beamtime. The fitted scale absorbs an isotropic difference
  (`cell.scale_uncertainty`, 2%, in quadrature with the geometry); the PAL TDO_31 data
  fit at 1.025–1.035, matching xia2.ssx's cells (116.4–117.5 against 114.3 Å) times the
  refined distance (117.2 against 118.0 mm). Anisotropic differences are not modelled.
- **Independence is assumed and isn't true.** Preferred orientation repeats the same
  spots from frame to frame (albion: 92% of strong spots recur), and bright frames
  dominate. The raw log Bayes factor is overconfident. A bootstrap over **frames**
  (resampling whole frames) gives the interval, and "decisive" uses its lower bound.
- **Scale-degenerate candidates:** two candidates whose line lists match under a q scale
  within the prior on s can't be told apart by this test. Before screening, check each
  pair (correlate their combs over the allowed scale range) and warn.
- **Sub- and supercells:** the evidence between them comes only from the extra lines.
  Flag related pairs (via Niggli reduction) in the log (*not yet*).
- **Unknown cell:** if no candidate beats the null clearly, say so.
- **Calibration against decoys** (decided 2026-11-28, from the PAL runs in §5): beating
  the null and the other candidates is not enough. A cell with few lines of high
  multiplicity, given a free scale, offset, w and σ, lines up with whatever clustering
  of spots is left (strong reflections repeated by preferred orientation, ring
  residue), and the frame bootstrap does not see it. So the best candidate is fitted
  against `cell.decoys` (8) wrong cells of its own kind (`powder::decoys`): the same
  space group (so the same absences and multiplicities, about as many lines), with
  the free parameters of its lattice system moved. Non-cubic cells change shape at the
  same volume (edges 6–12% apart, the isotropic part removed, since the scale fit
  would absorb it; angles 2–5°). A cubic cell can only change size, by 2.5–4.5 σ of
  the scale prior (≥ 6%), beyond the scale search. Deterministic. Decoys are fitted
  exactly as the candidates are (all 5 parameters, run in parallel). Fixing the beam
  offset at the candidate's fit would have been cheaper, but it took 20–60 off each
  decoy on the PAL runs, which favours the candidate. The best is decisive only if it
  also beats its best decoy by `cell.decisive` at the bootstrap's 5th percentile. Only
  the best is calibrated (the verdict is about it). Costs about 8 candidate fits more
  (≈ 20–60 s on 72 cores for the PAL runs).

### 2.6 Parameters

In `screen`'s master PHIL (`crates/quicken/src/params/screen.phil`, with the help
text):

```
cell {
  candidate = "CcP: 51.7 76.6 107.4 90 90 90 P212121"   # .multiple
  d_max = None              # default: 15 Å (centroid bias near the beamstop, §2.5)
  d_min = None              # default: the spots' 98th percentile, not below 2.5 Å
  exclude_resolution_range = None   # .multiple, d range (Å)
  exclude_ice = True
  min_spots = 30
  scale_uncertainty = 0.02  # the candidate cell vs the true one, isotropic
  max_recurrence = None     # e.g. 0.02; off: preferred orientation repeats Bragg spots
  ring_spots = 6            # per-frame rings (§2.5)
  min_ring_frames = 0.01    # dataset rings (§2.5)
  max_frames = 20000
  search_frames = 1000
  decisive = 4.6
  decoy = True              # calibrate the best against its decoys (§2.5)
  decoys = 8
}
geometry.uncertainty {      # 1σ
  beam_centre = 3           # px
  distance = 1.0            # mm
  wavelength = 0.002        # mean, relative
  wavelength_jitter = 0.002 # shot to shot, relative rms
  bandwidth = 0.001         # within a shot, relative rms
}
output.cells = None         # JSON (§2.4)
```

Space groups are looked up by number, Hermann–Mauguin symbol (with or without spaces,
short monoclinic forms, `R3`/`H3`/`R 3:R`) or `hall:<symbol>`, from a table of gemmi's
564 settings (`tools/gen_spacegroups.py`); the operations come from the Hall symbol, and
a test checks every setting's operations and absences against gemmi's.

---

## 3. The pair test (fallback)

Line positions ignore angles, so two candidates with nearly the same line list (a
pseudo-symmetric pair, or monoclinic with β ≈ 90°) can't be separated by §2. The pair
test adds angles. Within one frame, take pairs of low-resolution spot vectors and their
(|v₁|, |v₂|, angle). Score each pair against each candidate's table of
(|h₁|, |h₂|, angle between them), with the same mixture-with-background form as §2.2.
Like CrystFEL's TakeTwo, it needs no orientation search.

Only built if §2 proves not to be enough for the data we see. With very different
candidate cells it shouldn't be needed.

---

## 4. `quicken index`

What DIALS does, and how it finds multiple lattices per frame, is in
[dials-indexing.md](dials-indexing.md) (research for M11).

### 4.1 Without prior knowledge (the default)

Indexing stills to find the orientation and cell, as `dials.ssx_index`.

**Start with a DIALS-equivalent routine (decided 2026-11-28).** The first `index` copies
what `dials.ssx_index` does, so that it can be compared with it directly (M11's bar:
indexed images and cells). Each step follows
[dials-indexing.md](dials-indexing.md):

- `max_cell` from nearest-neighbour analysis per frame, then the 95th percentile over
  frames (§2 there);
- `fft1d`: a hemisphere of 1D FFTs of projected rlps, with direction refinement (§3.1);
- basis-vector combinations, Niggli reduction, known-symmetry filter (§3.4);
- stills candidate choice: the first 5 candidates, refined, lowest RMSD, ≤ 2 px (§4.2);
- global index assignment, tolerance 0.3 (§5);
- refinement of the crystal only, with beam and detector fixed (§6);
- the greedy multiple-lattice loop, with `max_lattices`, the 10% unindexed cutoff and
  5° separation (§7.1).

Equivalent means the same algorithms and defaults, not bit-identical results. The
departures from DIALS in §4.4 come afterwards, each judged against this baseline.

**Implementation (2026-11-29).** `quicken-index`: `max_cell`, `fft1d`, `crystal`
(Niggli), `combinations`, `assign`, `refine`, `outliers` (Sauter–Poon, Nave), `stills`
(the per-image driver); `quicken index` (alias `ssx_index`) reads a still sequence's
`.expt` and `strong.refl`, indexes the images in parallel and writes `indexed.expt`
(one experiment per lattice, keeping the image's scan) and `indexed.refl`. Where it
departs from DIALS:

- Refinement parameterises the P1 crystal as a small rotation plus the six elements of
  the upper-triangular `B` of `A = UB` (the same 9 degrees of freedom as DIALS'
  orientation and metric-tensor parameters), with central-difference derivatives.
  DIALS' LevMar loop, weights (1/σ² for X, Y; 10⁶ for ΔΨ) and termination rules (⅓
  pixel, RMSD converged, 100 steps) are kept.
- Lattices on one image are refined separately (beam and detector are fixed, so the
  joint refinement separates; only the termination test differs).
- The Rayleigh fit in Sauter–Poon and the Nave ML fit use a port of scitbx's L-BFGS
  (`lbfgs`, with Moré–Thuente's line search and both convergence tests) and the same
  settings. This matters: rstbx fits σ with an L1 functional but an L2 gradient, so σ
  is wherever the line search stops, and the outlier cut after it is discontinuous in
  σ (albion image 328: σ = 0.1112 keeps 41 of 50, the least-squares 0.1124 keeps 46).
- No auto-reduction (`min_nref_per_parameter = 1` fixes nothing once Sauter–Poon has
  required ≥ 10 reflections).
- Not yet: `B_covariance` in the output.
- `output.summary` writes the per-image summary `dials.ssx_index` returns to xia2.ssx
  (`{image: [{Image, identifier, n_indexed, n_strong, RMSD_X, RMSD_Y, RMSD_dPsi}]}`,
  RMSDs in px and degrees; images below `min_spots` get `n_strong` 0, as in DIALS).
  The input's columns are carried to `indexed.refl`, shoeboxes included.

A detail that matters: DIALS sets `d_min` to the highest resolution of the spots it
searched, and assigns indices only to spots with `d > d_min`, so the highest-resolution
spot is never indexed. Without this, marginal images differed (RMSD 2.06 against
DIALS' 1.99 px on one albion image).

### 4.2 With candidate cells

`index unit_cell=… space_group=…`. The DIALS-equivalent routine is `fft1d` with the
known-symmetry filter, falling back to `real_space_grid_search`
([dials-indexing §3.3](dials-indexing.md#33-real_space_grid_search-needs-a-cell)) on
frames where `fft1d` fails, as `dials.ssx_index` does.

**Implementation (2026-11-29).** `quicken-index` `known` (the target symmetry) and
`real_space` (`real_space_grid_search`); `quicken index` takes
`indexing.known_symmetry.{unit_cell, space_group, relative_length_tolerance,
absolute_angle_tolerance, max_delta}` and `method` (default `fft1d
real_space_grid_search`, tried in order on each image, the second only with a cell).
As DIALS: `max_cell` is 1.3 × the longest edge of the primitive setting (cctbx's
z2p matrices), candidates are refined in P1 and dropped if refinement takes them away
from the target symmetry, and the chosen lattice is then put into the target setting,
its spots reindexed, and refined with its metric constrained. Where it departs:

- **Matching the target directly instead of through cctbx.** DIALS finds the Le Page
  lattice symmetry of each candidate's reduced cell, the subgroup of the target
  Bravais type with the smallest δ, its reference and best cells, and change-of-basis
  operators back to the user's setting. quicken looks for a basis of the candidate
  lattice made of short vectors (indices ≤ 2 in the reduced basis) that has the
  user's cell within the tolerances, the user's centring (`det V` and an integer
  primitive transform), and the smallest Le Page δ over the two-folds of the target's
  holohedry (found as the two-folds that keep a generic metric of the point group and
  the centred lattice), at most `max_delta`. That basis is already in the user's
  setting. DIALS checks the cell only on its smallest-δ subgroup; quicken accepts any
  matching basis. After refinement DIALS checks only the Bravais type; quicken checks
  the cell too (a refined cell more than 10% from the target is dropped).
- **Symmetrising:** the metric `G = DDᵀ` of the basis is averaged over the point group,
  and the basis becomes `G_sym^½ G^-½ D` (closest in the metric sense), instead of
  cctbx's `crystal_orientation.constrain`.
- **Constrained refinement:** the reciprocal metric `G*` moves in the subspace the
  point group allows (an orthonormal basis of invariant symmetric matrices: 1
  parameter for cubic, 3 for orthorhombic, …), with `B` its Cholesky factor; DIALS'
  `symmetrize_reduce_enlarge` spans the same models.
- The orientation check between lattices uses the proper rotations of the Laue group,
  as DIALS does with the newer crystal's space group.
- **`space_group` without `unit_cell`** (DIALS then filters by Bravais type only, and
  `max_cell` is estimated as without symmetry): the conventional axes that lie along
  two-folds of the target's holohedry are chosen from the candidate lattice's own
  two-folds (Le Page's search: direct and reciprocal rows with indices ≤ 2 in the
  reduced basis, δ ≤ `max_delta`), the others from all short lattice vectors; the
  smallest δ wins, then the shortest basis. A candidate with fewer two-folds than the
  target holohedry is rejected at once. `real_space_grid_search` is skipped (it
  needs lengths).
- Not yet: `A_matrix`; non-reference centred settings use their own centring's z2p for the
  primitive lengths, where DIALS uses the reference setting's.

Beyond that (§4.4), several candidates are allowed. Each frame gets its best candidate,
scored by fraction of spots indexed, RMSD, and observed/predicted completeness of
low-resolution reflections (which penalises a supercell). The pair-test tables (§3)
provide the starting orientations.

### 4.3 In `screen`: an opt-in cell suggestion

`screen index.sample=200`: index the 200 frames with the most spots (≥
`index.min_spots`, 30) as §4.1 does, cluster the cells, and report the largest
cluster's highest lattice symmetry. This is how `screen` suggests a cell without
candidates. It is off by default.

**Implementation (M12, 2026-11-29).** `commands/suggest.rs`: the strongest frames are
kept while screening; at the end each frame's spots get the file's geometry (first
panel; every centroid variance 0.25 px², since `screen`'s centroids have none), and
the max cell (per-frame nearest neighbours without ice-ring spots, then the 95th
percentile) and `index_still` run on them. Spots closer than 5 px are merged first:
`screen`'s labelling splits spots far more often than DIALS' (albion's 200 strongest
frames: 31% of spots within 6 px of another, against 5% for `dials.find_spots`), and
the split pairs made the max cell 706 Å. Cells cluster greedily (5% in lengths, 5°
in angles, P1 Niggli), and the largest cluster's median cell goes through
`highest_lattice_symmetry` (`known.rs`): each Bravais lattice from cF down to aP is
tried with the cell-free Le Page search of §4.2, at δ ≤ `index.max_delta` (3°, as
DIALS' cluster report), and the first that fits is the suggestion, in its
conventional cell. The log ends with `Cell: suggested cI 51.05 51.05 51.05 90.00 90.00
90.00 (Le Page δ 0.27°, from 62 crystals)`.

Albion (1600 frames, `index.sample=200`): every threshold suggests cI, a = 51.04–51.05
Å (DIALS' clustering: 51.07). With `dispersion_extended` 64 of the 200 frames index
(0.5 s); with `screen`'s default `poisson_local` 13, and with `dispersion` 15. Only 80
of `poisson_local`'s 200 strongest frames are frames DIALS indexes at all: frames with
many spots are often rings and noise, and its spots are split more. Using more
frames, or ranking frames by something better than the spot count, is open.

### 4.4 Candidate options after the DIALS-equivalent baseline

Not decided: options to try once §4.1–4.2 match `dials.ssx_index`. Each is kept only if
it does better on the usefulness metrics
([validation §3](validation.md#3-usefulness-metrics)) than the baseline. The literature
details are from memory and need checking before implementation.

**One periodicity kernel.** `fft1d`, `real_space_grid_search` and `fft3d` all maximise
the same lattice-periodicity sum, Σⱼ exp(2πi rlpⱼ·**t**), over real-space vectors
**t**. They differ in how **t** is sampled, whether the amplitude or the real part is
scored, and in direction refinement
([dials-indexing §3.1, §3.3](dials-indexing.md#31-fft1d-rstbx-dps)). A single kernel
(directions × spots, matrix and trig, SIMD and GPU friendly) with those as settings can
cover all three.

Without a cell:
- **XGANDALF-style gradient ascent** (Gevorkov et al. 2019, Acta Cryst A75): sample
  vectors over a shell of lengths, then climb a smoothed periodicity score with a
  tightening tolerance. Avoids the coarse-grid phase loss of the high-resolution spots.
  Works with or without a cell.
- **DirAx / asdf-style triplets** (Duisenberg 1992; CrystFEL `asdf`): candidate
  vectors normal to planes through spot triplets, then a periodicity check. Cheap and
  deterministic for modest spot counts.
- **Cell from pooled pair statistics** (untested idea). Histogram, over all hits, the
  lengths of short within-frame spot differences, and the (length, length, angle) of
  pairs of them. The peaks give the reciprocal cell without indexing any frame. That would
  automate the consensus step of §4.1 and avoid per-frame supercells. It can reuse
  `screen`'s spot pools.

With a cell:
- **TakeTwo** (Ginn et al. 2016, Acta Cryst D72): match spot-vector pairs against the
  cell's table of (length, length, angle), and cluster the rotations that give. Each
  lattice on a frame is its own rotation cluster, so multiple lattices need no greedy
  search again. This is §3's pair test carried through to orientations.
- **Triplet hashing** (astrometry.net-style, untested here): look up rotation-invariant
  features of spot triplets in a precomputed table of the cell's low-resolution
  triplets, then check each hit. Faster lookup than TakeTwo and more tolerant of noise
  spots.
- **TORO / `ffbidx`** (Gasparotto et al. 2024): a GPU real-space search with better
  scoring. A ready-made speed comparison (`fast-feedback-service` wraps it).
- **Felix** (Beyerlein et al. 2017, IUCrJ): a multi-crystal orientation search, if
  frames with several lattices turn out to be common.

Scoring, independent of the search:
- **Supercell guard:** a volume term, low-resolution completeness, and the
  non-primitive basis check that the DIALS stills path lacks
  ([dials-indexing §4.2](dials-indexing.md#4-choosing-the-best-candidate), §4.2 there).
- **A cheaper candidate ranking** (index count and RMSD after one quick orientation fit)
  before the full Sauter–Poon/Nave refinement, which is probably the main cost.
- **Wider tolerance along the radial direction**, where mosaicity and bandwidth spread a
  still's spots.

**Not** pursued: powder indexing (DICVOL/TREOR-style) of the virtual powder alone. For
protein cells the low-resolution lines overlap and low-symmetry cells are ambiguous, so it
works only in easy cases (cubic, tetragonal, small cells). The overlay plot (§2.4) is the
useful part of the powder pattern.

---

### FFT basis search

The directional FFT reuses its scratch buffer and the search caches the
fixed hemisphere grids. It computes angular coordinates only for directions
that survive the score filter during grid sampling. A cheap squared-magnitude
scan narrows the peak candidates. The final comparison uses the original
hypotenuse calculation on bins within roundoff of the maximum, in channel
order, to preserve the reported score and the first-maximum tie rule.

On AVX2, the FFT grid sampler also projects each reflection onto four
directions together (eight on AVX-512) and tracks their extrema in the same pass. Separate
multiply and add instructions preserve the scalar dot product's rounding.
Each direction then uses the same histogram and FFT code as the scalar
path, in the original order. Direction refinement, short batches, and
`QUICKEN_SIMD=scalar` use single-direction projections.

### Real-space grid scoring on AVX2 and AVX-512

The real-space search caches its hemisphere directions. On AVX2 with FMA,
it estimates four basis-vector scores at once (eight on AVX-512, lane for
lane the same operations, so bit-identical to AVX2) using a range-reduced cosine
polynomial. The fast path is limited to finite input whose component bounds
keep every dot product within 3,072 turns and to at most 100,000 reflections.
The comparison uses an error allowance of 1e-9 per reflection per score,
covering polynomial truncation, range reduction, and accumulation. When two
score intervals overlap, the comparison uses the original scalar cosine sums
and preserves the original order for ties. Scalar scoring also serves CPUs
without AVX2 and inputs outside these bounds. Use `QUICKEN_SIMD=scalar` to
force scalar scoring when comparing results.

### Profiling still indexing

Set `QUICKEN_INDEX_PROFILE=1` when running `quicken index` with the usual
arguments to log reflection loading and setup wall time. Each method attempt
also logs the frame index, input spot count, success, and elapsed time spent
on basis search, candidate generation and selection, candidate refinement, and
joint refinement. Attempts on different workers overlap, so their times add up
to worker time and can exceed wall time. Set the same variable on
`quicken find_spots` to time writing its strong-reflection table.

### 4.5 Rotation indexing

Native implementation (2026-12-19). `quicken index imported.expt strong.refl`
runs steps 1–4 below in Rust with no Python
(`crates/quicken/src/commands/rotation_index.rs`, `crates/index/src/rotation/`):
mm/φ mapping with parallax, entering flags, max_cell estimation (ice-ring and
overlap filters, 45° nearest-neighbour blocks, log histogram), FFT3D (DIALS
gridding and weights, real-input transform, periodic flood fill, five-number
outlier cut, vector grouping and harmonic removal), candidate combinations,
rotation assignment (duplicate hkl compete only within π/4 in φ),
non-primitive correction with rstbx's modularity tests, four-iteration static
candidate fits on at most 20 reflections per degree in parallel, weighted
ranking, and five refine_shells macro-cycles through the
[static fitter](quicken-refine-plan.md#implementation-status). Several sweeps
index independently (`joint_indexing=False`; Auto with several sweeps errors as
DIALS does). Inputs or options outside this set (multi-panel detectors, input
crystals, `joint_indexing=True`, other search methods, known symmetry, multiple
lattices (`max_lattices` > 1), unsupported refinement options) are rejected
with a "Not implemented" error naming the reason; quicken never hands indexing
to DIALS.

Known approximations: auto-reduction `action=fix` during candidate evaluation
rejects the candidate instead of fixing parameters; the output keeps the
input row order within each class rather than DIALS' concatenation order.

Validation (`tools/indexing/check_rotation.py`, `compare_rotation.py`, release
build, DIALS `f35ecd4b7`). A 90° synthetic P1 sweep: 17,800 of 17,813 indexed by
both, IoU 1, hkl agreement 1, same columns, flag counts within 4 Tukey
outliers; 1.6 s against DIALS' 9.9 s. dials_data `insulin_processed` strong
spots (re-saved through current dxtbx): 21,753 against 21,752 indexed, IoU
0.99995, hkl agreement 1, same basis, cell lengths within 0.015 Å; 1.6 s. All
15 HDRMX datasets, multi-sweep included, pass with hkl agreement 1 and IoU ≥
0.9949 per sweep, 18× faster than `dials.index` in total
([refine plan, HDRMX validation](quicken-refine-plan.md#hdrmx-validation-on-2026-12-20)).

The steps below record the design.

The existing §4 plan covers independent stills. Running it
on successive images would discard the spindle angle, split 3D spots and give
a different crystal on every frame. Reuse the cell, symmetry, combination,
FFT1D and known-cell search primitives. Audit assignment for repeated observations
and retain the stills driver and its defaults for zero-width scans. The powder
likelihood and alternative searches in §4.4 are independent of this work.

Target `dials.index` at `f35ecd4b7` in `../dist/modules/dials`, especially
`command_line/index.py`, `algorithms/indexing/{indexer,model_evaluation}.py`
and `lattice_search`. [DIALS indexing](dials-indexing.md) describes the search
and scoring. The [refinement plan](quicken-refine-plan.md) defines the common
static fit. Rotation integration can continue using DIALS outputs meanwhile.

1. **Map one sweep.** Dispatch before the still-only check in
   `crates/quicken/src/commands/index.rs`. Resolve rotation PHIL separately
   from SSX. Use merged 3D strong spots and map panel pixels through the detector
   to s₁ and array z through the scan to φ in radians. For
   q = S R(φ) F A h, compute rlp = F⁻¹ R(−φ) S⁻¹ (s₁ − s₀), using the datum
   axis, fixed F and setting S exactly once. Keep experiment, imageset, panel,
   entering sense and original row. Compare rlp and variance with DIALS for
   offset, multi-axis and reverse sweeps. Estimate max_cell by angular blocks
   and crossing sense as in [§2](dials-indexing.md), or use the primitive prior.
2. **Find a lattice.** First exercise geometry and assignment with a supplied
   reference crystal. Then implement default FFT3D gridding, weighting, transform,
   peak clustering, harmonic filtering and vector optimisation. Compare intermediate
   grids and ranked vectors. Offer FFT1D and real-space grid search with compatible
   priors. Generate reduced candidates, correct nonprimitive bases when appropriate,
   apply known symmetry and track changes of basis through hkl and crystal output.
3. **Rank candidates.** Depends on refinement R1. Assign at the search cutoff,
   fit static models for four iterations with auto-reduction fix and at most
   20 reflections per degree under the reference sampling rules. Follow
   [§4.1](dials-indexing.md) rejection and weighted volume, positional RMSD and
   indexed-fraction scoring. Record candidate order, failures and tie breaks.
   Keep this profile separate from standalone refinement.
4. **Extend resolution.** Port refine_shells (up to five cycles), including
   d_min_start, Auto step and final cutoff. Recompute reciprocal points after
   geometry changes, reassign, refine and return outliers to the available pool.
   Match index defaults including 100 reflections per degree and Tukey for scans.
   Check cell volume stability and stop as DIALS does. Keep the scan-varying
   pass for `quicken refine`. Write indexed.expt and indexed.refl with scan
   ranges, identifiers, unassigned rows, flags, predictions and shoeboxes
   checked against the reference output options.
5. **Extend coverage.** Handle multiple sweeps independently by default and
   jointly with combine_scans. Test shared models, gaps and repeated hkl on
   different turns. Add multiple lattices with separation, residual spot
   cutoff and joint reassignment tests. Never merge observations by hkl alone.

**Performance.** Profile mapping, grid construction, FFT, peak finding, candidate
assignment and fits individually. Batch f64 geometry and fractional hkl rounding,
tolerance tests and counts with scalar and runtime SIMD paths as in refinement §4.
Test exact half-integer ties and cutoffs. Use planned vectorised FFTs, reuse
buffers and bound concurrent grids by memory. Parallelise candidate fits in
batches, consuming results in generator order so stopping and ranking are stable.
Compare scalar, SIMD and fixed-core throughput and peak RSS on the same strong
tables as DIALS. Use the refinement plan's proposed speed and memory targets.
Measured hot spots still open are listed in the refinement plan's
[remaining performance work](quicken-refine-plan.md#remaining-performance-work).

**Acceptance.** Start with simulated truth and thaumatin_i03_rotation, then the
single and multi-sweep sets in refinement §4. Freeze strong inputs and compare
per stage. Align symmetry-equivalent settings and lattice IDs before comparing
assignments by original spot. Proposed gates are ≥99% indexed-set intersection
over union, ≥99.9% hkl agreement on common rows after alignment and matching
lattice counts on unambiguous fixtures. Inspect alternate solutions and rejected
spots. Run DIALS refinement on both index outputs before swapping in quicken
refinement, then test integration and merging. Keep §5 stills regressions green.

---

## 5. Validation

The powder likelihood is a `screen` feature, judged by usefulness
([validation §3](validation.md#3-usefulness-metrics)).

- **Synthetic** (`powder::tests`): 300 stills of the CcP cell, 30% noise spots, a
  (1.5, −1.0) px beam offset and 0.2% jitter, against TDO_31 and hewl: picks
  CcP decisively and recovers the offset to < 0.3 px and the scale to < 0.1%; CcP
  stands out from 4 of its decoys (bootstrap 5% > 4.6) and hewl does not.
- **PAL beamtime (`ue_261126_SFX`, 2026-11-27)**, against the four `pal.yaml` cells
  (CcP, TDO_21, TDO_31, hewl), with the beamtime mask and its ring exclusions, all
  defaults as now (rings, σ ≤ 2.7×, ±3σ high-pass, d 15–2.5 Å, 2% cell scale). Truth:
  `proc/pal.sqlite` annotations and xia2.ssx's cells. The spot pools were dumped
  (`QUICKEN_CELLS_DUMP`) and fitted with `crates/index/examples/cells_fit.rs`.

  | Run | Truth | Best | ln B over runner-up (bootstrap 5%) | Notes |
  |---|---|---|---|---|
  | 283 | TDO_31 | TDO_31 ✓ | 1291 (1205) | 4622 frames; wrong cells ≤ 161 |
  | 293 | TDO_31 | TDO_31 ✓ | 298 (249) | 4377 frames; wrong cells ≤ 93 |
  | 224 | CcP | CcP ✓ | 36 (8.4) | 853 frames; scale 1.006, offset (−1.6, +1.2) px as the ring fits |
  | 200 | CcP | hewl ✗ | 68 (45) | 273 frames; weak (xia2.ssx never integrated it): CcP has ≤ +10 near its true scale |
  | 100 | hewl | hewl | 2079 (1850) | extremely ring-noisy, low-resolution only: no answer should be confident here |

  **Decoys showed the comparison was not calibrated.** Fitting a perturbed copy of each
  candidate (edges × 1.11, 0.92, 1.08) alongside: the hewl-shaped decoy scored 303 on
  CcP run 224 (CcP 121), 332 on TDO run 293 (TDO_31 392), 1915 on hewl run 100. Small,
  high-symmetry cells have few lines of high multiplicity; with 5 free parameters they
  align with whatever clustering of spots is left (strong reflections, preferred
  orientation, ring residue). The bootstrap over frames does not see this.

  **With the calibration (§2.5, 2026-11-28),** `screen` on the same runs, 8 decoys:

  | Run | Truth | Status | Best | ln B over its best decoy (bootstrap 5%) | Time |
  |---|---|---|---|---|---|
  | 283 | TDO_31 | decisive ✓ | TDO_31 | 1184 (1086) | 106 s |
  | 293 | TDO_31 | decisive ✓ | TDO_31 | 286 (235) | 105 s |
  | 224 | CcP | not decisive | CcP | −151 (−185) | 88 s |
  | 200 | CcP | not decisive | hewl | 9 (−17) | 54 s |
  | 100 | hewl | decisive ✓ | hewl | 1617 (1412) | 82 s |

  No wrong cell is called. On 224 the true cell, at its refined scale (xia2.ssx
  51.76 77.03 107.87, ×1.006 of the candidate, as fitted), loses to a decoy
  (51.5 80.0 103.2) by 151: that run's evidence (14% of hits indexed) was never from
  CcP's lines, so the earlier ✓ was luck. With the cells_fit example (all 4 candidates,
  8 decoys each), every wrong candidate on every run scored 14–760 *below* its own
  best decoy. hewl 100 is called, and right: it beats its decoys by 1617. But its
  implied cell is 4% above the cryo candidate (the scale is near the search's edge)
  and the run is ring-noisy, so it is worth a second look. Fixed-offset decoys
  (cheaper) gave the candidate 20–60 more on every run, e.g. hewl on 200 +29
  (bootstrap 4.0) instead of +9 (−17), so decoys are fitted in full.

  Before the ring rejection and the narrower lines (first version, 2026-11-27) the wrong
  cell won on runs 100 and 293, every candidate scored in the thousands with w → 1, and
  fitted scales sat at the edge of the search.
- **albion** (Mac only): the true body-centred cubic cell (a ≈ 51 Å) against unrelated
  decoys and the cell scaled by 3%; not yet run.

`index` (§4) is validated against `dials.ssx_index`: indexed images and cells.

- **albion, 2026-11-29** (DIALS' `strong.refl` and still sequence, defaults): the max
  cell is the same (172.3 Å), and **the same 268 images are indexed** (10314 spots
  against DIALS' 10327). Per image the number of indexed spots differs by ≤ 3 except on
  image 448 (25 against 37): there every candidate agrees with DIALS (25 spots, RMSD
  1.1112 px), but DIALS' final refinement cycle, which restarts from the refined
  crystal, keeps 37 at its second Sauter–Poon pass; presumably the refinement stops at
  a slightly different point (different parameterisation path) and the cut moves. Every
  crystal is the expected body-centred cubic cell (P1 Niggli 44.2 Å, 109.5°). On images
  295 and 328 every candidate's RMSD and refined cell agree with DIALS' to the printed
  precision. Time: 12 s against DIALS' 159 s (DIALS `nproc=8`, quicken all 12 cores,
  M3 Pro). Compared by `cmp_index.py`-style per-image matching (images by scan number).
- **Grid scans, 2026-11-29** (same procedure): max cell identical (1775.2, 1869.6 Å).
  `thau_3_113`: DIALS 88 images (7933 spots), quicken 88 (7943), 87 in common.
  `thau_3_114`: DIALS 147 (22935), quicken 148 (22954), 143 in common, 4 DIALS only,
  5 quicken only. Examined 2026-11-29: every image that only one program indexes
  gets a nonsense cell (a ~216 Å edge with others of 250–1500 Å, against thaumatin's
  58 × 58 × 150 Å), from 4–12 spots: the very large max cell lets `fft1d` fit noise,
  and which noise fit survives the RMSD limit differs. Images with a thaumatin-like
  cell (two edges < 62 Å): 113, 13 in both; 114, quicken 44 and DIALS 41, none of them
  indexed by only one program. Time 27 s and 54 s against DIALS'
  135 s and 240 s (the very large max cell makes the fft1d sampling fine).
- **Through integration, 2026-11-29** (albion, defaults, `dials.ssx_integrate nproc=8`):
  (A) DIALS spots and indexing; (B) DIALS spots, `quicken index`; (C) `quicken
  find_spots output.shoeboxes=True`, `quicken index`. B and C give identical results
  (the spots and shoeboxes are identical); against A: 246 crystals integrated in each,
  49112 against 49068 reflections, 44144 against 44096 with `integrated_sum`.
- **CuNiR with a cell, 2026-11-29** (`cunir_serial_processed`, 5 stills, re-saved by
  dxtbx and as HDF5 `.refl`; `unit_cell=96.4,96.4,96.4,90,90,90 space_group=P213
  max_lattices=3`): as DIALS, all 5 images indexed with 360 spots; `fft1d` fails on
  images 1, 2 and 4 and `real_space_grid_search` indexes them. Per image the indexed
  counts, RMSDs (to 4–6 digits) and cells (to 0.001 Å) are the same as DIALS'. Every
  spot has the same index up to symmetry, except that on images 1 and 4 quicken chose
  the other hand of P2₁3's indexing ambiguity (the 4-fold that m-3̄ lacks), which is
  equally valid. 0.06 s against DIALS' 5.9 s (`nproc=1`). With `space_group=P213`
  alone, both index the same 3 images (`fft1d` only) with the same spot counts
  (196, 34, 62) and RMSDs.
- **albion with a cell, 2026-11-29** (`unit_cell=51.07,51.07,51.07,90,90,90
  space_group=I23`, DIALS' `strong.refl`): quicken indexes 461 images (20642 spots;
  270 with `fft1d`, 191 with `real_space_grid_search`), DIALS 462 (20648; 270 and
  192). All 461 are in common, and 460 have the same number of indexed spots. Image
  920 (12 spots) DIALS only: `real_space_grid_search` gives five candidates of one
  lattice with RMSDs equal to 1e-5 px, DIALS takes the first and quicken the fifth;
  in their different bases a near-duplicate spot pair resolves the other way, and
  quicken's final Sauter–Poon pass then rejects every spot (as DIALS' own `fft1d`
  pass does on this image). Image 348: 44 against 40 spots, the final constrained
  cycle's outlier cut (the candidate is at 1.99 px). 2.2 s against DIALS' 236 s
  (`nproc=8`). With the cell, 193 more images index than without (461 against 268).
- **`max_lattices=3`, 2026-11-29** (as xia2.ssx runs it): on albion, with and without
  the cell, neither program finds a second lattice on any image, and the results are
  those of `max_lattices=1`. On grid scan 114 both find 166 lattices in all; quicken
  puts more than one on 14 images and DIALS on 16, 11 of them the same images. None of
  these extra lattices is thaumatin-like: on these data the loop fits noise in both
  programs.

---

## 6. Open

- Which §4.4 options to pursue after the DIALS-equivalent baseline.
- Whether the per-frame κ_f posterior is good enough to report as a per-shot wavelength.
- Whether to fit σ or fix it from the spot sizes.
- Why decoys fit so well on PAL data (w → 1 for decoys with ln LR in the hundreds on
  CcP 224 and TDO 293): what structure at the line-width scale is left after the ring
  filters. Removing it would make the test more sensitive; the calibration only keeps
  it honest.
- Centroid bias near the beamstop: background-subtracted centroids would let the
  low-resolution lines (the most discriminating for big cells) back in.

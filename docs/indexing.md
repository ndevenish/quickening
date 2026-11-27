# Indexing: candidate cells in `screen`, and `quicken index`

Detailed design for deciding which of a few candidate unit cells a serial dataset has
(in `quicken screen`), and for the later `quicken index`. The top-level plan is
[PLAN.md](../PLAN.md); the spots these use come from `screen`
([spotfinding §4](spotfinding.md#4-quicken-screen-rapid-feedback)); how the results are
judged is [validation.md](validation.md).

Status: **design only** (2026-11-27). Nothing here is implemented.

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
  smoothed on a scale much wider than the line spacing. C_k has a local mean of 1: it
  carries the line *structure* and none of the smooth envelope.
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
within one shot: σ² = σ_spot² + (q · Δλ/λ)². Fitted per candidate within bounds, or fixed
from the data (PHIL, §2.6).

### 2.3 Geometry: global nuisances and per-shot jitter

- **Global (per dataset, per candidate):** beam centre (x, y), and one q scale s. The
  detector distance and the mean wavelength are almost degenerate (both scale q at low
  angle), so they are fitted together as s and reported as an equivalent distance. Also
  w_k, and σ if it isn't fixed. Priors are the stated uncertainties (§2.6), centred on
  the header values or on `screen`'s beam-centre estimate
  ([spotfinding §4](spotfinding.md#4-quicken-screen-rapid-feedback)). Fitted by
  maximising the log posterior (Nelder–Mead or Gauss–Newton over 4–5 parameters); the
  posterior over candidates uses a Laplace approximation over them, so the null (which
  has no geometry parameters) is fairly penalised.
- **Per shot:** each frame f has its own q scale κ_f = λ̄ / λ_f from wavelength jitter,
  with prior κ_f ~ N(1, σ_λ). It is integrated out per frame, on a fixed grid
  (≈ 41 points over ±4σ_λ):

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
- Per frame (table columns, later): `cell_llr_<k>`, the log-likelihood ratio of each
  candidate against the null. That's the per-frame cell assignment if a dataset ever
  turns out to be a mixture, at no extra cost.
- A plot: the pooled q histogram (b-normalised, so the smooth envelope is flat) with each
  candidate's lines overlaid at its fitted geometry. It also shows when none of the
  candidates fits.
- Log lines, as for the beam-centre estimates: a running total during screening, and
  "decisive" once the bootstrap lower bound of the best log Bayes factor against the
  runner-up passes `cell.decisive` (default ln 100).

### 2.5 Streaming, independence and failure modes

- **Streaming:** with the global nuisances fixed, each frame adds `log L_fk` per
  candidate and the totals just add up. Refit the global nuisances on a growing pool
  (e.g. after 200, 1000, 5000 hits, then every 5000), then re-sum. Tabulate each C_k on a
  fine q grid so a spot costs a lookup.
- **Independence is assumed and isn't true.** Preferred orientation repeats the same
  spots from frame to frame (albion: 92% of strong spots recur), and bright frames
  dominate. The raw log Bayes factor is overconfident. A bootstrap over **frames**
  (resampling whole frames) gives the interval, and "decisive" uses its lower bound.
- **Scale-degenerate candidates:** two candidates whose line lists match under a q scale
  within the prior on s can't be told apart by this test. Before screening, check each
  pair (correlate their combs over the allowed scale range) and warn.
- **Sub- and supercells:** the evidence between them comes only from the extra lines.
  Flag related pairs (via Niggli reduction) in the log.
- **Unknown cell:** if no candidate beats the null clearly, say so. Also include a
  decoy, a random cell of similar volume, in the report, so the log Bayes factor of a
  wrong cell is visible.

### 2.6 Parameters (proposed PHIL)

```
cell {
  candidates = None          # multiple: "name: a b c al be ga space_group"
  d_max = None               # q window; default: beamstop edge to detector corner
  d_min = None
  decisive = 4.6             # ln Bayes factor, bootstrap lower bound
  decoy = True
}
geometry.uncertainty {
  beam_centre = 5            # px, 1σ about the header (or estimated) centre
  distance = 1.0             # mm, 1σ
  wavelength_jitter = 0.002  # relative rms, per shot
  bandwidth = 0.002          # relative rms, within one shot
}
```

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

### 4.1 Without prior knowledge (the default)

Indexing stills to find the orientation and cell, as `dials.ssx_index`. The method is to
be chosen when the milestone starts: candidates are real-space grid search per frame
(low-resolution difference vectors), and clustering the cells found on a sample of
frames to get a consensus cell, then reindexing all frames with that cell.

### 4.2 With candidate cells

`index unit_cell=… space_group=…`, with several candidates allowed. For each frame,
an orientation search with the cell fixed. Each frame is assigned its best candidate,
scored by fraction of spots indexed, RMSD, and observed/predicted completeness of
low-resolution reflections (which penalises a supercell). The pair-test tables (§3)
provide the starting orientations.

### 4.3 In `screen`: an opt-in cell suggestion

`screen index.sample=200` (proposed): run §4.1 on the 200 strongest hits and report the
clustered cells. This is how `screen` suggests a cell without candidates. It is slower
than the rest of `screen` and off by default.

**Not** pursued: powder indexing (DICVOL/TREOR-style) of the virtual powder alone. For
protein cells the low-resolution lines overlap and low-symmetry cells are ambiguous, so it
works only in easy cases (cubic, tetragonal, small cells). The overlay plot (§2.4) is the
useful part of the powder pattern.

---

## 5. Validation

The powder likelihood is a `screen` feature, judged by usefulness
([validation §3](validation.md#3-usefulness-metrics)):

- **albion** (known cell from `dials.ssx_index`: the P1 cell 44.0, 44.2, 44.3 Å, 109.4°
  is body-centred cubic, a ≈ 51 Å): candidates are the true cell, two unrelated decoys
  (e.g. thaumatin and lysozyme cells), and the true cell scaled by 3% (just outside a
  tight distance prior). Report: the posterior, the number of hits needed to become
  decisive, the bootstrap interval, and that the scaled cell is flagged as degenerate
  when its scale is inside the prior.
- **Synthetic:** random orientations of a known cell with added noise spots, a known beam
  offset and known per-shot jitter. Recover the cell, the offset and the jitter scale.
- **PAL run 15** (XFEL) once its candidate cells are known.

`index` (§4) will be validated against `dials.ssx_index`: indexed images and cells.

---

## 6. Open

- The real-space vs FFT method for §4.1.
- Whether the per-frame κ_f posterior is good enough to report as a per-shot wavelength.
- Whether to fit σ or fix it from the spot sizes.

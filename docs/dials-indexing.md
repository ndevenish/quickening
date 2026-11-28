# How DIALS indexes, and how it finds multiple lattices

Research for M11 (`quicken index` for stills, [indexing §4](indexing.md#4-quicken-index)).
This is a description of DIALS, not a quicken design. Decisions taken from it go in
[indexing.md](indexing.md).

Sources: `dials/src/dials/algorithms/indexing/` (paths below are relative to it unless
given in full), `command_line/{index,ssx_index}.py`, rstbx `indexing_api/`, and xia2
`Modules/SSX/`, at DIALS `1b55bd137` (2026-11-26). Measurements in §8 come from the
DIALS build in `/Users/nickd/dials/dist`.

---

## 1. Overall shape

Every DIALS indexer runs the same pipeline. Only the candidate search (§3) and the way
candidates are scored (§4) change.

1. **Map spots to reciprocal space.** `centroid_px_to_mm`, then
   `map_centroids_to_reciprocal_space` gives each spot an `rlp` (a reciprocal-lattice
   point in the lab frame, Å⁻¹). For stills φ = 0, so this is
   `rlp = (s₁ − s₀)` with |s₁| = |s₀| = 1/λ.
2. **Estimate `max_cell`** (§2), unless a cell is given. With a cell,
   `max_cell = 1.3 × max(a, b, c)` of the primitive cell.
3. **Candidate search** (§3) on the spots not yet indexed (`id == −1`). It returns
   candidate crystal models, triclinic (P1) and Niggli-reduced.
4. **Choose the best candidate** (§4), refining a few of them.
5. **Index all spots** against every lattice found so far (§5), and apply the known
   symmetry if one was given.
6. **Refine** (§6).
7. **Look for another lattice** in what is left (§7). If one is found, go back to step 5.

`Indexer.from_parameters` (`indexer.py`) picks the class. Experiments that are not
`ImageSequence`s, or `stills.indexer=stills`, get `StillsIndexer*`; otherwise the class
is `BasisVectorSearch` or `LatticeSearch`. For stills it **turns the `ImageSequence` into
an `ImageSet`** and removes the scan and goniometer, so the indexed `.expt` of a still
sequence is shaped differently from its input. (`ssx/processing.py` puts the scan and
goniometer back when it joins the results.) quicken keeps still sequences (CLAUDE.md
rules), so it must not copy this.

`dials.ssx_index` (§8) runs this pipeline on each image separately. It is `dials.index`
with stills defaults (`method=fft1d`, `stills.indexer=stills`, beam and detector fixed),
running in a process pool.

---

## 2. `max_cell` estimation

`max_cell.py` and `nearest_neighbor.py` (`NeighborAnalysis`):

- First drop spots in ice-ring resolution bands, and spots whose bounding boxes overlap
  (`filter_ice`, `filter_overlaps`, both on by default).
- For each image (for rotation data, each 45° block, with entering and exiting spots kept
  apart), find each rlp's nearest neighbour with ANN. Each neighbour distance gives a
  direct-space distance `1/|Δrlp|`.
- Keep distances > 1 Å and drop the longest 1%. Histogram them (log bins by default,
  about 5 per bin), and take the end of the last bin whose height is > 25% of the
  highest bin. **`max_cell` = 1.3 × that value.**
- `dials.ssx_index` (`ssx/processing.py` `preprocess`) runs this on each image that has
  ≥ `min_spots` spots (default 10). With more than 20 images it uses the **95th
  percentile** of the per-image values for the whole dataset, otherwise the largest.

`max_cell` sets the FFT sampling (§3.1) and the largest basis vector the search accepts.
If it is too small the search loses the long axis; if it is too large the 1D FFTs get
coarser and noisier.

---

## 3. Candidate search strategies

There are two kinds of strategy, registered as Python entry points and chosen with
`indexing.method`:

- **Basis-vector searches** (`dials.index.basis_vector_search`) look for candidate
  *direct-space vectors* from the periodicity of the rlps. A shared combination step
  (§3.4) then builds cells from them.
- **Lattice searches** (`dials.index.lattice_search`) return whole crystal models
  directly. All the lattice searches DIALS has need a known cell.

| Method | Kind | Needs a cell | Default for | Reference |
|---|---|---|---|---|
| `fft3d` | basis vectors | no | `dials.index` (rotation) | Bricogne 1986; Campbell 1998 |
| `fft1d` | basis vectors | no | `dials.ssx_index` (tried first) | Steller et al. 1997 (DPS); Sauter et al. 2004 |
| `real_space_grid_search` | basis vectors | **yes** (lengths only) | `dials.ssx_index` with a cell (tried second) | Gildea et al. 2014 |
| `low_res_spot_match` | lattice | yes, and the space group | — (electron diffraction) | — |
| `pink_indexer` | lattice | yes | — (polychromatic, Laue) | Gevorkov et al. 2020 |
| `ffbidx` | lattice | yes | — (optional CUDA package) | Gasparotto et al. 2024 (TORO) |

**So without a cell, DIALS has `fft1d` and `fft3d`, and nothing else.**

### 3.1 `fft1d` (rstbx DPS)

`basis_vector_search/fft1d.py` hands everything to rstbx
`indexing_api.lattice.DPS_primitive_lattice` (C++ `dps_core`):

- Directions are sampled over a hemisphere with grid step
  `min(0.029 rad, 2 × d_min_obs / max_cell)`, where `d_min_obs` is the spots' highest
  resolution. 0.029 rad is about 7,900 directions (Rossmann's value).
- For each unit direction d (`Directional_FFT`, `dps_core/directional_fft.cpp`):
  - project every rlp onto d, giving p = rlp · d;
  - histogram the projections into m bins, with
    m = 1 + (p_max − p_min) × 5 × `max_cell`, rounded up to a 2·3·5-smooth size
    (5 is the fixed `granularity`);
  - take the real-to-complex FFT. The score `kval` is the largest **amplitude**
    |F_k| (not power, not the real part) for k ≥ 3, at k = `kmax`;
  - the direction becomes a direct-space vector of length `kmax / (m Δp)`, about
    `kmax / (p_max − p_min)`. The longest length it can give is about 2.5 × `max_cell`.

  Only the single strongest frequency per direction is kept, and nothing checks that it
  is the fundamental rather than a harmonic. A direction scores highly when it is
  parallel to a short direct-lattice vector t, because rlp · t is then an integer for
  every spot. The largest possible `kval` is N (the number of spots).

  Using the amplitude makes the score blind to a constant shift of the projections. So a
  small origin error (beam centre, an offset of the rlps as a whole) costs `fft1d`
  little. The Σcos score of §3.3 is penalised by it.
- Sampling is adaptive (`sampling.py` `HemisphereSampler`, `hemisphere_shortcut`). If
  the grid step is ≥ 0.016 rad, the whole hemisphere is sampled once. Below that (large
  cells or high resolution), a first pass runs at 0.016 rad (about 25,000 directions)
  with a looser cut, `kval > n_spots/10`. The second pass samples at the full step, but
  only near the directions that passed.
- Directions with `kval > N / 4` and length < `max_cell` are kept. They are taken in
  `kval` order, skipping any within 5° (chord 0.087) of one already taken, up to 30.
- Each is refined (`dps_extended::refine_direction`) by a recursive 5 × 5 search around
  the current best, with the step divided by 4 each time, down to grid step / 100.
- `setSolutions` sorts by `kval` and **drops any direction within 10° of a stronger one
  (or of its opposite)**. Two lattices with nearly parallel axes therefore lose one of
  those axes at this stage.
- Coarse-grid phase error: at half a grid step, a spot at |rlp| = 0.4 Å⁻¹ projected on a
  137 Å vector is off by about 0.8 cycles. High-resolution spots only line up after the
  refinement, so the coarse pass is driven by the low-resolution spots.
- The result is a list of direct-space vectors (`DPS.getSolutions()`), strongest first.

The cost is about `n_directions × (n_spots + FFT of m bins)`, with
m ≈ `(p_max − p_min) × granularity × max_cell`. That is cheap for stills (tens to
hundreds of spots), which is why it is the stills default. All rlps are used, at all
resolutions.

### 3.2 `fft3d`

`basis_vector_search/fft3d.py` plus C++ `fft3d.h`:

- **Resolution cut:** `d_min = max(5 × max_cell / n_points, d_min_obs)`, with
  `n_points = 256`, so that the FFT cell (`n_points × d_min / 2`) is ≥ 2.5 × `max_cell`.
  Spots beyond `d_min` are left out.
- Each rlp is written onto a 256³ grid with weight `exp(−B |rlp|²/4)` and
  `B = −4 d_min² ln 0.05`, so the highest-resolution points get weight 0.05. A
  complex-to-complex FFT follows, and its power `|F|²` is the Patterson-like map of the
  lattice.
- **Peaks:** zero everything below 15 × rms, flood-fill the rest, and keep peaks whose
  volume is ≥ 15% of the largest (ignoring an outlier-sized origin peak, cut at
  Q3 + 5 × IQR). At least 4 peaks are required.
- Peak positions become direct-space vectors. Keep those with `min_cell < |v| < 2 × max_cell`,
  group nearly equal vectors (within 10% in length and 5° in direction), and drop
  approximate integer multiples of a shorter vector with a larger peak. Sort by peak
  volume.

This needs real 3D coverage of reciprocal space, so it suits rotation data. With one
still the rlps lie on a thin Ewald-sphere cap and the 3D map has poor resolution along
the beam.

### 3.3 `real_space_grid_search` (needs a cell)

`basis_vector_search/real_space_grid_search.py`:

- Hemisphere directions at step 0.02 rad (about 15,700 directions). For each unique cell
  length L ∈ {a, b, c} and each direction d, the score is
  `Σᵢ cos(2π rlpᵢ · L d)`, the same functional as `optimise.py` (International Tables F
  eq. 11.4.3.4). It is one dense matrix product, (directions × lengths) × spots.
- Sort by score, group as above (10%, 5°), and keep the best vector of each of the first
  30 groups (`max_vectors`).
- The combination step (§3.4) and the known-symmetry filter then build cells from those
  vectors.

This is a brute-force orientation search over two angles per axis, using only the cell
lengths. Properties worth knowing:

- **The lengths are fixed.** A cell or wavelength-scale error of ε shifts the phase by
  ε × h. A 2% error at h = 20 is 0.4 of a cycle, so high-order spots stop contributing.
  `fft1d` searches over lengths and does not have this problem.
- **The directions are not refined.** `optimise_initial_basis_vectors` is False by
  default. With a step of 0.02 rad (≤ about 0.01 rad off), |rlp| = 0.4 Å⁻¹ and
  L = 96 Å, the phase error is about 0.4 of a cycle (cos ≈ −0.7). So high-resolution
  spots add noise, and the score really comes from the low-resolution spots. The stills
  refinement of §4.2 fixes the orientation afterwards.
- **Σcos assumes the origin is a lattice point**, unlike `fft1d`'s amplitude (§3.1).
- The candidate vectors only ever have the cell-edge lengths, never face diagonals. Every
  candidate is therefore a cell of the right shape, and the known-symmetry filter checks
  the angles. It is what saves frames where `fft1d` finds nothing: in §8 it indexed 3 of the
5 frames.

### 3.4 Building cells from basis vectors (`basis_vector_search/combinations.py`)

`candidate_orientation_matrices`:

- Take at most 100 vectors and all ordered triples i < j < k, **sorted by i² + j² + k²**,
  so that triples of the strongest vectors come first. `max_combinations` can cap the
  number of triples.
- Reject triples where angle(a, b) is within 20° of 0° or 180°, or angle(a × b, c) is
  within 20° of 90° (nearly coplanar). Flip signs so the angles are obtuse and the basis
  is right-handed.
- Make a P1 `Crystal`, Niggli-reduce it, and keep it if
  `V > abc / 100` (the labelit 2004 volume cut).

This is a generator, and step §4 stops pulling from it after `max_refine` models.

With a known symmetry, `filter_known_symmetry` keeps only models whose metric matches the
target Bravais lattice (Le Page δ ≤ `max_delta` = 5°). If a cell was given it also
needs the cell within 10% in lengths and 5° in angles. After the first lattice,
`filter_similar_orientations` drops models within `minimum_angular_separation` (5°) of
any lattice already found (§7).

### 3.5 The lattice searches (all need a cell)

- **`low_res_spot_match`** (`lattice_search/low_res_spot_match.py`) uses only the
  lowest-resolution spots (10 by default). It matches each spot to candidate hkl by d*
  within a band of ±4σ along the radial direction. It then builds pairs, triplets (and
  optionally quads) of spot→hkl assignments whose observed rlp separations match the
  expected ones, drops pairs on the same radial line (clock angle < 5°), and scores each
  set by the total distance mismatch. U comes from a least-squares superposition of the
  ideal and observed rlps. This is the pair-test idea of
  [indexing §3](indexing.md#3-the-pair-test-fallback) taken to a full search.
- **`pink_indexer`**: rotograms for broad-bandpass data.
- **`ffbidx`**: PSI's CUDA TORO implementation. It returns up to 32 cells, given a cell.
  fast-feedback-service already wraps it (`ffs.ssx_index.GPUIndexer`; Rust plan in
  `fast-feedback-service/docs/rust-rewrite.md`).

---

## 4. Choosing the best candidate

The two indexer families score candidates in quite different ways.

### 4.1 Rotation (`LatticeSearch.choose_best_orientation_matrix`, `model_evaluation.py`)

For each candidate, in generator order, until `max_refine` = 50 have been accepted:

1. Index the unindexed spots within `d_min` against it (§5).
2. **Non-primitive basis correction** (`non_primitive_basis.py`, only when no cell was
   given). Look for systematic patterns in the hkl (rstbx `tools.R`, e.g. h+k = 2n on
   more than 90% of the indexed spots). If one is found, transform to the smaller cell,
   Niggli-reduce, and reindex. Repeat until no pattern is left. Drop the candidate if
   V < `min_cell_volume` (25 Å³).
3. Apply the known symmetry, if any.
4. `ModelEvaluation.evaluate`: a short refinement (4 iterations, auto-reduction "fix",
   not scan-varying, 20 reflections per degree). Reject the candidate if
   n_indexed < 5 or RMSD_xy > 6 px.

These runs go in parallel (`easy_mp`). The best candidate is chosen with
`solution_scorer`:

- **`weighted`** (default): `score = Δlog₂ V + Δlog₂ rmsd_xy + Δ(−log₂ f_indexed)`,
  each term measured from the best value among the candidates, power 1, lowest score
  wins. Doubling the volume costs as much as doubling the RMSD or halving the fraction
  indexed.
- `filter`: the older rstbx scheme. Drop solutions that index < 5% of what the best one
  indexes; drop doubled cells (a cell with one or more edges halved matches another
  solution within 5% and 1°, and n_indexed < 1.1×); keep likelihood (1 − rmsd) ≥ 0.8 ×
  best; keep V < 1.25 × the smallest V; keep n_indexed ≥ 0.9 × best; then take the
  highest likelihood.

### 4.2 Stills (`StillsIndexer.choose_best_orientation_matrix`, `stills_indexer.py`)

This method replaces the rotation one entirely. It takes the **first `max_refine` = 5**
candidates in generator order (so the five triples of the strongest vectors, §3.4), and
for each:

1. Index the unindexed spots in P1.
2. If `refine_candidates_with_known_symmetry` (default False), convert to the target
   symmetry first.
3. If `refine_all_candidates` (default True), run the full stills refinement cycle:
   - Sauter–Poon outlier rejection (`identify_outliers`, rstbx
     `find_outliers_from_matches`)
   - refine
   - Sauter–Poon again
   - Nave Δψ outlier rejection (`NaveParameters.nv_acceptance_flags`)
   - refine again
   - Nave once more, to turn the crystal into a `MosaicCrystalSauter2014` with a domain
     size and half-mosaicity.

   Drop the candidate if the refined cell no longer matches the target symmetry.
4. Record its positional RMSD (px), n_indexed and the Ewald proximal volume.

**Lowest RMSD wins.** Fail if it is above `xy_rmsd_threshold` (Auto → **2.0 px** for
stills). The Ewald proximal volume is only used for a log message ("Couldn't figure out
which candidate is best").

What the stills path does *not* have, though the rotation path does:

- no non-primitive basis correction;
- no volume term, doubled-cell filter or fraction-indexed term;
- no parallel evaluation of candidates (`dials.ssx_index` parallelises over images
  instead).

So a **supercell that indexes a subset of the spots with a lower RMSD can win.** §8
shows this: without a cell, 2 of the 4 indexed CuNiR frames came out as √2 supercells of
the 96.4 Å cubic cell (96.4 × 136.3 × 136.3, and 134.6 × 136.2 × 333.9), and the
clustering step reported them as singletons. Nothing in DIALS stills indexing would
reject them. Downstream, xia2.ssx clusters the cells and the user picks one.

---

## 5. Assigning indices (`assign_indices.py`, C++ `index.h`)

- **Global** (default; `index_assignment.simple.hkl_tolerance = 0.3`). For each spot and
  each lattice, `h_f = A⁻¹ rlp`, rounded to `h`. The spot goes to the lattice with the
  smallest `|h_f − h|²`, if that is ≤ 0.3², and `h ≠ (0,0,0)`. **If several spots get
  the same hkl in the same lattice** with |Δφ| < 45° (always true for a still), only the
  one closest to integer keeps it; the others become unindexed. This is how one still
  ends up with one spot per reflection.
- **Local** (XDS-style, `epsilon=0.05, delta=8, l_min=0.8, nearest_neighbours=20`).
  Indices are propagated along a minimum spanning tree of nearest-neighbour rlp
  differences. It handles distorted lattices, and is not used for stills by default.

The resolution limit `d_min` applies: spots beyond it stay unindexed. For stills,
`d_min_start` (default None) means all resolutions.

---

## 6. Refinement after indexing

- **Rotation:** `n_macro_cycles = 5`, with `d_min` stepping out from `d_min_start` to the
  data limit. Each cycle reindexes every spot with the current models, then refines. The
  outlier algorithm defaults to Tukey. A > 50% cell-volume change aborts.
- **Stills:** a single refinement, no macrocycles (`n_macro_cycles`, `d_min_step` and
  `d_min_final` are ignored, with a warning). The Sauter–Poon/Nave cycle of §4.2 is used.
  `dials.ssx_index` sets: beam and detector fixed, crystal only;
  `auto_reduction.min_nref_per_parameter = 1`, `action = fix`; stills weighting. So each
  frame refines about 9 parameters (orientation 3, cell up to 6) from as few as about 10
  spots. In §8, `Too few reflections to parameterise …` shows parameters being fixed on a
  small frame.
- `stills.isoforms`: an optional list of fixed cells. Each indexed lattice is refined
  with each isoform's cell fixed, and the lowest RMSD wins (with an optional RMSD bound
  and beam restraint). This is DIALS' closest equivalent to
  [indexing §4.2](indexing.md#42-with-candidate-cells) ("choose between candidate cells
  per frame"). It needs `lookup_symbol` to match the indexed space group.

---

## 7. Multiple lattices

### 7.1 The loop (`Indexer.index`, `StillsIndexer.index`)

Multiple lattices are found **greedily and one at a time**. Each new lattice comes from a
fresh candidate search on the spots that no lattice has indexed yet:

```
experiments = []
loop:
    if len(crystals) >= max_lattices: stop                       # default 1
    if crystals:
        S = spots with d > min d of the indexed spots
        if #unindexed(S) < recycle_unindexed_reflections_cutoff × |S|: stop   # 0.1
    new = find_lattices()           # §3 + §4, on spots with id == -1 only
    (on later passes, an exception from this is logged and ignored)
    reset every id to -1; index ALL spots against ALL lattices (§5)
    if no lattice was added: stop
    apply known symmetry to the new lattice(s)
    if the newest lattice is < 5° from an earlier one: drop it, stop
    refine all lattices together
    if refinement fails: drop the newest lattice, stop
          (rotation: raise if it is the only lattice)
```

Details that matter:

- **Search input.** `find_candidate_basis_vectors` uses only spots with `id == −1`, so
  the spots of the first lattice are removed before the second search. Each later search
  sees fewer spots, and the remaining spots may be mostly noise.
- **Reassignment.** After each new lattice, all spots are re-indexed jointly. Each spot
  goes to whichever lattice fits it best, so a spot that the first lattice took
  loosely can move to the second.
- **Orientation separation.** Two checks use `minimum_angular_separation` = 5°.
  `filter_similar_orientations` removes such candidates during the search (in
  `BasisVectorSearch` only, not in the lattice-search strategies), and
  `_remove_similar_crystal_models` checks again after indexing. Both compare U matrices
  over the rotations of the crystal's Laue group (`compare_orientation_matrices.py`). A
  P1 candidate has only the identity, so a P1 copy of the same lattice in a permuted
  basis is not recognised as similar. In practice that copy indexes nothing new, because
  its spots are already taken.
- **Joint refinement.** For stills, all lattices on a shot are refined in one refiner,
  with the beam and detector shared (fixed in `ssx_index`).
- **Stop rule.** The 10% cutoff counts only spots at resolutions that some indexed spot
  reaches. Unindexed spots beyond the indexed resolution do not keep the search going.
- **Defaults.** `max_lattices` = 1 in `dials.index` and `dials.ssx_index`; **3 in
  xia2.ssx** (`indexing.max_lattices`, passed as
  `multiple_lattice_search.max_lattices`). The output has one experiment per lattice,
  all sharing the image. The summary table has one row per lattice (`expt_id`).

### 7.2 What used to exist: cluster analysis of difference vectors

Gildea et al. (2014) described a multi-lattice method for `fft3d`
(`cluster_analysis_search`). It took the vectors between pairs of FFT peaks, clustered
them (DBSCAN or hierarchical), and built a graph: one node per cluster, an edge where
two clusters share > 25% of their peaks. Maximal cliques of ≥ 3 nodes each gave one
lattice's basis, with one shared basis vector allowed for aligned plates. That found
several lattices **at once** from one FFT. The 2019 indexing refactor (`6b5f05af4`)
removed it. The PHIL `multiple_lattice_search.cluster_analysis { … }` is still there but
**nothing reads it**. DIALS today has only the greedy loop of §7.1.

---

## 8. `dials.ssx_index` and xia2.ssx: whole-dataset orchestration

`ssx/processing.py`:

1. Split the reflections by experiment (one table per image). Images with fewer than
   `min_spots` (10) spots are not indexed.
2. Compute the dataset `max_cell` (§2).
3. Method list: `fft1d`, then `real_space_grid_search` if a cell was given.
   `index_one` tries each method in order and stops at the first that succeeds.
4. `index_all_concurrent`: one `Indexer` per image in a `multiprocessing.Pool`,
   `imap_unordered`, `indexing.nproc = 1` inside each worker.
5. Join the results: experiment identifiers are renumbered, the scan and goniometer are
   restored, and identical detectors are combined into one model.
6. **Report only.** Unit-cell clustering of all indexed crystals (Andrews–Bernstein
   distance, `report_on_crystal_clusters`) is logged and written to the HTML. It does
   **not** choose a consensus cell or reindex.

xia2.ssx (`Modules/SSX/data_integration_standard.py`) completes the two-pass workflow:

- **Without a cell and space group:** "assess crystals". Spotfinding and `ssx_index`
  run on batches of 1000 images until 250 crystals have been indexed. The clustering is
  reported and xia2 **stops**: "Rerun with a space group and unit cell to continue
  processing". The user picks the cell.
- **With a cell:** a joint geometry refinement (beam and detector) on at least 250
  indexed crystals, then a re-import with that geometry. After that comes batch
  processing (spotfinding, `ssx_index` with the cell and `max_lattices = 3`,
  integration).

So the automatic "find a consensus cell, then reindex with it" that
[indexing §4.1](indexing.md#41-without-prior-knowledge-the-default) proposes is done in
xia2.ssx by a person. DIALS has no automatic consensus step.

### Measured: CuNiR, 5 stills (`dials_data cunir_serial_processed`)

`imported_with_ref_5.expt` + `strong_5.refl`, `nproc=1`, about 6 s wall for each
command, of which about 3.5 s is indexing (DIALS reports 3.49 s with the cell).

| Run | Frames indexed | Spots indexed | Notes |
|---|---|---|---|
| No cell, `fft1d` | 4/5 | 320 | Frame 2 failed with RMSD 2.05 px (> 2.0). Max cell 137.3 Å. Cells: 2 cubic 96.4 Å; 2 √2 supercells (see §4.2) |
| No cell, `max_lattices=3` | 4/5 | 320 | The same. Frame 3 (194/329 indexed, 135 left) found no second lattice |
| `unit_cell=96.4 P213 max_lattices=3` | 5/5 | 360 | `fft1d` failed on frames 1, 2, 4 ("No suitable indexing solution found": the known-symmetry filter rejects its candidates); `real_space_grid_search` indexed them. All RMSDs ≤ 1 px |

---

## 9. Takeaways for M11

These are observations, not decisions. Decisions go in [indexing.md](indexing.md).

- **The no-prior-knowledge baseline is `fft1d` per frame.** To match `dials.ssx_index`
  on "indexed images and cells", quicken needs a per-frame search that works without a
  cell. The stills reference here is `fft1d` (a hemisphere of 1D FFTs), not `fft3d`. A
  real-space search needs cell lengths, so as the no-cell method it is either a
  `fft1d`-style periodicity scan (the same cosine functional over a range of lengths), or
  the second pass after a consensus cell is known.
- **Supercell guard.** The stills scorer ranks by RMSD only (§4.2) and lets √2
  supercells through (§8). For quicken's own algorithms, which are judged by usefulness,
  a volume or completeness penalty (as indexing §4.2 already plans) and the
  non-primitive-basis check (§4.1) are cheap and clearly help.
- **Two passes are the real workflow.** xia2.ssx always ends up as: index a sample
  without a cell → cluster → index everything with the cell, falling back to
  `real_space_grid_search`. The cell-known pass did better here (5/5 against 4/5, with
  lower RMSDs). quicken can automate the step a person does between the passes.
- **Where the time goes.** Per candidate: two Sauter–Poon passes, two refinements and two
  Nave passes, for up to 5 candidates per lattice. That is per-frame least squares,
  repeated, and probably costs much more than the `fft1d` search itself. A cheaper
  candidate ranking (index count and RMSD after one fast orientation fit) before any full
  refinement is the obvious place to save time. To be measured.
- **Multiple lattices are a simple greedy loop** (§7.1), with three parameters:
  `max_lattices`, a 10% unindexed cutoff over the indexed resolution range, and 5°
  separation. Then joint reassignment and joint refinement. Copying the loop is easy; how
  well it works depends on how well the single-lattice search copes with sparse,
  noisy leftovers. A comparison should use `max_lattices=3`, as xia2.ssx does.
- **Output shape.** One experiment per lattice, all sharing the image's imageset, as a
  still sequence (do not copy DIALS' `ImageSet` conversion, §1). Spots of a frame are
  never merged across frames (CLAUDE.md serial rule). Multiple lattices on one frame are
  separate experiments sharing the frame.
- **GPU precedent.** The only GPU indexer in DIALS (`ffbidx`, TORO) needs a cell.
  A GPU no-cell search would be new work.

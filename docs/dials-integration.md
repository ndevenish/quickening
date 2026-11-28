# How DIALS integrates serial data, as xia2.ssx runs it

Research for a possible `quicken integrate` for stills (PLAN §9, M13). This describes
DIALS, not a quicken design.

Sources: `dials/src/dials/command_line/ssx_integrate.py`,
`algorithms/integration/ssx/{ssx_integrate,ellipsoid_integrate,stills_integrate}.py`,
`algorithms/profile_model/ellipsoid/` (`algorithm.py`, `indexer.py`, `model.py`,
`parameterisation.py`, `refiner.py`, `boost_python/ext.cc`), and xia2
`Modules/SSX/data_integration_programs.py`, at DIALS `9d87d99cd` (2026-11-26).
Measurements in §7 come from the DIALS build in `/Users/nickd/dials/dist`.

---

## 1. What xia2.ssx runs

`ssx_integrate()` in xia2 calls `dials.command_line.ssx_integrate.run_integration`
in-process, once per batch directory, on `indexed.expt` and `indexed.refl` (the table
split by experiment, so one table per crystal). Its PHIL is the
`dials.ssx_integrate` working PHIL plus:

- `algorithm = ellipsoid` (xia2's default; `stills` is the alternative, §6) and `nproc`;
- `profile.ellipsoid.rlp_mosaicity.model = simple6` (xia2 `integration.ellipsoid.rlp_mosaicity`,
  default `simple6`);
- `prediction.d_min`/`d_max`, and for ellipsoid also `profile.ellipsoid.prediction.d_min`/`d_max`;
- `output.batch_size = 1000`;
- `profile.ellipsoid.refinement.min_n_reflections = max(n_uc + 3 + 1, n_M + 1)`, where
  `n_uc` is the number of free cell parameters for the crystal's space group
  (`CrystalUnitCellParameterisation.num_free()`), and `n_M` is 6 for `simple6`. For a cubic
  crystal and `simple6` this is 7: the "expected 7" in the albion failures
  ([validation](validation.md)).
- a user PHIL file (`integration.phil`) between the defaults and xia2's own settings.

`dials.ssx_integrate`'s own overrides of the DIALS integration defaults are
`profile.fitting = False` (summation only), `profile.ellipsoid.refinement.n_cycles = 1`,
`background.simple.outlier.algorithm = Null`, and `gaussian_rs.min_spots.overall = 0`.

Afterwards xia2 writes `integrated_N.{expt,refl}` per batch of 1000 crystals, clusters the
crystals' cells (`report_on_crystal_clusters`) and writes the HTML/JSON report. The
data-reduction step (`xia2.ssx_reduce`) reads `intensity.sum.*`, `partiality` (default
filter `partiality_threshold = 0.25`), `lp`, `qe` and `d`.

## 2. Driver: per crystal, in a process pool

`run_integration` splits the crystals into batches of `output.batch_size`. In each batch,
`process_batch`:

1. Turns each experiment's `ImageSequence` into a one-image `ImageSet` and removes the
   scan (the stills integration code needs this), keeping the scan to put back afterwards.
2. Sorts the crystals by number of reflections, largest first, and maps
   `wrap_integrate_one` over a `multiprocessing.Pool(nproc)`. Each crystal is independent:
   there is no shared model, and crystals on the same image are integrated separately
   (each reads the image itself).
3. A crystal that raises `RuntimeError` is reported ("Processing crystal N failed due to
   error: …") and dropped. The common errors are §3.1's "Too few reflections", a too-large
   or too-small mosaicity, a cell volume change > 20 %, and bad strong spots (≤ 0 counts).
4. Joins the successes: restores scan, imageset, goniometer and a shared detector; renumbers
   `id`; deletes the `shoebox` column; and logs a summary table (image, crystal,
   n-indexed, n-integrated, mean I/σ, mosaicity).

## 3. The ellipsoid integrator (`EllipsoidIntegrator.run`)

The model: each reciprocal-lattice point is a 3D normal distribution N(A·h, Σ) in
reciprocal space (Å⁻¹), with Σ the "RLP mosaicity". `simple1` is Σ = σ²I, and `simple6` is
Σ = MMᵀ with M lower triangular (6 parameters, Cholesky). The `angular` models add a
term that scales with |r|² perpendicular to r. Wavelength spread is fixed at zero
(`delta`). A still records the part of that distribution that lies on the Ewald sphere.

For each crystal, after setting its `id` to 0:

`n_macro_cycles = 3` times:

1. **Preprocess** (§3.1) the indexed strong spots: reindex, outlier rejection, and an
   initial integration giving each spot a shoebox with background. Macro cycles 2 and 3
   first re-predict the input spots with the refined crystal
   (`predict_after_ellipsoid_refinement`) and start again from the original table.
2. **Refine** (§3.2): `n_cycles = 1` pass of profile (Σ) then crystal (U and B).

Then once:

3. **Predict** (§3.3) all reflections to the detector's resolution limit, keeping those
   whose RLP lies within the χ²₃ quantile of the Ewald sphere.
4. **Integrate** (§3.4): bbox and mask from the model, background, summation, centroid,
   LP and QE corrections, and partiality.

### 3.1 Preprocess

`reindex` (`indexer.py`):

- **Index.** For each spot, s₁ from the centroid pixel, scaled to |s₀|, r = s₁ − s₀ and
  h = round(A⁻¹ r). A changed index is logged ("Reindexing …") and kept. Spots with
  h = (0,0,0) or |h − h_frac| ≥ 0.3 are dropped.
- **Predict** each kept spot: s₂ = s₀ + A·h (the RLP centre, off the sphere), and s₁ = s₂
  scaled to |s₀|, intersected with the detector (`xyzcal`).
- **Outliers.** FAST-MCD (robust location and scatter) on the 2D pixel residuals
  (x and y, obs − calc); a spot is kept if its Mahalanobis distance² is below the
  χ²₂ quantile at `outlier_probability = 0.975`, **and** its residual is < 2 px
  (`max_separation`). FAST-MCD draws random subsets (`n_trials = 500`, seeded once with
  `flex.set_random_seed(0)` when the module is imported). On albion's first 40 crystals,
  `nproc=1` and `nproc=4` gave identical intensities.
- If fewer than `min_n_reflections` spots remain: "Too few reflections to perform
  refinement" and the crystal fails.

`initial_integrator` (`algorithm.py`) then works on those spots:

- **σ_D**, the beam-divergence e.s.d. (`ComputeEsdBeamDivergence`): over each spot's
  foreground pixels, the intensity-weighted variance of the angle between the pixel's s₁
  and the spot's s₁; σ_D is the root of the mean over spots.
- **bbox** from the gaussian_rs `BBoxCalculator` with σ_D × 6 (no rocking width), around
  the *observed* s₁.
- A new shoebox is allocated and **read from the image** (`extract_shoeboxes`).
- **Mask**: gaussian_rs `MaskCalculator` with σ_D × 3, then every pixel that was in the
  strong spot's foreground (mask exactly 5, `Valid | Foreground`, in the spotfinding
  shoebox) is marked `Foreground | Strong` (`1<<2 | 1<<3`). This is why integration
  needs the spotfinding shoeboxes in its input `indexed.refl`; without them it stops at
  "Unknown column 'shoebox'". The output tables have no shoeboxes: `wrap_integrate_one`
  deletes the column unless `debug.output.shoeboxes = True`.
- Overloaded and invalid pixels are flagged; **background** (`auto` → GLM `constant3d`,
  robust, tuning constant 1.345, for a counting detector with gain 1; otherwise `simple`);
  **summation**; **centroid**; and d.

### 3.2 Refine (Fisher scoring, maximum likelihood)

`RefinerData.from_reflections` reduces each spot to four numbers through
`reflection_statistics` (C++), in a frame where z is along s_p (the observed s₁, scaled to
|s₀|):

- `ctot`: the summed background-subtracted counts over the foreground pixels with
  positive counts;
- `xbar`: the count-weighted mean position of those pixels on the sphere (2D, Å⁻¹);
- `Sobs`: their count-weighted 2×2 covariance;
- `sp`.

`ctot` values above Q3 + 1.5·IQR are clamped to that value ("damping"), because the
likelihood weights each spot by its counts. A spot with `ctot` ≤ 0 or `Sobs` diagonal ≤ 0
fails the crystal (`BadSpotForIntegrationException`).

Each spot's likelihood (`ReflectionLikelihood`), with μ = R·s₂ and S = R·Σ·Rᵀ rotated into
the spot's frame, partitioned into the 2D position part (1) and the along-beam part (2):

- marginal: ε = |s₀| − μ₂, and the term ctot · (ln S₂₂ + ε²/S₂₂);
- conditional: μ̄ = μ₁ + S₁₂ ε / S₂₂ and S̄ = S₁₁ − S₁₂S₂₁/S₂₂, and the term
  ctot · (ln det S̄ + tr(S̄⁻¹ (Sobs + (xbar − μ̄)(xbar − μ̄)ᵀ)));
- log L = −½ (marginal + conditional), summed over spots.

Analytic first derivatives and the Fisher information are written out in `refiner.py`.
`FisherScoringMaximumLikelihood.solve` takes Fisher-scoring steps (Cholesky solve), with a
backtracking line search and a gradient-descent step when that fails, and stops on
`max_iter = 100`, a parameter step < 1e-7 or a log-likelihood change < `LL_tolerance = 1e-3`.

`run_ellipsoid_refinement` starts Σ at σ_D² I (σ_D from §3.1; `simple6` parameters
σ_D on the diagonal of M). Each cycle refines:

1. the **profile**: Σ only, with U and B fixed (`refine_profile`). Afterwards, an eigenvalue
   of Σ above `mosaicity_max_limit`² (0.004 Å⁻¹) or below 1e-12 fails the crystal;
2. the **crystal**: U and B, with Σ fixed (`refine_crystal`). U uses the DIALS refinement
   `CrystalOrientationParameterisation` (three small rotations), and B uses
   `CrystalUnitCellParameterisation`, which respects the space group's metric constraints.
   A cell volume change > 20 % (`max_cell_volume_change_fraction`) fails the crystal.

Then it re-predicts the spots (s₁, s₂, `xyzcal`), and logs the χ²₃ quantile needed to
predict every observed spot.

### 3.3 Predict

`IndexGenerator(unit_cell, space_group, d_min)` lists every index allowed by the space
group up to d_min (`prediction.d_min`, or the detector's maximum resolution at its
corners). For each h: r = A·h, s₂ = s₀ + r, s₃ = s₂ scaled to |s₀|. h is predicted if
(s₃ − s₂)ᵀ Σ⁻¹ (s₃ − s₂) is below the χ²₃ quantile of `FULL_PARTIALITY` =
erf(3/√2) ≈ 0.9973. Its s₁ is the direction of the conditional mean
(μ̄, |s₀|) rotated back; the reflection is kept if that ray hits a panel.

### 3.4 Integrate (`final_integrator`)

- **bbox**: corners of the conditional ellipse at the χ²₂ quantile of `FULL_PARTIALITY`
  (±√(D·S̄ᵢᵢ) along each axis), projected to the detector, plus a 4-pixel border.
  Reflections whose bbox misses its panel are dropped.
- Shoeboxes are **read from the image again**, and overloaded and invalid pixels flagged.
- **Mask**: a pixel is foreground if any of its four corners lies within the χ²₂ quantile
  of the conditional distribution (in the reflection's Kabsch-like 2D frame, Å⁻¹);
  otherwise it is background.
- Background (as in §3.1), **summation** (`intensity.sum.value`/`variance`,
  `background.*`, flag `integrated_sum`), **corrections** (`lp`; `qe` when the panel has a
  μ, as Eigers do) and centroid.
- **Partiality**, per reflection: in the frame of s₂, S₂₂ the along-beam variance and
  ε = |s₀| − |s₂|; partiality = exp(−ε²/(2 S₂₂)) · √(S₀₀/S₂₂), where S₀₀ is Σ's smallest
  eigenvalue. A variance (`partiality.inv.variance`) uses S₂₂/n_obs, with `n_obs` the number
  of spots refined.

The `integrated.refl` columns: `background.{mean,sum.value,sum.variance}`, `bbox`, `d`,
`entering`, `flags`, `id`, `imageset_id`, `intensity.sum.{value,variance}`, `lp`,
`miller_index`, `panel`, `partiality`, `partiality.inv.variance`, `qe`, `s1`, `s2`,
`xyzcal.{mm,px}`, and `xyzobs.{mm,px}.{value,variance}`. The `.expt` gains a refined
crystal (U and B) and an `ellipsoid` profile (`parameterisation`, `parameters`, `sigma`,
`n_obs`).

## 4. Image access

Each crystal reads its image **four times**: once per macro cycle in §3.1, and once in
§3.4. Crystals on the same image (multiple lattices) each read it again. The reads are
whole frames via dxtbx (`extract_shoeboxes`), in the pool's worker processes.

## 5. Failure behaviour

Everything that goes wrong for one crystal is a `RuntimeError` caught by the driver. The
crystal then gets an empty result and is omitted from the output. A crystal never fails
the run.

## 6. `algorithm = stills`

The alternative reuses `dials.integrate`'s stills path: `process_reference`, then
`from_predictions_multi` with the crystal's half-mosaicity and domain size, the
gaussian_rs profile (`ProfileModelFactory.create`) and masks, background, summation and
`_finalize_stills`. There is no per-crystal refinement and no partiality model. xia2.ssx
defaults to ellipsoid.

## 7. Cost

albion's first 40 indexed crystals (`image_range=1:40`, `nproc=1`), 7097 reflections
integrated, 36 s in `run_integration` (cProfile), about 0.9 s per crystal per core:

| Step | Time | Share |
|---|---|---|
| Refinement (§3.2, 120 cycles) | 20.8 s | 58 % |
| FAST-MCD outlier rejection (§3.1) | 7.2 s | 20 % |
| Initial integration (§3.1), mostly image reads | 4.9 s | 14 % |
| Final integration and prediction (§3.3–3.4) | 1.6 s | 4 % |

`extract_shoeboxes` takes 4.0 s of these (160 calls). Nearly all the remaining time is
per-reflection Python and numpy in the likelihood, its derivatives and the Fisher
information.

## 8. What a quicken port needs, and how hard it is

quicken already has: the image reader; spotfinding shoeboxes; still `.expt`/`.refl` I/O
with shoeboxes; space-group absences and reflection lists (M10); a symmetry-constrained
refinement of A through the reciprocal metric (M11); and detector geometry.

To write:

1. **Shoebox extraction** from a decoded frame, and masking of overloaded and invalid
   pixels: easy, with the image read once per frame and shared by its crystals.
2. **σ_D, the gaussian_rs bbox and mask, and the strong-spot mask merge**: small.
3. **Reindex and FAST-MCD**: the indexing part is trivial. FAST-MCD on 2D residuals is
   ~300 lines in DIALS, with random subsets; a deterministic port of the same algorithm is
   simple, but its subset choices won't match DIALS' RNG.
4. **GLM background** (`constant3d`, robust Huber) and **summation**: moderate; the GLM is
   an iteratively reweighted fit in DIALS' C++, and it needs to match closely, because the
   intensities depend on it.
5. **`reflection_statistics` and the likelihood**: the formulas are §3.2. The analytic
   derivatives and Fisher information for U, B and Σ are the bulk of the work. quicken's
   B parameterisation (G* constrained) differs from DIALS' `CrystalUnitCellParameterisation`,
   so the refined cells will agree only to convergence tolerance.
6. **Prediction, the model bbox and mask, partiality, LP and QE**: small, closed-form C++.
7. **Output**: the columns and the `ellipsoid` profile JSON of §3.4, batched like DIALS,
   and the per-crystal summary table. The HTML report is optional.

Only `simple6` (xia2's default) and `simple1` are needed at first; the angular models add
one more covariance term.

The parity bar can't be bit-identical: FAST-MCD's random subsets, iterative refinement and
a different B parameterisation all perturb results. The useful comparisons are: crystals
integrated, reflections and `integrated_sum` counts per crystal, intensity and partiality
correlation for common (crystal, h), refined cells and Σ, and, end to end,
`xia2.ssx_reduce` merging statistics (CC½, completeness) from each backend.

Speed: DIALS' cost is per-reflection Python (§7). The same arithmetic in Rust, with one
image read per frame, should be 50–100× faster per core. That would make integration as
fast as quicken's spotfinding and indexing; then the xia2.ssx pipeline would be limited by
data reduction.

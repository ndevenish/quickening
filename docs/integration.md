# Integration: `quicken integrate`

`quicken integrate` integrates indexed stills as `dials.ssx_integrate` does for xia2.ssx:
the ellipsoid algorithm, described in [dials-integration.md](dials-integration.md). The
top-level plan is [PLAN.md](../PLAN.md) (M13); how results are judged is
[validation.md](validation.md).

Status (2026-11-29): implemented, in `crates/integrate` (`quicken-integrate`) and
`crates/quicken/src/commands/integrate.rs`. On albion its intensities are identical to
DIALS' (§4).

---

## 1. What it does

`quicken integrate indexed.expt indexed.refl [PHIL]`, with the experiments and
reflections from `quicken index` or `dials.ssx_index`. Each indexed crystal goes through
DIALS' `EllipsoidIntegrator.run` ([dials-integration §3](dials-integration.md#3-the-ellipsoid-integrator-ellipsoidintegratorrun)).
Crystals are independent, and run in parallel. Those on the same image share one read
of it. A crystal that fails is logged, as DIALS logs it ("Processing crystal N failed
due to error: …"), and left out.

The input reflections need the spotfinding shoeboxes (`find_spots
output.shoeboxes=True`), because the initial integration adds each strong spot's pixels
to its foreground.

Output, as DIALS writes it: `integrated_N.refl` and `integrated_N.expt` for each batch of
`output.batch_size` input experiments that integrated anything, numbered by batch. The
reflection columns are DIALS' (dials-integration §3.4), with no shoeboxes. The
experiments keep the still-sequence shape: each keeps its imageset, scan, beam and
detector, its crystal is the refined one (other crystal fields, such as the space group
and `ML_*` mosaicity, are kept), and it gains an `ellipsoid` profile. Only the models
the batch's experiments use are written, and beams stay shared (DIALS writes one beam
per experiment).

## 2. Parameters

The PHIL is `dials.ssx_integrate`'s, for what quicken implements:

- `algorithm = ellipsoid` (`stills` is refused);
- `profile.ellipsoid.rlp_mosaicity.model`: `simple6` (default) or `simple1`; the angular
  models are refused;
- `profile.ellipsoid.refinement.*`, `profile.ellipsoid.indexing.fail_on_bad_index`,
  `profile.ellipsoid.prediction.probability`;
- `prediction.d_min`. As in DIALS, the ellipsoid integrator uses neither
  `prediction.d_max` nor `profile.ellipsoid.prediction.d_min`; both are accepted;
- `integration.background.algorithm` selects the background estimator for initial
  and final integration. `Auto` (the default) follows DIALS SSX and uses `glm`
  for `PAD` panels with unit gain and `simple` otherwise. `simple` fits a constant
  arithmetic mean to valid background pixels with no outlier rejection, as in DIALS
  SSX. `glm` fits a robust constant Poisson background and downweights outliers.
  This can help on photon-counting data with occasional contamination in background
  pixels. For the live detector data with gain 0.6, forcing `glm` shifts intensities
  relative to the DIALS default. Use `Auto` for comparisons to the default DIALS
  workflow.
- `nproc`, `output.batch_size`.
- `profile.ellipsoid.fixed.mode` (quicken only; DIALS has no equivalent):
  `off` (default) leaves out crystals that fail refinement, as DIALS does. `fallback`
  integrates them unrefined: the input crystal unchanged and a fixed RLP mosaicity
  Σ, summation as usual. Crystals with no indexed spots are kept too, and the `.refl`
  may be left out. `always` integrates every crystal that way. The fixed Σ is the mean
  of the covariances in `profile.ellipsoid.fixed.profile` (an `.expt` with ellipsoid
  profiles, such as the indexed hits' `integrated_1.expt`; required by `always`), or,
  in `fallback` without it, of the profiles refined in the same run. Its `n_obs`, which
  sets the partiality variance, is the median of theirs. Unrefined crystals carry no
  `used_in_refinement` flags, and their profile JSON is the fixed one. With
  `fixed.refine_orientation` (default) a fixed crystal with at least
  `fixed.min_n_reflections` (3) indexed spots first has its orientation refined:
  the spots re-indexed within 0.3, integrated as DIALS' initial integration does,
  and the three rotations fitted by the same likelihood with Σ and the cell fixed
  (no FastMCD or 2 px cut, which an EMC orientation several pixels off would fail;
  one pass drops spots beyond max(2 px, 3× the median residual) and refits). If that
  fails or turns the crystal by more than 2°, the input orientation is kept; the
  spots used carry `used_in_refinement`. This is for
  EMC-oriented stills too weak to refine; it is only as good as the input orientation
  ([EMC parity, packet 9](quicken-emc-parity.md#fixed-profile-integration-of-the-weak-crystals)).

Other `dials.ssx_integrate` parameters (`output.html`, `json`, `nuggets`, `history`,
`image_range`, `debug.output.shoeboxes`, the general integration scopes) are reported as
known DIALS parameters that quicken doesn't support. There is no HTML report and no
per-image statistics. Detectors must have one panel.

## 3. Differences from DIALS

- **FAST-MCD** (outlier rejection before refinement) draws random subsets. DIALS uses
  cctbx's generator, seeded once per process, and 500 trials. quicken uses its own
  generator, seeded the same for every call, and **5000 trials**, then DIALS' steps.
  More trials make it find the true MCD optimum, which DIALS' 500 can miss when the
  best basin is rare. On albion (§4), one crystal's second macro cycle reached that
  basin from only 1 of DIALS' 500 trials. DIALS found it, but quicken's first 500
  trials didn't. Because DIALS seeds once per process, its result for a crystal can
  also depend on which crystals its pool worker integrated before it
  ([validation](validation.md), "Integration backend"). quicken's result doesn't.
  quicken always uses the small-dataset variant (DIALS switches at 600 spots).
- **Crystal parameterisation.** `A = Φ(φ)·U₀·B(g)`: three rotations about the lab axes
  (mrad), as DIALS, and `B` the Cholesky factor of a reciprocal metric constrained by
  the space group, varied along an orthonormal basis of the allowed metrics
  (`KnownSymmetry::metric_basis`, ×10⁻⁵). That spans the same models as DIALS'
  `CrystalUnitCellParameterisation`. Its derivatives are central differences, so
  refined cells agree with DIALS to about 10⁻⁹ Å rather than bit for bit.
- **Images** are read once per frame. Inside shoeboxes, Quickening applies the
  experiment's scalar panel calibration `(raw − pedestal) / gain` in double precision.
  The trusted range is tested against the raw value and combined with the static mask.
  DIALS reads each
  crystal's image four times.
- Arithmetic DIALS does in `float` (shoebox data, summation, the centroid's pixel sums)
  is done in `f32`, in DIALS' order, so those results are bit-identical.

### Profiling integration

Set `QUICKEN_INTEGRATE_PROFILE=1` to log setup and output wall time, elapsed
read and decode time per distinct input image, and preprocessing, ellipsoid
refinement, prediction and summation time per crystal. Failed crystals
record the time spent up to the failure. Crystal records include summation
success counts and mean I/σ. Worker times can overlap within a batch.

## 4. Validation

albion, DIALS' `indexed.expt`/`indexed.refl` (268 crystals, from `dials.find_spots` and
`dials.ssx_index` at defaults), `dials.ssx_integrate` against `quicken integrate`
(2026-11-29):

- the same 246 crystals integrate. The same 22 fail, with the same messages ("Too few
  reflections to perform refinement: got N, expected 10");
- the same 49068 reflections. `intensity.sum.value` and `variance`, `xyzobs.*`,
  `background.*`, `bbox` and `flags` are identical;
- quantities from the refined model agree to refinement precision: cell edges to
  ~10⁻⁹ Å (max 2·10⁻⁸), Σ to ~10⁻⁹ relative, partiality to ~10⁻⁹ relative (max
  2·10⁻⁶), `xyzcal` to 2·10⁻⁶ px;
- time: 12.9 s on one thread (48 ms a crystal), 1.75 s on 12. DIALS takes about 0.9 s a
  crystal on one core ([dials-integration §7](dials-integration.md#7-cost)). On one
  thread, about a fifth of quicken's time is FAST-MCD and a fifth is image decoding.

In xia2.ssx: [validation](validation.md) ("Inside xia2.ssx").

On live runs 523, 526 and 555 (panel gain 0.6), DIALS SSX's `Auto` selected the
simple background. Replaying the final integration for nine crystals in DIALS
with Quickening's fixed profiles and predictions gave identical backgrounds
and summed intensities for all 28,903 reflections when DIALS was forced to use
`glm`. With `Auto` enabled in both programs, they integrated the same crystals
on all three runs. For matched reflections with positive intensities in both
outputs, the median intensity ratio was 1.000 on each run. Pearson correlations
over all matched intensities ranged from 0.99993 to 0.99996.

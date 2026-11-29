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
- `nproc`, `output.batch_size`.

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

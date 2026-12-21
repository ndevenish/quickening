# How xia2 processes rotation data (`pipeline=dials`)

Read from xia2 3.9.dev284+g7b05f01b (`~/dist/modules/xia2/src/xia2`), default
settings, macromolecular mode. Paths below are relative to that directory. quicken's
plan for a driver is in [quicken-xia2-plan.md](quicken-xia2-plan.md).

## 1. Control structure

xia2 is lazy and demand-driven, not a fixed script.

- **Data model:** `XProject → XCrystal → XWavelength → XSweep` (`Schema/`). Each sweep
  lazily creates an Indexer, a Refiner and an Integrater (`XSweep._get_indexer`,
  `_get_integrater`); each crystal creates one Scaler.
- **Pull:** asking a crystal for its output calls `scaler.scale()`, which asks each
  integrater for intensities, which asks its refiner, which asks its indexer.
- **Done flags:** every stage runs three nested loops,
  `while not finish_done: while not done: while not prepare_done:`
  (`Schema/Interfaces/{Indexer,Integrater,Scaler,Refiner}.py`). Each loop sets its flag
  before calling the step.
- **Feedback:** a later stage changes an earlier result by clearing that stage's flag
  (for example `set_indexer_done(False)`); the loops then re-run it and everything
  downstream of it.

## 2. Steps, in order (one sweep)

**Setup.** `xia2setup` scans directories or master files, groups images into sweeps and
writes `automatic.xinfo`.

**Index prepare** (`Modules/Indexer/DialsIndexer.py`, `_index_prepare`):

1. Import, then `dials.generate_mask` with `dials.masking` parameters.
2. `dials.estimate_gain` only if `gain=Auto`; the default is `None`, so skipped.
3. `dials.find_spots` over the whole sweep (with `fast_mode`: three wedges of 5 images
   at 0°, 45° and 90°). A hot mask is written for sweeps of more than 10 images. No
   spots is a fatal error.
4. Saturation check: counts spots and pixels above the trusted range (warning only).
5. `dials.detect_blanks` on the strong spots, skipped with `fast_mode`
   (`util/detect_blanks.py` in DIALS: the strong spots' z centroids in 2° bins; a bin is
   blank at ≤ 10% of the busiest bin). Only a warning, unless `remove_blanks=True`:
   then the sweep is split into its non-blank pieces (each at least `min_images`), and
   each becomes a new sweep processed from the start.
6. `dials.search_beam_position` unless `trust_beam_centre=True` (the default is False).
   Limited to the first 180° when there are more than 20,000 spots. A failure is
   logged and ignored.

**Index** (`_index`):

1. Method: xia2's PHIL sets `dials.index.method = fft3d`, so by default it runs
   **fft3d alone** (seen in every baseline run, docs/quicken-xia2-parity.md). Only with
   the method unset (`None`/Auto): with a user cell `real_space_grid_search`; otherwise
   both fft3d and fft1d, keeping fft1d only if it indexed more reflections *and* all
   three RMSDs are smaller.
2. `check_indexing_symmetry` (default off): hkl offset search, then reindex and two
   static refinements.
3. `dials.refine_bravais_settings` (unless a lattice was given): keeps only the
   `recommended` solutions and takes the highest-symmetry one (or P1 with
   `integrate_p1`). Reindexes to it. Every lattice's best cell goes into a solutions
   table (`_IndexerHelper`), sorted by lattice.
4. Index finish: `d_max` = the lowest-resolution indexed reflection × 1.05.
5. Loop: if the table's top solution differs from the lattice just indexed, re-index
   with that lattice and cell as input.

**Refine** (`Modules/Refiner/DialsRefiner.py`): static refinement, then scan-varying
if the oscillation range is over 5° and not `fast_mode`, both with
`reflections_per_degree=100`, `close_to_spindle_cutoff=0.02` and a smoother interval
width of 36° (range / 2 below 36°).

**Integrate** (`Modules/Integrater/DialsIntegrater.py`):

- `d_min` is always the detector's corner resolution (unless `dials.integrate.d_min`
  is set); `d_max` the indexer's low-resolution limit. Resolution is never cut at
  integration, so a later resolution change does not force re-integration.
- A `BadLatticeError` eliminates the lattice and resets (mainly the XDS path).
- Integrate finish reindexes to the space group and operator the scaler has set.

**Scale prepare** (`Modules/Scaler/DialsScaler.py`, `_scale_prepare`):

1. `dials.symmetry` per sweep (`_standard_scale_prepare`); with
   `multi_sweep_indexing`, once on all sweeps after a KB prescale (default off, except
   in small-molecule mode).
2. Lattice assertion (`decide_correct_lattice_using_refiner`): each lattice symmetry
   proposes, in order, is offered to the indexer (`set_indexer_asserted_lattice`):
   - `LATTICE_CORRECT`: already the top solution; carry on.
   - `LATTICE_POSSIBLE`: eliminate solutions down to it and clear the indexer's done
     flag: re-index, re-refine, re-integrate, then symmetry again.
   - `LATTICE_IMPOSSIBLE`: try the next.
3. Several sweeps: different lattices → `sort_lattices(...)[0]` asserted onto all.
   Different point groups are fatal, unless `probably_twinned`: then the lowest point
   group is forced and scale prepare re-runs.
4. Every sweep after the first is reindexed to the first with `dials.reindex` against
   its reflections. A cell parameter differing by more than 10% is fatal.
5. Optional mC → mI; batch offsets.

**Scale** (`_scale`):

1. `dials.scale`.
2. `assess_resolution_limits` (`Modules/Scaler/CommonScaler.py`) through
   `dials.estimate_resolution`. xia2 overrides `isigma` and `misigma` to `None`
   (`Handlers/Phil.py`), so the DIALS default CC½ = 0.3 (tanh fit) decides. A new limit
   clears the scaler's done flag, and `dials.scale` runs again with that `d_min`.
3. `dials.symmetry` in absences-only mode chooses the space group (no loop).
4. `dials.two_theta_refine` on the scaled reflections refines the unit cell
   (symmetry-constrained, from 2θ alone) that the merge and the MTZ files report. On
   9XYK it moved the cell 0.23–0.29% from the scan-varying refinement's (p1only) and
   0.7% (default).

**Finish** (`CommonScaler._scale_finish`): `dials.merge` (French–Wilson), merged and
unmerged MTZ, mmCIF, free-R flags, radiation-damage analysis with several sweeps, MTZ
history.

## 3. The feedback edges

| Trigger | Re-runs |
|---|---|
| Bravais top solution ≠ indexed lattice | index |
| Symmetry's lattice lower than indexed (`POSSIBLE`) | index → refine → integrate → symmetry |
| Sweeps disagree on lattice | the same, for the affected sweeps |
| Probable twinning | scale prepare, with a forced point group |
| New resolution limit after scaling | scale |
| Blank regions with `remove_blanks` | sweep split; the pipeline per piece |

`reintegrate_correct_lattice` defaults to True, so `integrate_p1=True` alone still
takes the second row: on 8BXT xia2 integrated in P1, `dials.symmetry` accepted hP, and
xia2 then re-indexed with `known_symmetry.space_group=143` (P3) from the same spots,
refined and integrated again before scaling. Only with
`reintegrate_correct_lattice=False` as well do the second and third rows re-run
nothing: symmetry is re-run with the lattice fixed instead
(`DialsScaler.py`, `integrate_p1 and not reintegrate_correct_lattice`).

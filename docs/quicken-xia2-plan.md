# M20 · `quicken xia2`: native rotation processing in one command

Process rotation sweeps from images to merged MTZ in one native command, making the
same decisions xia2 makes where they matter and deviating where quicken has decided
differently (§2). How xia2 itself works is in [dials-xia2.md](dials-xia2.md).

```sh
quicken xia2 image=/data/x_master.h5 [image=...] nproc=8
```

The deliverable is a Rust command that runs every stage in process, without Python,
DIALS or xia2. It writes DIALS-compatible intermediate files (`.expt`, `.refl`), so
any stage can be inspected or re-run with DIALS, and a report of every decision.
quicken's own algorithms in it are judged by usefulness metrics
([validation §3](validation.md#3-usefulness-metrics)); the end result is judged against
xia2 (§5).

Scope: single-panel rotation sweeps from NXmx and the numbered layouts quicken
imports ([formats](formats.md#numbered-rotation-images)), one crystal, one wavelength,
one or more sweeps. Out of scope for M20: multiple wavelengths (MAD), small-molecule
mode, multi-panel detectors, multiple lattices, stills (xia2.ssx has its own backends,
M13–M14).

## 1. Pipeline

A straight line with two loops, run by an explicit driver over typed stage results.
xia2's done-flag machinery (dials-xia2 §1) is not ported.

| Stage | quicken | Status |
|---|---|---|
| Sweep grouping and import | `import`, several masters in one invocation | done |
| Spot finding | `find_spots` | done |
| Blank detection | DIALS' rule on the strong spots (dials-xia2 §2, step 5) | to do: small |
| Sweep split on blanks (`remove_blanks`, default off) | re-enter the pipeline per piece | to do |
| Beam centre (`trust_beam_centre=False`) | [M19](quicken-beam-search-plan.md) | done (packet 6 wires it in) |
| Index, P1 | native FFT3D ([indexing §4.5](indexing.md#45-rotation-indexing)) | done |
| Refine | static, then scan-varying ([refine plan](quicken-refine-plan.md)) | done |
| Integrate | to the detector corner ([M16](quicken-integrate-rotation-plan.md)) | done |
| Symmetry | [M18](quicken-symmetry-plan.md), jointly over sweeps | done for P1 inputs |
| Common setting across sweeps | reindex to the first sweep (§3) | to do |
| Scale | [M17](quicken-scale-rotation-plan.md) | done |
| Resolution → rescale | CC½ = 0.3, then scale again with that `d_min` (§2.3) | done (packet 2) |
| Final cell (`dials.two_theta_refine`) | symmetry-constrained fit after the second scale | done for one sweep (packet 3a) |
| Space group from absences | after scaling, Laue group fixed (§3) | to do |
| Merge and export | [merge](quicken-merge-plan.md): French–Wilson, free R, merged MTZ | merged done; unmerged MTZ to do (§3) |
| Report | decisions, table 1, timings | to do |

The loops: resolution → rescale until the limit is stable (in practice once), and the
blank split, which restarts the pipeline for each piece. There is no lattice
elimination loop (§2.1).

## 2. Decisions

### 2.1 Integrate in P1; decide symmetry after integration (decided 2026-12-20)

xia2's default integrates in the highest-symmetry lattice that
`refine_bravais_settings` recommends, and re-indexes and re-integrates when
`dials.symmetry` disagrees (dials-xia2 §3). quicken integrates in P1 and lets
`quicken symmetry` decide from the intensities, as xia2 does with
`integrate_p1=True`.

- **Why:** symmetry judged from intensities rather than geometry alone, and no
  index → integrate → symmetry loop. This is usually the better choice.
- **Consequence:** `refine_bravais_settings` is not on the critical path and is not
  ported for M20. Scan-varying refinement runs unconstrained in P1.
- **Validation:** compare with xia2 run both ways (§5): the default, and
  `integrate_p1=True reintegrate_correct_lattice=False`, which is the like-for-like
  comparison. `integrate_p1=True` alone still re-integrates in the accepted lattice
  (dials-xia2 §3).

### 2.2 Indexing method

xia2's PHIL sets `dials.index.method=fft3d`, and every baseline ran fft3d alone
(dials-xia2 §2, Index step 1; [parity](quicken-xia2-parity.md)). Native rotation
indexing has FFT3D, so there is no fft1d to port (settled in packet 1). On an indexing
failure the driver stops with the error: no fallback to DIALS.

### 2.3 Resolution

xia2 estimates the limit with CC½ = 0.3 (tanh fit), then **re-runs `dials.scale` with
that `d_min`**. `quicken scale d_min=auto` instead estimates the crossing and flags the
rows beyond it as excluded, without refitting
([rotation scale plan §3](quicken-scale-rotation-plan.md)). The driver follows xia2:
scale, estimate, scale again with `d_min`. quicken's scaling is fast enough that the
second pass costs little; the report shows both limits if they differ. A user `d_min`
skips the estimate, as in xia2.

### 2.4 Refinement schedule

xia2's rule, not quicken's `scan_varying=Auto`: scan-varying only above 5° of rotation,
with the interval width set to range / 2 below 36°. This keeps the comparison with
xia2 direct. Whether `Auto` does as well is a later question.

### 2.5 Header verification

**Plan deviation, 2026-12-21.** Packet 6 moves ahead of packets 3–5 for the
one-sweep driver. The default `trust_beam_centre=False` applies
[M19 §2.2](quicken-beam-search-plan.md#22-check-by-indexing) to the normal
index stage. Reuse the full indexing for a verified header or an explicitly
unverified narrow sweep. Warn on the latter. Before reporting an unverified
header, try the M19 local Sauter–Poon fallback. A verified header skips it. After fallback, index afresh with
the chosen beam and detector because the candidate fit used a subset. Stop on
failure. Save the decision in `index/beam.json` even on verification failure,
and include it as `beam_centre` in the final report. Explicit trust skips
verification and search and sets that field to null.

### 2.6 Interface and outputs

Command-line keys follow xia2 where one exists: `image=`, `space_group=`,
`unit_cell=`, `d_min=`, `anomalous=`, `trust_beam_centre=`, `remove_blanks=`,
`nproc=`. Packet 1 fixes the list and the output layout. Proposed:

- `DataFiles/`: merged MTZ with free-R flags, scaled unmerged MTZ.
- `<stage>/` working directories with each stage's `.expt`, `.refl` and logs.
- `quicken-xia2.json`: every decision with its inputs (blank regions, beam-centre
  candidates and the choice, indexing result, Laue and space group with scores,
  resolution estimates, the second scale), table 1, per-stage wall time and peak RSS.
- A text summary on stdout, in the style of xia2's table 1.

## 3. Gaps to close

1. **Blank detection:** a pure function of `strong.refl` and the scan; port DIALS'
   rule exactly (parity is trivial).
2. **Sweep splitting** on blanks, with `min_images`.
3. **A common setting across sweeps.** Sweeps indexed independently in P1 have
   unrelated bases. xia2's default reindexes each sweep against the first with
   `dials.reindex` (reference reflections). Packet 4 first establishes how
   `quicken symmetry`'s joint analysis behaves on independently indexed sweeps (the
   multi-sweep fixtures so far came from consistent settings), then ports the reference
   reindexing or extends the joint analysis.
4. **Space group from absences after scaling.** xia2 runs `dials.symmetry` in
   absences-only mode on the scaled data. `quicken symmetry` tests screw axes only
   after choosing the Laue group itself (`systematic_absences.check`); it needs a mode
   that keeps the input Laue group and runs only the absence tests on scaled input.
5. **Unmerged MTZ export** of the scaled data. Neither `quicken scale` nor `merge`
   writes one (2026-12-20); xia2 always does. Write it from the scaled table, with
   DIALS' `dials.export` columns.
6. **The driver and its report.**
7. **M19**, the beam-centre search, for xia2's default `trust_beam_centre=False`.
8. **The final cell** (packet 3a). The single-sweep driver fits a static cell to
   observed scattering angles after scaling and passes it to merge as
   `best_unit_cell`. See the [comparison](quicken-xia2-parity.md#final-cell-packet-3a).
   Joint refinement across sweeps remains for packet 4.

## 4. What the driver does not do

- No DIALS or Python fallback for any stage: a stage that rejects its input stops the
  run with that stage's error.
- No lattice elimination, no `refine_bravais_settings`, no `check_indexing_symmetry`
  (§2.1).
- No gain estimation (xia2's default skips it too), no `fast_mode`, no radiation-damage
  analysis, no mmCIF in M20.

## 5. Validation

**Reference runs.** xia2 (`pipeline=dials`) on the HDRMX datasets the native stages
were validated on ([refine plan](quicken-refine-plan.md#hdrmx-validation-on-2026-12-20)),
excluding inputs quicken does not import (36GK: pre-NXmx Eiger), and on the dials.data
rotation sets. Three times per dataset: the default, `integrate_p1=True`, and `p1only` (both P1
options). Record the xia2,
DIALS and cctbx versions, the effective PHIL, `xia2.json`, wall time and peak RSS on a
fixed CPU set; bulk outputs outside Git.

**Comparison**, against the `p1only` run (`integrate_p1=True
reintegrate_correct_lattice=False`) first:

| Quantity | Bar |
|---|---|
| Blank regions | identical (same rule, same spots) |
| Beam centre | M19's own bar; with `trust_beam_centre=True`, the header |
| Space group | same Hall symbol |
| Cell | within 0.1% (lengths) and 0.1° |
| Resolution limit | within 0.05 Å |
| Table 1 (overall and outer shell): CC½, completeness, multiplicity, I/σ, Rpim | within the tolerances M17's parity record set for scaling |
| Wall time and peak RSS | reported per stage, against xia2 on the same CPUs |

Differences against the default xia2 run are reported, not gated: they measure what
§2.1 changes. Any dataset where the space group differs from xia2's default gets a
written explanation in the parity record.

**Speed target:** agreed in packet 1 from the baselines. The native stages are already
3.4–70× faster than DIALS individually (M16, refine plan), so end to end the target
should be at least 5× xia2 on the same cores.

## 6. Implementation order

| Packet | Work | Gate |
|---|---|---|
| 1 ✅ ([parity](quicken-xia2-parity.md); CLI, outputs and speed target proposed, awaiting agreement) | xia2 baselines (§5) and their decisions extracted from `xia2.json`; agree CLI, outputs and the speed target. | Baselines and a decision table per dataset in `docs/quicken-xia2-parity.md`. |
| 2 ✅ ([parity](quicken-xia2-parity.md#driver-one-sweep-packet-2): gate passed; 9.7–13.2× xia2) | Driver for one sweep with `trust_beam_centre=True`: import → find_spots → index → refine → integrate → symmetry → scale → merge, in process, with the report. | Same space group and resolution within 0.05 Å as xia2 `integrate_p1=True` on 8BXT, 9XYK and 9S04, with the resolution step done as in §2.3. |
| 3 | Resolution rescale, the absences step, unmerged MTZ, table 1. | §5's comparison on every single-sweep dataset. |
| 3a ✅ | Final symmetry-constrained cell from two-theta observations, used by merge. Standalone `quicken two_theta_refine` command and terminal report. | Matches DIALS on the three scaled datasets and integrated 8BXT; cell included in the merged MTZ. [Parity and timings](quicken-xia2-parity.md#final-cell-packet-3a). |
| 4 | Several sweeps: common setting (gap 3), batch offsets. | §5 on 1VQR and the other multi-sweep HDRMX sets. |
| 5 | Blank detection and the sweep split. | Blank regions identical to xia2's on every dataset; split runs on a sim sweep with a blank block. |
| 6 | Header verification in the index stage (§2.5), search on failure. | §5 with the default settings. |
| 7 | Performance: overlap stages where the data allow (find_spots during import; per-sweep stages across sweeps). | The speed target. |

Release gate: §5's bars on every dataset with default settings, and the speed target.

## 7. Open questions

- Whether to keep xia2's refinement schedule (§2.4) or switch to `scan_varying=Auto`
  once it has the centroid analysis.
- Whether a `fast_mode` (spot finding on wedges, summation only) is worth having for
  beamline feedback, given that `screen` covers rapid feedback.
- Joint indexing of several sweeps, once native indexing has it, would make gap 3
  unnecessary for sweeps of one crystal.

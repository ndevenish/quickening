# Standalone `quicken merge` implementation plan

Merge `quicken scale` (or `dials.scale`) output as `dials.merge` does: merged intensities,
merging statistics, the CC½ resolution estimate, French–Wilson amplitudes and an MTZ.
[The DIALS reduction notes](dials-reduction.md) describe what DIALS does (§3.6 and §6),
what it costs (§7) and the feasibility assessment (§8.3 item 8). This plan turns that into
work packets. It follows the [scale plan](quicken-scale-plan.md)'s conventions: one packet
per model, each with a fixture, a command and a completion check.

## Why now

On the full Helsinki job (72,856 crystals), quicken's scale takes 26 min where DIALS' took
88.7 h ([parity doc](quicken-scale-parity.md), "Packet 7"). The two merges xia2 runs after it
take 68 min in-process (42 + 26), and a standalone `dials.merge` of that output was still
loading after 50 min at ~45 GB. Merging is now the larger cost of the two steps quicken
replaces, and its MTZ and table 1 are what users read.

## Command and scope

```bash
quicken merge scaled.expt scaled.refl \
  output.mtz=merged.mtz output.json=merged.json
```

- **Inputs**: one or more scaled `.expt`/`.refl` pairs, read streaming, as `quicken scale`
  reads them. Also the minimal `group_*` tables xia2's `_merge` writes (`intensity`,
  `sigma`, `miller_index`, `flags`, `d`; [reduction §3.6](dials-reduction.md#36-merging-_merge)),
  so xia2 can call it per merge group.
- **Parameters**: `dials.merge`'s names. Settings that change the numbers: `d_min`,
  `d_max`, `best_unit_cell` (default: median cell), `partiality_threshold` (default 0.4;
  xia2 passes 0.25), `combine_partials` (xia2: False), `anomalous` (True),
  `merging.n_bins` (20), `merging.use_internal_variance` (False), `truncate` (True),
  `french_wilson.*`, `r_free_flags.*`, `output.additional_stats` (xia2: True). One
  wavelength only; fail clearly on several, and on `exclude_images`,
  `assess_space_group=True`, `r_free_flags.reference` and `french_wilson.implementation=cctbx`.
- **Outputs**: the MTZ (same columns, types and order as DIALS,
  [reduction §6](dials-reduction.md#6-merging-merge--merge_scaled_array_to_mtz_with_report_collection)
  step 7), `merged.json` with the `merging_stats`, `merging_stats_anom` and cut statistics
  in `dials.merge.json`'s layout, and the table-1 log text xia2 parses ("High resolution
  limit", "Suggested"). No HTML report.
- **Out of scope**: multi-wavelength MTZ datasets, the space-group assessment, the HTML
  report, and the xia2 back end (a follow-on, [reduction §8.4](dials-reduction.md#84-order-and-benefit) step 3).

## Parity bar

The inputs to merging are fixed (a scaled `.refl`), and nothing in DIALS' merge is fitted
by an optimiser, so most of it can match to rounding:

| Output | Target |
|---|---|
| Filtered observations (after `filter_reflection_table`) | identical row set |
| IMEAN, SIGIMEAN, N, I(±), SIGI(±), N(±) | identical HKL sets; values rtol 1e-12 |
| Merging statistics, every bin and overall (completeness, multiplicity, ⟨I/σ⟩, Rmerge/Rmeas/Rpim, CC½, CCano, σ-τ CC½, Rsplit) | rtol 1e-10 |
| IHALF1/2, NHALF1/2 and the random-half CC½ | as above. The split is **deterministic**: cctbx `split_unmerged` draws from a default-seeded scitbx Mersenne twister, restarted per call. Matching it needs that generator and DIALS' observation order within each group (packet 1 records it) |
| CC½ resolution fit ("Suggested") | rtol 1e-8 |
| F, SIGF, F(±), SIGF(±), DANO, SIGDANO | rtol 1e-10 |
| FreeR_flag | not compared: Python `random`, unseeded. quicken uses a seeded generator with the same fraction and binning, documented as a difference |
| Wilson B | decided in packet 7 |

Comparisons use DIALS' own `scaled.{expt,refl}` as input, so the crystal-vector ULPs that
make quicken-scaled Helsinki differ in the French–Wilson columns (parity doc, packet 6)
don't apply. `tools/parity/compare_scale_merge.py` already compares two `dials.merge`
outputs. Merge parity reuses it with the tighter tolerances above, and with no
informational columns.

## Design

[Reduction §8.3](dials-reduction.md#83-components) item 8, "A port would work differently":

- Sort the filtered observations once into ASU groups (reuse `scaling::groups` and the
  `quicken-index` space groups), keeping each group's observations in DIALS' order.
- Accumulate per-group sums once: the inverse-variance means, normal and anomalous, the
  sums each statistic needs, and the two half-datasets. Derive every binned statistic
  from those sums, including the cut statistics at the suggested limit. DIALS rebuilds
  the merging statistics several times through cctbx; quicken computes them once.
- Keep only the merge columns per observation (~40 B: ASU index, intensity, σ, d, flags)
  and stream the input, as `quicken scale` does. The full Helsinki merge should then fit
  in a few GB.
- No parallelism until parity holds, as for scale. Per-group and per-bin work is
  independent, so it can be added later without changing results.

## Work packets

| Packet | Deliverable | Completion check |
|---|---|---|
| **1. Capture DIALS baselines** | Extend `tools/parity/scale_pal.py` (or a sibling `merge_pal.py`) to run `dials.merge` with recorded parameters on each fixture's DIALS `run-1/scaled.{expt,refl}` and dump checkpoints: the filtered rows (keys), the scaled miller array in the order cctbx sorts it, the merged normal and anomalous arrays with redundancies, every merging-statistics bin, the half datasets, the CC½ fit, and the French–Wilson outputs. Capture both entry points, the `dials.merge` command and xia2's in-process `merge_scaled_array_to_mtz_with_report_collection` on `group_*` tables. Record the cctbx version. | Run twice: everything except the R-free flags is identical, which confirms the half split is deterministic. Fixtures: the five scaling fixtures (ccp, helsinki, the two error-fit fixtures, ccp-partials), plus one with a centric space group and one small enough (<200 unique reflections) to take the flat-prior French–Wilson fallback. |
| **2. Input and merged intensities** | `quicken merge` reads the inputs (both shapes), takes the median cell, recomputes d, applies `filter_reflection_table(intensity_choice=scale)` (scaled, not bad, not outliers, inverse scale > 0, partiality ≥ threshold, d limits), and merges equivalents, normal and anomalous: weighted mean, σ = (Σw)^-½, redundancy. | Row keys identical to packet 1's filtered rows. Merged arrays and redundancies within rtol 1e-12 on every fixture. |
| **3. MTZ writer** | A minimal MTZ writer (header records, column types, one crystal/dataset at the mean wavelength, symmetry operators, cell; missing values as MTZ NaN), in its own module with no merge logic. Independent of packet 2, so it can run alongside. | Round trip through gemmi and iotbx: header, cell, space group, column labels and types match DIALS' `merged.mtz`. Write DIALS' own columns back out and compare value by value. |
| **4. Merging statistics** | iotbx `dataset_statistics` as `ExtendedDatasetStatistics` uses it: equal-volume binning (20 bins), complete set per bin (index generation within the d limits, absences, ASU, centrics), every statistic in `merging_stats` and `merging_stats_anom`, the random-half split (port of scitbx's Mersenne twister and `split_unmerged`), σ-τ CC½ and the `additional_stats` set. IHALF1/2 into the MTZ. | Every bin and the overall row of both stats blocks within rtol 1e-10. IHALF/NHALF columns as merged intensities. Document each definition (singletons in Rmerge, which σ, CC½ significance) next to the code. |
| **5. Resolution estimate** | `resolution_cc_half(limit=0.3)` (DIALS `util/resolution_analysis.py`) and the cut statistics recomputed at the suggested limit when it is > 0.005 Å inside the data, derived from the existing per-group sums, not a second merge. | Suggested d_min within rtol 1e-8, cut statistics as in packet 4, and a fixture where the fit fails (DIALS logs and omits the column). |
| **6. French–Wilson and DANO** | DIALS' `french_wilson` (`algorithms/merging/french_wilson.py`): binning, expected intensities, acentric and centric posterior moments, the < 200-reflection flat-prior fallback, and the anomalous path (F± → F by merging, DANO/SIGDANO). | F, SIGF, F±, SIGF±, DANO, SIGDANO within rtol 1e-10, the rejected-reflection count identical, on every fixture including the centric and fallback ones. |
| **7. Reports and remaining columns** | `merged.json`, the table-1 text in DIALS' layout, R-free flags (seeded; `fraction`, `max_free`, `n_shells`, lattice symmetry, relative to the complete set), and a decision on Wilson B: port mmtbx `wilson_scaling` (n_residues 200) or report a documented, simpler estimate. | `compare_scale_merge.py` passes on DIALS-scaled input for every fixture, with only FreeR_flag (and Wilson B, if not ported) informational. xia2's regular expressions find both limits in the log. The free fraction and shell distribution match DIALS' to statistical tolerance. |
| **8. Full PAL acceptance** | Merge the full Helsinki `scaled.refl` (DIALS' and quicken's) and the full CcP output. Report wall time, peak RSS and stage times, against both DIALS' standalone `dials.merge` and xia2's in-process merges. | Same parity checks at full size (identical row sets and HKL sets, statistics within tolerance). Wall time and RSS recorded in the parity doc. |

Packets 2 and 3 can run in parallel. Packet 4 needs 2. Packets 5 and 6 need 4 (5 reuses
its sums, 6 its binning). Packet 7 needs all of them.

## Risks

- **Order within groups.** The half split consumes random numbers in observation order
  within each group, so CC½, IHALF and Rsplit match only if quicken's order is cctbx's.
  Packet 1 records the order and packet 4 checks it before anything else.
- **iotbx definitions.** The statistics have many small conventions (bins at the edges,
  centric handling in CCano, which σ ⟨I/σ⟩ uses). Port each from the source, not from
  descriptions, and pin each with a fixture value.
- **Wilson B.** An mmtbx ML fit with a composition model. It is reported only, so a
  documented difference is acceptable if porting proves large.

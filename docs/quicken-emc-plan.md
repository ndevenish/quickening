# `quicken emc` implementation plan

Reconstruct a serial dataset's 3D intensities with EMC, using the frames too weak to
index. [emc.md](emc.md) summarises the algorithm ([L&E]) and its crystallographic use
([Lan]); this plan turns that into work packets. Like the
[scale](quicken-scale-plan.md) and [merge](quicken-merge-plan.md) plans, each packet has a
fixture, a command and a completion check.

Unlike the other quicken targets, this one is planned for **one GH200** (72 Grace cores,
480 GB LPDDR5X, H100-class GPU with 96 GB HBM3, NVLink-C2C between them). Two NVLinked
GH200s are available if the method clearly needs them. Anything larger must be split
across many smaller GPU nodes. [Machine](#machine-one-gh200-two-or-many) says what the
design needs, based on [Budgets](#budgets).

## Why

quicken's serial pipeline keeps only hits: frames with ≥ 30 strong spots, which can be
indexed (CLAUDE.md). On the primary serial set, albion, `dials.ssx_index` indexes 268 of
1600 frames ([validation §2](validation.md#2-parity-harness)), and the rest are dropped.
Many of the dropped frames hold diffraction from small or weak crystals. EMC uses those
photons without orienting any single frame, so the data can include crystals smaller than
indexing allows, or, at fixed crystal size, fewer frames and lower dose. [Lan] showed
2.27 Å from frames that mostly had < 20 peaks.

## Command and scope

```bash
quicken emc imported.expt frames=selected.txt \
  unit_cell=79.1,79.1,37.9,90,90,90 space_group=P43212 d_min=2.0 \
  seed.mtz=hits_merged.mtz prior.expt=indexed.expt \
  output.mtz=emc.mtz output.expt=emc_oriented.expt output.state=emc.h5
```

- **Inputs**: an imported still sequence (`.expt`, or a `.nxs` imported internally as
  `fs` does), and optionally a frame list from `quicken screen` (`--selected`). Rotation
  data are refused, since their orientations are known.
- **Prior knowledge**: a unit cell and space group are required. They come from
  `quicken index`/`dials.ssx_index` on the hits, or from the user. Optional extras:
  - a seed MTZ (merged hits) to start the model;
  - the indexed frames' orientations as priors (`prior.expt`).
- **Outputs**:
  - an MTZ of intensities integrated from the 3D map, written with the merge plan's
    writer (packet 3);
  - per-frame MAP orientations as a `.expt`, for frames whose posterior is sharp
    enough to integrate conventionally (`quicken integrate`, then scale and merge as
    usual);
  - a state file (model grid, sparse posteriors, schedule position) to resume or
    refine;
  - a diagnostics JSON (ΔW, I(K,Ω|W) and log-likelihood per iteration, half-map CC½
    per shell).
- **Out of scope for now**: phasing and the difference map (crystallography phases
  downstream), single-particle data, multiple crystal forms in one run, and per-frame
  unit-cell variation (a risk; see Risks).

## Correctness bar

EMC has no DIALS counterpart, so it is one of quicken's own algorithms, judged by
usefulness metrics ([validation §3](validation.md#3-usefulness-metrics)). There are three
references, in order of strength:

1. **Synthetic truth.** A generator that knows every frame's orientation and the true
   intensity: orientation recovery rate (misorientation below δθ modulo the Laue group),
   map CC against truth, and integrated-intensity R and CC against the input.
2. **Thinned real data.** Take albion frames that DIALS indexed (their orientations are
   the truth) and binomially thin each pixel's counts to N photons per frame. Then
   measure orientation recovery against DIALS' crystal models as N drops. This tests the
   real detector, background, partiality and cell spread, with truth to compare against.
3. **Real sub-threshold frames.** Merge hits only, then hits plus EMC. Compare
   completeness, multiplicity, CC½ per shell, and CC of the shared reflections. Also test
   the EMC-oriented frames: integrate and merge them with the normal pipeline, and check
   that their intensities agree with the hits'.

Optionally, cross-check the algorithm against **Dragonfly** (Ayyer et al. 2016): one
iteration from the same model on the same sparse frames should give the same P_jk and
updated model, within floating-point tolerance. Dragonfly is a separate program with its
own licence: run it as an external tool, never copy its code.

Kernels: every GPU and CPU SIMD kernel has the packet 3 scalar CPU implementation as its
reference, but EMC is exempt from CLAUDE.md's bit-identical rule (decided 2026-12-07).
There is no external algorithm to reproduce, so the bit-identical rule would only pin
quicken's GPU code to quicken's CPU code. Kernels instead agree with the reference within
the tolerances in Design §Numerics.

## Design

### Inputs: sparse frames and the detector table

- Read frames through the existing ingest pipeline ([ingest](ingest.md)). For each frame,
  keep non-zero pixels inside the mask and the resolution limits as (pixel index, count):
  a `u32` list for single photons and a (`u32`, `u16`) list for multiple counts (the
  layout of [L&E] §VIII A and Dragonfly). Eiger data are already photon counts. A
  thresholded, gain-quantised path as in [Lan] can be added for integrating detectors
  later.
- **Detector table**: one entry per usable pixel. q_i = s1_i − s0 at the pixel centre
  from the `dx2rs` detector and beam models (multi-panel works unchanged), in the
  crystal-frame grid units of the model. Each entry also carries a correction c_i
  (solid angle × polarisation × efficiency), so the expected count is c_i·W(R_j q_i).
  [L&E] had no corrections: its detector was idealised.
- Photons per frame are recorded by resolution shell, so a stage that uses data to 3 Å
  only reads its own prefix: photons are sorted by |q|.

### Rotation sampling

- 600-cell quaternion sampling with Voronoi weights exactly as [L&E] Appendix C
  (emc.md §2.4).
- **Symmetry.** The model frame is the crystal's reciprocal-lattice frame, set by the
  seed. Symmetrise the model under the Laue group in C. Then orientations related by the
  group's rotations are equivalent, so sample only one fundamental zone of SO(3), with
  boundary weights corrected. This divides M_rot by |G| (8 for 422, 24 for cubic). [Lan]
  imposed no symmetry, as validation; for quicken it is on by default, with
  `symmetry=none` to reproduce [Lan].
- **Indexing ambiguity** (merohedral lattices with lower Laue symmetry, e.g. P3). The
  fundamental zone of the *Laue group*, not the lattice, contains the alternative
  settings as distinct orientations. The model breaks the tie, so EMC resolves the
  ambiguity as part of orientation; no separate reindexing step is needed.
- **Neighbour maps** for the local scheme: each fine sample's coarse Voronoi parent
  (the C matrix of [Lan]). Orientation blocks are ordered along a space-filling curve on
  S³ so that consecutive orientations in a GPU block are close, which keeps model reads in
  cache.

### Model

- A dense f32 grid in the crystal frame. Voxel ≈ 1/(4·a_max), half-width q_max/voxel
  (emc.md §3.4): 317³ for HEWL at 2 Å, 801³ for a 200 Å cell. Friedel and Laue symmetry
  are imposed in C.
- **Seed** ([Lan] §2.4.2): Gaussian peaks of random height at every predicted hkl. With
  a seed MTZ, use its intensities as the heights instead, plus a radial background from
  the frames' azimuthal average.
- **Lattice-sparse model** (later, packet 10): store only patches around each hkl plus a
  smooth radial background. This cuts memory for large cells. It also lets the
  orientation-dependent total S_j be computed from the reflections near the Ewald sphere
  instead of every pixel (see Risks, "full-detector passes").

### The iteration

What packet 3 implements, with its departures from the papers marked:

1. **Score.** For each frame k and each orientation j it searches:
   L_jk = log w_j + Σ_{i∈photons(k)} K_ik log(c_i W(R_j q_i)) − φ_k S_j,
   where S_j = Σ_i c_i W(R_j q_i) runs over all usable pixels. S_j is frame-independent:
   one full-detector pass per orientation per iteration.
2. **Scale.** A per-frame scale φ_k models crystal volume and flux; [L&E] has none.
   The default profiles it out per (j, k): φ = N_k / S_j, so the last term becomes
   −N_k log S_j at no extra cost. The alternative is Dragonfly's alternating per-frame
   scale. Both are compared in packet 3.
3. **Posterior.** Per frame, keep a running maximum and normalise with log-sum-exp.
   Keep only entries with L_jk − max_j L ≥ log ε_p ([Lan] Appendix A, eq. 9). The
   result is a sparse P with N_p entries per frame.
4. **Update (M and C fused).** The grid's ML update with linear interpolation:
   W′(p) = Σ_jk P_jk Σ_i f(p − R_j q_i) K_ik / Σ_j B̃_j D_j(p), with
   B̃_j = Σ_k P_jk φ_jk and D_j(p) = Σ_i c_i f(p − R_j q_i). [L&E]'s C-step instead weights
   every tomogram equally (eq. 14). That is undefined when a pruned posterior leaves
   B_j = 0, so quicken uses the data-weighted form. Packet 3 checks it against eq. 14 on
   dense posteriors, and checks what Dragonfly uses. The numerator is a sparse splat
   (N_p orientations × N photons per frame). The denominator is a full-detector splat per
   orientation with B̃_j > 0.
5. **Symmetrise** (Friedel, Laue) and compute the diagnostics: ΔW, I(K,Ω|W),
   log-likelihood, and the posterior entropy per frame.

### Schedule

[Lan]'s workflow, extended:

1. A low-resolution global stage (d ≥ 4–5 Å, small n), started from the seed.
2. Raise n and d_min while I(K,Ω|W) keeps rising, as in [L&E]'s ramp.
3. One full-resolution M-step with the converged posteriors ([Lan] §3.2).
4. **Local refinement**: [Lan]'s (n_c, n_f) scheme, generalised to several levels (a
   coarse-to-fine tree as in cryo-EM's adaptive and branch-and-bound searches).
   Periodically do a global coarse rescan so frames can escape wrong orientations.

Each stage stops on ΔW below a threshold and an I(K,Ω|W) plateau. The schedule is data
in the state file, so a run can resume or extend it.

### GPU kernels

CUDA C++ compiled by `nvcc` in `build.rs` and loaded with `cudarc`, which is already the
planned GPU route (PLAN §3). Shared device plumbing goes in `quicken-accel`; the EMC
kernels go in a new `quicken-emc` crate with a `cuda` feature. The CPU path (`rayon`)
is the scalar reference and runs small problems, including on the Mac.

- **Score kernel** (the hot loop). Do not materialise tomograms W_ij: on a 16M Eiger,
  one orientation block of them is GBs. Instead each thread block owns a tile of frames
  with their photons in shared memory and loops over an orientation block. For each
  photon it rotates q_i (9 FMA), reads the model with trilinear interpolation (8
  gathers; neighbouring orientations hit neighbouring voxels, so they come from L1/L2),
  and accumulates. Each thread keeps the online maximum and the pruned list for its
  frames.
  For small detectors (MM-PAD-sized), the alternative of materialising log W blocks
  and doing a sparse-dense product may win. Packet 5 benchmarks both.
  Hardware texture filtering is fast, but its 8-bit weights are not reproducible on
  the CPU; it is evaluated as an option only.
- **Full-detector kernels**: S_j (gather) and the denominator splat (scatter). These
  are M_rot × M_pix work and dominate the local stage on large detectors.
- **Update splat**: the sparse numerator, with atomics.
- **Storage**: photons and the sparse P live in the Grace LPDDR5X when they exceed HBM.
  Each frame tile is streamed once per orientation sweep over NVLink-C2C. The model
  grids live in HBM.

### Numerics

Fast GPU arithmetic is allowed: hardware `__logf`/`__expf`, FMA contraction, f32 atomics in
any order, and (if packet 5 shows it pays) f16/bf16 model reads. Results may then differ
between runs and between rank counts. Each (j, k) score is a sum of up to ~10⁴ terms, so
it accumulates in f64, or in f32 with compensation; a few ulp in log W do not matter.

EM iterations amplify small differences: near-tied orientations can switch, and two runs
can follow different but equally good paths. So implementations are compared in two
ways:

- **One iteration from the same model and frames** (packet 5 and 8 tests), against the
  scalar reference:
  - scores |ΔL_jk| ≤ 10⁻³ nats;
  - posteriors max |ΔP_jk| ≤ 10⁻⁴;
  - the same pruned sets, except entries within 10⁻³ nats of the ε_p cut;
  - updated model voxels within relative 10⁻⁵ of max W.

  These are starting values, to be tightened or loosened with packet 5's measurements,
  and recorded in the parity doc.
- **Whole runs**, by the usefulness metrics (Correctness bar): differences must sit
  within the spread of reseeded runs of the reference.

### Distribution

Split by **frames**, as in [Lan] Appendix A:

- Each rank holds its frames' photons, a model replica and its posterior entries.
- S_j is split by orientation across ranks and all-gathered (M_rot floats).
- The W′ numerator and denominator are all-reduced (NCCL through `cudarc`) once per
  iteration.

Communication per iteration is two model volumes plus S_j: ≤ ~1 GB for HEWL, a few GB
for a 200 Å cell. That is small next to the compute, so the same code serves one GH200,
two NVLinked GH200s, or many PCIe GPU nodes over InfiniBand.

## Budgets

Estimates to be replaced by packet 0's census and packet 5's measured kernel rate.
"p·o" is one photon scored against one orientation. The assumed rate is **10¹² p·o/s per
GH200**, to be measured. The Diamond row assumes N = 10⁴ photons per frame (3000 within
3 Å), mostly background: the largest unknown.

| Case | Global stage (per iteration) | Local (60, 150) (per iteration) | Full-detector S_j at n_f (per iteration) | Memory |
|---|---|---|---|---|
| [Lan] reproduction: 2.7·10⁵ frames, N = 3000, M_pix ≈ 10⁵, no symmetry, n = 40 | 2.6·10¹⁵ p·o ≈ 45 min (less with the 3 Å cut) | 1.3·10¹² p·o ≈ 1 s | 1.7·10¹³ ≈ 20 s | < 10 GB |
| Diamond SSX, HEWL-like, 422, 16M Eiger (M_pix ≈ 10⁷ to 2 Å), 10⁶ frames | n = 40: 1.2·10¹⁵ ≈ 20 min; at n = 10: 1.9·10¹³ ≈ 20 s | 1.6·10¹³ ≈ 16 s | 2.1·10¹⁴ ≈ 3–4 min, the dominant term | photons ~45 GB (LPDDR), P ~12 GB, model < 1 GB |
| 200 Å cell, 2 Å, order 4, 10⁶ frames | global only at low n | ≈ HEWL's if n_c and n_f scale together (cost ∝ N_p·M_fine/M_coarse) | 6.9·10¹⁵ ≈ 2 h: needs packet 10 | model 2 GB/volume |

For the Diamond HEWL case, a schedule of ~10 global iterations at n ≤ 20, two or three
global rescans at n = 40 and 10–20 local iterations takes 1–2 h on one GH200. Of that,
~1 h is the full-detector term, so cutting it (Risks) brings the run under an hour.

## Machine: one GH200, two or many

- **Start on one GH200** (this machine). It holds everything: photons spill to the
  480 GB LPDDR5X at C2C bandwidth, and the model and posteriors fit in HBM. No case above
  needs more memory, except very large cells with a dense model, which packet 10 handles.
  The GPU here is shared: 89 of 96 GB HBM were in use on 2026-12-07, so packet 0
  confirms what is free.
- **A second GH200 helps only with wall time.** Frame sharding gives close to 2×, and
  NVLink is not needed (one model-sized all-reduce per iteration). The goal is "as fast
  as possible, and scales when needed" (decided 2026-12-07), so multi-rank (packet 8) is
  a later milestone after single-GPU optimisation. From packet 3 on, frames, posteriors
  and the update are kept per shard, even with one shard, so adding ranks is additive
  and needs no restructuring.
- **Many smaller nodes** run the same frame-sharded code. Per-node memory is a model
  replica (≤ 2 GB per volume up to 200 Å cells with the dense grid) plus a share of
  photons. Beyond that, the lattice-sparse model is required. Communication is the same
  per-iteration all-reduce, which InfiniBand handles easily.

## Work packets

| Packet | Deliverable | Completion check |
|---|---|---|
| **0. Feasibility census** | CPU only, existing readers. For albion (and the second dataset once chosen, Decision 4), per frame: masked photon counts by resolution shell, for hits, non-hits with any signal, and blanks (by `screen` class); the cell; free HBM on this machine. Plug these into the Budgets model. Move albion and the DIALS references to this machine. | Table recorded in a new `docs/quicken-emc-parity.md`: N, M_pix, M_data, n_c, n_f, M_rot and the p·o per stage for each dataset. Go/no-go for one GH200 stated. |
| **1. Sparse frames and detector table** | `quicken-emc` crate. Frame extraction into a sparse store (HDF5, own layout; optional Dragonfly-format writer for the cross-check). Detector table with q_i, c_i, mask and per-shell ordering. | q_i equal DIALS' s1 − s0 at pixel centres within 1e-12 (dxtbx `get_lab_coord`). Photon totals per frame equal the image sums over the mask. Round trip of the store. |
| **2. Rotation sampling** | 600-cell sampler with weights; fundamental zone per Laue group; coarse→fine parent map; space-filling ordering. | Count = 10(5n³+n) over SO(3); Σw = 1; measured covering radius ≈ 0.944/n from 10⁶ random rotations; the zone samples, expanded by G, reproduce the full set; every fine sample has one parent. |
| **3. Scalar reference EMC + synthetic generator** | CPU (rayon over frames), f32 with the shared software log/exp: score, scale (profiled and alternating), sparse posterior, fused update, symmetrisation, diagnostics, state file. Generator: truth intensities (synthetic or a merged MTZ) as Gaussian peaks on the lattice, plus radial background, any `.expt` detector, random orientations, per-frame scale, Poisson. | Fixed point ([L&E] App. B): one iteration from the truth with abundant data leaves the model unchanged within sampling error. From a random seed, a small synthetic crystal (small cell, 4 Å) converges: ≥ 95 % of frames within δθ of the truth, map CC ≥ 0.95. Data-weighted vs eq. 14 C-step compared on dense posteriors. Optional: one iteration matches Dragonfly. |
| **4. Schedule and local updates** | Resolution and n ramp, [Lan]'s local scheme and its multi-level extension, global rescans, stopping rules. | On synthetic data where the full search is affordable, local updates reach the same log-likelihood (≤ 1 % gap) and map CC. Measured speed-up compared with eq. 10. |
| **5. GPU kernels** | Score (on-the-fly and materialised variants), S_j, splats, posterior pruning; LPDDR streaming of photon tiles. Microbenchmarks in `quicken bench`. | Within the one-iteration tolerances (Design §Numerics) of packet 3 on its fixtures. Measured p·o/s and full-detector interpolations/s on this GH200, recorded, and the Budgets table updated. |
| **6. Seeding, cell and priors** | Seed from cell (random heights) or MTZ; prior orientations for indexed frames (a von Mises–Fisher prior around DIALS' orientation, or fixed). | Thinned albion (correctness bar 2): orientation recovery against DIALS vs N per frame, with and without priors, recorded. |
| **7. Outputs** | Integration of the map at hkl (ellipsoidal window, background shell, partials rejected) → MTZ; half-map CC½ (frames split in two, M-step with fixed posteriors); MAP orientations to `.expt` for frames above a posterior-sharpness cut; diagnostics JSON. | Synthetic: integrated intensities vs truth (R, CC) recorded. Oriented frames integrate with `quicken integrate`, and their merged intensities agree with the map's. |
| **8. Multi-rank** (later milestone) | Frame sharding, S_j split, all-reduce via NCCL; one process per GPU. | One iteration within the §Numerics tolerances for 1, 2 and 4 ranks (several ranks on one GPU, then 2 GH200), whole runs within the reseeded spread. Scaling efficiency measured. |
| **9. Real-data acceptance** | Full runs on albion and the larger collection: hits only vs hits + EMC. | The correctness bar 3 metrics recorded in the parity doc, with wall time, peak memory and the stage breakdown (no fixed budget: the profile says what to optimise next). |
| **10. Model extensions** (follow-on, by need) | Explicit background term c_i(φ_k W + b_k B_i), with B_i from `screen`'s blank frames; a "no crystal" class in the posterior to soft-reject blanks; the lattice-sparse model with S_j from the reflections; multi-lattice rejection (normalised surprise). | Each one judged on packet 9's metrics against the previous model. |

Packets 1 and 2 can run in parallel; 3 needs both; 4 and 5 need 3; 6 and 7 need 4; 8
needs 5; 9 needs 6–8. Packet 0 comes first and can change the plan's sizes.

## Risks

- **Photons per frame.** [Lan] had 3000 per frame, with 90 % background. Diamond frames
  on a 16M Eiger probably carry more background photons, and cost is linear in N.
  Packet 0 measures it. Mitigations, in order:
  - resolution and shell cuts for the global stages;
  - excluding the water-ring band from the global search;
  - an explicit background model (packet 10), which keeps background photons out of the
    model but not out of the scoring cost.
- **Full-detector passes.** S_j and the denominator cost M_rot × M_pix per iteration.
  On a 16M detector they, not the data term, dominate the local stage (Budgets).
  Options:
  - binned pixels for these two terms only (exact if peaks span several bins);
  - reusing S_j between late iterations, when W hardly changes;
  - the lattice-sparse model, where S_j is a sum over reflections near the Ewald sphere.
  Packet 5 measures these, packet 10 implements the best.
- **Non-isomorphism and partiality.** Per-frame cell variation smears high-resolution
  peaks in one model. Ewald-sphere point sampling of a voxel model approximates
  partiality. Watch it in packet 9's high-resolution CC½. A per-frame cell is out of
  scope.
- **Blank and multi-crystal frames.** Blanks dilute nothing if they get diffuse
  posteriors, but they cost time: pre-select with `screen`. Multiple lattices give
  wrong, confident posteriors (packet 10).
- **Local minima.** A wrong seed cell or hand gives a self-consistent wrong model.
  The global rescans, two independent seeds' half-maps, and agreement with the indexed
  hits' orientations (prior-free run) detect it.
- **Run-to-run variation.** With unordered f32 atomics, repeated runs differ. If that
  makes debugging hard, a deterministic mode (fixed-order sums, i64 fixed-point splats)
  can be added as an option, not the default.

## Decisions

1. **Kernel numerics** (2026-12-07): EMC kernels are compared with the scalar reference
   within tolerances (Design §Numerics), not bit for bit.
2. **Outputs** (2026-12-07): both the integrated map (MTZ) and the oriented frames
   (`.expt`) for the normal integrate/scale/merge pipeline.
3. **Speed** (2026-12-07): no fixed wall-time budget: as fast as possible, scaling to
   more GPUs when needed. Multi-rank (packet 8) is a later milestone.
4. **The second dataset** (open, to choose later): a larger, sparse (low-dose or
   small-crystal) Diamond SSX collection with a known structure, beyond albion's 1600
   frames. Until then, packets 0 and 9 use albion only.

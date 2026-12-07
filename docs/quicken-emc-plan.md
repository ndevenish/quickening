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

There is no cross-check against **Dragonfly** (Ayyer et al. 2016): it would need the
frames in Dragonfly's input format, and that writer was dropped (2026-12-07). The
synthetic truth above is the reference instead.

Kernels: every GPU and CPU SIMD kernel has the packet 3 scalar CPU implementation as its
reference, but EMC is exempt from CLAUDE.md's bit-identical rule (decided 2026-12-07).
There is no external algorithm to reproduce, so the bit-identical rule would only pin
quicken's GPU code to quicken's CPU code. Kernels instead agree with the reference within
the tolerances in Design §Numerics.

## Design

### Inputs: sparse frames and the detector table

- Read frames through the existing ingest pipeline ([ingest](ingest.md)). For each frame,
  keep non-zero pixels inside the mask and the resolution limits as (pixel index, count):
  a `u32` list for single photons and a (`u32`, `u32`) list for multiple counts (the
  layout of [L&E] §VIII A and Dragonfly; the store is
  [formats §8](formats.md#8-emc-frame-store-quicken-emc)). Eiger data are already photon counts. A
  thresholded, gain-quantised path as in [Lan] can be added for integrating detectors
  later.
- **Detector table**: one entry per usable pixel. q_i = s1_i − s0 at the pixel centre
  from the `dx2rs` detector and beam models, in the crystal-frame grid units of the
  model. Multi-panel detectors give a table of the same form; packet 1 builds it for
  single-panel detectors only, which all the datasets in hand are. Each entry also carries a correction c_i
  (solid angle × polarisation × efficiency), which multiplies both the crystal and
  the background terms of the expected count (Model).
  [L&E] had no corrections: its detector was idealised.
- Photons per frame are recorded by resolution shell, so a stage that uses data to 3 Å
  only reads its own prefix: photons are sorted by |q|.
- **Per-frame background** (Decision 5; [Lan18] §2.1, emc.md §5.2). b_ik = c_i b_k(|q_i|):
  each frame's radial profile, from annular means of the corrected counts. It is
  iterated with outlier pixels excluded, an outlier being a count ≥ the Poisson quantile
  K_ε of the current b (ε = 10⁻⁵), until b_k converges. It is stored per frame as a short
  profile (one value per |q| bin), not per pixel, and computed in the same pass as the
  sparse store. No blank frames are needed.
- **Candidate peaks**: the same pass groups each frame's outlier pixels into clusters
  (8-connected). Clusters of 2–200 pixels are candidate peaks (their centroids are
  kept); larger ones are masked for that frame. [Lan18] used 2–10 on 172 µm pixels;
  on albion's 75 µm Eiger that masks 96 % of DIALS' indexed spots, and 200 keeps
  95.7 % of them as peaks ([parity, packet 1](quicken-emc-parity.md#packet-1-sparse-frames-and-detector-table-2026-12-07)). Candidate peaks feed the candidate orientations
  (Rotation sampling).

### Rotation sampling

- 600-cell quaternion sampling with Voronoi weights exactly as [L&E] Appendix C
  (emc.md §2.4).
- **Symmetry.** The model frame is the crystal's reciprocal-lattice frame, set by the
  seed. Symmetrise the model under the Laue group in C. Then orientations related by the
  group's rotations are equivalent, so sample only one fundamental zone of SO(3), with
  boundary weights corrected. This divides M_rot by |G| (8 for 422, 24 for cubic). [Lan]
  imposed no symmetry, as validation; for quicken it is on by default, with
  `symmetry=none` to reproduce [Lan]. The zone is the Dirichlet cell around the
  identity. The 600-cell is symmetric under the icosahedral group, so for Laue groups
  inside it up to a rotation (1, 2, 222, 3, 32, 23) the samples are rotated to make G
  an exact symmetry: the zone holds one sample per G-orbit and expands to the full
  set. Groups with 4- or 6-fold axes can't be made exact. Their zone covers SO(3) to
  1.2–1.3 δθ at its boundaries, with 3·10⁻⁴ of rotations beyond δθ at n = 40. The
  samples next to the boundary (a layer one sample thick, 22–33 % of the zone at
  n = 8, falling as 1/n) carry weights off by ~15 % rms against their Monte Carlo
  Voronoi volumes, against ~1.5 % for exact zones
  ([parity, packet 2](quicken-emc-parity.md#packet-2-rotation-sampling-2026-12-07)).
- **Indexing ambiguity** (merohedral lattices with lower Laue symmetry, e.g. P3). The
  fundamental zone of the *Laue group*, not the lattice, contains the alternative
  settings as distinct orientations. The model breaks the tie, so EMC resolves the
  ambiguity as part of orientation; no separate reindexing step is needed.
- **Neighbour maps** for the local scheme: each fine sample's coarse Voronoi parent
  (the C matrix of [Lan]). Orientation blocks are ordered along a space-filling curve on
  S³ so that consecutive orientations in a GPU block are close, which keeps model reads in
  cache.
- **Candidate orientations per frame** (Decision 7; [Lan18], emc.md §5.2). Match the
  frame's candidate peaks within ~4 Å against the lattice at every sample of a moderate
  order (n = 70 in [Lan18]). Record each orientation where ≥ 3 peaks fall within r_p of
  predicted reflections. The global stage then searches only these for that frame:
  hundreds to thousands instead of M_rot. The matching costs ~(peaks) × M_rot per frame,
  about 10⁴× less than scoring every photon. Unlike [Lan18], frames with no candidates
  are **kept** and get the full search (Schedule), since frames with fewer than 3
  detectable peaks are the sparsest, which EMC exists for. Wrong or missing candidates
  are caught by the global rescans. On albion (n = 70, ≥ 3 matches within
  r_p = 0.002 Å⁻¹) every indexed frame's DIALS orientation is within δθ of one of its
  ~400 candidates, all other hits and 58 % of weak frames get candidates, and 2 % of
  blank frames do. Frames with many peaks (lysozyme: median 71 within 4 Å, most not
  from the indexed lattice) get 10⁴–10⁵ chance candidates at a fixed 3 matches, so
  the count is set per frame from the chance-match rate: the smallest m ≥ 3 with
  about 10 chance candidates expected among the zone's samples. A peak matches
  within r_p + κ·δθ·|q| (r_p = 0.001 Å⁻¹, κ = 0.5), which absorbs the sampling error.
  That keeps every DIALS orientation on albion with ~120 candidates per frame, and
  81 % on lysozyme with ~9. The rest have too few peaks on the indexed lattice to
  beat chance, and take the full search. **To do (packet 2 follow-up):** a true
  orientation can also be lost to sampling: its nearest sample, up to δθ away, falls a
  match or two short (lysozyme images 371 and 855, [parity](quicken-emc-parity.md#candidate-criterion-chance-rate-threshold-and-q-dependent-radius)).
  The fix is a second pass: samples within ~2 of the threshold are seeds, each is
  refined by a least-squares rotation aligning its peaks to their nearest lattice
  points, and recounted with the tight radius. A seed that reaches the threshold is
  kept as a candidate (the zone sample, not the refined orientation). Refinement also
  lifts chance seeds, so the seed threshold is calibrated on each frame's peaks with
  scrambled directions to keep ~F chance candidates. Expected: lysozyme 81 % → ~85–88 %,
  a tighter radius on albion, and most benefit on weak frames near the threshold.

### Model

- **Expected count** (Decision 5; [Lan18] eq. 3): μ_ijk = b_ik + c_i φ_k W(R_j q_i). The
  per-frame background b_ik (Inputs) is fixed during EMC. W is the crystal's intensity
  only.
- **Lattice-restricted W** ([Lan18]): voxels within r_p of a predicted reciprocal-lattice
  point (from the required cell) are free; all others are held at zero throughout.
  Diffuse scatter off the lattice is left to b_ik or lost. r_p is a parameter set from
  the peak width, and packet 3 measures its effect.
- Storage: a dense f32 grid in the crystal frame with the restriction as a mask. Voxel
  ≈ 1/(4·a_max), half-width q_max/voxel (emc.md §3.4): 317³ for HEWL at 2 Å, 801³ for a
  200 Å cell. Friedel and Laue symmetry are imposed in C.
- **Seed** ([Lan] §2.4.2): Gaussian peaks of random height at every predicted hkl. With
  a seed MTZ, use its intensities as the heights instead. A stage at higher resolution
  reseeds outside the previous stage's limit and keeps its map inside it ([Lan18] §3.2.2).
- **Patch storage** (packet 10): store only the patches around each hkl instead of the
  masked dense grid. This cuts memory for large cells. With the restriction, S_j can also
  be computed from the reflections near the Ewald sphere instead of every pixel (Risks,
  "Full-detector passes").

### The iteration

What packet 3 implements, with its departures from the papers marked:

1. **Score.** For each frame k and each orientation j it searches:
   L_jk = log w_j + Σ_{i∈photons(k)} K_ik log(b_ik + c_i φ_k W(R_j q_i)) − φ_k S_j,
   where S_j = Σ_i c_i W(R_j q_i) runs over all usable pixels; Σ_i b_ik is the same for
   every j and is dropped. S_j is frame-independent: one full-detector pass per
   orientation per iteration. A photon whose R_j q_i misses every lattice patch adds
   K_ik log b_ik, again the same for every j. The reflection-driven score that skips
   those photons (Risks, "Photons per frame") is a packet 5 option, not the reference.
2. **Scale.** A per-frame scale φ_k ≥ 0 models illuminated crystal volume and flux;
   [L&E] has none. With a background term it has no closed form. As in [Lan18] (eq. 8),
   it is updated in alternation with W, by a line search on a convex 1D function of each
   frame. It starts from the frame's mean candidate-peak excess over b, and is held
   fixed for the first iterations of a stage. The profiled φ = N_k/S_j of the earlier
   plan assumed no background and is dropped. Frames converging to φ_k = 0 are
   crystal-free ([Lan18] rejected 2142 such frames).
3. **Posterior.** Per frame, keep a running maximum and normalise with log-sum-exp.
   Keep only entries with L_jk − max_j L ≥ log ε_p ([Lan] Appendix A, eq. 9). The
   result is a sparse P with N_p entries per frame. A temperature β ≤ 1 multiplies
   every L_jk before normalising: Dragonfly's deterministic annealing
   ([emc.md §4.1](emc.md#41-implementation)), raised by the schedule. The ε_p cut applies
   after β, so a low β keeps more entries.
4. **Update (M and C fused).** With the background, each photon is split in
   expectation between crystal and background:
   K̂_ijk = K_ik · c_i φ_k W(R_j q_i) / μ_ijk, evaluated at the current W (the E-step of
   a two-source Poisson mixture). The grid's update with linear interpolation is then
   closed form, inside the lattice mask:
   W′(p) = Σ_jk P_jk Σ_i f(p − R_j q_i) K̂_ijk / Σ_j B̃_j D_j(p), with
   B̃_j = Σ_k P_jk φ_k and D_j(p) = Σ_i c_i f(p − R_j q_i).
   - *Departure from [Lan18]*, which solves each tomogram value by a line search
     (eq. 7), allowing W′_ij < 0 from noise, then merges with the same B̃ weights
     (eq. 9). The split keeps W ≥ 0. That biases weak reflections upward, and
     French–Wilson downstream expects unbiased intensities, negative ones included.
     Packet 3 compares the two on synthetic data, the weak-intensity bias included.
     If the bias matters, the line search becomes the reference.
   - *Weights.* The data-weighted denominator (B̃_j) is shared by [Lan18] eq. 9 and
     Dragonfly eq. 22. [L&E]'s C-step weights every tomogram equally (eq. 14), which is
     undefined when a pruned posterior leaves B_j = 0. Packet 3 checks the two forms
     agree on dense posteriors.
   - *Cost.* The numerator is a sparse splat (N_p orientations × the frame's photons;
     K̂ = 0 for photons off the patches). The denominator is a full-detector splat per
     orientation with B̃_j > 0.
5. **Symmetrise** (Friedel, Laue) and compute the diagnostics: ΔW, I(K,Ω|W),
   log-likelihood, and the posterior entropy per frame.

### Schedule

[Lan]'s workflow, extended:

1. A low-resolution global stage (d ≥ 4–5 Å, small n), started from the seed, at a low
   β, raised as I(K,Ω|W) saturates. Frames with candidate orientations (Decision 7)
   search only those. The model is built from them first. Frames without candidates join
   once it has converged, with a full search at the stage's n, against a model that is
   now good. On a large collection, a frame subset can do that first full search
   (Budgets). Our frames carry 10⁵–10⁶ photons, far above
   Dragonfly's 2.8·10⁴ high-fluence case, so a β schedule is expected to be needed:
   frames collapsing onto too few orientations is the failure it prevents. The lattice
   seed may make it unnecessary, and packet 4 tests both.
2. Raise n and d_min while I(K,Ω|W) keeps rising, as in [L&E]'s ramp.
3. One full-resolution M-step with the converged posteriors ([Lan] §3.2).
4. **Local refinement**: [Lan]'s (n_c, n_f) scheme, generalised to several levels (a
   coarse-to-fine tree as in cryo-EM's adaptive and branch-and-bound searches).
   Periodically do a global coarse rescan so frames can escape wrong orientations.

Each stage stops on ΔW below a threshold and an I(K,Ω|W) plateau. Within a stage, n
rises when the log-likelihood gain falls to ≤ 1 % of |L| per iteration ([EEL]'s
criterion, ~2× faster than a fixed n). The scale φ is held fixed for the first iterations
and then alternated with W ([Lan18]). The schedule is data in the state file, so a run
can resume or extend it.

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
- **Storage and streaming.** Only the model, the W′ numerator and denominator, and S_j
  must be resident in HBM (≤ 0.5 GB for HEWL, ~6 GB for a 200 Å cell). Photons and the
  sparse P need not be. The loop runs **frames outer**, as [Lan]'s ranks do (Appendix
  A): a tile of frames is copied to the GPU and scored against every orientation of the
  stage, its posteriors are normalised, and its numerator splat is done before the next
  tile. That works because a frame's P is complete once its tile has seen all
  orientations. Each iteration then reads the photon store once, sequentially. Tiles
  are double-buffered so the copy overlaps compute. The store is held as sorted pixel
  indices, delta-coded as varints, plus an exception list for counts ≥ 2: 1.15 B per
  entry on albion and lysozyme frames, against 4 B for raw `u32` (packet 0). It lives in
  HBM, then the LPDDR5X (over C2C), then NVMe, whichever first holds it. Even from NVMe
  the read takes minutes per iteration, against hours of compute, so storage does not
  limit a run's size. Compute does (Budgets).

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

"p·o" is one sparse entry (a non-zero pixel) scored against one orientation. The assumed
rate is **10¹² p·o/s per GH200**, until packet 5 measures it. Published rates
([emc.md §2.4, §4.2](emc.md#42-timing)): [L&E] 3–5·10⁷ p·o/s on "a 3 GHz machine"
(2009), and Dragonfly 1.0·10¹⁰ p·o/s on 90 Xeon cores, 1.1·10⁸ per core (2016).
The GH200 assumption is ~100 of those 90-core machines. The only published GPU rate
([EEL], emc.md §6) is 1.5·10⁹ dense pixel-orientation evaluations per second per GTX 680,
at ~1.4 % of that card's peak. Scaled by peak flops alone, that style of kernel would give
~3·10¹⁰ on an H100. So the 10¹² assumption needs a kernel ~30× more efficient than any
published one: compute-bound, with model reads from cache. Packet 5 is where this is
won or lost. [Lan18], closest to our data, took 41 h + 25 h (plus 68 h for half-data
reconstructions) on 64 vCPUs for 1.2·10⁵ frames. On 72 Grace cores, the CPU path
(packet 3) at Dragonfly's 2016 per-core rate would do ~8·10⁹ p·o/s. That is ~13 min per
global iteration on albion as it is (6.2·10¹² p·o) and ~5.5 h on lysozyme (1.6·10¹⁴),
less if Grace's cores are faster per p·o. So the CPU path can run albion-sized data,
slowly, as well as being the reference for synthetic problems; packet 3 measures its
rate. N, the entries per frame, is
measured by packet 0's census ([parity record](quicken-emc-parity.md#packet-0-feasibility-census-2026-12-07)),
which also has the full tables. The model, as `tools/emc/census_budget.py` evaluates it:

- n_f = ⌈3.8 a_max/d_min⌉, n_c = 0.4 n_f, global n_g = ⌈1.5 a_max/d_global⌉ ([Lan]'s 150,
  60 and 40 for HEWL at 2 and 3 Å); M_rot(n) = 10(5n³ + n)/|G|.
- Global: M_data·N(d_global)·M_rot(n_g). Local: M_data·N(d_min)·N_p·M_rot(n_f)/M_rot(n_c),
  N_p = 100. Full-detector S_j: M_pix(d)·M_rot(n), and the denominator splat the same again.
- Memory: 4 B per entry plus 2 B per multi-count entry, 8 B per sparse-P entry, and a
  (8 a_max/d_min + 1)³ f32 grid per model volume.

| Case | N to 3 Å / 2 Å | Global (per iteration) | Local (per iteration) | Full-detector S_j at n_f | Memory |
|---|---|---|---|---|---|
| [Lan] reproduction: 2.7·10⁵ frames, M_pix ≈ 10⁵, no symmetry, n = 40 | 3000 (assumed) | 2.6·10¹⁵ p·o ≈ 45 min | 1.3·10¹² ≈ 1 s | 1.7·10¹³ ≈ 20 s | < 10 GB |
| albion as is: 1137 non-blank frames, 51 Å, I23, (n_c, n_f) = (39, 98) | 7.5·10⁴ / 1.4·10⁵ | 6.2·10¹² ≈ 6 s | 2.5·10¹¹ ≈ 0.25 s | 2.6·10¹³ ≈ 26 s | photons 0.6 GiB |
| lysozyme_ssx_25keV as is: 1000 frames, HEWL, 422, (60, 151) | 4.1·10⁵ / 8.0·10⁵ | 1.6·10¹⁴ ≈ 2.7 min | 1.3·10¹² ≈ 1.3 s | 1.3·10¹⁴ ≈ 2.1 min | photons 3.1 GiB |
| albion-like frames, 10⁶ of them | as albion | 5.5·10¹⁵ ≈ 1.5 h | 2.2·10¹⁴ ≈ 3.7 min | 2.6·10¹³ ≈ 26 s | photons 527 GiB, P 12 GiB |
| lysozyme-like frames, 10⁶ of them | as lysozyme | 1.6·10¹⁷ ≈ 46 h | 1.3·10¹⁵ ≈ 21 min | 1.3·10¹⁴ ≈ 2.1 min | photons 3.1 TiB, P 12 GiB |
| 200 Å cell, 2 Å, order 4, 10⁶ frames | — | global only at low n | ≈ HEWL's if n_c and n_f scale together | 6.9·10¹⁵ ≈ 2 h: needs packet 10 | model 2 GB/volume |

The datasets in hand take seconds to minutes per iteration and fit one GH200 easily. At
10⁶ frames the measured N is 14–80× the 10⁴ assumed before the census, almost all
background. Storage is handled by streaming the compressed store
([GPU kernels](#gpu-kernels), "Storage and streaming"): 160 GiB (albion-like) to
0.9 TiB (lysozyme-like). Compute is the limit. For scale, [Lan]'s global stage was
2.6·10¹⁵ p·o per iteration and ran on CPUs. albion-like frames at 10⁶ need 5.5·10¹⁵
(1.5 h per iteration on one GH200), lysozyme-like 1.6·10¹⁷ (46 h). [L&E]'s
coarse-to-fine schedule cuts the global stage without any orientation information. Run
it on a frame subset at a lower resolution, then the local stage on every frame. With
10⁵ frames at 4 Å, a global iteration takes 2.5 min (albion-like) or 65 min
(lysozyme-like). The local stage on all 10⁶ frames takes 3.7 or 21 min per iteration.

## Machine: one GH200, two or many

- **Start on one GH200** (this machine), planning for its whole GPU: 96 GB HBM
  (Decision 6; the 8 GiB free during packet 0 was other users' temporary load). The
  datasets in hand fit in HBM outright. Larger photon stores stream from the LPDDR5X or
  NVMe ([GPU kernels](#gpu-kernels)). Only a very large cell's dense model outgrows one
  GPU, which packet 10's lattice-sparse model handles.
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
| **0. Feasibility census** (done 2026-12-07, [parity record](quicken-emc-parity.md#packet-0-feasibility-census-2026-12-07)) | CPU only, existing readers. For albion (and the second dataset once chosen, Decision 4), per frame: masked photon counts by resolution shell, for hits, non-hits with any signal, and blanks (by `screen` class); the cell; free HBM on this machine. Plug these into the Budgets model. Move albion and the DIALS references to this machine. | Table recorded in a new `docs/quicken-emc-parity.md`: N, M_pix, M_data, n_c, n_f, M_rot and the p·o per stage for each dataset. Go/no-go for one GH200 stated. |
| **1. Sparse frames and detector table** (done 2026-12-07, [parity record](quicken-emc-parity.md#packet-1-sparse-frames-and-detector-table-2026-12-07)) | `quicken-emc` crate. Frame extraction into a sparse store (HDF5, own layout). Detector table with q_i, c_i, mask and per-shell ordering. Per-frame radial background b_k by [Lan18]'s iterated outlier rejection, and candidate peaks, in the same pass. | q_i equal DIALS' s1 − s0 at pixel centres within 1e-12 (dxtbx `get_lab_coord`). Photon totals per frame equal the image sums over the mask. Round trip of the store. On synthetic frames with a known radial background, b_k recovered within its Poisson error. On albion, DIALS' indexed spots are among the candidate peaks (recall recorded). |
| **2. Rotation sampling** (done 2026-12-07, [parity record](quicken-emc-parity.md#packet-2-rotation-sampling-2026-12-07); exact zones for groups without 4- or 6-fold axes only; the candidates' local-refinement pass is still to do, Design §Rotation sampling) | 600-cell sampler with weights; fundamental zone per Laue group; coarse→fine parent map; space-filling ordering. Candidate orientations per frame: candidate peaks matched against the lattice (needs packet 1's peaks). | Count = 10(5n³+n) over SO(3); Σw = 1; measured covering radius ≈ 0.944/n from 10⁶ random rotations; the zone samples, expanded by G, reproduce the full set; every fine sample has one parent. On albion's DIALS-indexed frames, the fraction whose DIALS orientation (modulo the Laue group) lies within δθ of a candidate, and the candidates per frame, recorded against r_p. |
| **3. Scalar reference EMC + synthetic generator** | CPU (rayon over frames), f32 with the shared software log/exp: score with the background term, per-frame scale by line search (alternating with W), sparse posterior with temperature β, lattice-restricted fused update with the expected photon split, symmetrisation, diagnostics, state file. Generator: truth intensities (synthetic or a merged MTZ) as Gaussian peaks on the lattice, plus radial background, any `.expt` detector, random orientations, per-frame scale, Poisson. | Fixed point ([L&E] App. B): one iteration from the truth with abundant data leaves the model unchanged within sampling error. From a random seed, a small synthetic crystal (small cell, 4 Å) converges: ≥ 95 % of frames within δθ of the truth, map CC ≥ 0.95. Data-weighted vs eq. 14 C-step compared on dense posteriors. Expected-split update vs [Lan18]'s per-tomogram line search: map CC and weak-intensity bias recorded. Synthetic frames carry a radial background 10–100× the Bragg photons (as albion and [Lan18]). On a synthetic P4₃2₁2 crystal (an inexact zone), orientation recovery and map CC for frames whose true orientation lies within δθ of the zone boundary against the rest: if they differ, boundary weights get a Monte Carlo correction, then a sampling exact for 4-fold groups (cubochoric) is considered ([parity, packet 2](quicken-emc-parity.md#zone-weights-monte-carlo)). |
| **4. Schedule and local updates** | Resolution, n and β ramp, [Lan]'s local scheme and its multi-level extension, global rescans, stopping rules. | On synthetic data where the full search is affordable, local updates reach the same log-likelihood (≤ 1 % gap) and map CC. Measured speed-up compared with eq. 10. High-signal synthetic frames from a random seed, with and without a β schedule: whether frames collapse onto too few orientations. |
| **5. GPU kernels** | Score (on-the-fly and materialised variants), S_j, splats, posterior pruning; LPDDR streaming of photon tiles. Microbenchmarks in `quicken bench`. | Within the one-iteration tolerances (Design §Numerics) of packet 3 on its fixtures. Measured p·o/s and full-detector interpolations/s on this GH200, recorded, and the Budgets table updated. |
| **6. Seeding, cell and priors** | Seed from cell (random heights) or MTZ; prior orientations for indexed frames (a von Mises–Fisher prior around DIALS' orientation, or fixed). | Thinned albion (correctness bar 2): orientation recovery against DIALS vs N per frame, with and without priors, recorded. |
| **7. Outputs** | Integration of the map at hkl (ellipsoidal window, background shell, partials rejected) → MTZ; half-map CC½ (frames split in two, M-step with fixed posteriors); MAP orientations to `.expt` for frames above a posterior-sharpness cut; diagnostics JSON. σ(I_hkl) by error propagation through the update ([Lan18] Appendix A). Multi-crystal frames flagged from the converged P (> 0.05 at two orientations not related by the point group, [Lan18]). | Synthetic: integrated intensities vs truth (R, CC) recorded. Oriented frames integrate with `quicken integrate`, and their merged intensities agree with the map's. |
| **8. Multi-rank** (later milestone) | Frame sharding, S_j split, all-reduce via NCCL; one process per GPU. | One iteration within the §Numerics tolerances for 1, 2 and 4 ranks (several ranks on one GPU, then 2 GH200), whole runs within the reseeded spread. Scaling efficiency measured. |
| **9. Real-data acceptance** | Full runs on albion and the larger collection: hits only vs hits + EMC. | The correctness bar 3 metrics recorded in the parity doc, with wall time, peak memory and the stage breakdown (no fixed budget: the profile says what to optimise next). |
| **10. Model extensions** (follow-on, by need) | A fixed per-pixel background term B_i (detector-frame structure the radial b_k misses), from `screen`'s blank frames; a "no crystal" class in the posterior to soft-reject blanks; patch storage of W with S_j from the reflections; multi-lattice rejection (normalised surprise). | Each one judged on packet 9's metrics against the previous model. |

Packets 1 and 2 can run in parallel; 3 needs both; 4 and 5 need 3; 6 and 7 need 4; 8
needs 5; 9 needs 6–8. Packet 0 comes first and can change the plan's sizes.

## Risks

- **Photons per frame** (measured by packet 0). [Lan] had 3000 per frame, with 90 %
  background. albion has 1.4·10⁵ non-zero pixels per frame to 2 Å, of which blank
  frames alone give 5.8·10⁴; lysozyme_ssx_25keV has 8·10⁵. The score's cost is linear
  in N, so at 10⁶ frames a global iteration over every frame takes 1.5 h (albion-like)
  to 46 h (lysozyme-like) on one GH200 (Budgets). Storage is streamed and does not
  limit this. Mitigations, in order:
  - a global stage on a frame subset at lower resolution, then the local stage on every
    frame ([L&E]'s coarse-to-fine; Budgets);
  - resolution and shell cuts for the global stages (albion at 4 Å instead of 3 Å:
    1.5 h → 25 min per global iteration);
  - excluding the water-ring band from the global search;
  - **background out of the score.** Model the expected count as
    c_i(φ_k W(R_j q_i) + b_k B_i), with B_i the per-pixel background in the detector
    frame (from `screen`'s blank frames, packet 10). Then
    log(φW + bB) = log(bB) + log(1 + φW/(bB)). The first term is the same for every
    orientation and drops out of P_jk. With a lattice-sparse W (zero away from the
    peaks), the second term is non-zero only for photons inside a predicted spot's
    footprint in orientation j. So the score can run over the reflections predicted for
    each orientation, looking up the frame's photons in their footprints, instead of over
    every photon. Its cost then scales with the photons near spots, not with N.
    It needs no orientation prior. The factorisation is exact algebra, applied to every
    orientation the stage samples, the same set as now. The spots come from the
    model's lattice rotated by R_j, not from the frame, so blank and weak frames are
    scored as every other frame is. It does need three things. B_i comes from blank
    frames, or, without any (lysozyme), from the per-pixel median over all frames, since
    Bragg photons rarely land on the same pixel twice. b_k comes from the frame's total
    counts. And W must be lattice-sparse, which the required cell makes possible. The
    likelihood is unchanged when W is exactly zero off the patches; diffuse scatter off
    the lattice is then either in B or lost. A bonus: a blank frame fits φ_k ≈ 0, which
    is packet 10's "no crystal" class almost free. It reduces compute, not storage:
    every photon can fall in some orientation's footprint, so all are kept. The cost
    per (j, k) is (spots predicted) × (footprint pixels) × (occupancy, 2–17 %). The
    number of spots predicted per orientation depends on the peak width and is not yet
    measured. The lookup of a frame's photons by pixel is the kernel's hard part. One
    layout keeps a tile of frames as dense per-pixel bitmaps (1.2 MB per frame), so
    that a spot's footprint is a coalesced gather across the tile.
    Decision 5 adopted [Lan18]'s model (background term, lattice-restricted W) as the
    core design. This reflection-driven score built on it remains a packet 5 option.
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
  posteriors and φ_k → 0, but they cost time: pre-select with `screen`. Frames without
  candidate orientations pay the full search, so blanks without peaks are the costliest
  frames to keep. Multiple lattices give wrong, confident posteriors: packet 7 flags them
  as [Lan18] did, and packet 10 adds normalised surprise.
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
   frames. Until then, packets 0 and 9 use albion only. Packet 0 also measured the
   public `lysozyme_ssx_25keV` (HEWL, I24, 1000 frames, 41 indexed): small, but a
   known structure with mostly unindexable hits.
5. **Background in the model** (2026-12-07): [Lan18]'s model is the core design from
   packet 3: a per-frame radial background b_ik in the expected count, and W restricted
   to patches of radius r_p around the reciprocal-lattice points (Design, Model and
   The iteration). It has precedent on real serial data with heavy background
   (emc.md §5). The reflection-driven score that skips photons outside the patches
   (Risks, "Photons per frame") is a packet 5 option, not the reference.
6. **The whole GPU** (2026-12-07): plan for the GH200's full 96 GB HBM. The 8 GiB free
   during packet 0 was other users' temporary load.
7. **Candidate orientations** (2026-12-07): both. Frames with spot-matched candidate
   orientations ([Lan18]) search only those in the global stage. Frames without any are
   kept, not dropped, and get the full search once the model has converged, on a frame
   subset if the collection is large (Design, Rotation sampling; Schedule).

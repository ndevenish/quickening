# EMC: reconstructing 3D intensities from unoriented sparse frames

What the EMC (expand–maximize–compress) algorithm is, what data it applies to, and how the
serial-crystallography paper builds on the original. The implementation plan is
[quicken-emc-plan.md](quicken-emc-plan.md).

Sources (PDFs in `papers/`, not committed; read them with poppler, `pdftotext -layout`, which on the GH200 comes from `pixi global install poppler`):

- **[L&E]** N.-T. D. Loh & V. Elser, *Reconstruction algorithm for single-particle
  diffraction imaging experiments*, Phys. Rev. E **80**, 026705 (2009). The algorithm.
- **[Lan]** T.-Y. Lan, J. L. Wierman, M. W. Tate, H. T. Philipp, V. Elser & S. M. Gruner,
  *Reconstructing three-dimensional protein crystal intensities from sparse unoriented
  two-axis X-ray diffraction patterns*, J. Appl. Cryst. **50**, 985–993 (2017), and its
  corrigendum, J. Appl. Cryst. **51**, 230 (2018). The corrigendum only fixes the colour
  key of Fig. 3. The method, applied to protein crystals.
- **[Dfly]** K. Ayyer, T.-Y. Lan, V. Elser & N. D. Loh, *Dragonfly: an implementation of
  the expand–maximize–compress algorithm for single-particle imaging*, J. Appl. Cryst.
  **49**, 1320–1335 (2016). The reference implementation (§4).

Related work they cite and that we will need: Wierman et al. (2016), IUCrJ **3**, 43 (single-axis crystal EMC, the step
before [Lan]); Loh et al. (2010), PRL **104**, 225501 (per-frame fluence as an extra
latent variable).

---

## 1. The problem

Each frame k records photon counts K_ik at detector pixels i. The sample's orientation Ω
for that frame is unknown. The signal is so weak that a frame cannot be oriented on its
own: a few hundred to a few thousand photons, mostly 0 or 1 per pixel. The aim is the 3D
intensity W(q) (the mean photon count at spatial frequency q, in a reference
orientation) that best explains all frames together.

The cue is that 2D frames are slices through the same 3D intensity (Ewald spheres
through the origin). Any two slices intersect along an arc, so frames constrain each
other even when none can be oriented alone.

## 2. Loh & Elser (2009): the algorithm

### 2.1 Data it targets

Single-particle imaging at X-ray free-electron lasers: many identical copies of one
particle (a virus or a large complex), one per shot, in random orientations, and no
crystal. The intensity is a continuous speckle pattern. Data are *photon-sparse*: the
paper studies N = 10–640 mean photons per frame on a detector of M_pix pixels, with up to
M_data = 10⁶ frames. All tests use **simulated** data: random binary-contrast "labyrinth"
particles of radius R = 4–8 resolution elements, plus GroEL low-pass filtered to R = 8.
Phasing to real space then uses the difference map, which crystallography doesn't need.

### 2.2 Model and likelihood

- Discretise orientations as M_rot rotations R_j with weights w_j (Σ w_j = 1).
- **Tomographic representation**: W_ij = W(R_j·q_i), the mean count at pixel i if the
  orientation is j. These M_pix × M_rot numbers *overspecify* W (tomograms overlap), so
  the algorithm treats them as independent during maximisation and then restores
  consistency.
- Poisson log-likelihood of frame k at orientation j:
  log R_jk = Σ_i K_ik log W_ij − Σ_i W_ij  (eq. 18).
- Posterior over orientations: P_jk = w_j R_jk / Σ_j' w_j' R_j'k  (eq. 10).

### 2.3 One EMC iteration, C·M·E : W(p) → W′(p)

1. **E (expand).** Interpolate the 3D grid W(p) onto each rotated detector:
   W_ij = Σ_p f(p − R_j q_i) W(p), with f trilinear (Table III).
2. **M (maximise).** Compute P_jk, then the EM update of each tomogram:
   W′_ij = Σ_k P_jk K_ik / Σ_k P_jk  (eq. 11). Each frame's photons are averaged into
   every orientation, weighted by how probable that orientation is.
3. **C (compress).** Splat the tomograms back onto the grid with the same interpolation
   weights: W′(p) = Σ_ij f(p − R_j q_i) W′_ij / Σ_ij f(p − R_j q_i)  (eq. 14), then
   impose Friedel symmetry W(p) = W(−p) by averaging.

Iterate until the update ΔW = ⟨|W′ − W|²⟩ vanishes. The true intensity, rotated
arbitrarily, is a fixed point (Appendix B), so the solution is defined up to a global
rotation.

### 2.4 Techniques worth keeping

- **Sparse photons.** Only pixels with counts enter Σ_i K_ik log W_ij, so the dominant
  cost is M_data × M_rot × N, not × M_pix. The Σ_i W_ij term does not depend on the frame:
  compute it once per orientation.
- **Numerics.** Work in log space and subtract the per-frame maximum before
  exponentiating (the paper warns about over/underflow).
- **Rotation sampling (Appendix C).** Unit quaternions from the 600-cell: subdivide each
  of its 600 tetrahedral cells into an fcc lattice with n divisions per edge, then
  project to S³. M_rot(n) = 10(5n³ + n), covering radius δθ ≈ 0.944/n rad. Weights are
  the Voronoi volumes: a deficit factor f_0 = 0.877 (vertex), f_1 = 0.980 (edge) or
  1 (face, interior), times the projection factor (q·c)/‖q̃‖³.
  | n | 8 | 40 | 60 | 100 | 150 | 240 |
  |---|---|---|---|---|---|---|
  | M_rot | 2.6·10⁴ | 3.2·10⁶ | 1.1·10⁷ | 5.0·10⁷ | 1.7·10⁸ | 6.9·10⁸ |
  | δθ | 6.8° | 1.35° | 0.90° | 0.54° | 0.36° | 0.23° |
- **Choosing n.** Speckles are σ voxels wide at q_max = σR, so δθ ≈ 1/R and n ≈ R.
  For crystals the same argument uses the Bragg-peak width (§3.3).
- **Detector geometry.** q_i is computed from each pixel position on the Ewald sphere
  (eq. 25), in grid units, inside a disc of radius q_max, minus a central cut q < q_min
  (beamstop or forward speckle). Any pixel layout works: the algorithm only sees a table
  of q_i.
- **Diagnostics.** The mutual information
  I(K,Ω|W) = (1/M_data) Σ_k Σ_j P_jk log(P_jk / w_j)  (eq. 19) comes free from the
  M-step. It measures how well frames are oriented. Raise n until it stops increasing
  (Fig. 6), and use its plateau together with ΔW → 0 as the stopping test.
- **Feasibility criterion.** The information rate reduction
  r(N) = 1 − I(K,Ω|W) / I(K,W|Ω) > ½, with I(K,W|Ω) = (1 − γ)N for sparse counts (γ is
  Euler's constant), separates easy and hard reconstructions. N ≈ 28–37 suffices for
  R = 4–8, growing only logarithmically with R. Below it, convergence becomes long and
  non-monotonic (Fig. 8), and resolution is lost. By contrast, pairwise cross-correlation
  classification needs N ≫ √M_pix and scales as M_data². EMC correlates data against a
  model, so it is linear in M_data.
- **Signal-to-noise.** S = √(N·M_data / M_rot), roughly √(photons per tomogram), must be
  ≳ 30 for full resolution (Fig. 10). Too few frames give a lower-resolution model, not
  a failure.
- **Coarse to fine.** Reconstruct at low n with fewer frames, then raise n and M_data
  when I(K,Ω|W) saturates (GroEL: n = 5 → 7 → 8 with 2·10⁵ → 5·10⁵ → 10⁶ frames).
  Each refinement needs only a few iterations.
- **Cost.** Memory for W_ij and W′_ij is M_pix × M_rot ∝ R⁵ (1 GB at R = 8). Time is
  N·M_data·M_rot ∝ R⁶ per iteration, dominated by the M-step; E and C "use far less
  time" (§V, §VIII B). The iteration count is roughly independent of R. The only
  timings (§VII E, GroEL, N = 100, "a 3 GHz machine"; no core count or parallelism is
  stated) imply these throughputs, with p·o one photon scored against one orientation:
  | Stage | M_rot | M_data | p·o per iteration | Time per iteration | p·o/s |
  |---|---|---|---|---|---|
  | n = 5 | 6300 | 2·10⁵ | 1.3·10¹¹ | 40 min | 5.3·10⁷ |
  | n = 8 | 25 680 | 10⁶ | 2.6·10¹² | ~24 h | 3.0·10⁷ |

  Their M-step reads precomputed log W_ij from the materialised tomograms (1 GB at
  n = 8), with no interpolation in the inner loop: about 60–100 cycles per p·o at
  3 GHz if it ran on one core. The rate falls at n = 8, plausibly as the tomograms
  outgrow the cache. [Lan] gives no hardware or timing at all.
- **Parallelism proposed.** Distribute blocks of orientations j. A master does E and C;
  workers correlate their tomograms with all the data.
- **Known gaps** (§VIII). The paper flags shot-to-shot fluence variation (one more latent
  variable per frame) and background, which needs a model, e.g. from dark/blank frames.

## 3. Lan et al. (2017): EMC for sparse serial crystallography

### 3.1 Data

The data imitate synchrotron serial microcrystallography (SMX), where crystals are too
small or radiation-sensitive to give indexable stills: frames with too few Bragg peaks
for conventional indexing (20–30 needed).

- One large HEWL crystal (0.4 × 0.4 × 0.6 mm) on a dim Cu Kα rotating anode (10⁷
  photons/s), with an MM-PAD detector, 4 ms frames. Two orthogonal axes: φ turns
  continuously through 360° at each χ, and χ steps 0.1° over 0–15.9°.
- Pixels are photon-counted after dark subtraction, thresholding and division by the
  gain. Only non-zero pixels are stored.
- Every 100 consecutive frames are summed into one "collapsed" frame. That gives
  **2.7 × 10⁵ frames with ~3000 photons each**, ~90 % of them background or diffuse
  scatter. Most frames show fewer than 20 peaks, even by a generous criterion (Fig. 2).
  Summing only 30 frames failed beyond 3 Å. A dose estimate says an ~8 µm³ crystal at a
  synchrotron would give this signal within its room-temperature lifetime.
- The orientations are known from the goniometer but are **not given to EMC**. They are
  used only to build a reference map to judge the result.

### 3.2 Results

With no orientation information and no imposed symmetry, EMC reconstructed the 3D
intensity to **2.27 Å** (CC* = 0.5), with R = 21 % against the reference map's integrated
intensities (excluding I/σ < 2). The 0k0, k = 2n absences of P4₃2₁2 came out unprompted.
The algorithm reconstructs everything on the detector: Bragg peaks, background and
diffuse scatter.

### 3.3 What it adds to Loh & Elser

1. **A different target, the same algorithm.** The crystal's 3D intensity is a lattice of
   Bragg peaks on a background instead of a continuous speckle pattern. E, M and C are
   unchanged ([Lan] §2.4.1 restates eqs. 1–2), and the update needs no knowledge of the
   lattice.
2. **Real, measured data.** [L&E] used simulations only. [Lan] works with a real
   detector (gaps, photon quantisation, 90 % background), proving robustness beyond the
   simulated case. Wierman et al. 2016 did the single-axis case. [Lan] makes the rotation
   space 2D, so M_rot grows as n³ as for random orientations.
3. **Restricted rotation set.** It samples only quaternions inside the rotation subset
   the experiment explored (globally aligned by indexing the reference map). The authors
   argue this carries over to true SMX by using all of SO(3). This is a prior on w_j.
4. **Lattice-aware seeding.** The starting model has small 3D Gaussians of random height
   at every predicted Bragg position, from a cell obtained by indexing. In real SMX the
   cell would come from indexing a pseudo-powder pattern. [L&E] started from random
   intensities. For a crystal, the seed fixes the lattice orientation in the model frame
   and speeds convergence a lot.
5. **Resolution ramp.** First a standard EMC run at n = 40 on data to 3 Å only. Then one
   M-step with the converged probabilities, using all data to 2 Å, assembles a full-
   resolution starting map. Then local updates at (n_c, n_f) = (40, 60), (60, 100) and
   (60, 150). This is [L&E]'s coarse-to-fine idea, with the photon set ramped by
   resolution instead of frame count.
6. **Local update scheme (§2.4.3)**, the main algorithmic addition. Once a low-
   resolution model exists, each frame's posterior is concentrated on a few
   orientations.
   - At coarse order n_c, compute P_{j_c k} for all coarse samples. Keep the "probable"
     list B_{j_c k} = 1 if P > ε_p.
   - Assign each fine sample (order n_f) to the coarse sample whose Voronoi cell holds it
     (matrix C_{j_c j_f}).
   - Iterate with P_{j_f k} computed only for fine samples next to a probable coarse
     sample, and set to zero elsewhere.
   - Recompute B by a global coarse search only when the map has converged. Stop when
     a recomputation no longer changes the map.

   Speed-up (Appendix B), with recalculation every N_iter iterations and N_p probable
   coarse samples per frame:
   N_iter·M_fine / (M_coarse + N_iter·N_p·M_fine/M_coarse). For (60, 150), N_p ≈ 100 and
   N_iter = 10 this is **156×**. The likelihood cannot exceed the full search's. The
   scheme is a speed device, close to Neal & Hinton's sparse EM. It doesn't depend on
   Bragg peaks, so it applies to single particles too.
7. **Memory-efficient parallel implementation (Appendix A).** [L&E] distributed
   orientations; [Lan] distributes **frames**.
   - Each process holds a full copy of W(q) and a block of frames.
   - It strides through the orientations in steps of M_step, building W_ij on the fly
     for each step. It never holds all tomograms.
   - It keeps only entries with R_jk / max_j R_jk > ε_p, prunes the saved list when the
     running maximum rises (eq. 9), then normalises the survivors.
   - A second pass over orientations rebuilds the W′_ij blocks and splats them into a
     local W′(q). An all-reduce of W′(q) ends the iteration.

   Memory drops from M_rot × M_data + M_pix × M_rot to N_p·M_data + M_pix·M_step, which
   is independent of q_max. The paper's aim is "only tens of gigabytes" even at very fine sampling. It
   reports no hardware, wall time or processor count. Its only cost figure is the
   local scheme's speed-up, so [Lan]'s run time can't be compared with quicken's
   budgets directly. Without this, a moderate-resolution reconstruction needs
   hundreds of TB (Ayyer et al. 2016).
8. **Crystallographic output and validation.** The map is integrated over ellipsoidal
   windows aligned to the reciprocal lattice, with background from surrounding voxels.
   Peaks touching detector gaps or the map edge are rejected as partials. Quality is
   reported as ⟨I/σ⟩ per shell, CC½ from splitting symmetry mates, CC*, and R against
   the reference.
9. **Open issues named for real SMX.** Varying crystal size (a per-frame scale, as in
   Loh et al. 2010, at about twice the cost), multiple lattices (reject them with the
   normalised surprise function), varying background, and random rather than continuous
   orientations (expected not to matter given enough frames). They estimate 10⁵–10⁶ frames
   are needed. The recommended workflow is standard EMC at low resolution, then local
   updates for high-resolution peaks.

### 3.4 Sizes for crystals

For a crystal the angular resolution needed is set by the Bragg-peak width w in
reciprocal space at q_max: δθ ≈ w/q_max, so n ≈ 0.944·q_max/w. [Lan]'s final n_f = 150
(0.36°) at 2 Å for HEWL (a = 79 Å) moves a peak at q_max by ≈ 0.003 Å⁻¹, a quarter of the
1/79 Å⁻¹ lattice spacing. Calibrated on that: **n_f ≈ 3.8·a_max/d_min**, and the grid
voxel should be ≈ 1/(4·a_max). Roughly:

| Case | n_f | M_rot (SO(3)) | M_rot / \|G\| | Grid (2 q_max/voxel)³ |
|---|---|---|---|---|
| HEWL, 79 Å, 2 Å, 422 | 150 | 1.7·10⁸ | 2.1·10⁷ | 317³ = 3.2·10⁷ voxels |
| 200 Å cell, 2 Å, order 4 | 380 | 2.7·10⁹ | 6.9·10⁸ | 801³ = 5.1·10⁸ voxels |

Here |G| is the order of the rotation part of the Laue group. [Lan] imposed no symmetry,
but sampling only SO(3)/G divides M_rot by |G| once the model is symmetrised
([plan](quicken-emc-plan.md), Design).

## 4. Ayyer et al. (2016): Dragonfly

[Dfly] is the software paper for the reference EMC implementation: C with hybrid
MPI + OpenMP, plus Python utilities and a simulator for single-particle imaging (SPI) at
LCLS. It is GPL-3 (`github.com/duaneloh/Dragonfly`), so quicken may run it but not copy
from it. Everything below is as of the 2016 paper; later versions may differ.

### 4.1 Implementation

- **Parallel over orientations**, unlike [Lan]'s frames. Each MPI or OpenMP rank takes a
  subset of r, builds those tomograms from its copy of W on the fly, and computes R_dr
  for all frames. R_dr is reduced across ranks for the normalisation. Each rank merges
  its updated tomograms into a local model, and the models are reduced. So the full
  P_dr (M_data × M_rot) is held in RAM. Appendix E says that is GB to TB, against MB
  for the frames and the model, and "future versions may write them to disk". [Lan]
  Appendix A's frame distribution with pruned P is the fix.
- **Per-frame scale** (Appendix C, `need_scaling`). R_dr uses φ_d W_rt. With no joint
  closed form, W and φ are updated alternately:
  W′_rt = Σ_d P_dr K_dt / Σ_d P_dr φ_d (eq. 22) and φ′_d = Σ_t K_dt / Σ_rt P_dr W_rt
  (eq. 23). Eq. 22 is the data-weighted tomogram update. The paper doesn't say how the
  tomograms are weighted when merged into the 3D grid.
- **Deterministic annealing** (§2.3, §3.2.2, Appendix F). With strong signal per frame,
  too fine a rotation sampling or too few frames, reconstructions from random starts
  get stuck: all frames collapse onto far too few orientations. The fix is
  P_dr = R_dr^β / Σ_r R_dr^β with β < 1, raised during the run (`beta_schedule`:
  multiply by `beta_jump` every `beta_period` iterations). In the high-fluence example
  (N = 2.8·10⁴), β started at 0.001 and doubled every 10 iterations to 0.256 at
  iteration 80. Then the sampling was raised from 6 to 9 for 10 more iterations.
  Appendix F's argument is that at high signal, near-identical patterns gain likelihood
  by taking separate orientations, so false maxima appear. The true solution is
  empirically stable once reached.
- **Pixel categories** (detector file, §2.5.2): 0 orients and merges; 1 merges only
  (e.g. corners); 2 is bad. The detector file gives each pixel's q in voxel units and a
  polarisation × solid-angle factor (Appendices B, D). Super-pixel binning is
  supported, and Appendix D calls it compute- and memory-efficient when speckles are
  oversampled.
- **Photon format** (§2.5.3, `.emc`): a 1024-byte header (frame and pixel counts), then
  per-frame counts of single- and multi-photon pixels, all single-photon pixel indices,
  all multi-photon indices, and their counts. Everything is 32-bit.
- **Schedule** (§3.2.1): raise the rotation level step by step (`run_emc.py -R`) once
  the speckles stop changing, so only a few iterations run at the finest sampling.
- **Diagnostics** (§3.1): r.m.s. model change, mutual information, model
  log-likelihood (which can be transiently high early on, from over-fitting), and each
  frame's most likely orientation over the iterations, the most informative of the
  four.
- **Background**: not modelled. A uniform background is only simulated. Future work
  named in the paper: a measured "background file" as prior knowledge, and learning and
  rejecting an unknown background (Loh 2014).

### 4.2 Timing

The one measured run, Fig. 7 (CXI, TMV, 150 × 150 pixels, N = 90, M_data = 5·10⁵): 55
iterations in < 6 h on 90 Intel Xeon X7542 cores (2.67 GHz), the slowest at 15 min with
204 960 orientations (level 16).

| Run | p·o per iteration | Time | p·o/s | p·o/s per core |
|---|---|---|---|---|
| [Dfly] TMV, level 16 | 9.2·10¹² | 15 min on 90 cores | 1.0·10¹⁰ | 1.1·10⁸ |
| [L&E] GroEL, n = 5 (§2.4) | 1.3·10¹¹ | 40 min, cores not stated | 5.3·10⁷ | — |

Tables 3 and 4 give memory against dimensionless resolution R̃: P_dr is the largest
term, scaling as R̃⁵. At S = 50 it reaches 468 GB for R̃ = 10 and 3.9 PB for R̃ = 45.


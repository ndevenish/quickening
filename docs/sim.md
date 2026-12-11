# `quicken sim`: synthetic diffraction data

`quicken sim` makes NXmx data of a crystal from a structure: a PDB model (F_calc with
bulk solvent, through `crates/quicken/src/reference`) or an MTZ file (intensities or
amplitudes). It writes rotation sweeps or random stills, with the true models
recorded alongside, so tests and benchmarks have data where the answer is known.

The physics is approximate. The aim is data that processes like real data and
behaves sensibly as you change the parameters (signal, background, resolution, crystal
variation), not a detector-physics simulation. It is judged like `screen`: by usefulness
(validation §3), not parity.

Code: `crates/sim` (`quicken-sim`: RNG, geometry, prediction, background, rendering,
calibration, NeXus writer) and `crates/quicken/src/commands/sim.rs` (inputs, PHIL,
truth outputs). Parameters: `quicken sim -h`.

## 1. Determinism

The same parameters and seed give **bit-identical files** on any machine, architecture
and thread count:

- **Counter-based RNG.** Philox4x32-10. Every random number is addressed by
  `(seed, domain, id, block)`, not drawn from a shared sequential stream. Domains
  separate uses (crystal orientation, per-image crystal, pixel noise, …), `id` is
  the image (and pixel, where needed), and `block` counts within that. Pixel noise for
  pixel `p` of image `i` is block `p/4`, lane `p%4` of `(seed, NOISE, i)`. So an image
  draws the same values whichever thread renders it and in whatever order. Images are
  written in order.
- **No platform maths.** Every transcendental (`exp`, `ln`, `sin`, `cos`, `erf`,
  `lgamma`, `atan2`, …) comes from the pure-Rust `libm` crate, never `std` (which calls
  the system libm, and that can differ by an ulp between platforms). Rust never fuses
  `a*b+c` without being asked, and the code never asks (`mul_add` is not used).
- **Fixed summation order.** Spot footprints are accumulated in prediction order and
  merged by a stable sort, so the per-pixel λ is the same sum every time.
- The PDB F_calc path (`reference::fcalc`) uses `std` maths, so a PDB input can differ
  by an ulp in |F|² between platforms. That would almost never change a drawn count,
  but it is not a guarantee. For a cross-platform guarantee, use MTZ input.
  `crates/sim/tests/determinism.rs` checks thread-count independence and pins
  checksums of a fixed stills run and a fixed rotation run (recorded on x86-64).
  On another architecture, a different checksum is a determinism bug.
- Files are byte-reproducible as well: object timestamps are off, and the
  `start_time` is a fixed placeholder.

## 2. Model

All geometry is in the dxtbx lab frame (beam along −z, `s0 = (0,0,−1/λ)`); the NeXus
writer converts to McStas.

**Structure factors.** The input is expanded to P1 over the full sphere, by the space
group's rotations and, for non-anomalous data, Friedel's law. An anomalous MTZ, or a PDB
with f″ ≠ 0 at the wavelength (Sasaki tables), keeps I(+) ≠ I(−).
With `structure.fill_missing` (the default), indices missing from an MTZ (incomplete
data, or beyond its resolution) get a Wilson-distributed intensity: the shell mean
times an exponential draw (acentric statistics for every reflection). Beyond the data,
the mean comes from a straight-line fit of ln⟨I⟩ against s² over the outer half of the
shells. `structure.b_extra` multiplies everything by `exp(−B s²/2)`, with s = 1/d.

**Signal per observation** (expected photons):

- rotation: `k · v(φ) · I · P / L`, where `L = |m·(s1×s0)|/(|s0||s1|)` (DIALS'
  Lorentz factor, floored at 0.02). The frame fraction comes from a Gaussian rocking
  curve, `σ_φ = √(σ_mos² + σ_div²)/|ζ|`, integrated over each frame with `erf`.
  `v(φ)` is the illuminated-volume variation: `1 + a₁cos(φ−φ₁) + a₂cos(2(φ−φ₂))`,
  with amplitudes drawn from `rotation.scale_variation` (a plate-like crystal turning
  in the beam).
- stills: `k · v · I · P · p`, where the partiality is `p = exp(−ε²/2σ_ε²)`, ε is the
  distance of the reciprocal-lattice point from the Ewald sphere, and
  `σ_ε² = (|r|σ_mos)² + (1/D_domain)² + (|r|²/(2|s0|)·σ_λ/λ)²`. `v` is lognormal per
  crystal (`stills.size_sigma`). The cell varies per crystal (`stills.cell_sigma`,
  relative, with equal cell lengths kept equal), and so does the orientation
  (uniform on SO(3)). With `stills.hit_rate` < 1, some frames have no crystal.
- `P` is the polarisation factor (`beam.polarization_fraction`, normal (0,1,0)).

**Spot shape.** A 2D Gaussian on the detector: an angular spread
`σ_a = beam.divergence` mapped through the detector Jacobian at the spot, so spots
stretch at oblique incidence, plus the beam size. Each pixel's weight is a 3×3
sub-sample of that Gaussian. The weights are normalised over the footprint, so the
counts in a spot are exactly the expected total.

**Background**, in counts per pixel per image, scaled by each pixel's relative solid
angle `Ω = cos α·(D/r)²` and by `P`:

- air scatter (on by default): `air · (0.4 + 0.6·exp(−(d*/0.35)²))`;
- rings: `Σ I_r · exp(−(d* − 1/d_r)²/2w_r²)`. Ice (off by default) is the ten
  hexagonal-ice rings DIALS filters, with relative intensities; `background.ring`
  adds others, for example a solvent ring at 3.2–3.7 Å.
- beamstop (on by default): a disk, plus an arm to the detector edge, whose shadow
  transmits `beamstop.transmission` (0). Like a real beamstop, it is **not** in the
  `pixel_mask`.

**Counts.** Each pixel is `Poisson(λ_bg) + Poisson(λ_signal)` (a sum of independent
Poissons is Poisson). Each draw takes one 32-bit word. 0 and 1 come from comparing it
with integer CDF thresholds (cached per pixel for the background, so most pixels cost
one compare). Otherwise the sampler uses inversion for λ < 16, and PTRS (Hörmann 1993,
as numpy) on its own stream above that. Values are
clipped at `saturation_value`. Module gaps get `2^bits − 1` and bit 0 in `pixel_mask`,
as an Eiger writes them. Binomial thinning, for example by detector efficiency, would
just rescale λ, so it is folded into the scale.

## 3. Resolution calibration (`intensity.cc_half_resolution`)

Unless `intensity.scale` is given, the scale `k` is set so that an *ideal* processing
of the data would reach CC½ = `intensity.cc_half` (0.3) at `cc_half_resolution`. A
prediction pass over the whole dataset records, for every observation in a shell
of ±2% in d* around the target, its counts per unit intensity `g` and the background in
a summation footprint, `B` (3σ in the detector plane × 3σ_φ in frames). Then:

- the variance of an observation's intensity estimate is
  `v = (g·k·I + 1.1·B)/g²`, and the variance of a half-dataset mean is
  `2/Σ 1/v` (inverse-variance weights, half of the observations per half);
- `CC½(k) = Var_j(k·I_j) / (Var_j(k·I_j) + ⟨σ²_half⟩_j)` over the unique
  reflections with ≥ 2 observations. This rises monotonically with k, so k is found by
  bisection in log k.

This is the counting-statistics limit. Real processing adds errors (partiality and
scale models in stills especially), so DIALS' CC½ = 0.3 point will come out at somewhat
lower resolution. `intensity.relative_error` adds `(e·k·I)²` to each v to allow for
that. The reflections are predicted to `structure.d_min`, by default the smaller of
the detector corner and `0.8 × cc_half_resolution`, so the spots fade into the noise
rather than stopping at a hard edge.

## 4. Outputs

- `output.nexus` (`sim.nxs`): NXmx, single file. `data` is `(n, ny, nx)`, chunked per
  frame, bitshuffle/LZ4, u16 or u32 (`output.bit_depth`). Also written:
  `pixel_mask`, `saturation_value`, `bit_depth_readout`, and a single
  `NXdetector_module` with `det_z` and the sample `omega`. Stills have omega fixed with
  zero width, so the scan rule (PLAN §4.3) imports them as a still sequence.
  `/entry/simulation` (NXcollection) holds the truth: `seed`, `parameters` (the
  effective PHIL), `scale_k`, and per image `crystal_A` (dxtbx A = UB at φ = 0, n×3×3),
  `unit_cell`, `crystal_scale`, `wavelength` and `hit`.
- `output.experiments` (`sim.expt`): the import of the NeXus file with the true
  crystal(s) attached. Rotation has one crystal. Stills have one experiment per hit,
  with its own beam when the wavelength jitters. Identifiers are UUIDs derived from
  the seed.
- `output.reflections` (off by default): a `.refl` of every predicted observation:
  `miller_index`, `id`, `panel`, `xyzcal.px` (DIALS frame coordinates: z is
  `(φ − start)/width` for rotation, the image index + 0.5 for stills),
  `intensity.sim.value` (expected photons over the whole observation), `partiality`,
  `d`.

## 5. Performance

Work is split by image across rayon threads, and frames are written in order, batch by
batch. A rotation sweep predicts once per batch of 32 frames, by φ window. Stills
predict per image over the whole P1 list. The background λ and its thresholds are
computed once. Per pixel, drawing costs a quarter of a Philox call and a compare; then
comes the bitshuffle/LZ4 encode. The encoder's `shuffle` was rewritten as a
one-pass gather/transpose/scatter, checked bit-identical against the staged port.

Measured (2026-12-10, 28-core x86-64, 9S04 cell 164 × 88 × 117 Å, u32):

| Run | Frames/s |
|---|---|
| Rotation, Eiger2 4M, 0.1°, 900 frames | 58 |
| Stills, Eiger2 16M, ~10k predicted reflections/frame, 28 threads | 24 |
| Stills, Eiger2 16M, 8 threads | 15 |

What remains is spread out: the pixel loop (memory-bound: ~13 B/pixel of maps), the
encode (~20%) and Philox (~12%). Next steps, if needed: a SIMD Philox (4 lanes
already line up with 4 pixels), SIMD shuffle for the encode, and splitting a frame's
pixel loop across threads when there are fewer images than cores.

## 6. Validation and open points

Tests (`cargo test -p quicken-sim`): the Random123 known-answer vectors for Philox, the
mean and variance of both Poisson samplers, footprint normalisation, symmetry expansion
and consistent filling, calibration monotonicity, thread-count independence and the
pinned checksums.

Against DIALS (dials-dev20261121), on 9S04's refined model and data
(`/dls/mx-scratch/mep23677/hdrmx/9S04/data/structure`), 2026-12-10:

- **Rotation, MTZ (F-obs), 50 × 0.1°, Eiger2 4M at 150 mm.** `dials.import` gives
  the written geometry. With the known cell, `dials.index` indexes 98% of the strong
  spots. The refined cell is within 0.003 Å of the truth, and `U` within 0.015°.
- **Rotation, 900 × 0.1°, the default `cc_half_resolution = 2.0`.** `dials.find_spots`
  → `index` → `refine` → `integrate` → `scale` gives a CC½-fit resolution limit of
  **1.93 Å**, with CC½ 0.67, 0.47, 0.26 and 0.12 in the shells around 2 Å, and a smooth
  fall into noise beyond. DIALS' profile fitting does a little better than the
  summation estimate the calibration assumes.
- **Stills, 200 frames, hit rate 0.8, Eiger2 16M, with ice rings.** `dials.import`,
  `find_spots` and `ssx_index` (with the known cell) index 158 of the 159 hits and no
  blank frames. Median misorientation from the truth is 0.009° (max 0.04°). The cells
  agree with each crystal's own varied true cell to 0.07% (median).
- **PDB input** (F_calc + bulk solvent with Sasaki f′/f″) runs and gives anomalous
  intensities. Not yet taken through DIALS.

Open:

- The stills calibration is not yet checked against DIALS' merged CC½ (xia2.ssx).
- Not modelled (candidates): radiation damage (per-frame B), multiple lattices per
  still, absorption, detector point spread and parallax, centric statistics in the
  filled intensities, data split over several files (`_data_00000N.h5` with VDS), and
  per-image wavelengths in the NeXus file.
- Short sweeps leave few repeated reflections for the calibration. `quicken sim` warns
  below 200, and stops below 10.

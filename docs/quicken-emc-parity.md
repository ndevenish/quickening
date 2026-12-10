# `quicken emc` parity and measurement record

The record for the [EMC plan](quicken-emc-plan.md): what each packet measured, how, and
against what. Bulk data stays out of Git.

## Packet 0: feasibility census (2026-12-07)

### Setup

On the GH200 (`aarch64`, 72 Grace cores, 573 GiB host memory, one GH200 480GB GPU):

| What | Where |
|---|---|
| albion raw data (copied from the Mac) | `~/data/i24_albion_ssx/` |
| `lysozyme_ssx_25keV` (`dials.data get`, also `lysozyme_ssx_processed`) | `~/data/dials_data/` |
| DIALS references, regenerated here | `~/data/quicken_ref/{albion_ssx,lysozyme_ssx}/` |
| Census outputs | `~/data/emc_census/` |

The DIALS references are new, made by DIALS 3.dev.1591-gefc16a8bd (local build in
`~/dist`), not copied from the Mac:

```bash
dials.import <nxs> convert_stills_to_sequences=True output.experiments=imported.expt
dials.find_spots imported.expt nproc=32
dials.ssx_index imported.expt strong.refl unit_cell=<cell> space_group=<sg> nproc=32
```

- **albion**: `unit_cell=51.07,51.07,51.07,90,90,90 space_group=I23` (validation §2).
  462 of 1600 images index. The Mac's 268 was without a cell.
- **lysozyme**: `unit_cell=79.1,79.1,37.9,90,90,90 space_group=P43212`. 41 of 1000
  images index, though 820 have ≥ 30 strong spots. That is a property of the data, not
  of the geometry. `lysozyme_ssx_processed` (xia2.ssx) integrated only 21 crystals, with
  a refined beam centre within 1 px of the header in x. `quicken screen`'s fitted centre
  (11.5 px off in y) indexed nothing.

The census itself:

```bash
quicken screen <nxs> output.table=<name>_screen.parquet
cargo build --release --example emc_census
target/release/examples/emc_census --nproc 32 --screen <name>_screen.parquet \
    <quicken_ref>/imported.expt <name>.csv <name>.json
dials.python tools/emc/census_budget.py <name>.csv <name>.json <quicken_ref>/indexed.expt \
    --a-max <a> --laue-order <|G|> [--d-min 2.0 --d-global 3.0]
```

`emc_census` (`crates/quicken/examples/emc_census.rs`) counts each frame's usable pixels
by resolution shell at the pixel centre. "Usable" means the Nexus pixel mask, the
panel's mask rectangles and the trusted range, as `find_spots` uses them. It counts
photons, non-zero pixels ("entries", the sparse store's rows and the score's cost) and
pixels with ≥ 2 counts. It reads both datasets in ~2 s on 32 threads. **Check**: on
albion frames 0, 283, 1599 and lysozyme frames 0, 98, the photon sums and non-zero
counts equal dxtbx's `get_raw_data` over `get_mask`, exactly. `census_budget.py` joins
DIALS' indexed images and `screen`'s `n_spots` (the same hit counts as DIALS'
`strong.refl`: 693 vs 693 on albion, 814 vs 820 on lysozyme) and evaluates the
[Budgets](quicken-emc-plan.md#budgets) model.

### Photons per frame

Classes: *indexed* by `dials.ssx_index`; *hit*, ≥ 30 `screen` spots but not indexed;
*weak*, 1–29 spots; *blank*, 0 spots. "Entries" are non-zero pixels.

**albion** (I24, Eiger2 9M, λ = 0.62 Å, 9.45·10⁶ usable pixels, to 1.35 Å; cell
51.07 Å, I23, |G| = 12):

| Class | Frames | Entries ≤ 3 Å, median (mean) | Entries ≤ 2 Å, median (mean) | Photons ≤ 2 Å, median | Multi-count entries |
|---|---|---|---|---|---|
| indexed | 462 | 96 288 (91 752) | 185 164 (179 685) | 302 991 | 3.6 % |
| hit, not indexed | 256 | 96 856 (95 553) | 184 482 (182 881) | 260 448 | 3.1 % |
| weak | 419 | 38 603 (43 557) | 59 784 (68 277) | 60 525 | 0.9 % |
| blank | 463 | 37 417 (37 601) | 57 422 (57 757) | 57 788 | 0.6 % |

| d (Å) | ∞–10 | 10–6 | 6–4 | 4–3 | 3–2.5 | 2.5–2 | 2–1.75 | 1.75–1.5 | 1.5–1.25 |
|---|---|---|---|---|---|---|---|---|---|
| M_pix | 240 755 | 452 142 | 827 495 | 1 257 978 | 1 259 353 | 2 469 220 | 1 727 288 | 1 051 125 | 168 777 |
| entries, mean of non-blank | 9 248 | 14 081 | 22 301 | 29 218 | 24 612 | 39 890 | 24 140 | 12 911 | 2 233 |
| entries / M_pix | 0.038 | 0.031 | 0.027 | 0.023 | 0.020 | 0.016 | 0.014 | 0.012 | 0.013 |

**lysozyme_ssx_25keV** (I24, CdTe Eiger2 9M, λ = 0.50 Å, 9.45·10⁶ usable pixels, to
1.27 Å; HEWL 79.1 Å, P4₃2₁2, |G| = 8):

| Class | Frames | Entries ≤ 3 Å, median (mean) | Entries ≤ 2 Å, median (mean) | Photons ≤ 2 Å, median | Multi-count entries |
|---|---|---|---|---|---|
| indexed | 41 | 408 516 (409 845) | 790 147 (795 623) | 864 616 | 8.0 % |
| hit, not indexed | 779 | 419 004 (421 549) | 810 303 (819 983) | 890 681 | 8.1 % |
| weak | 180 | 341 782 (371 980) | 612 275 (700 005) | 651 395 | 7.3 % |
| blank | 0 | | | | |

| d (Å) | ∞–10 | 10–6 | 6–4 | 4–3 | 3–2.5 | 2.5–2 | 2–1.75 | 1.75–1.5 | 1.5–1.25 |
|---|---|---|---|---|---|---|---|---|---|
| M_pix | 221 109 | 418 600 | 752 279 | 1 132 579 | 1 148 303 | 2 159 999 | 1 796 064 | 1 370 812 | 454 407 |
| entries, mean of non-blank | 38 064 | 68 335 | 124 862 | 180 886 | 151 494 | 233 748 | 144 377 | 88 991 | 26 540 |
| entries / M_pix | 0.172 | 0.163 | 0.166 | 0.160 | 0.132 | 0.108 | 0.080 | 0.065 | 0.058 |

What this says:

- **Frames are background-dominated, as the plan feared, and by far more.** [Lan] had
  3000 photons per frame, and the plan assumed 10⁴ to 2 Å. albion has 1.4·10⁵ entries per
  non-blank frame and lysozyme 8·10⁵: 14× and 80× the assumption.
- **The background floor is measurable on albion.** Blank frames, with no crystal, carry
  5.8·10⁴ entries to 2 Å, almost all single photons. Weak frames carry only ~10⁴ more,
  and hits ~1.2·10⁵ more (Bragg, diffuse and solvent scatter together). So ~85 % of a
  weak frame's photons are the blank-frame background.
- **Lysozyme is not sparse.** 8–17 % of pixels are non-zero to 3 Å, so the sparse store
  saves only ~10× over a dense frame. It has no blank frames to separate the background.
- **Entries ≈ photons.** Multi-count entries are 1–8 %, so the (`u32`) single-photon
  list dominates the store.

### Free HBM

`nvidia-smi` on 2026-12-07: 97 871 MiB total, 89 084 MiB used by other processes (two
vLLM engines and a Python process), 8 196 MiB free. That load is temporary: the plan
assumes the whole 96 GB (Decision 6).

### Photon store size

Sorted non-zero pixel indices, delta-coded as LEB128 varints, plus 2 B per entry with
counts ≥ 2: **1.15 B per entry** on albion frames 0, 283, 500, 1000, 1599 and
lysozyme frames 0, 98, 300, 600, 900 (from `get_raw_data` over `get_mask`), against
4 B for `u32`. At 10⁶ frames that is ~160 GiB albion-like (fits the 480 GB LPDDR5X) and
~0.9 TiB lysozyme-like (NVMe). `/scratch-nvme` (a Samsung PM9A3, 894 GB) is not writable
by this user, so its read rate was not measured.

### Budgets with the measured numbers

The packet 0 projection used 10¹² p·o/s. The current plan uses the
[Packet 5 measurements](#packet-5-gpu-kernels). Each entry is scored once per orientation. M_data counts the
non-blank frames: albion 1137, lysozyme 1000. n_g = ⌈1.5 a/3 Å⌉, n_f = ⌈3.8 a/2 Å⌉,
n_c = 0.4 n_f, N_p = 100.

| | albion (n_g = 26, (n_c, n_f) = (39, 98)) | lysozyme (n_g = 40, (60, 151)) |
|---|---|---|
| N to 3 Å / to 2 Å | 7.5·10⁴ / 1.4·10⁵ | 4.1·10⁵ / 8.0·10⁵ |
| M_rot at n_g / n_f (fundamental zone) | 7.3·10⁴ / 3.9·10⁶ | 4.0·10⁵ / 2.2·10⁷ |
| Global iteration, this dataset | 6.2·10¹² p·o, 6 s | 1.6·10¹⁴, 2.7 min |
| Local iteration, this dataset | 2.5·10¹¹, 0.25 s | 1.3·10¹², 1.3 s |
| Full-detector S_j at n_f (each of S_j and the denominator) | 2.6·10¹³, 26 s | 1.3·10¹⁴, 2.1 min |
| Memory, this dataset: photons, P, model per volume | 0.6 GiB, 13 MiB, 33 MiB (206³) | 3.1 GiB, 12 MiB, 120 MiB (318³) |
| Global iteration at 10⁶ frames | 5.5·10¹⁵, 1.5 h (25 min at d_g = 4 Å) | 1.6·10¹⁷, 46 h |
| Local iteration at 10⁶ frames | 2.2·10¹⁴, 3.7 min | 1.3·10¹⁵, 21 min |
| Memory at 10⁶ frames: photons, P | 527 GiB, 12 GiB | 3.1 TiB, 12 GiB |

### Go/no-go for one GH200

- **Go for the datasets in hand.** At 10³ frames everything fits in HBM, even in the
  8 GiB free that day: photons 0.6–3 GiB, posteriors and three model volumes < 0.5 GiB. An iteration
  costs seconds to minutes at the assumed rate, and the full-detector S_j and
  denominator terms, not the data term, set the local stage's time.
- **At 10⁶ frames: go for albion-like frames, conditional for lysozyme-like ones.**
  First recorded as a no-go for storage; revised the same day. Streaming a compressed
  store frames-outer, one read per iteration, removes the storage limit (plan
  [GPU kernels](quicken-emc-plan.md#gpu-kernels)). What remains is compute. A global
  iteration over every frame takes 1.5 h (albion-like) or 46 h (lysozyme-like); [Lan]'s
  was 2.6·10¹⁵ p·o, on CPUs. A global stage on 10⁵ frames at 4 Å takes 2.5 min or
  65 min per iteration, and the local stage on all 10⁶ takes 3.7 or 21 min. That
  schedule is feasible on one GH200, with lysozyme-like runs taking hours to a day.
  Taking the background out of the score (plan Decision 5) is a further speed-up, not a
  requirement. **Superseded for the normal case by the galileo census below.**

### galileo: the normal case (2026-12-07)

galileo (Decision 4 of the plan) is a 25 600-frame I24 collection, the size of a usual
synchrotron SSX dataset: Eiger2 9M, λ = 0.7085 Å, P2₁2₁2₁, 54 × 94 × 100 Å, data in
`~/galileo` (`~/data/galileo` links to it), cell and space group in its `galileo.yaml`.

```bash
quicken import ~/galileo/galileo_193.nxs        # in ~/data/emc_packet9/galileo/hits
quicken screen ~/galileo/galileo_193.nxs output.table=galileo_screen.parquet
target/release/examples/emc_census --nproc 64 --screen galileo_screen.parquet \
    imported.expt galileo.csv galileo.json
python tools/emc/census_budget.py galileo.csv galileo.json indexed.expt \
    --a-max 100 --laue-order 4 --d-min 2.0 --d-global 4.0 --frames 25600
```

The census takes 23 s and `screen` 58 s. `indexed.expt` is `quicken index` on the
5849 frames with ≥ 30 spots: 3343 index.

| Class | Frames | Entries ≤ 4 Å, median | Entries ≤ 2 Å, median | Photons ≤ 2 Å, median | Multi-count entries |
|---|---|---|---|---|---|
| indexed | 3343 | 1 181 212 | 4 464 976 | 10 364 803 | 66.1 % |
| hit, not indexed | 4860 | 1 180 378 | 4 452 650 | 10 280 156 | 65.7 % |
| weak (1–29 spots) | 17 397 | 1 176 521 | 4 427 897 | 10 098 431 | 64.6 % |
| blank (0 spots) | 0 | | | | |

| d (Å) | ∞–10 | 10–6 | 6–4 | 4–3 | 3–2.5 | 2.5–2 | 2–1.75 | 1.75–1.5 | 1.5–1.25 |
|---|---|---|---|---|---|---|---|---|---|
| M_pix | 199 725 | 380 286 | 698 288 | 1 057 653 | 1 112 051 | 2 113 321 | 1 863 730 | 1 561 342 | 467 737 |
| entries, mean | 183 380 | 349 573 | 643 010 | 950 428 | 880 994 | 1 394 947 | 953 068 | 682 796 | 193 044 |
| entries / M_pix | 0.918 | 0.919 | 0.921 | 0.899 | 0.792 | 0.660 | 0.511 | 0.437 | 0.413 |

- **The frames are dense, not sparse.** 90 % of the pixels to 3 Å are non-zero, and the
  mean background is 1.36 counts per usable pixel (`screen`). There are 32× albion's
  entries per hit and 5.5× lysozyme's. Every frame has at least one spot.
- **The Bragg signal is a few per cent of the photons.** Indexed frames carry 2.6 %
  more photons to 2 Å than weak ones.
- **Spot widths** (`screen`, hits): median FWHM 2.0 px (radial 1.8, tangential 2.0),
  7.6·10⁻⁴ Å⁻¹ at 3.8·10⁻⁴ Å⁻¹ per pixel. The plan's default patch radius,
  r_p = 0.35/a_max = 0.0035 Å⁻¹, is 4.6× that FWHM.

Budgets for all 25 600 frames at the packet 5 rates, today's score (every entry,
every orientation searched), n_g = 38 at 4 Å, (n_c, n_f) = (76, 190) at 2 Å, |G| = 4:

| Stage, per iteration | M_rot | Pairs | Time |
|---|---|---|---|
| global, n_g | 6.9·10⁵ | 2.1·10¹⁶ | 10 d |
| local (n_c, n_f), N_p = 100 | 1.6·10³ per frame | 1.8·10¹⁴ | 2.1 h |
| full-detector S_j at n_f | 8.6·10⁷ | 4.8·10¹⁴ | 2.9 h |
| full-detector denominator at n_f | 8.6·10⁷ | 4.8·10¹⁴ | 2.2 h |

Memory: photons 556 GiB in the sparse layout, model 401³ = 0.24 GiB per volume. The
full-detector rows depend on the cell and d_min, not on the photons.

**Extraction.** `emc_extract` keeps every frame in memory until it writes the store.
On galileo to 2 Å it reached 303 GB resident in 3 min with 226 GB free, and was
stopped. A 200-frame extract took 6.4 s, peaked at 11.6 GB and wrote 6.1 GB: 30 MB
per frame on disk, against 5.6 MB for one byte per pixel.

**Pixels inside the lattice patches** (`tools/emc/patch_footprint.py`, 6 random
orientations, no mask):

| d_min (Å) | r_p (Å⁻¹) | Pixels to d_min | In patches | Fraction | Reflections | Pixels per reflection |
|---|---|---|---|---|---|---|
| 4 | 0.0035 | 1 406 726 | 127 825 | 0.0909 | 714 | 179 |
| 4 | 0.00175 | 1 406 726 | 16 096 | 0.0114 | 347 | 46 |
| 4 | 0.001 | 1 406 726 | 3048 | 0.0022 | 199 | 15 |
| 2 | 0.0035 | 6 059 042 | 548 410 | 0.0905 | 2806 | 195 |
| 2 | 0.00175 | 6 059 042 | 68 019 | 0.0112 | 1380 | 49 |
| 2 | 0.001 | 6 059 042 | 12 593 | 0.0021 | 780 | 16 |

The fraction grows as r_p³: reflections ∝ r_p, pixels per reflection ∝ r_p². These
are pixels whose own q lies within r_p. The model interpolates trilinearly, so W is
non-zero wherever any of a pixel's 8 stencil voxels is free, and the voxel adds a
margin. `--step` counts that way (3 orientations; 0.0025 Å⁻¹ is today's 0.25/a_max):

| Voxel (Å⁻¹) | r_p (Å⁻¹) | Fraction to 4 Å | Fraction to 2 Å | Pixels per reflection, 2 Å |
|---|---|---|---|---|
| 0.0025 | 0.0035 | 0.322 | 0.322 | 384 |
| 0.0025 | 0.00175 | 0.080 | 0.080 | 150 |
| 0.0025 | 0.001 | 0.029 | 0.031 | 128 |
| 0.001 | 0.00175 | 0.031 | 0.031 | 82 |
| 0.001 | 0.001 | 0.0080 | 0.0080 | 33 |
| 0.0005 | 0.00175 | 0.020 | 0.020 | 67 |
| 0.0005 | 0.001 | 0.0049 | 0.0048 | 25 |

On today's grid a patch-only pass saves 3–35×. With a voxel of about r_p/2 the saving
approaches the r_p³ rate. A dense grid at 0.0005 Å⁻¹ would be ~2000³ voxels (32 GB per
f32 volume); patch storage holds ~30 voxels per reflection at r_p = 0.001 Å⁻¹.

**The orientation sampling sets a floor on r_p.** The nearest sample is up to
δθ ≈ 0.944/n from a frame's true orientation, which moves a reflection by up to δθ·|q|.
A patch must cover that as well as the spot, so r_p(q) = r₀ + κ·δθ·|q|. With
r₀ = 0.001 Å⁻¹ and a 0.0005 Å⁻¹ voxel (`--blur κ·0.944/n`, 2 orientations):

| Order n | δθ (rad) | Fraction to 4 Å, κ = 0.5 / 1 | Fraction to 2 Å, κ = 0.5 / 1 |
|---|---|---|---|
| 38 (global n_g) | 0.025 | 0.098 / 0.377 | 0.381 / 0.816 |
| 76 (n_c) | 0.012 | 0.032 / 0.098 | 0.100 / 0.381 |
| 190 (n_f) | 0.005 | 0.013 / 0.024 | 0.024 / 0.067 |

So the per-iteration times of the budget above become:

| Stage | Today | Patch-only, κ = 0.5 | κ = 1 |
|---|---|---|---|
| global, n_g = 38, 4 Å | 10 d | 24 h | 3.8 d |
| local (76, 190), 2 Å | 2.1 h | 3.0 min | 8.4 min |
| S_j at n_f, 2 Å | 2.9 h | 4.2 min | 12 min |
| denominator at n_f, 2 Å | 2.2 h | 3.2 min | 8.8 min |

Both assume a pixel in a patch costs what a scored entry costs today. Coarser sampling
does not help the global stage: M_rot falls as n³ but the fraction rises towards 1, and
M_rot × fraction is smallest at the coarsest order. The global stage has to search
fewer orientations per frame instead. The radial width of the spots (Ewald offset,
mosaicity, cell spread × |q|), which sets r₀, is not visible on the detector and is not
yet measured.

**Go/no-go: no-go for today's design on the normal case.** The sparse store does not
fit, and a global iteration takes days. Patch-only work, on a patch-stored model with
voxels finer than the spots, brings the local stage and the detector passes to
minutes. The global stage still takes about a day per iteration over every frame. It
needs a restricted search: spot-matched candidates, priors for the indexed frames,
a frame subset, or binned pixels at lower resolution.

**Spot-matched candidates** (frames 1–1000, extracted to 4 Å in 12 s, 8.6 GB; defaults
of the [chance-rate criterion](#candidate-criterion-chance-rate-threshold-and-q-dependent-radius)):

```bash
emc_extract --d-min 4.0 --images 1-1000 imported.expt sub1000_4A.h5
emc_candidates --cell 54,94,100,90,90,90 --space-group P212121 --n 70 --r-p 0.001 \
    --kappa 0.5 --false-rate 10 --screen galileo_screen.csv sub1000_4A.h5 indexed.expt
```

| Frames | With any candidate | Candidates per frame, median (p90) |
|---|---|---|
| indexed (80) | 80, all with the indexed orientation within δθ | 47 (229) |
| hit, not indexed (91) | 77 | 6 (30), over all non-indexed frames with any |
| weak (829) | 73 (8.8 %) | as above |

Candidate peaks to 4 Å per frame: median 1, p90 21. On the whole collection, weak
frames without candidates are about 60 % of the frames (8.8 % of 17 397 weak frames
get candidates), and they need the full global search: about 15 h per iteration at
κ = 0.5. Most of them cannot be oriented at all at galileo's background, and the
matrix screen makes the global search over the rest cheap
([below](#orientability-and-the-matrix-screen-galileo)).

### Orientability and the matrix screen (galileo)

Can a global search orient galileo's frames at all, and can it be made cheap? Synthetic
frames on galileo's own detector table and background: each frame takes a real frame's
radial background profile and mask (frames 1–1000, extracted to 4 Å) and adds Poisson
Bragg photons from a sharp truth model (Gaussian peaks, σ = 3.2·10⁻⁴ Å⁻¹ on a
5·10⁻⁴ Å⁻¹ grid, heights from the hits' merged MTZ) at a random orientation. It is
scored against the whole P2₁2₁2₁ zone with the model `quicken emc` seeds from the same
MTZ (radius 0.35/a_max, default voxel), one iteration at β = 1, the scale held at the
true value. Ideal conditions: the right intensities, the right scale.

```bash
emc_orientability --cell 54,94,100,90,90,90 --space-group P212121 --mtz ../hits/merged.mtz \
    --order 25 --d-min 6 --frames 32 --targets 300,1000,3000 --rescore 1000 sub1000_4A.h5
```

**How bright are real frames?** Summed intensities of the integrated indexed frames
(`integrated_1.refl`, summation) give the Bragg photons per indexed frame: p10/p50/p90 =
1439/4477/14 731 to 6 Å, 3368/9412/28 641 to 4 Å, 5104/14 629/43 583 to 2 Å. The
screen's spot photon totals put weak frames (1–29 spots) at a median of 630 against
9758 for hits (p90 2335): 6.5 % of a hit's at the median and 24 % at p90. A typical weak
frame therefore carries about 300 Bragg photons to 6 Å, and the brightest tenth about
1000.

**Exact search.** MAP within δθ of the truth (modulo the Laue group), and the median
posterior mass within 2δθ:

| d_min, order (samples) | background photons per frame | Bragg photons | MAP within δθ | mass within 2δθ |
|---|---|---|---|---|
| 6 Å, 25 (195 375) | 1.47·10⁶ | 30 / 100 / 300 | 0/32 each | 0 |
| | | 1000 | 12/32 | 0.024 |
| | | 3000 | 30/32 | 1.000 |
| 4 Å, 38 (685 995) | 3.35·10⁶ | 30 / 100 / 300 / 1000 | 0/16 each | 0 |
| | | 3000 | 14/16 | 1.000 |

Below about 1000 Bragg photons to 6 Å, or 1000–3000 to 4 Å, a frame cannot be oriented
against galileo's background even with the true model and scale. A typical weak frame
has about 300 to 6 Å (600 to 4 Å), the brightest tenth about 1000 (2300): most weak
frames are below the limit. It is an information limit, which no speed-up of the search
changes. 6 Å is the better global resolution for faint frames: a frame with 1000 Bragg
photons to 6 Å has about 2100 to 4 Å (the indexed frames' ratio), but the 4 Å search
also takes 2.3× the background, and fails where the 6 Å one recovers a third.

**Matrix screen.** With log(1 + x) ≈ x − x²/2 the score is
log w_j + φ·A_jk − ½φ²·B_jk − φ·S_jk, with A = Σ K·W/b, B = Σ K·W²/b² and S = Σ c·W
over the frame's unmasked pixels. A and B are products of an orientation × pixel matrix
of W with a pixel × frame matrix, so each W value serves every frame, and φ has the
closed-form optimum (A − S)/B. The screen ranks every sample; its top 1000 are rescored
with the exact score at the true scale. CPU, f32 accumulated in 1024-pixel blocks, same
frames as the exact search above:

| Bragg photons (6 Å) | φ | truth ranked 1 | ≤ 10 | ≤ 100 | ≤ 1000 | exact MAP in top 1000 | rescored MAP within δθ | rescored MAP = exact MAP |
|---|---|---|---|---|---|---|---|---|
| 300 | true / fitted | 0/32 | 0/32 | 2/32 | 4/32 | 32/32 | 0/32 | 32/32 |
| 1000 | true | 12/32 | 22/32 | 24/32 | 27/32 | 32/32 | 12/32 | 32/32 |
| 1000 | fitted | 13/32 | 22/32 | 24/32 | 27/32 | 32/32 | 12/32 | 32/32 |
| 3000 | true | 31/32 | 32/32 | 32/32 | 32/32 | 32/32 | 30/32 | 32/32 |
| 3000 | fitted | 30/32 | 32/32 | 32/32 | 32/32 | 32/32 | 30/32 | 32/32 |

The screen followed by exact rescoring of its top 1000 picks the exact search's MAP on
every frame (96/96), and the screen's own rank 1 recovers as many frames as the exact
search. With `--bf16` (W, W², K/b and K/b² rounded to bf16, as tensor cores take them)
the ranks are identical. The fitted φ does as well as the true one.

Cost: 3.6·10¹² pairs (orientation × pixel × frame) in 66 s on the CPU's 72 cores,
5.5·10¹⁰ per second, shared with a GPU job, plus 8 s for the exact rescoring. The exact
GPU search of the same frames took 270–600 s per row (sharing the GPU), at
1.15·10¹⁰ pairs per second for score, scale fit and update together. A plain CPU
loop beats it because W is interpolated once per orientation and pixel instead of once
per frame.

At 4 Å (the same 16 frames as the exact search there, order 38, `--screen-only`, so
recovery is compared by count rather than frame by frame), the screen ranks the truth
first on 0/16 frames at ≤ 1000 Bragg photons and 14/16 at 3000, and rescoring its top
1000 recovers 14/16, as the exact search did; at 1000 photons the truth is in the top
1000 on 5/16 frames. 1.4·10¹³ pairs per photon level took 435 s on the CPU,
3.2·10¹⁰ per second, against about 20 min for the exact GPU search of the faint levels.

Not yet tested: a learned model and a fitted scale through the exact rescoring, frames
as bright as the hits (about 9400 Bragg photons to 4 Å, where x − x²/2 is least
accurate), and binned pixels.

## Packet 1: sparse frames and detector table (2026-12-07)

Crate `quicken-emc` (`crates/emc`): the detector table (`detector.rs`), the radial
background (`background.rs`), candidate peaks (`peaks.rs`), the frame store
(`store.rs`, layout in [formats §8](formats.md#8-emc-frame-store-quicken-emc)) and
extraction (`extract.rs`), which does all of a frame in one pass after decoding.

```bash
cargo build --release -p quicken-emc --examples
target/release/examples/emc_extract --nproc 32 <quicken_ref>/imported.expt ~/data/emc_frames/<name>.h5
python tools/emc/check_store.py <quicken_ref>/imported.expt ~/data/emc_frames/<name>.h5 \
    --frames 0,283,500,1000,1599 --sample 100000      # DIALS python (source ~/dist/dials)
target/release/examples/emc_peak_recall ~/data/emc_frames/<name>.h5 \
    <quicken_ref>/indexed.expt <quicken_ref>/indexed.refl
```

| | albion | lysozyme_ssx_25keV |
|---|---|---|
| Frames, table pixels | 1600, 9 454 133 | 1000, 9 454 152 |
| Extraction (32 threads), write | 6.4 s, 0.5 s | 5.4 s, 2.3 s |
| Entries per frame, median (mean) | 84 249 (146 176) | 1 064 063 (1 057 296) |
| Background iterations, median (max) | 3 (5) | 3 (6) |
| Candidate peaks per frame, median (mean) | 15 (64.3) | 110 (118.3) |
| Pixels masked as large clusters, mean per frame | 0 | 0.3 |
| Store size | 1.31 GB (4 B per entry, uncompressed) | |

Checks:

- **q against dxtbx.** 10⁵ random table entries per dataset: max |q − (unit(panel.get_pixel_lab_coord(x + ½, y + ½))/λ − s0)| = 4.4·10⁻¹⁶ Å⁻¹ (albion), 8.9·10⁻¹⁶
  (lysozyme), with dxtbx's parallax-corrected px→mm. Within the 10⁻¹² bar.
- **Photon totals.** The store's counts and non-zero entries per frame equal
  `get_raw_data` summed over `get_mask` (static mask and trusted range), exactly, on
  albion frames 0, 283, 500, 1000, 1599 and lysozyme frames 0, 98, 300, 600, 999.
- **Round trip.** `store::tests::round_trip`: write, read, equal (frames with and
  without peaks, an empty frame).
- **Background recovery.** `background::tests::recovers_radial_background`: a
  synthetic 400 × 400 detector, 40 bins, b at 0.006 (albion's level), 0.3 and 5
  photons per pixel with a radial modulation, plus 200 four-pixel spots of 30 counts
  each. Every bin's estimate is within 5σ of the truth (σ = √(b/Σc)), and the mean z²
  over the bins is < 2.2 (≈ 1 expected). At b = 0.006 the outlier threshold K_ε is 3
  counts.
- **Recall of DIALS' indexed spots** (a candidate peak's centroid within 2 px of the
  DIALS centroid), albion, the 20 648 indexed reflections on 462 frames:

  | Largest peak (outlier pixels) | Recall | Indexed spots inside masked large clusters |
  |---|---|---|
  | 10 ([Lan18]) | 0.033 | 19 866 |
  | 25 | 0.187 | 16 634 |
  | 50 | 0.442 | 11 110 |
  | 100 | 0.906 | 1 049 |
  | **200 (default)** | **0.957** | 0 |

  At 200 pixels, by resolution: ∞–6 Å 0.981, 6–4 0.981, 4–3 0.963, 3–2 0.973,
  < 2 Å 0.923; 0.918 within 1 px. 146 candidate peaks per indexed frame, 3.3 per
  indexed spot. Lysozyme (1028 indexed reflections on 41 frames): 0.953.

  [Lan18]'s 2–10 pixel peaks were on a PILATUS (172 µm pixels) and frames with
  ≤ 20 peaks. On albion's 75 µm Eiger most of the indexed (strongest) frames' spots
  have more than 25 pixels above K_ε = 3 counts, and none more than 200, so a
  10-pixel limit masks almost all of them.
  albion has no large non-Bragg clusters at all (nothing is masked at 200), so the
  default is 200.

## Packet 2: rotation sampling (2026-12-07)

`sampling.rs` (600-cell, weights, fundamental zone, Hilbert order, parent map, nearest
lookup, covering), `symmetry.rs` (dxtbx's B, the Laue group's Cartesian rotations),
`candidates.rs` (peak-lattice matching).

```bash
target/release/examples/emc_sampling --n 4,8,20,40 --randoms 1000000
target/release/examples/emc_sampling --space-group I23 --cell 51.07,51.07,51.07,90,90,90 \
    --n 4,8,20,40 --parents 39,98
target/release/examples/emc_sampling --space-group P43212 --cell 79.1,79.1,37.9,90,90,90 \
    --n 4,8,20,40 --parents 60,151
target/release/examples/emc_candidates --cell 51.07,51.07,51.07,90,90,90 --space-group I23 \
    --n 70 --min-matches 3 --r-p 0.001,0.002,0.003,0.005,0.008 \
    --screen ~/data/emc_census/albion_screen.parquet ~/data/emc_frames/albion.h5 <quicken_ref>/indexed.expt
```

### Sampling

Over all of SO(3), n = 4, 8, 20, 40: the count is 10(5n³ + n) exactly (3240, 25 680,
400 200, 3 200 400), Σw − 1 ≤ 7·10⁻¹², and the lightest/heaviest weight is 0.644
([L&E] C14). Covering radius from 10⁶ random rotations: max 0.981–0.991 δθ, mean
0.58 δθ, with δθ = 4/(nτ³) = 0.944/n.

**Fundamental zones.** The 600-cell's vertices are the binary icosahedral group 2I,
so the sample set is invariant under left multiplication by 2I. A Laue group that is
conjugate to a subgroup of the icosahedral rotations (1, 2, 222, 3, 32, 23) is made an
exact symmetry by rotating the samples by a fixed `u`. Groups with 4- or 6-fold axes
are not, and only their largest such subgroup is exact.

| Group | |G| | Exact for | Zone count × |G| / M_rot | Zone covering, max / δθ (mean; beyond δθ) | Expansion by G = full set |
|---|---|---|---|---|---|
| 2, 222, 3, 32 (unit test, n = 5) | 2–6 | |G| | 1 exactly | | yes |
| I23 (albion), n = 4…40 | 12 | 12 | 1.0000 | 0.980–0.987 (0.58) | yes, n = 4, 8, 20, 40 |
| P4₃2₁2 (HEWL), n = 8 / 20 / 40 | 8 | 4 | 0.998 / 1.001 / 1.000 | 1.27 / 1.26 / 1.21 (0.58; 2.2·10⁻³ / 4.9·10⁻⁴ / 2.7·10⁻⁴) | n/a |
| P6₁22, n = 20 | 12 | 6 | 1.000 | 1.26 (0.58; 7.5·10⁻⁴) | n/a |
| I432, n = 20 | 24 | 12 | 1.023 | 1.16 (0.58; 4.4·10⁻⁴) | n/a |

For the inexact groups the zone's weights are still normalised to Σw = 1, the mean
covering is unchanged, and the rotations farther than δθ from every sample are a
boundary layer: 3·10⁻⁴ of SO(3) at n = 40, shrinking as 1/n.

**Parent maps** (each fine sample's nearest coarse sample modulo G; brute-force
agreement in `sampling::tests::parents_are_nearest`):

| | (n_c, n_f) | Fine / coarse samples | Children per parent, min / median / max | Largest fine-to-parent angle | Time |
|---|---|---|---|---|---|
| albion, I23 | (39, 98) | 3 921 715 / 247 195 | 12 / 16 / 27 (mean 15.9) | 0.92 δθ(n_c) | 1.6 s |
| HEWL, P4₃2₁2 | (60, 151) | 21 525 160 / 1 350 513 | 7 / 16 / 27 (mean 15.9) | 1.25 δθ(n_c) | 6.5 s |

Every fine sample has exactly one parent. **Order**: samples are sorted along a 4D
Hilbert curve; the mean angle between consecutive samples is < 3 δθ
(`hilbert_order_is_local`), against ~2 rad in random order.

### Candidate orientations

Frames' candidate peaks with d ≥ 4 Å, matched at n = 70 (δθ = 13.5 mrad, [Lan18]'s
order); a peak matches within r_p of a reciprocal-lattice point the space group
allows. The DIALS orientation of each indexed frame (R = Uᵀ from `indexed.expt`) is
within 11.1 mrad of the nearest zone sample (max over frames, < δθ), which checks
the conventions.

**albion** (I23, 1 429 225 zone samples; peaks with d ≥ 4 Å per frame: median 4,
p90 15; 462 indexed frames, 256 other hits, 419 weak, 463 blank):

| min matches | r_p (Å⁻¹) | Indexed: DIALS within δθ of a candidate (2δθ) | Candidates per indexed frame, median (p90) | Other frames with any candidate: hit / weak / blank | Candidates per such frame, median (p90) | Time |
|---|---|---|---|---|---|---|
| 3 | 0.001 | 0.926 (0.996) | 20 (39) | 255/256, 25/419, 2/463 | 18 (75) | 1.1 s |
| 3 | **0.002** | **1.000** (1.000) | **381 (1487)** | 256/256, 242/419, 9/463 | 197 (2875) | 1.2 s |
| 3 | 0.003 | 1.000 (1.000) | 2212 (9342) | 256/256, 260/419, 9/463 | 884 (10 501) | 1.2 s |
| 3 | 0.005 | 1.000 (1.000) | 36 276 (93 532) | 256/256, 260/419, 9/463 | 13 529 (69 561) | 1.7 s |
| 3 | 0.008 | 1.000 (1.000) | 497 583 (780 987) | 256/256, 260/419, 9/463 | 311 896 (529 586) | 3.6 s |
| 5 | 0.001 | 0.173 (0.273) | 1 (4) | 81/256, 8/419, 0/463 | 1 (3) | 0.9 s |
| 5 | 0.002 | 1.000 (1.000) | 43 (76) | 256/256, 24/419, 1/463 | 49 (125) | 1.0 s |
| 5 | 0.003 | 1.000 (1.000) | 159 (392) | 256/256, 75/419, 1/463 | 179 (574) | 1.0 s |
| 5 | 0.005 | 1.000 (1.000) | 1461 (7876) | 256/256, 76/419, 1/463 | 1536 (6175) | 1.3 s |

At DIALS' own orientation a median of 11 peaks match within 0.001 Å⁻¹ and 14 within
0.002. With [Lan18]'s ≥ 3 matches, r_p = 0.002 Å⁻¹ finds every indexed frame's
orientation among a few hundred candidates (≈ 3·10⁻⁴ of the zone), and gives
candidates to all non-indexed hits and 58 % of weak frames. Blank frames almost never
get any, so under Decision 7 they take the full search.

**lysozyme** (P4₃2₁2, 2 144 176 zone samples; peaks with d ≥ 4 Å per frame: median 71,
p90 143; 41 indexed frames, 779 other hits, 180 weak):

| min matches | r_p | Indexed: DIALS within δθ of a candidate | Candidates per indexed frame, median (p90) | Other frames with any: hit / weak | Per such frame, median (p90) |
|---|---|---|---|---|---|
| 3 | 0.001 | 0.390 | 119 (484) | 778/779, 63/180 | 311 (1531) |
| 3 | 0.002 | 0.976 | 22 674 (75 289) | 779/779, 126/180 | 57 043 (252 540) |
| 3 | 0.003 | 1.000 | 307 054 (834 502) | 779/779, 130/180 | 691 049 (1 572 082) |
| 6 | 0.002 | 0.732 | 26 (522) | 756/779, 29/180 | 333 (4626) |
| 6 | 0.003 | 0.927 | 8144 (71 343) | 779/779, 69/180 | 51 239 (454 130) |
| 10 | 0.003 | 0.585 | 7 (710) | 713/779, 7/180 | 685 (23 218) |
| 15 | 0.003 | 0.341 | 0 (4) | 400/779, 0/180 | 8 (208) |

(13–14 s each.) Lysozyme's frames carry ~20× albion's peaks, and only a median of 10
of them (within 0.002 Å⁻¹) match the DIALS lattice at its own orientation: most are
other lattices or not Bragg peaks. So a fixed match count either admits chance
matches (10⁴–10⁵ candidates per frame) or loses the true orientation. [Lan18]'s
criterion assumed ≤ 20 peaks per frame.

### Candidate criterion: chance-rate threshold and |q|-dependent radius

Two changes to the matcher (`candidates.rs`). Peak i matches within
r_i = r_p + κ·δθ·|q_i|, since a sample up to δθ from the truth moves a peak by up to
δθ·|q|. The count is set per frame: a wrong orientation matches ~Poisson(μ) peaks
with μ = Σ (4/3)π r_i³ ρ (ρ the allowed lattice points per Å⁻³), and a frame needs
the smallest m ≥ 3 with M·P(X ≥ m) ≤ F, about F chance candidates per frame among
the M zone samples. Same runs as above (n = 70), with `--kappa K --false-rate F`.

**lysozyme** (41 indexed frames):

| κ | F | r_p | Matches needed, median (p90); μ | DIALS within δθ of a candidate | Candidates per indexed frame, median (p90) | Other frames with any: hit / weak |
|---|---|---|---|---|---|---|
| fixed ≥ 3 (above) | | 0.002 | 3; 0.56 | 0.976 | 22 674 (75 289) | 779/779, 126/180 |
| 0 | 1 | 0.001 | 5 (5); 0.07 | 0.195 | 1 (3) | 416/779, 37/180 |
| 0 | 1 | 0.002 | 8 (10); 0.56 | 0.659 | 3 (10) | 644/779, 54/180 |
| 0 | 1 | 0.003 | 13 (18); 1.90 | 0.732 | 3 (9) | 593/779, 38/180 |
| 0 | 10 | 0.001 | 4 (5); 0.07 | 0.293 | 3 (23) | 701/779, 63/180 |
| 0 | 10 | 0.002 | 7 (9); 0.56 | 0.780 | 8 (30) | 773/779, 84/180 |
| 0 | 10 | 0.003 | 12 (16); 1.90 | 0.829 | 10 (33) | 762/779, 68/180 |
| 0.5 | 1 | 0.001 | 9 (12); 0.72 | 0.780 | 3 (8) | 665/779, 63/180 |
| 0.5 | 1 | 0.002 | 14 (19); 2.20 | 0.683 | 4 (11) | 581/779, 41/180 |
| 0.5 | 1 | 0.003 | 20 (31); 5.01 | 0.341 | 1 (10) | 464/779, 12/180 |
| **0.5** | **10** | **0.001** | 8 (11); 0.72 | **0.805** | **9 (27)** | 772/779, 93/180 |
| 0.5 | 10 | 0.002 | 12 (18); 2.20 | 0.780 | 10 (33) | 768/779, 71/180 |
| 0.5 | 10 | 0.003 | 19 (28); 5.01 | 0.537 | 10 (22) | 731/779, 39/180 |
| 1 | 1 | 0.001 | 15 (22); 2.75 | 0.561 | 3 (9) | 536/779, 31/180 |
| 1 | 10 | 0.001 | 14 (20); 2.75 | 0.780 | 11 (29) | 756/779, 61/180 |
| 1 | 10 | 0.002 | 20 (32); 5.79 | 0.366 | 3 (25) | 705/779, 38/180 |

**albion** (462 indexed frames):

| κ | F | r_p | Matches needed, median (p90) | DIALS within δθ | Candidates per indexed frame, median (p90) | Other frames with any: hit / weak / blank |
|---|---|---|---|---|---|---|
| fixed ≥ 3 (above) | | 0.002 | 3 | 1.000 | 381 (1487) | 256/256, 242/419, 9/463 |
| 0 | 10 | 0.002 | 3 (3) | 1.000 | 270 (539) | 256/256, 242/419, 9/463 |
| 0 | 10 | 0.003 | 3 (4) | 1.000 | 325 (654) | 256/256, 260/419, 9/463 |
| **0.5** | **10** | **0.001** | 3 (4) | **1.000** | **122 (375)** | 256/256, 249/419, 9/463 |
| 0.5 | 10 | 0.002 | 4 (5) | 1.000 | 238 (526) | 256/256, 259/419, 8/463 |
| 0.5 | 1 | 0.001 | 3 (4) | 1.000 | 100 (247) | 256/256, 247/419, 9/463 |

The default is now κ = 0.5, r_p = 0.001 Å⁻¹, F = 10. The chance-rate threshold
removes lysozyme's chance candidates (22 674 → 9 per indexed frame) and keeps the
DIALS orientation on 81 % of its indexed frames (from 98 % with the chance
candidates). On albion it changes nothing that mattered: every orientation is kept,
with a third of the candidates. Albion's remaining ~100 candidates are the samples
around the true orientation, not chance. The |q| term helps when r_p is small and
hurts when it is large (μ grows as r³). The lost 19 % on lysozyme are frames where
DIALS' lattice explains too few of the peaks (median 10 of 71, and the threshold
is 8): no peak-count threshold separates those from chance. Under Decision 7 they
take the full search.

6 of the 41 indexed frames (15 %) have candidates but none near DIALS' orientation
(`emc_candidates ... --kappa 0.5 --false-rate 10 --r-p 0.001 --diagnose`). For the
best candidate and for DIALS' orientation, "refined" is the most matches over 20 000
rotations within δθ of it, with the same radii. "Chance" is the number of orientations
expected to reach that count by chance over the zone and those trials (≪ 1: not
chance; conservative, as the local trials are correlated).

| Image | Peaks | Needed (μ) | Best candidate: matches, refined (chance) | Its angle to DIALS | DIALS: matches, refined (chance) |
|---|---|---|---|---|---|
| 371 | 71 | 8 (0.76) | 13, 14 (5·10⁻³) | 1010 mrad | 11, 13 (0.1) |
| 381 | 49 | 7 (0.48) | 10, 10 (5) | 1440 mrad | 6, 7 (3·10⁴) |
| 519 | 32 | 6 (0.31) | 6, 6 (4·10⁴) | 902 mrad | 6, 7 (2·10³) |
| 786 | 33 | 6 (0.39) | 9, 9 (20) | 1079 mrad | 6, 6 (2·10⁵) |
| 855 | 50 | 7 (0.50) | 8, 8 (3·10³) | 1046 mrad | 11, 11 (0.3) |
| 971 | 12 | 5 (0.14) | 6, 6 (4·10²) | 1199 mrad | 2, 2 (4·10⁸) |

- **A second lattice: image 371.** Its best candidate gains a match on refinement
  (14) and no chance accounts for it. DIALS' lattice is as strong (13), 1 rad away:
  two crystals.
- **The true orientation lost to sampling: 371 and 855.** At DIALS' own orientation
  11 peaks match against a threshold of 8 and 7, but the nearest zone sample, up to
  δθ away, falls below it. A local refinement of near-threshold orientations would
  recover these.
- **DIALS' lattice barely visible within 4 Å: 381, 519, 786, 971** (2–7 matches,
  consistent with chance). DIALS indexed these on spots beyond 4 Å. Their candidates
  are chance matches, as F = 10 allows.

### Zone weights (Monte Carlo)

`emc_sampling --mc-weights 8,30000000`: 3·10⁷ random rotations reduced into the
zone, each assigned to its nearest sample modulo G, at n = 8. Each sample's count
against its weight. "Boundary" samples are those that some rotation in the zone
reaches only through a g ≠ 1. z² = 1 is counting noise alone.

| Group | Samples per … | Interior: rms rel. error (max), z² | Boundary: samples, rms rel. error (max), z² |
|---|---|---|---|
| SO(3) | 1168 | 0.033 (0.20), 1.21 | none |
| I23 (exact) | 14 019 | 0.017 (0.11), 3.6 | 519 of 2140: 0.016 (0.12), 3.5 |
| P4₃2₁2 | 9360 | 0.031 (0.30), 8.7 | 702 of 3205: 0.144 (0.48), 196 |
| P6₁22 | 14 019 | 0.031 (0.21), 13 | 674 of 2140: 0.137 (0.46), 263 |
| I432 | 28 436 | 0.040 (0.15), 45 | 353 of 1055: 0.151 (0.38), 660 |

[L&E]'s weights approximate the Voronoi volumes to ~1.5 % rms (the excess over
counting noise for SO(3) and I23). In the inexact zones, the boundary samples' weights
are off by ~15 % rms and up to ~50 %, and the interior ones by ~3 %. The boundary is
a layer about one sample thick, so its share of the zone falls as 1/n: 22–33 % here
at n = 8, a few % at the n_f of the local stage.

### Candidate local refinement

The matcher now fits a small rotation to samples within two matches of the
threshold, using their matched reciprocal-lattice points as correspondences.
It bounds the fit by δθ, then recounts at r_p and returns the original sample
index if the fit qualifies. With F set, it runs the same search on one
deterministically scrambled copy of each frame's peaks, preserving each |q|.
It raises the Poisson threshold until at most F samples qualify on that copy.
This measures the chance budget on the scrambled control.

Repeat the candidate runs above at n = 70 with `--kappa 0.5 --false-rate 10`.
Add `--refine` for the calibrated fit. Recall counts indexed frames with a
candidate within δθ modulo the Laue group.

| Dataset | r_p (Å⁻¹) | Local fit | Indexed recall | Candidates per indexed frame, median (p90) | Other frames with any candidate, hit / weak / blank |
|---|---|---|---|---|---|
| albion | 0.001 | off | 462/462 | 122 (375) | 256/256, 249/419, 9/463 |
| albion | 0.001 | on | 462/462 | 115 (313) | 256/256, 249/419, 9/463 |
| albion | 0.0007 | off | 462/462 | 182 (349) | 256/256, 228/419, 9/463 |
| albion | 0.0007 | on | 462/462 | 136 (275) | 256/256, 228/419, 9/463 |
| lysozyme | 0.001 | off | 33/41 | 9 (27) | 772/779, 93/180, — |
| lysozyme | 0.001 | on | 33/41 | 9 (27) | 772/779, 93/180, — |

At the default radius, refinement reduced albion's candidate counts while
preserving indexed recall and weak-frame coverage. At the tighter radius,
indexed recall was already complete without refinement, and both runs had fewer
weak frames with candidates. Lysozyme's aggregate recall stayed at 33/41, below
the projected 85–88%. Refinement is opt-in because calibration adds a full scan.
A synthetic regression verifies that a sample two matches short can qualify
after fitting and keeps its grid index.

## Packet 3: scalar reference and synthetic generator

Run the 4 Å fixture on the Neoverse-V2 host with eight Rayon threads.

```sh
RAYON_NUM_THREADS=8 cargo run --release -p quicken-emc --example emc_reference -- --radius-check
RAYON_NUM_THREADS=8 cargo run --release -p quicken-emc --example emc_reference -- --tetragonal --continuous
RAYON_NUM_THREADS=8 cargo run --release -p quicken-emc --example emc_reference -- --tetragonal --continuous --mc-weights 100000
```

The P1 fixture uses a triclinic cell of 12 × 14 × 16 Å, 96 Poisson frames, a
28 × 28 synthetic detector and a 20:1 ratio of radial background to Bragg
counts. Its mean expectation is 84,550 Bragg photons and 1,691,010 background
photons per frame. The fixed-point and primary convergence checks draw random
orientations from the scoring grid of order 2. This isolates the iteration
from the angular discretization error. The generator also draws continuously
uniform random orientations. The example accepts an `.expt` geometry and an MTZ
intensity column via `--expt PATH` and `--mtz PATH LABEL`. Use `--cell` and
`--space-group` to match the crystal and `--write-store PATH` to save the frames.

All map CCs use voxels inside the truth's lattice patches to 4 Å, with the MAP
orientations compared modulo the proper Laue rotations. The weak-peak bias is
the mean signed difference from the truth at 31 weak P1 reflection centres.

| P1 compression from truth, one iteration | Map CC | Relative ΔW | Weak peak bias (model units) |
|---|---:|---:|---:|
| Voxel expected split | 0.99998 | 0.00343 | +0.00002 |
| Planned tomogram expected split | 0.97293 | 0.20432 | −0.00893 |
| Signed per-tomogram line search | 0.97049 | 0.20666 | −0.00737 |

The planned interpolation splat blurs the truth even with noise-free expected
counts because it distributes each tomogram count in proportion to interpolation
weight alone. The reference instead includes the old intensity of each
contributing voxel in that voxel's share of the count. This is the exact
Poisson partition for a fixed trilinear interpolation stencil and preserves
the noise-free fixed point before symmetrisation. A masked-pixel regression
test verifies the fixed point with expected counts. The signed control uses the
Lan18 line search followed by data-weighted compression.

At β = 10⁻⁶ with dense posteriors, the planned data-weighted and L&E eq. 14
equal-tomogram updates had inter-map CC 1.000000 to six places and both had
ΔW = 0.27144. Nearly uniform posteriors make the orientation exposures nearly
equal in this test. For nonuniform exposures these weights differ.

With a random intensity seed and 40 global iterations at β = 1, the sampled
fixture recovered 94/96 orientations (97.9%) within δθ and reached map CC
0.96831. With the same truth and settings, radii of 0.025, 0.035 and 0.045 Å⁻¹
gave map CCs of 0.84097, 0.96831 and 0.98348, respectively. The tight mask
truncates the truth's patches. The full-run reference rate on this dense
synthetic fixture was 1.89 × 10⁸ photon–orientation pairs/s with eight threads,
including scale fitting, full-detector passes and compression.

### Inexact P4₃2₁2 zone

The tetragonal fixture uses a 13 × 13 × 10 Å cell and continuous orientations
at order 4, with the same detector and background ratio. It recovers 78/96
orientations within δθ in the global search, with pooled map CC 0.87475.
The subgroup comparisons start separate fits from the same seed.

| Zone weights | Truth within δθ of a zone boundary | Pooled orientation recovery | Independent orientation recovery | Independent map CC |
|---|---|---:|---:|---:|
| 600-cell quadrature | Yes | 37/46 | 36/46 | 0.80880 |
| 600-cell quadrature | No | 41/50 | 41/50 | 0.79989 |
| Monte Carlo, 100,000 draws | Yes | 37/46 | 36/46 | 0.80878 |
| Monte Carlo, 100,000 draws | No | 41/50 | 41/50 | 0.79990 |

The observed boundary recall difference is smaller than one binomial standard
error, and the boundary map CC is slightly higher. Correcting the weights
leaves recovery unchanged. It adjusts prior volumes while the sample positions
stay fixed. The continuous-orientation results remain below the 95% recovery
and 0.95 map CC demonstrated by the on-grid P1 fixture. These measurements
support retaining the 600-cell sampling for the next packet.

## Packet 4: schedule and local updates

The reference accepts stages with decreasing d, increasing sampling orders
within a hierarchy, and configurable β values. It checks an orientation
information plateau and relative ΔW for convergence, with a likelihood-gain
criterion before increasing the order. It can compress once at a finer
resolution using the previous stage's frozen posteriors and scales. The local
search periodically starts from a coarse global rescan and carries retained
fine hypotheses forward. With spot-matched candidates, candidate-free frames
join a full search after the initial bootstrap.

With the same P1 data and 40 scoring iterations, the local run used a 4.6 Å
global bootstrap and a 4 Å stage with a fixed-posterior compression followed
by the order 1 → 2 hierarchy. The table compares the final models with a fresh
full search at 4 Å and β = 1, using each model's fitted scales. The likelihood
is relative to background only and includes the quadrature prior.

| Run | Photon–orientation pairs | Wall time (s) | MAP samples occupied at first / final iteration | Map CC | Full log likelihood |
|---|---:|---:|---:|---:|---:|
| Full (L&E eq. 10), β = 1 | 980,582,400 | 5.186 | 85 / 86 | 0.96831 | 671,953.455 |
| Full, β = 0.0001 → 0.01 → 1 | 980,582,400 | 5.251 | 85 / 86 | 0.96956 | 671,897.632 |
| Local, β = 1 | 107,095,200 | 2.705 | — / 86 | 0.96677 | 671,959.486 |

Local scoring did 9.16× less work and took 1.92× less wall time, including the
coarse rescans, fixed-posterior compression and other full-detector passes.
The likelihood gap was 0.00090% and the map CC difference was 0.00154.
Both global runs occupied at least 83 MAP samples in every iteration, with
86 distinct orientation samples in the truth. There was no collapse on this
high-signal fixture. The continuous tetragonal run had a 0.566%
likelihood gap and CC 0.87739 for local versus 0.87475 for full search.

On the continuously rotated P1 fixture at order 6, the unannealed full search
recovered 87/96 orientations with CC 0.88746. The hierarchy used 12.93× fewer scoring pairs, with map CC 0.86790 and a 2.599%
likelihood gap. Continuous P1 data at these orders fall short of the
on-grid acceptance results.

### CPU reference from a frame store

The `emc_reconstruct` example runs packet-1 stores through these stages, writes
one JSON diagnostics record per iteration, and checkpoints in HDF5
([format](formats.md#9-emc-reconstruction-checkpoint-quicken-emc)). A config
for the default P1 fixture is shown below. For extracted real frames,
`candidate_order` optionally runs packet-2 candidate matching at that order.
Precomputed candidates can instead be supplied as `candidates` with
`order` and `indices` arrays in frame-store order.

```json
{
  "cell": [12, 14, 16, 81, 97, 108],
  "space_group": "P1",
  "radius": 0.035,
  "sigma": 0.017,
  "seed": 11,
  "schedule": {
    "epsilon": 0.001,
    "stages": [
      {"d_min": 4.6, "orders": [2], "betas": [0.01, 1.0],
       "min_iterations": 1, "max_iterations": 2, "hold_scale": 1, "rescan_every": 0,
       "map_tolerance": 0.005, "information_tolerance": 0.005, "likelihood_tolerance": 0.01},
      {"d_min": 4.0, "orders": [1, 2], "betas": [1.0], "fixed_posterior_step": true,
       "min_iterations": 2, "max_iterations": 5, "hold_scale": 0, "rescan_every": 3,
       "map_tolerance": 0.005, "information_tolerance": 0.005, "likelihood_tolerance": 0.01}
    ]
  }
}
```

```sh
cargo run --release -p quicken-emc --example emc_reconstruct -- frames.h5 state.h5 config.json
cargo run --release -p quicken-emc --example emc_reconstruct -- frames.h5 state.h5
```

The checkpoint regression test resumes during candidate bootstrap and compares
every subsequent grid and sparse posterior with the uninterrupted trajectory
through a three-level hierarchy.

## Packet 5: GPU kernels

The build embeds CUDA kernels for SM80 and SM90. The tests and benchmarks below ran
on one NVIDIA GH200 480GB (driver 580.196.07, CUDA 13.4 compiler). Enable the backend
with the Cargo feature `cuda`. The reconstruction example accepts `--cuda` on a
new run or when resuming an HDF5 checkpoint. That entry point packs the decoded
photon lists in LPDDR and double-buffers tiles on a dedicated transfer stream.

```sh
cargo test -p quicken-emc --features cuda --lib -- --ignored
RAYON_NUM_THREADS=8 cargo run --release -p quicken-emc --features cuda --example emc_reference -- --check-cuda
RAYON_NUM_THREADS=8 cargo run --release -p quicken-emc --features cuda --example emc_reference -- --check-cuda --tetragonal --continuous
cargo run -p quicken --features cuda -- bench emc=True 'synthetic.size=256 256' output.json=/tmp/quicken-emc-small.json
cargo run -p quicken --features cuda -- bench emc=True 'synthetic.size=1024 1024' output.json=/tmp/quicken-emc-medium.json
cargo run -p quicken --features cuda -- bench emc=True 'synthetic.size=4148 4362' output.json=/tmp/quicken-emc-eiger.json
```

The one-iteration checks use the Packet 3 truth model with fixed orientation lists,
then a random-seed model with a global search. Each uses 96 frames, scale fitting and
two temperatures (β = 0.0001 and 1). The table reports the maximum across both
temperatures and both GPU score variants. The separate expected-count test also
checks frame-masked photons and frame-masked detector exposure.

| Fixture | Max score error (nats) | Max posterior error | Frames with different pruned sets | Max voxel error / peak W |
|---|---:|---:|---:|---:|
| P1, truth and global steps | 1.46·10⁻¹¹ | 4.66·10⁻¹⁰ | 0 | 5.07·10⁻⁷ |
| P4₃2₁2, truth and continuous global steps | 1.46·10⁻¹¹ | 7.46·10⁻⁹ | 0 | 4.11·10⁻⁷ |
| Plan tolerance | 10⁻³ | 10⁻⁴ | 0 outside the cutoff margin | 10⁻⁵ |

CUDA's standard `log1pf` initially exceeded the absolute score tolerance on the
high-count fixture (1.35·10⁻³ nats). Using the reference's nonnegative software-log
approximation brought score error within tolerance. The geometry and score sums use
f64. Splats still accumulate using unordered f32 atomics.

The two-stage comparison anneals at 4.6 Å, compresses with fixed posteriors at 4 Å,
then uses a coarse-to-fine search. Scalar and CUDA runs used the same seed and
schedule. End-to-end timings cover the schedule and exclude fixture generation and
initial photon packing. Both high-count fixtures packed to 3.00 bytes per nonzero
pixel because their counts normally require an exception.

| Fixture | Scalar / CUDA wall time | Rescored MAP, both | Map CC, both | Full log likelihood, scalar / CUDA |
|---|---:|---:|---:|---:|
| P1 | 1.590 / 0.413 s | 94/96 | 0.96258 | 656997.150 / 656997.135 |
| P4₃2₁2 continuous | 2.091 / 0.662 s | 78/96 | 0.92879 | 358326.060 / 358326.058 |

The microbenchmarks use eight synthetic frames with about 12% nonzero pixels, a
51 Å cell, 4 Å resolution and 60 orientations. Rates are medians of five CUDA
event timings after warm-up. Geometry and tiled photon buffers were already uploaded.
The numerator benchmark assigns one orientation per frame. The denominator assumes
all 60 orientations have exposure and uses an empty frame mask. These timings
include device buffers and kernel launches for each measured pass.

| Detector shape | Usable pixels | On-the-fly score (G p·o/s) | Materialised score (G p·o/s) | Integral + materialisation (G pix·o/s) | S_j (G pix·o/s) | Denominator (G pix·o/s) |
|---|---:|---:|---:|---:|---:|---:|
| 256 × 256 | 49,464 | 21.97 | 67.67 | 25.56 | 26.58 | 38.71 |
| 1024 × 1024 | 791,008 | 26.03 | 73.04 | 3.47 | 35.94 | 61.97 |
| 4148 × 4362 | 13,649,616 | 23.64 | — | — | 44.52 | 61.19 |

Posterior pruning and compaction processed 27–31 million scores/s on these
480-pair tiles. Sparse numerator rates were 1.65, 13.62 and 23.01 G retained p·o/s
in detector size order, including volume initialization and assignment upload. At 256 × 256,
materialisation plus scoring took about 0.16 ms compared with 0.24 ms for the
direct integral plus on-the-fly scoring. At 1024 × 1024, materialisation plus
scoring took about 14.3 ms compared with 3.1 ms for direct integral plus scoring.
The Eiger-sized materialisation would exceed the 512 MiB cap. The plan's budget
uses the Eiger-sized on-the-fly rates. The measured rates replace the earlier
10¹² p·o/s scoring assumption.

## Packet 6: seeding, cell and priors

`quicken emc` builds Gaussian peaks from the specified cell and space group.
Allowed symmetry orbits missing from the seed MTZ get one shared random height
per orbit. The MTZ reader defaults to `IMEAN` and expands the merged intensities
through the space group and Friedel symmetry. It clips negative seed heights
to zero. The CLI reads indexed stills with `prior.expt`. A soft prior sums the
antipodal quaternion von Mises–Fisher density over the Laue orbit and is
normalized on each active search grid. With `prior.fixed=True`, an indexed
frame uses its exact DIALS rotation, including between grid samples. Frames
without a unique prior run the standard search. Both prior modes are saved in
checkpoints. The fixed-prior resume test covers a subsequent hierarchical stage
and checks that free frames cannot score another frame's fixed rotation.

### Thinned albion

Run on the GH200 with CUDA.

```bash
cargo run --release -p quicken-emc --features cuda --example emc_thinned -- \
  ~/data/emc_frames/albion.h5 ~/data/quicken_ref/albion_ssx/indexed.expt
```

The fixture selects 48 evenly spaced uniquely indexed stills in image order.
The last 32 calibrate a 5 Å map with three M-steps starting from a random
I23 cell seed and using their exact DIALS orientations. The first 16 are held
out. Each retained photon is independently kept with probability
`min(1, target / frame_photons)` inside 5 Å and outside the frame mask. The
background profile is scaled by the same probability. Initial scale estimates
are reduced by the thinning fraction and calibrated by the mean fitted to
initial scale ratio from the 32 training frames. MAP recovery is computed
against DIALS modulo I23 within δθ(24) ≈ 0.0393 rad using one global scoring
pass from the same calibrated map for each condition.

| Target photons/frame | Mean retained | No prior | Soft κ = 2,500 | Soft κ = 100,000 |
|---:|---:|---:|---:|---:|
| 100 | 100 | 5/16 | 16/16 | 16/16 |
| 1,000 | 990 | 5/16 | 16/16 | 16/16 |
| 5,000 | 4,977 | 5/16 | 16/16 | 16/16 |
| 20,000 | 19,981 | 5/16 | 6/16 | 16/16 |

The strong prior is centered on the reference orientation and measures how
well the prior constrains the search. The held-out unassisted recovery was
31% on this coarse grid across the measured photon counts. At 20,000 photons,
the likelihood often moved the MAP outside the recovery radius with the
weaker of the two priors.

## Packet 7: map integration and conventional integration

The final posteriors and fitted scales are frozen for one full-map M-step and
two M-steps on a seeded, balanced frame split. Zero-scale frames and frames
with posterior mass above 0.05 on at least two Laue-inequivalent orientations
are excluded from the exported maps. The half-map integration uses the same
windows and shell voxels in both halves. The diagnostics JSON reports Pearson
CC½ in equal-width (1/d^2) shells, the number of common reflections per shell,
the iteration history, and each frame's MAP probability, rotation, scale and
multi-crystal flag.

The MTZ uses the standard merged `IMEAN` and `SIGIMEAN` columns in the
non-anomalous ASU. Integration uses an ellipsoid in the crystal Cartesian
frame, by default a sphere of radius 0.8 times the lattice patch radius, and
subtracts the mean in an enclosing shell. The peak must fit inside the
resolution cutoff and have full voxel coverage after symmetrization.
`SIGIMEAN` propagates observed Poisson counts through the voxel update,
symmetrization and integration weights with posteriors, scales, background
and the previous map held fixed. Contributions from the same count are
summed before squaring. The reported variance represents count noise
conditional on the fitted model.

### Synthetic intensities

```bash
cargo run --release -p quicken-emc --example emc_reference -- --output-check synthetic.mtz
```

The 96-frame P1 local-schedule fixture integrates 62/62 truth reflections.
A global least-squares intensity scale gives (R = 0.0415) and Pearson
CC = 0.9981 against the same apertures on the truth map. All 62 `SIGIMEAN`
values are positive. The five half-map shells have 8, 14, 15, 21 and 3 common
reflections, with CC½ above 0.9999 in each.

### Conventional integration of EMC-oriented albion stills

Use the albion imported and indexed experiment lists from packet 0. Sort the
image numbers with one indexed experiment per image, then select indices
`floor(i × count / 96)` for `i = 0..95`. Keep these experiments from the
imported list in `source.expt` and put the corresponding 1-based image
numbers in `frames.txt`. Keep the input identifiers, scans and imageset.
The reconstruction uses the existing albion sparse store, the I23 cell
51.07 Å, and one stage at 5 Å, order 4, β = 1, six iterations, hold scale
for one iteration, no rescans, epsilon 0.001, and zero plateau tolerances.

```bash
quicken find_spots source.expt output.shoeboxes=True -o strong.refl
quicken emc source.expt frames=frames.txt \
  unit_cell=51.07,51.07,51.07,90,90,90 space_group=I23 d_min=5 \
  schedule=schedule.json backend=cuda input.store=~/data/emc_frames/albion.h5 \
  prior.expt=~/data/quicken_ref/albion_ssx/indexed.expt prior.fixed=True \
  input.strong=strong.refl output.refl=oriented.refl
quicken integrate emc_oriented.expt oriented.refl output.batch_size=100 \
  prediction.d_min=5 profile.ellipsoid.prediction.d_min=5
quicken scale integrated_1.expt integrated_1.refl \
  output.experiments=scaled.expt output.reflections=scaled.refl
quicken merge scaled.expt scaled.refl d_min=5 truncate=False anomalous=False \
  output.mtz=conventional.mtz output.json=conventional.json
```

`input.strong` is optional. When supplied with `output.refl`, EMC assigns
Miller indices to the existing strong spots using each exported MAP crystal
and preserves the shoeboxes required by `quicken integrate`. This comparison
checks the integration handoff and intensity agreement with fixed DIALS
orientations. Packet 9 covers unindexed frames.


The final EMC map contains 81 reflections to 5 Å. Conventional integration
processed 90 of the 96 exported crystals and produced 1,840 observations.
The other six crystals had fewer than the ten reflections required for
profile refinement. Scaling and merging retained 591 observations of 25
reflections, all shared with the EMC map. On those reflections the intensity
CC is 0.909 and R is 0.391 after fitting a global least-squares scale.
The ten EMC half-map shells contain 5–11 paired reflections, with CC½
ranging from 0.137 to 1.000. Reloading the completed HDF5 checkpoint and
exporting through the CPU command reproduced the MTZ and diagnostics JSON
byte for byte. A separate three-frame smoke run imported the original Nexus
file, accepted an MTZ seed and fixed DIALS priors, and wrote a sparse store,
checkpoint and oriented experiments.

## Packet 12: patch-only work

**Patch pixels** (`patches.rs`). A pixel's stencil can see a free voxel only when R·q
lies within radius + √3·step of a lattice point, so `PatchIndex` returns the table
entries within that reach of each reflection near the Ewald sphere (a uniform grid over
the table's q). Tests on a synthetic flat detector: every pixel whose stencil has a free
voxel is returned, and the background-free score and the exposure splat over the patch
pixels equal the full sums (dense and patch storage).

**Patch storage** (`Storage::Patches`, model.rs). One n³ box per lattice point on the
dense grid's voxel lattice, found by rounding B⁻¹q; exact while radius + √3·step is
below half the lattice spacing (0.005 Å⁻¹ on galileo). It keeps the dense layout's
interpolation arithmetic, so values, masks, stencil weights and samples are bit-equal to
the dense model's inside the resolution sphere (the dense cube clips patches beyond it),
and map integration gives the same intensities. The CUDA stencil follows the same
layout; a full GPU iteration on a patch-stored fixture matches the scalar reference
within 10⁻⁵ of the peak.

**r_p from the hits.** DIALS' ellipsoid profiles (`simple6`) of the 2854 integrated
galileo crystals give the reciprocal-lattice-point σ along its principal axes:

| Axis | σ, p10 / p50 / p90 (10⁻⁴ Å⁻¹) |
|---|---|
| largest | 6.1 / 7.3 / 8.5 |
| middle | 4.9 / 6.0 / 7.2 |
| smallest | 1.0 / 1.7 / 4.1 |

A 3σ sphere is r_p ≈ 0.0022 Å⁻¹, twice the 0.001 the budgets assumed from the detector
spot width (which hides the radial extent). The profiles are flattened: an ellipsoidal
patch would hold about a third of the sphere's voxels.

**galileo, 4 Å** (frames 1–8 of `sub1000_4A.h5`, 1.28·10⁶ entries, 1.19·10⁶ photon
entries per frame, 50 random orientations, P2₁2₁2₁ model seeded from the cell):

```bash
emc_patches --cell 54,94,100,90,90,90 --space-group P212121 --d-min 4 \
    --radius 0.001,0.002,0.0035 --step 0.0005 --patch-storage sub1000_4A.h5
```

| r_p (Å⁻¹) | voxel (Å⁻¹) | reach (Å⁻¹) | patch fraction | model voxels, patch storage | find (ms per orientation, one core) |
|---|---|---|---|---|---|
| 0.001 | 0.0005 | 0.0019 | 0.014 | 2.5·10⁷ | 2.7 |
| 0.002 | 0.0005 | 0.0029 | 0.050 | 7.5·10⁷ | 5.5 |
| 0.0035 | 0.0005 | 0.0044 | 0.177 | 2.4·10⁸ | 12.5 |
| 0.001 | 0.0025 (default) | 0.0053 | 0.32 | dense 8.4·10⁶ | 19 |
| 0.0035 | 0.0025 (default) | 0.0078 | 0.70 | dense 8.6·10⁶ | 57 |

At 2 Å with r_p = 0.002 Å⁻¹ and a 0.0005 Å⁻¹ voxel the patch-stored model is 5.9·10⁸
voxels (2.4 GB of f32) against 8.1·10⁹ (32 GB) dense, so the model, numerator and
denominator fit in HBM together. The score over patch pixels equalled the full score on
every frame and orientation. CPU per-pixel rates (1–7·10⁶ pixels per second per core,
shared with a GPU job) are not the measure; the patch kernels' GPU rate is.

**Patch score on the GPU.** `PatchIndex` is a dense grid of cells (one reach wide) over
the bounding box of the table's q, each listing its entries; the device uses the same
table. `patch_score` takes the pairs of a tile grouped by orientation: one block compacts
the reflections near the Ewald sphere into shared memory, sweeps each one's cells with
all its threads, gathers W once per pixel, and sums the background-free score and S over
the unmasked patch pixels for every frame of the group, read from dense per-row copies of
the tile (`densify`). Against the full on-the-fly score with S_j (packet 5's kernels), on
the same galileo frames and the P2₁2₁2₁ zone at order 12 (21 630 samples × 8 frames,
4 Å, patch storage at a 0.0005 Å⁻¹ voxel, scale 1):

```bash
emc_patches --cell 54,94,100,90,90,90 --space-group P212121 --d-min 4 --frames 8 \
    --step 0.0005 --patch-storage --radius 0.002,0.0035 --gpu-order 12 sub1000_4A.h5
```

| r_p (Å⁻¹) | patch fraction | patch score (s) | full score + S_j (s) | speed-up | patch pixels/s | full pixels/s | max relative difference |
|---|---|---|---|---|---|---|---|
| 0.002 | 0.050 | 0.91 | 7.95 | 8.7 | 1.2·10¹⁰ | 2.8·10¹⁰ | 4·10⁻¹³ |
| 0.0035 | 0.177 | 3.28 | 14.1 | 4.3 | 1.2·10¹⁰ | 1.6·10¹⁰ | 1·10⁻¹⁴ |

A first version with one block per pair and one thread per reflection ran at
6·10⁸ patch pixels/s (most threads idle: about 1 % of reflections are near the sphere);
compacting the hits gave 5·10⁹, and sharing the walk across a tile's frames 6.6·10⁹.
Nsight Compute (profiling enabled for users with `NVreg_RestrictProfilingToAdminUsers=0`)
then showed that version at 12.5 % occupancy: 193 registers per thread for two
16-member f64 accumulator arrays. Staging each chunk's W in shared memory, with 8
threads per group member consuming it, cut that to 86 registers (5 blocks per SM) and
gave 1.2·10¹⁰. A patch pixel still costs about 2× a full-kernel pixel; the profile
puts 43 % of stalls at block barriers (per chunk and per reflection) and most of the
rest on L1/TEX reads.

**Patch kernels in the iteration.** With patch storage the CUDA iteration scores,
fits scales (`scale_terms`, then the reference's 32-step bisection), and splats the
numerator and denominator over patch pixels only. Masked pixels are excluded throughout.
Device tests (`patch_storage_iteration_matches_scalar`, `scale_fit_matches_scalar`, a
masked frame) match the scalar reference within 10⁻⁵ of the peak voxel and in every
fitted scale.

**A galileo iteration** (`quicken emc`, 2026-12-07). All 1000 frames of `sub1000_4A.h5`;
one stage at 4 Å; a global search over the P2₁2₁2₁ zone at order 8 (6 420 samples, so
6.4·10⁶ pairs); two iterations, the first holding the scale; voxel 0.0005 Å⁻¹ and
r_p = 0.002 Å⁻¹ on both storages:

```bash
quicken emc -v hits/imported.expt unit_cell=54,94,100,90,90,90 space_group=P212121 \
  d_min=4 radius=0.002 voxel=0.0005 storage=patches schedule=schedule.json \
  backend=cuda input.store=cand/sub1000_4A.h5
```

| storage | model voxels | iteration 1 (s) | iteration 2, with scale fit (s) | map export (s) | wall (s) |
|---|---|---|---|---|---|
| dense | 1.0·10⁹ | 1 583 | — (stopped) | — | — |
| patches | 7.5·10⁷ | 22.7 | 23.6 | 13.5 | 63 |

Both storages give the same first-iteration log-likelihood (−418 308 799.57). The patch
score therefore runs at about 1.9·10¹⁰ patch pixels/s inside the iteration. The dense
full score, at 5.3·10⁹ pixels/s, is slower than its
2.8·10¹⁰ above because its 10⁹-voxel grid no longer caches.

Three fixes made this run usable:

| Fix | Before | After |
|---|---|---|
| Galileo frames are nearly dense (1.2·10⁶ photon entries per frame against 1.28·10⁶ table entries). The 2M-entry tile limit left one frame per tile, so no orientation walk was shared. Raising it to 32M gives 16-frame tiles. | 471 s per iteration | 23 s |
| Tiles now unpack their frames in parallel. | 15 s of serial tile preparation | 6 s, hidden behind the GPU score |
| The exported full and half maps take their fixed-posterior volumes from the CUDA compress pass (the CPU reference remains for `backend=cpu`), and the photon variances run in parallel over frames. | 153 s export | 13.5 s |

`fixed_volumes_match_scalar` checks the device volumes against the CPU split within 10⁻⁵
on both storages. With `backend=cuda` the GPU's float atomics vary the exported MTZ in
the last bits between runs (7·10⁻⁸ relative here). The CPU export still reproduces the
MTZ byte for byte from a resumed checkpoint, now including the voxel and storage the
checkpoint records.

This run maps only 2 reflections. A fine voxel puts about 140 voxels in each peak
aperture, and an aperture is used only if every one of them is covered. A global
order-8 search over 1000 mostly unorientable frames
([above](#orientability-and-the-matrix-screen-galileo)) does not cover them, so the run
measures time only.

**r_p growing with |q|** (`model::Radius`). The radius around lattice point h is
r₀ + g·|h|: the model mask, the brick size (sized for the widest patch), each reflection's
reach in `PatchIndex` and the CUDA walk (stored with its center), and the integration
window and shell all follow it. Checkpoints record g; older ones load with g = 0.
`quicken emc` takes `radius_growth=` and `profile=`:

- **`profile=`** (an integrated `.expt` with ellipsoid profiles) sets r₀ = 3σ and the
  seed σ from the median profile's widest axis. On galileo's hits that gives
  r₀ = 0.00218 Å⁻¹ and σ = 7.3·10⁻⁴ Å⁻¹, matching the table above.
- **The growth** defaults to half the finest orientation spacing, 0.472/n. It is capped
  so the widest patch, plus its stencil margin, stays within 0.45 of half the lattice
  spacing at the resolution limit. On galileo at order 12 the cap takes it from 0.039 to
  0.0017, with a warning. The uncapped patches would be 0.012 Å⁻¹ at 4 Å, wider than
  half the 0.005 Å⁻¹ spacing.
- **The voxel** with patch storage defaults to r₀/4. Its stencil margin then adds little
  to the patch ([plan, Budgets](quicken-emc-plan.md#budgets)).

The CPU tests cover:
- the mask against each point's own radius;
- dense against patch storage with growth;
- patch pixels and patch sums against full sums with growth.

The CUDA tests (`patch_storage_iteration_matches_scalar`, `patch_score_matches_full_score`)
add a growing radius. A 16-frame galileo run with `profile=`, patch storage and the
default growth, exported on the GPU, matches the CPU export of its resumed checkpoint to
1.8·10⁻⁷ on 54 reflections.

**One iteration against the scalar reference.** On packet 3's fixtures, `emc_reference
--check-cuda --patches 0.012,0.004,0.02` uses the same truth and seed heights, patch-stored
with r = 0.012 + 0.02·|q| on a 0.004 Å⁻¹ voxel. Its fixtures' 0.035 Å⁻¹ radius does not fit
patch storage in their 12–16 Å cells. `max_score_error` now scores a patch-stored model
over its patch pixels. On albion, `emc_patch_check` runs 32 frames, I23 zone at order 4
(270 samples), 5 Å, r = 0.004 + 0.005·|q|, voxel 0.002, scale fit:

```bash
target/release/examples/emc_patch_check --cell 51.07,51.07,51.07,90,90,90 --space-group I23 \
    --d-min 5 --radius 0.004 --growth 0.005 --step 0.002 --order 4 --frames 32 albion.h5
```

| Fixture | Max score error (nats) | Max posterior error | Frames with different pruned sets | Max voxel error / peak W | Max scale error / max(φ, 1) |
|---|---:|---:|---:|---:|---:|
| P1, truth and global steps | 0 | 4.7·10⁻¹⁰ | 0 | 2.4·10⁻⁷ | — |
| P4₃2₁2, truth and continuous global steps | 0 | 4.7·10⁻¹⁰ | 0 | 2.1·10⁻⁷ | — |
| albion, 32 frames, global at order 4 | 4.5·10⁻¹³ | 4.7·10⁻¹⁰ | 0 | 3.7·10⁻⁷ | 9.4·10⁻¹⁰ |
| Plan tolerance | 10⁻³ | 10⁻⁴ | 0 outside the cutoff margin | 10⁻⁵ | 10⁻⁵ (the CUDA tests') |

On the fixtures the f32 terms summed in f64 come out exact, so the scores agree
exactly. The reference took 21 s for albion's annealed iteration, and CUDA 0.95 s.

Packet 12 is done. Open, and not needed by later packets:
- the local stage (indexed priors, hierarchical orders) timed on all galileo frames;
- the patch walk's block barriers (43 % of stalls).


## Held-out test on galileo's indexed frames (2026-12-08)

Can EMC orient real frames whose answer is known? 300 of the 3343 indexed galileo
frames (single-crystal, integrated; random, seed 20261207) lose their DIALS
orientations. The other 3043 keep theirs as fixed priors and so build the model. One
stage at 6 Å, a global search over the P2₁2₁2₁ zone at order 25 (195 375 samples,
δθ = 37.8 mrad) for the held-out frames, four iterations at β = 1, dense storage, radius
0.0035 Å⁻¹, a random seed (no MTZ, so no leak from the merged hits). `emc_heldout` scores
each held-out frame's MAP rotation against DIALS (modulo the Laue group), binned by its
summed integrated intensity to 6 Å:

```bash
quicken emc -v hits/imported.expt frames=frames.txt unit_cell=54,94,100,90,90,90 \
  space_group=P212121 d_min=6 radius_growth=0 prior.expt=train.expt prior.fixed=True \
  schedule=schedule.json backend=cuda
emc_heldout --cell 54,94,100,90,90,90 --space-group P212121 --order 25 --d-min 6 \
  --source hits/imported.expt --indexed hits/indexed.expt --integrated hits/integrated_1.expt \
  --refl hits/integrated_1.refl --test test_images.txt [--state emc.h5 --store indexed_6A.h5] emc.json
```

**Radial background (before the fix), 1 h 29 min:**

| Bragg photons (6 Å) | frames | MAP within δθ | within 2δθ | median misorientation (mrad) |
|---|---|---|---|---|
| 300–1000 | 9 | 0 | 0 | 1595 |
| 1000–3000 | 76 | 2 (3 %) | 2 (3 %) | 1447 |
| 3000–10 000 | 153 | 25 (16 %) | 29 (19 %) | 1258 |
| ≥ 10 000 | 62 | 20 (32 %) | 24 (39 %) | 1069 |
| all | 300 | 47 (16 %) | 55 (18 %) | 1329 |

The posteriors are sharp (median MAP probability 1.000) yet mostly wrong, far below the
synthetic frames' 30/32 at 3000 photons. A control set of 200 training frames comes out
at 0 mrad, so the comparison is sound. Scoring each held-out frame exactly under the
learned model (scale fitted at each rotation; `--state --store`) separates the causes:

- On 187 of the 253 failures the DIALS orientation itself scores below the MAP, by a
  median of 136 nats: the likelihood prefers the wrong orientation.
- On the other 66 the DIALS orientation wins, but the nearest zone sample (median
  22 mrad away) does not, except on 7: the learned model, built from exact
  orientations, is sharper than the order-25 sampling error × |q| allows.

**The cause: the background is not radial.** `emc_background_ratio` sums the counts
and the radial background over all 3343 frames for each table entry:
R = ΣK / Σ c·b(|q|) should be 1 within Poisson error (1.1 %), plus a small Bragg share.

| |q| (Å⁻¹) | sd of R per pixel | Poisson sd | R by 45° azimuth sector |
|---|---|---|---|
| 0.040 | 0.130 | 0.010 | 1.18 1.09 1.01 0.96 0.99 0.90 0.91 1.04 |
| 0.093 | 0.099 | 0.011 | 1.09 1.05 1.02 0.99 1.02 0.94 0.98 1.05 |
| 0.160 | 0.086 | 0.011 | 1.06 1.02 1.00 0.99 1.01 0.94 0.99 1.03 |

R's quantiles over the detector are 0.77 / 0.96 / 1.01 / 1.06 / 1.28 (1, 25, 50, 75,
99 %). The structure is broad, at pixel and module scale, and fixed from frame to frame.
A galileo frame has 1.5·10⁶ background photons to 6 Å against a few thousand Bragg
photons. So a few percent of fixed structure outweighs the Bragg signal, and any
orientation whose patches cover bright pixels gains. The synthetic tests drew a radial
background and could not show this.

The pattern is stable. R from odd against even frames correlates at 0.974 per pixel,
and from the first against the second half of the run (in image order) at 0.969, each
with a spread of 0.15. The two halves differ by 0.034 and 0.038 (sd per pixel), against
about 0.022 from Poisson noise alone; the rest is Bragg photons on different pixels and a
little drift over time. So averaging frames measures it: 3343 frames give about 1 % per
pixel, all 25 600 about 0.4 %.

**The fix** (packet 10's per-pixel background term, multiplicative): the expected
background is c_i·s_i·b_k(|q_i|), with s_i measured from the frames themselves
(`FrameStore::fit_background_shape`, `quicken emc background.shape=True`, the default):
(ΣK + m)/(Σc·b + m) per entry with m = 100 prior counts, normalised so each radial bin
keeps Σc·s = Σc. Under the unchanged learned model, the shape alone makes the DIALS
orientation outscore the MAP on 157 of 300 frames (111 before) and the nearest zone
sample on 48 (7 before).

**With the shape, retrained** (same run, `background.shape=True`; `shape/`):

| Bragg photons (6 Å) | frames | MAP within δθ | within 2δθ |
|---|---|---|---|
| 1000–3000 | 76 | 7 (9 %) | 7 (9 %) |
| 3000–10 000 | 153 | 26 (17 %) | 29 (19 %) |
| ≥ 10 000 | 62 | 20 (32 %) | 24 (39 %) |
| all | 300 | 53 (18 %) | 60 (20 %) |

A small gain: under its own model the DIALS orientation still loses to the MAP on 181
frames. The shape is real but is not the main cause. This run took 6 h 30 min, 5.2 h of
it in one iteration's CPU scale fit (dense storage): frames with broad posteriors times
5·10⁵ photon entries each. The fit now uses the most probable orientations holding
1 − 10⁻⁴ of the mass, at most 256 (`scale_support`).

**The map had not converged.** Its relative change was still 0.2 per iteration after
four. `emc_model_floor` samples W at the lattice points within 6 Å, 0.003 Å⁻¹ from them
(4σ of a real spot), and at the cell centres h + ½:

| Model | W at lattice points, p50 | W 0.003 Å⁻¹ off, p50 | W at h + ½ | CC with DIALS' merged IMEAN (6 Å) |
|---|---|---|---|---|
| dense, 4 iterations (held-out run) | 0.033 | 0.016 | 0 | 0.61 |
| dense, 20 iterations (training frames only) | 0.052 | 0.009 | 0 | 0.73 |
| patches (`profile=`), 20 iterations | 0.127 | 0.0001 | 0 | 0.75 |

The 4-iteration map is half floor: wherever the mask allows (radius 0.0035 Å⁻¹ on a
0.0025 Å⁻¹ voxel, so about 70 % of the pixels), W holds signal that no Bragg peak puts
there. The likely mechanism is the expected-split update's slow decay of spurious
signal: with no Bragg photons, a voxel's next value is W/(1 + φW/b), so excess left by
the seed (random heights 0.1–1.1, against learned peaks of about 0.05) shrinks only as
b/(φn). The relative change falls as 1/n too (0.17, 0.034 and 0.017 at iterations 4, 12
and 20). A floor over most of the detector lets an orientation gain by putting it on
bright background, like the shape it partly absorbs. Patch storage confines it to about
5 % of the pixels and the learned floor all but vanishes there; its log-likelihood after
20 iterations is 1.94·10⁷ against 8.3·10⁶ for the dense map.

**One global search under a fixed model** (`emc_heldout --search N`, with
`--state-frames`): the 300 test frames, the map trained on the other 3043 for 20
iterations, the GPU screen's top 1000 of the zone at order N rescored exactly (scale
fitted at each), with the background shape. "Search misses" are failures where the DIALS
orientation scores above the MAP found, so a better search could fix them; the other
failures are the model's.

| Model | Order (samples) | Screen (s) | Within 37.8 mrad | Within δθ | Search misses |
|---|---|---|---|---|---|
| dense | 25 (195 375) | 8 | 52 | 52 | – |
| dense | 50 (1.56·10⁶) | 48 | 107 | 90 | 26 |
| dense | 100 (1.25·10⁷) | 456 | 125 (42 %) | 81 | 3 |
| patches | 50 (1.56·10⁶) | 36 | 68 | 64 | 113 |
| patches | 100 (1.25·10⁷) | 271 | 147 (49 %) | 118 | 28 |

By Bragg photons (within 37.8 mrad, order 100), the dense map finds 1/9 frames below
1000, 20/76 at 1000–3000, 66/153 at 3000–10 000 and 38/62 above; the patch map 1/9,
26/76, 80/153 and 40/62. Exact rescoring of 1000 orientations
per frame takes about 200 s on the CPU for the 300 frames.

**A template from blank frames** (`template.rs`, `emc_background_template`). The 6811
galileo frames with at most 2 spots, from the 6 Å store of all 25 600 frames, give a
background template without Bragg photons. Fitted to the even ones and scored by
Pearson χ² per entry on the odd ones (1 for a perfect model):

| Background | χ² per entry |
|---|---|
| radial | 1.0407 |
| multiplicative template | 1.0030 |
| affine template (per-pixel slope and offset against the frame's level) | 6.19 |

The multiplicative template removes 93 % of the radial background's excess. The
affine one cannot be determined: a frame's radial level varies by only 4–5 % (CV,
blanks and hits alike), so a pixel's offset is indistinguishable from its scale over
that range, and the per-pixel regression is noise (slope ± 0.20, as √(μ/(n·var b))
predicts). An additive term would also make no difference to these frames' scores.
Retrained with the blank multiplicative template (patch map, 20 iterations, CC 0.755),
the order-100 search finds 147/300 within 37.8 mrad (119 within δθ, 27 search misses),
the same as with the shape fitted to the training frames themselves. With the radial
background alone (`background.shape=False`, otherwise the same) it finds 138/300 (112
within δθ, 34 search misses), and the map is unchanged (CC 0.755). So for the clean patch
map the template is worth about 9 frames in 300; the map itself limits the rest.

**Iterations.** The patch map (blank template) trained for 4, 8 and 20 iterations
gives CC 0.747, 0.751 and 0.755 and orients 152, 148 and 147 of the 300 held-out frames
(order 100). Over-relaxing the update (W·(n/d)^α) is unstable because φ and W trade
scale: at α = 2 the map's scale drifts (peaks of about 590) and the likelihood falls
after iteration 8; α = 3 diverges. Seeding from the merged MTZ starts on a different
scale and ends lower. For the patch map, convergence is not the limit.

**The failing frames** (`emc_frame_diag`, the 4-iteration patch map, the 122 frames
where the DIALS orientation scores below a MAP beyond 37.8 mrad):

- Geometry is consistent: every integrated DIALS reflection to 6 Å lies inside the
  map's patch at the DIALS orientation, a median 0.0007 Å⁻¹ from B·h.
- The DIALS orientation explains more Bragg photons: the photon excess over background
  in its patches is a median 5207 against 3913 at the MAP. Its net score is lower
  (median 1213 against 3520).
- The MAP's advantage sits on one or two spots. In each frame examined, a 3×3 cluster of
  the frame's brightest pixels (several hundred to 1300 counts each, on a background of
  2–3) under one of the map's strongest reflections carries most of it: on image 3205,
  three pixels give 10 480 of the MAP's net 10 889, against 3254 for the whole DIALS
  orientation.

The score K·log(1 + φW/b) trusts each spot's brightness as Poisson around φW, but a
still's reflection intensities vary from the map's by large factors (partiality,
crystal to crystal), so matching the frame's brightest spot to the map's brightest
reflection outweighs the rest of the pattern. Capping each pixel's net term at T nats
(scales unchanged) makes the DIALS orientation win on 94, 98, 102, 102 and 101 of the
122 frames for T = 1, 2, 5, 10 and 20. The next step is a likelihood robust to
per-reflection intensity errors, judged by a full held-out search.

**Robust likelihoods in the held-out search** (`emc_heldout --likelihood`, the same
model and screen, its top 1000 cached with `--top-cache` and rescored under each
likelihood; `reference::Likelihood`). The capped score sums min(K·log(1 + φW/b) − c·φW,
T) over the pixels with W > 0. The outlier mixture takes each pixel's count as Poisson
with probability 1 − ε, or from P(K) = 1/((K + 1)(K + 2)) with probability ε, relative to
the same mixture at W = 0, so a count that neither orientation explains scores the
same for both. A gamma-Poisson count (signal variance φW + (φW)²/α) does not help: its
tail is exponential in K/φW, so one 1000-count pixel still scores about 1400 nats
more under a strong reflection (φW = 50) than a weak one (φW = 1). 251 of the 300
frames have a screened pick within 37.8 mrad of DIALS, the most that rescoring can
find.

| Likelihood | Scale fitted under | Within 37.8 mrad | Within δθ | Search misses | Rescoring (s) |
|---|---|---|---|---|---|
| Poisson | Poisson | 152 | 123 | 26 | 284 |
| cap 5 nats | Poisson | 139 | 56 | 49 | 382 |
| outlier, ε = 10⁻⁴ / 10⁻³ / 10⁻² | Poisson | 73 / 69 / 67 | 30 / 27 / 25 | 46 / 46 / 47 | 294 |
| cap 10³⁰ nats (check) | itself | 152 | 123 | 26 | 352 |
| cap 5 nats | itself | **226** | **177** | 33 | 350 |
| cap 20 nats | itself | 221 | 179 | 31 | 350 |
| outlier, ε = 10⁻⁴ / 10⁻³ | itself | 193 / 188 | 143 / 139 | 42 / 45 | 608 |

The scale must be fitted under the robust score (golden section over log φ, from
φ_Poisson/100 to 10·φ_Poisson). The Poisson fit is pulled up by the bright pixels, so
with their reward capped every other predicted reflection is overpredicted. Fitted under
itself, the cap at 5 nats orients 226 of 300 (75 %): 49/76 frames at 1000–3000 Bragg
photons, 118/153 at 3000–10 000 and 57/62 above. Of its 74 failures, at least 49 have
no screened pick near DIALS, so the Poisson screen now limits recall. The cap is
insensitive between 5 and 20 nats. The outlier mixture also floors the penalty for a
predicted pixel with no counts, so it charges little for reflections that are absent
(off the Ewald sphere, or weak in this crystal), and it does worse than the cap.

**The cap in the EMC, and the screen's count clip** (`Options::cap` and
`Options::screen_clip`; `quicken emc cap= screen_clip=`, or the schedule's `cap` and
`screen_clip`). The cap holds each photon pixel's net term at most T nats in the score
and the scale fit, on the CPU and in the CUDA score, patch-score and scale kernels
(`capped_scores_and_scales_match_scalar`: GPU scores within 10⁻³ nats, scales within
10⁻⁴ relative, with the cap biting). Each pixel's capped term is concave in φ, so the
scale's bisection on the derivative still holds. The clip caps counts in the screen's
sums A and B. Its recall (frames whose top 1000 holds a sample within 37.8 mrad of
DIALS, same map and order 100, `emc_heldout --recall-only`):

| Screen clip (counts) | none | 3 | 5 | 10 | 30 |
|---|---|---|---|---|---|
| Recall | 251 | 2 | 274 | **290** | 287 |

At 3 counts, barely above the background of about 2.5, almost every lit pixel clips
and the screen loses its contrast.

Rescored under the cap (5 nats), the same map orients 224/300 on the clip-5 picks and
233/300 (185 within δθ) on the clip-10 picks. The extra recall mostly turns search
misses (DIALS scoring above the MAP: 33 unclipped, 11 at clip 10) into frames that
prefer a wrong pick, so the capped score is now the limit.

Training under the cap (the same patch map, 4 iterations, `cap=5`) is worse. The
training frames' orientations are fixed, so only their scales change. Fitted under the
cap, a scale ignores the strongest pixels, and the map loses intensity accuracy: CC
with DIALS' merged IMEAN 0.550 against 0.747. Held out, that map orients 197/300 (cap,
clip-5 picks) against 224 for the Poisson-trained one. Map updates keep the Poisson
scale; the cap is for ranking orientations.

**One scale per frame.** The EMC scores every orientation of a frame at one scale.
Rescored with one fixed scale per frame (cap 5, clip-10 picks, `emc_heldout
--fixed-scale`):

| Scale | Within 37.8 mrad | Within δθ |
|---|---|---|
| fitted at each rotation | 233 | 185 |
| capped fit at the DIALS orientation | **238** | 191 |
| Poisson fit at the DIALS orientation | 149 | 91 |
| initial estimate (mean peak excess, `FrameFit::initial`) | 26 | 10 |

A single scale is enough if it is the capped fit at the right orientation. The
initial estimate is not in the map's units, so a global search from it fails. Two
estimates that do not use the DIALS orientation:

| Scale | Within 37.8 mrad | Within δθ |
|---|---|---|
| median of the capped fits at the frame's 1000 picks (`median`) | 231 | 185 |
| initial estimate × 0.048, the median capped-fit/initial ratio over 305 training frames (`calibrate`; p10–p90 0.019–0.126) | 221 | 171 |

The EMC now keeps two scales per frame (`FrameFit::score_scale`): the capped fit to
score orientations at, and the Poisson fit for the map. Frames never fitted start from
the calibrated initial estimate, with the ratios measured on the frames with prior
orientations (`reference::calibrate_initial_scales`, recorded in each iteration's
`scale_calibration`). `capped_iteration_matches_scalar` checks both scales on the GPU
against the CPU.

**Thinned held-out frames** (`emc_sweep`). Each test frame is thinned to a target
number of Bragg photons with its background kept: every unmasked entry's count K
becomes Binomial(K, p) + Poisson((1 − p)·c·b), with p = target / (DIALS' summed
intensity to 6 Å). Mean photons per frame stay at 1.52–1.53·10⁶ against 1.53–1.54·10⁶
unthinned, nearly all background. The 4-iteration patch map, the order-100 screen with
clip 10 (top 1000), rescored under cap 5 with the scale fitted at each rotation:

| Bragg photons per frame | frames | screen: a pick within 2δθ (18.9 mrad) | MAP within 37.8 mrad |
|---|---|---|---|
| unthinned | 300 | 289 | 233 (78 %) |
| 3000 | 215 | 209 | 180 (84 %) |
| 1000 | 291 | 266 | 188 (65 %) |
| 300 | 299 | 174 | 41 (14 %) |

Frames that had 3000–10 000 photons orient as often thinned to 3000 (125/153) as
unthinned (123/153): above about 1000 photons the map and the score limit, not the
photons. At 300 photons (about one per reflection, against about 2.5 background
counts per pixel) the screen still keeps a near pick for 174 frames, but the exact
score prefers a wrong orientation on most of them.

**First passes** (screen recall within 2δθ of the pass's order, by target; `blur` is
a dense map of Gaussian peaks with the checkpoint's MTZ intensities, σ widened in
quadrature by δθ/(2d); clip 10·f² for f×f binning):

| d (Å) : order : bin : map | samples | screen (s), 300 frames | unthinned | 3000 | 1000 | 300 |
|---|---|---|---|---|---|---|
| 6 : 100 : 1 : sharp | 1.25·10⁷ | 270 | 289 | 209 | 266 | 174 |
| 6 : 50 : 1 : sharp | 1.56·10⁶ | 34 | 278 | 202 | 249 | 132 |
| 6 : 50 : 1 : blur | 1.56·10⁶ | 60 | 262 | 202 | 225 | 61 |
| 6 : 25 : 1 : sharp | 195 375 | 5 | 251 | 179 | 176 | 102 |
| 6 : 25 : 1 : blur | 195 375 | 7 | 202 | 162 | 119 | 44 |
| 8 : 50 : 1 : blur | 1.56·10⁶ | 33 | 254 | 196 | 219 | 82 |
| 8 : 35 : 1 : blur | 536 025 | 11 | 235 | 188 | 187 | 66 |
| 8 : 35 : 2 : blur | 536 025 | 3 | 245 | 193 | 204 | 81 |
| 10 : 35 : 2 : blur | 536 025 | 2 | 227 | 169 | 181 | 80 |
| 10 : 25 : 2 : blur | 195 375 | 1 | 222 | 167 | 161 | 74 |
| 10 : 25 : 4 : blur | 195 375 | 0 | 227 | 171 | 172 | 84 |
| 12 : 20 : 2 : blur | 100 050 | 0 | 202 | 140 | 137 | 75 |

Binning raises recall at every setting tried, as well as cutting the cost. The
Gaussian map is worse than the trained one at the same setting (6 Å, order 25: 202
against 251), so it undersells the lower-resolution passes, which used it. Even so,
on the weakest frames the full order-100 pass at 6 Å keeps the most. A coarse pass's
picks rescored directly are poor (order 50: 99/291 at 1000 photons, against 188 at
order 100): the exact score is sharp, and a sample up to δθ = 19 mrad off scores
below a wrong orientation. A coarse pass needs local refinement before the exact
score, as the schedule's hierarchical levels give.

**The held-out EMC with the cap** (`quicken emc`, all 3343 frames, the 3043 training
frames fixed at DIALS, the 300 test frames free; patch map, blank template, a random
seed; one stage at 6 Å with a global search at order 100 screened to 1000, 4
iterations, the scale held for the first; `emc_heldout` on the result):

| Run | Test MAP within δθ (9.4 mrad) | within 2δθ | median misorientation (mrad) | map CC with DIALS' IMEAN | wall |
|---|---|---|---|---|---|
| Poisson | 122 | 152 | 17.4 | 0.731 | 18 min 35 s |
| cap 5, screen clip 10, two scales | **185** | **231** | 7.8 | 0.737 | 19 min 18 s |

By Bragg photons the capped run orients 3/8 test frames at 300–1000, 51/76 at
1000–3000, 119/153 at 3000–10 000 and 58/62 above (within 2δθ). The calibration ran
once, before the first iteration: ratios 0.027 (map) and 0.012 (score) on the random
seed. The full EMC matches the held-out rescoring (233), and keeping the Poisson scale
for the map update leaves the map as good as before.

**Pilot with weak and blank frames** (as above, plus 1500 weak frames, neither hits
nor blanks, and 500 blank frames (at most 2 spots), evenly spaced; 5343 frames from
`all_6A.h5`; 1 h 37 min, 190 GB peak memory, mostly the full store's read). The test
frames orient as before (233/300 within 2δθ) and the map CC is 0.728. Each frame's log
evidence against background only (`Diagnostics::evidence`, the final iteration):

| Group | Frames | Evidence p10 | p50 | p90 | MAP probability p50 |
|---|---|---|---|---|---|
| test, MAP within 18.9 mrad | 233 | 102 | 410 | 1207 | 1.000 |
| test, MAP beyond 37.8 mrad | 66 | 54 | 308 | 904 | 1.000 |
| weak | 1500 | −1.2 | 3.1 | 190 | 0.58 |
| blank | 500 | −1.4 | −0.6 | 1.9 | 0.28 |

No blank exceeds 2, and 90 % of the test frames exceed 100, so evidence separates a
crystal from no crystal. 240 of the 1500 weak frames (16 %) exceed 100. It barely
separates a right MAP from a wrong one, and neither does the MAP probability (1.000 for
both). The score gap to the best pick beyond 37.8 mrad of the MAP, as a share of the
MAP's score, separates them only partly: above 0.22 it keeps 196 of 231 right and 33
of 67 wrong frames (held-out rescoring, cap 5, clip 10).

**Most wrong MAPs are second lattices** (`emc_frame_diag`, the 56 test frames whose MAP
is beyond 37.8 mrad and outscores DIALS under the cap). Photon excess over background
in the MAP's patches outside DIALS' patches, against a control rotation (the MAP turned
90° about x) outside DIALS' patches, each over about 48 000 pixels: the control's
excess has median 593 (p90 1935). On 46 of the 56 frames the MAP's own excess exceeds
1000 and twice the control's, and on 32 it exceeds the excess in DIALS' patches
outside the MAP's. These frames hold a second crystal that DIALS did not index, often
the brighter one, and EMC found it. Counting those, EMC places a real lattice on about
279 of the 300 test frames. A MAP away from DIALS is therefore no measure of error on
multi-lattice serial data. Per-frame lattice counts, or [Lan18]'s multi-crystal
criterion on the converged posterior, are needed before merging EMC's frames.

Three findings:

1. **Sampling.** At order 25 a sharp map's spots fall outside their patches for the
   nearest sample (22 mrad × |q| = 0.0037 Å⁻¹ at 6 Å, beyond the 0.0035 radius). Finer
   orders recover the frames the model favours: at order 100 only 3 failures are search
   misses. The screen makes that affordable (8 min for 300 frames against
   1.25·10⁷ samples; it scales with frames × samples).
2. **The model.** Even at order 100, 172 of 300 frames prefer a wrong orientation over
   DIALS' under the 20-iteration dense map. The synthetic frames (true model, radial
   background) oriented 30/32 at 3000 photons. So the learned map, not the information
   in the frames, limits orientation. The patch map is far cleaner and does best at
   order 100 (147/300), but it needs the finer sampling: at order 50 most of its
   failures (113) are search misses, at order 100 still 28. Under it 125 frames prefer
   a wrong orientation.
3. **Convergence.** The expected-split update needs tens of iterations to clear the
   seed, and a global stage cannot afford that per stage. Remedies to try: a seed with
   heights near the data's scale (from the merged MTZ when there is one), an
   accelerated or exact per-voxel M-step, and holding the map's support to the patches.


## Packet 13: matrix screen

**Screen** (`screen.rs`, `cuda/screen.rs`). A global search keeps each frame's top N
orientations by the screen score log w_j + (A − S)²/(2B) (φ at its closed-form optimum,
[above](#orientability-and-the-matrix-screen-galileo)) and scores only those exactly
(`Stage::screen`, `quicken emc screen=`, default 1000 in the default schedule). The CPU
reference sums f32 terms in f64. The GPU forms, per frame tile, D = K/b − c and
Y = K/b² as dense bf16 rows over the detector table (D in f32 before rounding, so the
photon and S terms do not cancel in bf16), and per orientation tile W and W² in bf16.
cuBLAS `gemm_ex` gives A − S = W·Dᵀ and B = W²·Yᵀ with f32 accumulation. `screen_select`
keeps a 4096-entry candidate buffer per frame on the device, pruned by bitonic sort to the
top N whenever a tile overflows it.

`screen_matches_scalar` (6 frames of the packet 5 fixture, one masked, all of SO(3) at
order 5, 6300 samples in two orientation tiles; top 1, 5 and 40): every GPU pick scores
within 1 % of the score range of the CPU's N-th best, and each frame's CPU best is always
picked. The picked sets equal the CPU's on 16 of 18 frame × N cases.

**Recall on galileo-background frames** (synthetic frames as
[above](#orientability-and-the-matrix-screen-galileo), 32 per brightness, including
hit-bright ones; `--screen 1000` runs the production path, the same iteration with the
GPU screen's top 1000 and the exact score over those):

```bash
emc_orientability --cell 54,94,100,90,90,90 --space-group P212121 --mtz ../hits/merged.mtz \
    --order 25 --d-min 6 --frames 32 --targets 1000,3000,10000,30000 --rescore 1000 --bf16 \
    --screen 1000 sub1000_4A.h5
```

| Bragg photons (6 Å) | exact MAP within δθ | screened MAP = exact MAP | screened MAP within δθ | exact iteration (s) | screened iteration (s) |
|---|---|---|---|---|---|
| 1000 | 12/32 | 32/32 | 12/32 | 280 | 15 |
| 3000 | 30/32 | 32/32 | 30/32 | 279 | 13 |
| 10 000 | 31/32 | 32/32 | 31/32 | 274 | 13 |
| 30 000 | 31/32 | 32/32 | 31/32 | 274 | 13 |

The production path finds the exact search's MAP on all 128 frames, 20× faster on these
32 frames (shared with another GPU job), and the brightest frames (about 2× a p90 hit
at 6 Å) are no harder. The CPU emulation at the true scale dropped the exact MAP from its
top 1000 on one 30 000-photon frame; with the fitted φ that the kernel uses, it kept all.

## Packet 9: real-data acceptance on galileo (2026-12-09)

### Summary: extra frames over indexing (2026-12-10)

Of galileo's 25 600 images, indexing finds 3343 hits (2854 integrated by `quicken
index`), leaving 15 446 weak frames. EMC gives 5169 of them a sharp single-lattice
orientation, about 1.5× as many frames as indexing found. Conventional integration
keeps only 1065 of them (+32 %): the rest have too few spots to refine, and those
1065 raise multiplicity by a third but are about neutral to 2.2 Å. A fixed profile
integrates all 5169, but EMC's orientations (median 0.30° off) degrade every shell.
With orientation-only refinement, 3538 extra frames contribute refined data (+106 %),
improving CC½ below 3.5 Å (0.821 against 0.773) but still diluting the hits beyond.
So EMC more than doubles the frames that carry data, but turning that into better
high-resolution data needs orientations good to about 0.1°; the order-400 local
refinement pilot closes about half that gap. Details in the sections below.

| Frames | Count | Over indexed (3343) | Effect on merged data |
|---|---|---|---|
| Indexed hits (baseline) | 3343 (2854 integrated) | | CC½ 0.794, completeness 76.2 % |
| Weak frames (3–29 spots, or unindexed ≥ 30) | 15 446 | +462 % | not usable without orientations |
| EMC sharp single-lattice weak frames | 5169 | +155 % | half-map CC½ up in 8 of 10 shells of the 6 Å map |
| …integrated with full refinement | 1065 | +32 % | multiplicity 9.4 → 12.6; about neutral to 2.2 Å |
| …integrated with a fixed profile | 5169 (1065 + 4104) | +155 % | every shell worse |
| …with orientation-only refinement (3+ spots) | 3538 | +106 % | better below 3.5 Å; dilutes the hits beyond |

Spots are assigned within 0.1. The fixed-profile rows use `fixed.mode=fallback`; the
3538 come from the `always` run.

Frame classes: the 3343 indexed hits, the 6811 blanks (at most 2 spots,
`~/data/emc_packet9/galileo/blanks.txt`), and the remaining 15 446 frames as "weak"
(neither: 3–29 spots plus the ≥ 30-spot frames that did not index; the plan's 17 397
counts 1–29 spots). Every run: one stage at 6 Å, global search at order 100 screened to
1000, cap 5, screen clip 10, 4 iterations, scale held for the first, patch map, blank
template, all hits fixed at DIALS (`prior.expt=hits/indexed.expt prior.fixed=True`),
store `all_6A.h5`. Run directory `~/data/emc_p9` (`run.sh`, `compare.py`).

**Hits only** (3343 frames, 2 min 14 s): 3338 sharp single-lattice frames; 1380 of the
1432 unique reflections to 6 Å (the last shell, 6.32–6.00 Å, has 143 of 195 in both
half maps); CC with DIALS' merged IMEAN 0.745.

| d (Å) | ∞–19.0 | 19.0–13.4 | 13.4–11.0 | 11.0–9.5 | 9.5–8.5 | 8.5–7.8 | 7.8–7.2 | 7.2–6.7 | 6.7–6.3 | 6.3–6.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| half-map CC½ | 0.913 | 0.950 | 0.856 | 0.962 | 0.972 | 0.922 | 0.830 | 0.970 | 0.905 | 0.896 |

At 6 Å the hits alone already give a complete, well-determined map, so the weak frames
can only show their value in the EMC map through CC½ and CC with DIALS, and more
plausibly at higher resolution through conventional integration of their EMC
orientations.

**Hits + weak** (18 789 frames, 15 446 free; 8 h 07 min on the GPU, 182 GiB peak):
the same 1380 reflections; half-map CC½ up in 8 of 10 shells, but CC with DIALS'
IMEAN down to 0.703.

| d (Å) | ∞–19.0 | 19.0–13.4 | 13.4–11.0 | 11.0–9.5 | 9.5–8.5 | 8.5–7.8 | 7.8–7.2 | 7.2–6.7 | 6.7–6.3 | 6.3–6.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| half-map CC½ | 0.964 | 0.966 | 0.985 | 0.975 | 0.929 | 0.946 | 0.924 | 0.954 | 0.967 | 0.966 |

Of the weak frames, 5169 have a sharp single-lattice MAP (evidence median 87, 2400
above 100), 1193 are diffuse and 9084 are flagged multi-lattice. The multi-lattice
frames have median evidence 0.9 (quartiles −0.4, 7.4): mostly frames without signal
whose posterior splits between peaks, not second lattices as among the held-out hits.
The flag excludes them from the map either way, but it should not be read as a lattice
count on weak data. (`emc.json` frame `image` is 0-based; the image lists are 1-based.)

### The conventional handoff: strong-spot tolerance

`quicken emc input.strong=… output.refl=…` (here a resume of the finished checkpoint:
`input.state`, 5 min, 190 GB peak for the store read) exports the MAP crystals and
assigns each frame's strong spots (from `quicken find_spots` on all 25 600 images) at
fractional-hkl tolerance 0.3, as `quicken index` does. Integrating, scaling and merging
the hits that way (`quicken integrate … output.batch_size=100000`, `quicken scale`,
`quicken merge anomalous=False`), against the original pipeline from `quicken index`:

| Hits integrated from | spots per crystal (median) | crystals integrated | observations | CC½ overall | to 3.48 Å |
|---|---|---|---|---|---|
| `quicken index` (original) | 40 | 2854 | 926 840 | 0.794 | 0.773 |
| EMC export, tolerance 0.3 | 51 | 2707 | 1 183 011 | 0.666 | 0.631 |
| DIALS crystals, EMC's spots (0.3) | 51 | 2934 | 1 223 821 | 0.659 | |
| EMC export, spots within 0.2 | | 2660 | 1 081 646 | 0.733 | |
| EMC export, spots within 0.15 | | 2614 | 962 124 | 0.762 | |
| EMC export, spots within 0.1 | 35 | 2478 | 792 134 | 0.804 | |

EMC's fixed crystals agree with DIALS' to about 10⁻⁴, and swapping DIALS' crystals in
changes nothing: the loss is in the spots. `quicken index` keeps only spots that
survive its stills refinement and outlier rejection; EMC's assignment keeps every spot
within 0.3, about 30 % more, and integration fits wider profiles to them (1390–1450
reflections per crystal against 1080). Within 0.1 the merge matches the original's
CC½, at the cost of crystals that fall under the 10 spots profile refinement needs.
These runs filtered outside quicken (`~/data/emc_p9/filter_refl.py`); the tolerance
is now `output.hkl_tolerance`, default 0.1 (rejecting outliers by a refinement, as
indexing does, remains an option). `quicken scale` rejected mixed inputs whose Hall
symbols differ only by DIALS' leading space (`' P 2ac 2ab'` against EMC's
`'P 2ac 2ab'`); it now compares the parsed groups.

### The weak frames, integrated conventionally

The hits + weak checkpoint exported with strong spots (8508 MAP crystals, 8095 with
spots; the expt and refl are written in a minute, but the resume then rebuilds the map
for the default `output.mtz`/`diagnostics` on the CPU without patch storage, still
running after 5 h when stopped: pass `output.mtz=None output.diagnostics=None` for a
handoff-only export). The weak frames' 5169 crystals, filtered to a tolerance
(`weak_conv_now.sh`), integrated, then scaled and merged with the hits' original
`integrated_1`:

| Weak crystals | integrated | failed | 0 spots | observations | completeness | CC½ overall |
|---|---|---|---|---|---|---|
| none (hits only) | | | | 926 840 | 76.2 % | 0.794 |
| all, spots within 0.1 | 1065 | 3434 | 670 | 1 313 374 | 80.2 % | 0.748 |
| all, spots within 0.15 | 1263 | 3305 | 601 | 1 515 366 | 81.7 % | 0.679 |
| evidence > 100, within 0.1 | 1033 of 2400 | 1363 | 4 | 1 308 064 | 80.2 % | 0.752 |

| d (Å) | ∞–3.48 | 3.48–2.77 | 2.77–2.42 | 2.42–2.19 |
|---|---|---|---|---|
| hits only | 0.773 | 0.806 | 0.600 | 0.348 |
| + weak, 0.1 | 0.754 | 0.801 | 0.611 | 0.381 |
| + weak, 0.15 | 0.709 | 0.764 | 0.577 | 0.323 |
| + weak evidence > 100, 0.1 | 0.766 | 0.789 | 0.600 | 0.377 |

Attrition is in refinement, not in EMC: integration refines each crystal against its
strong spots and needs 10 after outlier rejection. At tolerance 0.1, 944 weak
crystals keep 1–2 spots (outlier rejection cannot start), 1550 keep 3–9, and of the
2005 with ten or more about half fall under ten after rejection; before any filter
only 2757 of the 5169 have ten spots within 0.3 (median 11). Selecting by evidence
picks nearly the same integrable crystals (1033 against 1065).

The integrated weak crystals raise multiplicity by a third (9.4 to 12.6) but add
completeness only beyond 1.6 Å, where CC½ is zero, and are about neutral to 2.2 Å:
mean I/σ(I) rises (3.5 to 3.9 at 3.48–2.77 Å), CC½ falls in the lowest shell and
rises at 2.4–2.2 Å. The wider tolerance is worse everywhere. Overall CC½ falls with
the high-resolution noise and is not the measure here. So for galileo: EMC orients a
third of the weak frames sharply and their photons tighten the 6 Å map (half-map
CC½), but through the conventional handoff they add no useful data beyond the 3343
hits. Per-crystal refinement does limit the handoff, so the plan's
[fixed profiles for EMC-oriented stills](quicken-emc-plan.md#fixed-profiles-for-emc-oriented-stills)
applies, with the MAP crystal held fixed too: about 4100 sharp weak crystals with at
least one spot are waiting for it. The other route is EMC's own map at higher
resolution. Albion is still to run.

### Fixed-profile integration of the weak crystals

`quicken integrate profile.ellipsoid.fixed.mode=fallback|always` (docs/integration.md
§2) integrates crystals that fail refinement with their input crystal and a fixed
mean Σ. On the 5169 sharp weak crystals (spots within 0.1), merged with the hits as
above (`~/data/emc_p9/fixed/`): every crystal integrates, 4104 of them unrefined. The
mean Σ of the weak crystals that refine (σ 0.29, 0.61, 0.72 × 10⁻³ Å⁻¹) is that of
the hits (0.27, 0.62, 0.72), whose profiles all share one lab-frame shape (narrowest
along the beam).

| d (Å) | ∞–3.48 | 3.48–2.77 | 2.77–2.42 | 2.42–2.19 | completeness | CC½ overall |
|---|---|---|---|---|---|---|
| hits only | 0.773 | 0.806 | 0.600 | 0.348 | 76.2 % | 0.794 |
| + 1065 refined weak | 0.754 | 0.801 | 0.611 | 0.381 | 80.2 % | 0.748 |
| + fallback, Σ from the run | 0.768 | 0.680 | 0.464 | 0.258 | 88.6 % | 0.295 |
| + fallback, Σ from the hits | 0.711 | 0.681 | 0.479 | 0.266 | 88.3 % | 0.368 |
| + all 5169 unrefined (always) | 0.722 | 0.608 | 0.372 | 0.194 | 88.6 % | 0.238 |

The unrefined crystals degrade every shell, and integrating even the refinable ones
unrefined is worst: the orientation, not the profile, is the problem. EMC's MAP
orientations (order 100, 6 Å) lie a median 0.30° (90 % 0.56°) from the refined
crystals of the same frames. At 3 Å that moves the RLP by 1.8 × 10⁻³ Å⁻¹, 2.5× the
profile's widest σ, so the shoebox sums background beside the spot. Fixed profiles need
orientations good to about 0.1° at 3 Å: a finer EMC stage (local refinement to a higher
order) or an orientation-only refinement that a few spots can support (3 parameters
against the ellipsoid refinement's cell and Σ).

With orientation-only refinement (`fixed.refine_orientation`, default on; 3+ spots),
2473 of the 4104 fallback crystals and 3538 of 5169 in `always` get a refined
orientation. On the 1065 crystals that also refine fully, it halves the distance to
the full refinement (median 0.30° to 0.15°, 90 % 0.45°).

| d (Å) | ∞–3.48 | 3.48–2.77 | 2.77–2.42 | 2.42–2.19 |
|---|---|---|---|---|
| + fallback, orientation refined | 0.821 | 0.716 | 0.477 | 0.239 |
| + always, orientation refined (Σ from the hits) | 0.800 | 0.735 | 0.485 | 0.234 |

The lowest shell now beats the hits alone (0.773), but from 3.5 Å the weak crystals
still dilute the hits: 0.15° is not yet the ≈ 0.1° that 3 Å needs, and 1631 fallback
crystals have fewer than 3 spots.

### Pilot: local refinement to order 400 at 4 Å (2026-12-10)

300 test frames, evenly spaced among the 1065 weak crystals that refine fully (whose
refined crystals are the reference), free; the 3343 hits fixed at DIALS. A 4 Å store of
those frames plus 1000 blanks (`emc_extract --d-min 4 --frames`, 47 s, 39 GB, 65 GB
peak) and a 4 Å multiplicative template from the blanks (χ² per entry 1.0009 against
the radial 1.0246). Run A: the full run's stage alone (6 Å, global order 100 screened to
1000, 4 iterations). Run B: that stage, then a local stage at 4 Å over orders 100 → 200
→ 400 (3 iterations, a fixed-posterior step first). Both with `radius_growth=0.00472`,
the order-100 default, so stage 1 is as before. Directory `~/data/emc_p9/pilot`.

| | A | B |
|---|---|---|
| wall time | 21 min 36 s | 41 min 33 s |
| peak memory | 73 GiB | 194 GiB |
| stage 1 iterations | 337, 311, 297, 301 s | the same |
| local iterations | | 618 s (samplings at 200 and 400 built, fixed-posterior step), 83 s, 89 s |
| scored pairs per local iteration | | 8500 (about 29 per test frame) |

The local search itself is cheap; the first local iteration's sampling build and the
order-400 zone (8·10⁸ samples) cost the time and the memory. Against the reference,
modulo 222 (`misorient.py`):

| Orientations | exported | misorientation p25 / p50 / p90 | ≤ 0.1° | ≤ 0.2° |
|---|---|---|---|---|
| full run, order 100 | 300 | 0.22 / 0.31 / 0.52° | 7 | 55 |
| A | 295 | 0.23 / 0.33 / 0.64° | 7 | 51 |
| B | 296 | 0.17 / 0.26 / 0.61° | 21 | 102 |

The reference has its own error (orientation-only refinement lands a median 0.15° from
it), so the distance overstates B's error. The strong spots hardly distinguish them
(per-frame median spot residual: reference 1.19 px, full run 1.68, B 1.62,
orientation-only refinement 1.44): turns across the beam barely move spots. What they
move is which reflections lie on the Ewald sphere, which integration measures.
Integrating the test frames unrefined (`fixed.mode=always`, the hits' Σ, no spots),
reflections with I/σ > 3 on the 291 frames in all four sets:

| Orientations | d > 4 Å | 4–2.5 Å |
|---|---|---|
| reference (full refinement) | 10 373 | 5991 |
| full run, order 100 | 9501 | 3917 |
| A | 9382 | 3833 |
| B | 10 087 | 4964 |

The local stage recovers about half of the high-resolution signal that the order-100
orientations lose. Of each 85 s local iteration the logged GPU preparation is about
10 s, and scoring 8500 pairs is negligible; the rest is presumably the passes over
every frame's 1.2·10⁶ pixels at 4 Å (score, scale and update), fixed hits included:
about 23 ms per frame (inferred, not timed separately). For all 18 789 frames that is
about 7 min per local iteration, plus about 9 min once for the samplings and 7 min for
the map export (half volumes 238 s, a patch index rebuild 192 s). The order-400 sampling takes about
120 GiB above the 6 Å run's memory, and the 4 Å store for every frame would be about
3.4× the 6 Å one: it needs packet 11's streaming store or a store of the sharp
frames only.

### Integrated experiments as input (2026-12-10)

`quicken emc integrated_1.expt strong.refl` (the plan's Command and scope) checked on
400 galileo frames (300 hits, 100 weak), order 50 at 6 Å, two iterations: the
sequence is rebuilt from the imageset (25 600 images), the cell defaults to the
crystals' median (53.92, 93.68, 100.05), 6811 images with ≤2 strong spots are blanks
(the template fitted to 200 of them in 2.3 s), and 2854 integrated crystals are fixed
priors. 153 of the 400 frames are free (the weak frames and 53 indexed hits without an
integrated crystal); 64 exported with MAP probability ≥ 0.9 at this coarse order, and
`quicken integrate emc_free.expt emc_oriented.refl profile.ellipsoid.fixed.mode=fallback`
integrated all 64 (62 with the fixed profile, 32 of those with a refined orientation).
The imported-input form gives the same MTZ, `.expt` (bar its history timestamp) and
`.refl` datasets as before the change with the CPU backend (24 of those frames, order
20, two iterations, 200 s each; 400 frames at order 50 had not finished one CPU
iteration in 8 hours). Two CUDA runs of the pre-change binary differ from each other in
the last digits of ΔW (0.5340843271 vs 0.5340843278), so CUDA can't show it.

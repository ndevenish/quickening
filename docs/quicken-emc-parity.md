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

The plan's [Budgets](quicken-emc-plan.md#budgets) model, from `census_budget.py`, at the
assumed 10¹² p·o/s. Each entry is scored once per orientation. M_data counts the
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
  requirement.

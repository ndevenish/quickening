"""The EMC feasibility census summary and budgets (docs/quicken-emc-plan.md, packet 0).

Joins the per-frame census of `emc_census` (CSV + JSON) with DIALS' indexed images
and prints, in Markdown:

1. frames and photons per class (indexed by `dials.ssx_index`; screen hit, ≥ 30 spots,
   not indexed; weak, 1–29 spots; blank, 0 spots);
2. the plan's Budgets model with the measured numbers.

Run with a DIALS python (dxtbx and numpy):

    dials.python tools/emc/census_budget.py census.csv census.json indexed.expt \\
        --a-max 79.1 --laue-order 8 [--d-min 2.0] [--d-global 3.0]

The model (Budgets in the plan; [Lan] calibrates every constant):
- n_f = ceil(3.8 a_max / d_min), n_c = round(0.4 n_f), global n_g = ceil(1.5 a_max /
  d_global) ([Lan]: 150, 60 and 40 for HEWL at 2 Å and 3 Å);
- M_rot(n) = 10 (5 n³ + n) / |G| over the fundamental zone;
- one scored photon-orientation (p·o) per sparse entry (non-zero pixel) and orientation:
  global = M_data N(d_global) M_rot(n_g); local = M_data N(d_min) N_p M_rot(n_f)/M_rot(n_c);
  full-detector S_j = M_pix(d) M_rot(n) (the denominator splat costs the same again);
- memory: photons 4 B per entry + 2 B per multi-count entry, sparse P 8 B per entry
  (N_p M_rot(n_f)/M_rot(n_c) per frame), model (8 a_max / d_min + 1)³ f32 voxels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math

import numpy as np
from dxtbx.model.experiment_list import ExperimentListFactory


def m_rot(n: int) -> int:
    return 10 * (5 * n**3 + n)


def sci(x: float) -> str:
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    return f"{x / 10**e:.1f}·10^{e}" if abs(e) > 2 else f"{x:.3g}"


def duration(s: float) -> str:
    if s < 120:
        return f"{s:.2g} s"
    if s < 7200:
        return f"{s / 60:.2g} min"
    if s < 172800:
        return f"{s / 3600:.2g} h"
    return f"{s / 86400:.2g} d"


def gib(b: float) -> str:
    return f"{b / 2**30:.3g} GiB"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("csv")
    p.add_argument("json")
    p.add_argument("indexed", help="dials.ssx_index indexed.expt")
    p.add_argument("--a-max", type=float, required=True, help="longest cell edge (Å)")
    p.add_argument("--laue-order", type=int, required=True, help="|G|, rotations in the Laue group")
    p.add_argument("--d-min", type=float, default=2.0)
    p.add_argument("--d-global", type=float, default=3.0)
    p.add_argument("--n-p", type=float, default=100.0, help="probable coarse samples per frame")
    p.add_argument("--rate", type=float, default=2.3e10, help="score p·o per second")
    p.add_argument("--integral-rate", type=float, default=4.5e10, help="S_j pixels/s")
    p.add_argument("--denominator-rate", type=float, default=6.1e10, help="denominator pixels/s")
    p.add_argument("--frames", type=float, default=1e6, help="M_data for the projection")
    a = p.parse_args()

    meta = json.load(open(a.json))
    with open(a.csv) as f:
        rows = list(csv.DictReader(f))
    image = np.array([int(r["image"]) for r in rows])
    n_spots = np.array([float(r["n_spots"]) for r in rows])
    shells = meta["shells"]

    def upto(d: float) -> list[int]:
        """Shells inside resolution d (an edge of the census shells)."""
        if not any(math.isclose(s["d_min"], d) for s in shells):
            raise SystemExit(f"{d} Å is not a shell edge: rerun emc_census with --shells")
        return [i for i, s in enumerate(shells) if s["d_min"] >= d - 1e-9]

    def col(kind: str, d: float) -> np.ndarray:
        return sum(np.array([float(r[f"{kind}_{i}"]) for r in rows]) for i in upto(d))

    el = ExperimentListFactory.from_json_file(a.indexed, check_format=False)
    indexed_images = {e.scan.get_image_range()[0] for e in el}
    indexed = np.isin(image, list(indexed_images))

    classes = {
        "indexed": indexed,
        "hit, not indexed": ~indexed & (n_spots >= 30),
        "weak (1–29 spots)": ~indexed & (n_spots >= 1) & (n_spots < 30),
        "blank (0 spots)": ~indexed & (n_spots == 0),
    }
    dg, dm = a.d_global, a.d_min
    nz_g, nz_m = col("nonzero", dg), col("nonzero", dm)
    ph_m, mu_m = col("photons", dm), col("multi", dm)
    print(f"## {meta['data']}\n")
    print(
        f"{meta['frames']} frames, λ = {meta['wavelength']} Å, "
        f"{meta['image_size'][0]}×{meta['image_size'][1]} px, "
        f"{meta['usable_pixels']} usable, detector to {meta['detector_d_min']:.2f} Å; "
        f"{len(indexed_images)} images indexed ({len(el)} lattices).\n"
    )
    print(
        f"| Class | Frames | Entries ≤ {dg} Å, median (mean) | Entries ≤ {dm} Å, median (mean) "
        f"| Photons ≤ {dm} Å, median | Multi-count entries |"
    )
    print("|---|---|---|---|---|---|")
    for name, m in classes.items():
        if not m.any():
            print(f"| {name} | 0 | | | | |")
            continue
        print(
            f"| {name} | {m.sum()} | {np.median(nz_g[m]):.0f} ({nz_g[m].mean():.0f}) "
            f"| {np.median(nz_m[m]):.0f} ({nz_m[m].mean():.0f}) | {np.median(ph_m[m]):.0f} "
            f"| {100 * mu_m[m].sum() / nz_m[m].sum():.1f} % |"
        )

    print("\nEntries per frame by shell (mean, non-blank frames):\n")
    nb = n_spots >= 1
    head = [
        f"{s['d_max'] if s['d_max'] else '∞'}–{s['d_min']}" for s in shells if s["usable_pixels"]
    ]
    print("| | " + " | ".join(head) + " |")
    print("|---" * (len(head) + 1) + "|")
    used = [i for i, s in enumerate(shells) if s["usable_pixels"]]
    print(
        "| M_pix | " + " | ".join(str(shells[i]["usable_pixels"]) for i in used) + " |"
    )
    ent = [np.array([float(r[f"nonzero_{i}"]) for r in rows])[nb].mean() for i in used]
    print("| entries | " + " | ".join(f"{e:.0f}" for e in ent) + " |")
    frac = [e / shells[i]["usable_pixels"] for e, i in zip(ent, used)]
    print("| entries / M_pix | " + " | ".join(f"{f:.3f}" for f in frac) + " |")

    # Budgets over the non-blank frames (what `screen` would pass on).
    n_g = math.ceil(1.5 * a.a_max / dg)
    n_f = math.ceil(3.8 * a.a_max / dm)
    n_c = round(0.4 * n_f)
    g = a.laue_order
    mr_g, mr_c, mr_f = m_rot(n_g) / g, m_rot(n_c) / g, m_rot(n_f) / g
    mpix_g = sum(shells[i]["usable_pixels"] for i in upto(dg))
    mpix_m = sum(shells[i]["usable_pixels"] for i in upto(dm))
    n_glob, n_loc = nz_g[nb].mean(), nz_m[nb].mean()
    multi = mu_m[nb].mean()
    fine_per_frame = a.n_p * m_rot(n_f) / m_rot(n_c)
    side = math.ceil(8 * a.a_max / dm) + 1
    print(
        f"\nBudgets for M_data = {sci(a.frames)} non-blank frames like these "
        f"(N = {n_glob:.0f} entries to {dg} Å, {n_loc:.0f} to {dm} Å), |G| = {g}, "
        f"n_g = {n_g}, (n_c, n_f) = ({n_c}, {n_f}), N_p = {a.n_p:.0f}.\n"
        f"Rates: score {sci(a.rate)} p·o/s, S_j {sci(a.integral_rate)} pixels/s, "
        f"denominator {sci(a.denominator_rate)} pixels/s.\n"
    )
    stages = [
        ("global, n_g", a.frames * n_glob * mr_g, mr_g, a.rate, True),
        ("local (n_c, n_f)", a.frames * n_loc * fine_per_frame,
         f"{sci(fine_per_frame)} per frame", a.rate, True),
        ("full-detector S_j at n_g", mpix_g * mr_g, mr_g, a.integral_rate, False),
        ("full-detector S_j at n_f", mpix_m * mr_f, mr_f, a.integral_rate, False),
        ("full-detector denominator at n_f (all exposed)",
         mpix_m * mr_f, mr_f, a.denominator_rate, False),
    ]
    here = nb.sum()
    scale = here / a.frames
    print(f"| Stage (per iteration) | M_rot | Entry-orientation pairs | Time | At this dataset's {here} frames |")
    print("|---|---|---|---|---|")
    for name, po, mr, rate, frame_dependent in stages:
        mr = mr if isinstance(mr, str) else sci(mr)
        po_here = po * scale if frame_dependent else po
        print(
            f"| {name} | {mr} | {sci(po)} | {duration(po / rate)} "
            f"| {sci(po_here)}, {duration(po_here / rate)} |"
        )
    photons_b = a.frames * (4 * n_loc + 2 * multi)
    p_b = a.frames * fine_per_frame * 8
    model_b = 4 * side**3
    print(
        f"\nMemory at {sci(a.frames)} frames: photons {gib(photons_b)}, sparse P {gib(p_b)}; "
        f"at {here}: photons {gib(photons_b * scale)}, P {gib(p_b * scale)}. "
        f"Model {side}³ = {gib(model_b)} per volume.\n"
    )


if __name__ == "__main__":
    main()

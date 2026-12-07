"""Detector pixels inside the lattice patches, per orientation (docs/quicken-emc-plan.md).

For random crystal orientations, count the pixels whose q = s1 - s0 lies within r_p of
a reciprocal-lattice point, and the reflections they belong to. This is the work of a
background-free (reflection-driven) score and of S_j over a lattice-restricted model,
against every pixel for the full-detector passes. Single-panel detectors, orthogonal
cells (the case measured); no mask.

    python tools/emc/patch_footprint.py imported.expt --cell 54,94,100 \\
        [--d-min 4,3,2] [--r-p 0.0035,0.00175,0.001] [--orientations 6] [--blur B] [--step S]
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    w, x, y, z = (u := rng.normal(size=4)) / np.linalg.norm(u)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pixel_q(expt: dict) -> np.ndarray:
    panel = expt["detector"][0]["panels"][0]
    beam = expt["beam"][0]
    fast, slow = np.array(panel["fast_axis"]), np.array(panel["slow_axis"])
    origin = np.array(panel["origin"])
    nx, ny = panel["image_size"]
    size = panel["pixel_size"][0]
    wavelength = beam["wavelength"]
    # dxtbx's beam direction points at the source.
    s0 = -np.array(beam["direction"]) / np.linalg.norm(beam["direction"]) / wavelength
    i, j = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5)
    lab = origin + (i * size)[..., None] * fast + (j * size)[..., None] * slow
    s1 = lab / np.linalg.norm(lab, axis=-1, keepdims=True) / wavelength
    return (s1 - s0).reshape(-1, 3)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("expt")
    p.add_argument("--cell", required=True, help="a,b,c (Å), orthogonal")
    p.add_argument("--d-min", default="4,3,2")
    p.add_argument("--r-p", default="0.0035,0.00175,0.001")
    p.add_argument("--orientations", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--blur",
        type=float,
        default=0.0,
        help="add blur·|q| to r_p (Å⁻¹ per Å⁻¹): κ·δθ, the orientation-sampling error",
    )
    p.add_argument(
        "--step",
        type=float,
        default=None,
        help="model voxel (Å⁻¹): count a pixel when any of its 8 trilinear stencil "
        "voxels lies within r_p of a lattice point, as the model interpolates",
    )
    args = p.parse_args()
    cell = np.array([float(x) for x in args.cell.split(",")])
    q = pixel_q(json.load(open(args.expt)))
    d = 1 / np.linalg.norm(q, axis=1)
    print("| d_min (Å) | r_p (Å⁻¹) | Pixels to d_min | In patches | Fraction | Reflections | Pixels per reflection |")
    print("|---|---|---|---|---|---|---|")
    for d_min in (float(x) for x in args.d_min.split(",")):
        sel = q[d >= d_min]
        for r_p in (float(x) for x in args.r_p.split(",")):
            rng = np.random.default_rng(args.seed)
            pixels, spots = [], []
            for _ in range(args.orientations):
                radius = r_p + args.blur * np.linalg.norm(sel, axis=1)
                qc = sel @ random_rotation(rng)  # q in the crystal frame
                h = qc * cell  # fractional hkl
                nearest = np.round(h)
                if args.step is None:
                    inside = np.linalg.norm((h - nearest) / cell, axis=1) < radius
                else:
                    base = np.floor(qc / args.step)
                    inside = np.zeros(len(qc), bool)
                    for corner in np.ndindex(2, 2, 2):
                        v = (base + corner) * args.step
                        hv = v * cell
                        free = np.linalg.norm((hv - np.round(hv)) / cell, axis=1) < radius
                        inside |= free
                pixels.append(inside.sum())
                spots.append(len(np.unique(nearest[inside], axis=0)))
            n, s = np.mean(pixels), np.mean(spots)
            print(
                f"| {d_min:g} | {r_p:g} | {len(sel)} | {n:.0f} | {n / len(sel):.4f} | {s:.0f} | {n / s:.0f} |"
            )


if __name__ == "__main__":
    main()

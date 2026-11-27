"""Spots from a `dials.find_spots` reflection file, per image, for quicken's spot parity
test (docs/validation.md §2).

Usage: libtbx.python strong_spots.py STRONG.refl OUT.json MASTER FRAME [FRAME ...]

For each 0-based FRAME (spots with floor(z) == FRAME), records every spot's columns in
file order: bbox, n_signal, intensity.sum.value/variance, xyzobs.px.value/variance and
id. Floats are written with Python's repr, so they round-trip exactly.
"""

import json
import math
import sys

from dials.array_family import flex


def main():
    refl, out, master, *frames = sys.argv[1:]
    frames = [int(f) for f in frames]
    r = flex.reflection_table.from_file(refl)
    z = r["xyzobs.px.value"].parts()[2]
    result = {"master": master, "reflections": refl, "frames": {}}
    for f in frames:
        sel = r.select((z >= f) & (z < f + 1))
        spots = []
        for i in range(len(sel)):
            spots.append(
                {
                    "bbox": list(sel["bbox"][i]),
                    "n_signal": sel["n_signal"][i],
                    "intensity": sel["intensity.sum.value"][i],
                    "intensity_variance": sel["intensity.sum.variance"][i],
                    "xyz": list(sel["xyzobs.px.value"][i]),
                    "xyz_variance": list(sel["xyzobs.px.variance"][i]),
                    "id": sel["id"][i],
                    "flags": sel["flags"][i],
                }
            )
        assert all(math.floor(s["xyz"][2]) == f for s in spots)
        result["frames"][str(f)] = spots
        print(f, len(spots), flush=True)
    with open(out, "w") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()

"""Strong-pixel masks from DIALS' dispersion thresholds, for quicken's threshold parity
test (docs/validation.md §2).

Usage: libtbx.python threshold_masks.py OUT.json MASTER FRAME [FRAME ...]

For each 0-based FRAME, thresholds `imageset.get_corrected_data` with
`imageset.get_mask` (as `dials.find_spots` does) using DIALS' `DispersionThresholdStrategy`
and `DispersionExtendedThresholdStrategy`, for each parameter variant in VARIANTS. Records
the number of strong pixels, a SHA-256 of their row-major indices (sorted, u32 LE) and,
when there are at most MAX_LISTED, the indices themselves.
"""

import hashlib
import json
import sys

import numpy as np
from dials.algorithms.spot_finding.threshold import (
    DispersionExtendedThresholdStrategy,
    DispersionThresholdStrategy,
)
from dxtbx.model.experiment_list import ExperimentListFactory

MAX_LISTED = 20000

# kernel_size is DIALS' PHIL order: (slow, fast).
VARIANTS = [
    {"name": "extended", "algorithm": "dispersion_extended"},
    {"name": "dispersion", "algorithm": "dispersion"},
    {"name": "extended_gain1", "algorithm": "dispersion_extended", "gain": 1.0},
    {"name": "dispersion_gain1.7", "algorithm": "dispersion", "gain": 1.7},
    {
        "name": "extended_k2x4",
        "algorithm": "dispersion_extended",
        "kernel_size": [2, 4],
        "sigma_background": 4.0,
        "sigma_strong": 2.5,
        "global_threshold": 2,
        "min_local": 0,
    },
    {
        "name": "dispersion_k4x2",
        "algorithm": "dispersion",
        "kernel_size": [4, 2],
        "min_local": 5,
    },
]
DEFAULTS = {
    "kernel_size": [3, 3],
    "gain": None,
    "sigma_background": 6.0,
    "sigma_strong": 3.0,
    "global_threshold": 0,
    "min_local": 2,
}


def strategy(v):
    cls = {
        "dispersion": DispersionThresholdStrategy,
        "dispersion_extended": DispersionExtendedThresholdStrategy,
    }[v["algorithm"]]
    return cls(
        kernel_size=tuple(v["kernel_size"]),
        gain=v["gain"],
        n_sigma_b=v["sigma_background"],
        n_sigma_s=v["sigma_strong"],
        min_count=v["min_local"],
        global_threshold=v["global_threshold"],
    )


def main():
    out, master, *frames = sys.argv[1:]
    frames = [int(f) for f in frames]
    imageset = ExperimentListFactory.from_filenames([master])[0].imageset
    variants = [{**DEFAULTS, **v} for v in VARIANTS]
    result = {"master": master, "variants": variants, "frames": {}}
    for i in frames:
        (image,) = imageset.get_corrected_data(i)
        (mask,) = imageset.get_mask(i)
        per = {}
        for v in variants:
            strong = strategy(v)(image, mask)
            idx = np.flatnonzero(strong.as_numpy_array().ravel()).astype("<u4")
            entry = {
                "n_strong": int(idx.size),
                "sha256": hashlib.sha256(idx.tobytes()).hexdigest(),
            }
            if idx.size <= MAX_LISTED:
                entry["indices"] = idx.tolist()
            per[v["name"]] = entry
        result["frames"][str(i)] = per
        print(i, {k: e["n_strong"] for k, e in per.items()}, flush=True)
    with open(out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()

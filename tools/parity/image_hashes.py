"""Per-frame hashes of the pixel values dxtbx reports, for quicken's image parity test.

Usage: libtbx.python image_hashes.py MASTER OUT.json [FRAME ...]
  Frames default to all. Each frame's `get_raw_data(i)` (a flex.int per panel) is
  converted to little-endian int32 bytes and hashed with SHA-256; a few summary values
  help diagnose a mismatch.
"""

import hashlib
import json
import sys

import numpy as np
from dxtbx.model.experiment_list import ExperimentListFactory


def main():
    master, out, *frames = sys.argv[1:]
    expts = ExperimentListFactory.from_filenames([master])
    imageset = expts[0].imageset
    fmt = imageset.get_format_class().get_instance(imageset.paths()[0])
    n = fmt.get_num_images()
    frames = [int(f) for f in frames] or list(range(n))
    result = {"master": master, "n_images": n, "frames": {}}
    for i in frames:
        (data,) = fmt.get_raw_data(i)
        a = data.as_numpy_array().astype("<i4", copy=False)
        result["frames"][str(i)] = {
            "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "shape": list(a.shape),
            "sum": int(a.astype(np.int64).sum()),
            "n_minus1": int((a == -1).sum()),
            "n_minus2": int((a == -2).sum()),
            "max": int(a.max()),
        }
        print(i, result["frames"][str(i)]["sum"], flush=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

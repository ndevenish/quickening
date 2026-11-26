"""Static masks dxtbx reports, for quicken's static-mask parity test.

Usage: libtbx.python static_masks.py OUT.json MASTER [MASTER ...]
  For each file, per module: the shape, the number of masked (False) pixels, and a
  SHA-256 of the mask as bytes (1 = valid). `null` when the format has no static mask.
"""

import hashlib
import json
import sys

from dxtbx.model.experiment_list import ExperimentListFactory


def main():
    out, *masters = sys.argv[1:]
    result = {}
    for master in masters:
        expts = ExperimentListFactory.from_filenames([master])
        imageset = expts[0].imageset
        fmt = imageset.get_format_class().get_instance(imageset.paths()[0])
        mask = fmt.get_static_mask()
        if mask is None:
            result[master] = None
            continue
        modules = []
        for m in mask:
            a = m.as_numpy_array().astype("u1")
            modules.append(
                {
                    "shape": list(a.shape),
                    "n_masked": int((a == 0).sum()),
                    "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                }
            )
        result[master] = modules
        print(master, [m["n_masked"] for m in modules], flush=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

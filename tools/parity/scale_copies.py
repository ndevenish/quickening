"""Make a synthetic full-size scaling input from one unscaled `.expt`/`.refl` pair.

  scale_copies.py <input.expt> <input.refl> <out-dir> <N>

Writes `<out-dir>/input-K.{expt,refl}` for K = 0..N-1. Each is the input with `-copyK`
appended to every experiment identifier (in the `.expt` and in the `.refl`'s
`identifiers` attribute). Copy 0 keeps the input's intensities; copy K > 0 adds
N(0, σ²) noise to `intensity.sum.value` (σ² = `intensity.sum.variance`, seeded by K),
so the copies are not identical observations and the outlier rounds and error model see
realistic scatter. Everything else, the scaling models in the `.expt` included, is copied.

Used for profiling `quicken scale` at full size without the PAL inputs (72 copies of
Helsinki's `reindex/processed_0` pair: 72,792 crystals, 113M rows, against the full
job's 72,856 and 118.8M). The result is not a parity fixture.

Runs under the DIALS python (h5py, hdf5plugin, numpy).
"""

import json
import shutil
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the bitshuffle filter for writing)
import numpy as np


def main():
    expt, refl, out, n = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    experiments = json.loads(expt.read_text())
    originals = [e["identifier"] for e in experiments["experiment"]]
    for k in range(n):
        for e, identifier in zip(experiments["experiment"], originals):
            e["identifier"] = f"{identifier}-copy{k}"
        (out / f"input-{k}.expt").write_text(json.dumps(experiments))
        target = out / f"input-{k}.refl"
        shutil.copyfile(refl, target)
        with h5py.File(target, "r+") as f:
            group = f["dials/processing/group_0"]
            names = [
                (s.decode() if isinstance(s, bytes) else s) + f"-copy{k}"
                for s in group.attrs["identifiers"]
            ]
            del group.attrs["identifiers"]
            group.attrs.create("identifiers", names, dtype=h5py.string_dtype())
            if k > 0:
                value = group["intensity.sum.value"]
                variance = group["intensity.sum.variance"][...]
                rng = np.random.default_rng(k)
                sigma = np.sqrt(np.clip(variance, 0.0, None))
                value[...] = value[...] + rng.standard_normal(len(sigma)) * sigma
        print(f"copy {k} written", flush=True)
    print(f"{n} copies of {refl} in {out}")


if __name__ == "__main__":
    main()

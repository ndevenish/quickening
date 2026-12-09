"""Copy a scaled `.expt`/`.refl` pair N times under new crystal identifiers
(merge plan, packet 2: the memory check).

  merge_copies.py <scaled.expt> <scaled.refl> <out-dir> <N>

Writes `<out-dir>/copy-K.{expt,refl}` for K = 0..N-1. Each is the input with `-copyK`
appended to every experiment identifier (in the `.expt` and in the `.refl`'s
`identifiers` attribute); nothing else changes. `quicken merge` refuses a crystal given
twice, so merging one input N times over needs N sets of identifiers.

Runs under the DIALS python (h5py).
"""

import json
import shutil
import sys
from pathlib import Path

import h5py


def main():
    expt, refl, out, n = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    experiments = json.loads(expt.read_text())
    originals = [e["identifier"] for e in experiments["experiment"]]
    for k in range(n):
        for e, identifier in zip(experiments["experiment"], originals):
            e["identifier"] = f"{identifier}-copy{k}"
        (out / f"copy-{k}.expt").write_text(json.dumps(experiments))
        shutil.copyfile(refl, out / f"copy-{k}.refl")
        with h5py.File(out / f"copy-{k}.refl", "r+") as f:
            group = f["dials/processing/group_0"]
            names = [
                (s.decode() if isinstance(s, bytes) else s) + f"-copy{k}"
                for s in group.attrs["identifiers"]
            ]
            del group.attrs["identifiers"]
            group.attrs.create("identifiers", names, dtype=h5py.string_dtype())
    print(f"{n} copies of {refl} in {out}")


if __name__ == "__main__":
    main()

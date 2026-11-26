"""Check a `quicken screen output.nxs=` file against its input with dxtbx (M4d).

    libtbx.python check_subset.py INPUT.nxs SUBSET.nxs [--every N]

The subset's `NXdata/original_image` gives each frame's 1-based image number in the
input. Checks that dxtbx reads the same beam, detector and goniometer from both, the
same per-image scan properties at the selected frames, and identical raw pixels (every
`--every`-th frame, plus the first and last frame and each side of every gap). Exits
non-zero on any difference. `--every 0` checks the models only.
"""

import argparse
import sys

import h5py
import numpy as np
from dxtbx.model.experiment_list import ExperimentListFactory


def load(path):
    el = ExperimentListFactory.from_filenames([path])
    imagesets = el.imagesets()
    assert len(imagesets) == 1, f"{path}: {len(imagesets)} imagesets"
    return el, imagesets[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("subset")
    ap.add_argument("--every", type=int, default=25)
    args = ap.parse_args()

    with h5py.File(args.subset, "r") as f:
        entry = next(v for v in f.values() if v.attrs.get("NX_class") in (b"NXentry", "NXentry"))
        data = next(
            v for v in entry.values() if v.attrs.get("NX_class") in (b"NXdata", "NXdata")
        )
        original = data["original_image"][()]
    el_in, iset_in = load(args.input)
    el_out, iset_out = load(args.subset)
    n = len(iset_out)
    assert n == len(original), f"{n} images but {len(original)} original_image entries"
    print(f"{args.subset}: {n} images of {len(iset_in)}")

    failures = []
    for what in ("beam", "detector", "goniometer"):
        a = getattr(iset_in, f"get_{what}")()
        b = getattr(iset_out, f"get_{what}")()
        if a != b:
            failures.append(f"{what} differs:\n{a}\n{b}")
    scan_in, scan_out = iset_in.get_scan(), iset_out.get_scan()
    if (scan_in is None) != (scan_out is None):
        failures.append(f"scan: {scan_in} vs {scan_out}")
    elif scan_in is not None:
        idx = original - 1
        osc_in = [scan_in.get_oscillation(int(i)) for i in idx]
        osc_out = [scan_out.get_oscillation(i) for i in range(n)]
        if osc_in != osc_out:
            failures.append("scan oscillations differ at the selected frames")
        props_in = scan_in.get_property_names() if hasattr(scan_in, "get_property_names") else []
        for name in props_in:
            a = np.asarray(scan_in.get_property(name))[idx]
            b = np.asarray(scan_out.get_property(name))
            if not np.array_equal(a, b):
                failures.append(f"scan property {name} differs")

    gaps = {0, n - 1}
    for k in range(1, n):
        if original[k] != original[k - 1] + 1:
            gaps.update((k - 1, k))
    # --every 0: models only (for data files that are not all present).
    check = sorted(gaps | set(range(0, n, args.every))) if args.every else []
    for k in check:
        a = iset_in.get_raw_data(int(original[k] - 1))
        b = iset_out.get_raw_data(k)
        for pa, pb in zip(a, b):
            if not (pa.as_numpy_array() == pb.as_numpy_array()).all():
                failures.append(f"image {k} (original {original[k]}) differs")
    print(f"compared pixels of {len(check)} frames")
    if failures:
        print("\n".join(failures))
        sys.exit(1)
    print("OK: same models" + (", same pixels" if check else ""))


if __name__ == "__main__":
    main()

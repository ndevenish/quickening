"""Compare single-sweep or multi-sweep rotation outputs with a DIALS baseline."""
import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np


def load(folder):
    with h5py.File(Path(folder) / "integrated.refl") as file:
        table = file["dials/processing/group_0"]
        columns = {k: v[()] for k, v in table.items()}
        identifiers = dict(zip(table.attrs["experiment_ids"], table.attrs["identifiers"]))
        return columns, identifiers


def match(a, b, tolerance):
    def groups(data):
        cols, ids = data
        result = {}
        for i, (eid, hkl, entering) in enumerate(zip(cols["id"], cols["miller_index"], cols["entering"])):
            result.setdefault((ids[eid], *hkl, entering), []).append(i)
        return result
    aa = groups(a)
    bb = groups(b)
    x, y = (np.degrees(t[0]["xyzcal.mm"][:, 2]) for t in (a, b))
    pairs = []
    ambiguous = [0, 0]
    for key, left in aa.items():
        candidates = sorted((abs(x[i] - y[j]), i, j)
                            for i in left for j in bb.get(key, ())
                            if abs(x[i] - y[j]) <= tolerance)
        used = [set(), set()]
        for side in (0, 1):
            indices = [c[side + 1] for c in candidates]
            ambiguous[side] += sum(indices.count(i) > 1 for i in set(indices))
        for _, i, j in candidates:
            if i not in used[0] and j not in used[1]:
                used[0].add(i)
                used[1].add(j)
                pairs.append((i, j))
    if not pairs:
        raise ValueError("no matches")
    print("ambiguous", ambiguous, "unmatched", [len(z) - len(pairs) for z in (x, y)])
    return np.array(pairs).T


def compare(a, b, tolerance):
    i, j = match(a, b, tolerance)
    a, b = a[0], b[0]
    ok = all(len(i) >= 0.999 * len(t["id"]) for t in (a, b))
    print("flag differences", np.count_nonzero(a["flags"][i] != b["flags"][j]))
    for method, bit in [("sum", 256), ("prf", 512)]:
        good, other = (t["flags"] & bit != 0 for t in (a, b))
        sel = good[i] & other[j]
        print(method, "matched", sel.sum(), "of", good.sum(), other.sum())
        ok &= sel.sum() >= 0.999 * max(good.sum(), other.sum())
        k = f"intensity.{method}."
        for t, valid in [(a, good), (b, other)]:
            var = t[k + "variance"][valid]
            ok &= np.all(np.isfinite(var) & (var > 0) & np.isfinite(t[k + "value"][valid]))
        x, y = i[sel], j[sel]
        residual = (b[k+"value"][y] - a[k+"value"][x]) / np.sqrt(a[k+"variance"][x])
        median = np.median(abs(residual))
        within = np.mean(abs(residual) <= 1)
        print("median signed", np.median(residual), "absolute", median, "within 1 sigma", within,
              "median variance ratio", np.median(b[k+"variance"][y] / a[k+"variance"][x]))
        ok &= median <= 0.05 and within >= 0.995
    # Optional columns (qe; simple background statistics) must be written
    # by both or neither.
    for key in ("lp", "qe", "partiality", "zeta", "background.mean", "background.mse",
                "background.dispersion"):
        if (key in a) != (key in b):
            print(key, "written by only one of the two")
            ok = False
        elif key in a:
            change = abs(a[key][i] - b[key][j])
            scale = np.maximum(abs(a[key][i]), 1)
            print(key, "max absolute change", change.max(), "relative", (change / scale).max())
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--degrees", type=float, required=True)
    args = parser.parse_args()
    if not compare(load(args.reference), load(args.candidate), args.degrees):
        raise SystemExit("row or intensity threshold failed")

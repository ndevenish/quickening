"""Compare a quicken output pair with an HDRMX DIALS baseline, without raw images.

Run in DIALS Python. Pass the reference and candidate work directories, then
indexed or refined. Compare in file order so reordering is also a failure.
"""

import argparse
import json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  registers the reflection compression filters
import numpy as np


PREDICTION_COLUMNS = {"s1", "xyzcal.mm", "xyzcal.px", "delpsical.rad"}
EXCLUDED = np.uint64(1 << 25)
USED = np.uint64(1 << 3)
OUTLIER = np.uint64(1 << 17)


def same_model(a, b, static):
    """Allow roundoff from independent static solvers, preserving model structure."""
    if not static or a == b:
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_model(a[k], b[k], static) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_model(x, y, static) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (float, int)):
        return np.isclose(a, b, rtol=1e-8, atol=1e-10)
    return False


def compare(reference, candidate, stage, static=False):
    if static and stage != "refined":
        raise ValueError("--static applies only to refined data")

    def models(directory, table):
        data = json.loads((directory / f"{stage}.expt").read_text())
        data.pop("history", None)
        identifiers = dict(
            zip(table.attrs["experiment_ids"], table.attrs["identifiers"], strict=True)
        )
        for i, experiment in enumerate(data["experiment"]):
            if identifiers[i] != experiment["identifier"]:
                raise ValueError(
                    f"{directory}: reflection identifier mismatch for experiment {i}"
                )
            if stage == "indexed":
                experiment.pop("identifier")
        return data

    with (
        h5py.File(reference / f"{stage}.refl") as ref,
        h5py.File(candidate / f"{stage}.refl") as test,
    ):
        path = "dials/processing/group_0"
        a, b = ref[path], test[path]
        left, right = models(reference, a), models(candidate, b)
        print(
            candidate.name,
            stage,
            len(left["experiment"]),
            "experiments",
            len(a["id"]),
            "rows",
            np.count_nonzero(a["id"][:] >= 0),
            "assigned",
        )
        differences = [
            key
            for key in left.keys() | right.keys()
            if not same_model(left.get(key), right.get(key), static)
        ]
        if differences:
            print("Different experiment fields", differences)

        def columns(table):
            names = []

            def collect(key, item):
                if isinstance(item, h5py.Dataset):
                    names.append(key)

            table.visititems(collect)
            return names

        if columns(a) != columns(b):
            raise ValueError("Reflection column names differ")
        for key in columns(a):
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                print(key, x.shape, y.shape, x.dtype, y.dtype)
                differences.append(key)
                continue
            count = 0
            for start in range(0, len(x), 262144):
                block = slice(start, start + 262144)
                u, v = x[block], y[block]
                # No calculated position exists for unassigned indexing rows.
                if stage == "indexed" and key in ("xyzcal.mm", "xyzcal.px"):
                    keep = a["id"][block] >= 0
                    u, v = u[keep], v[keep]
                if static and key in PREDICTION_COLUMNS:
                    count += np.count_nonzero(
                        ~np.isclose(u, v, rtol=1e-8, atol=1e-9, equal_nan=True)
                    )
                    continue
                if key == "flags" and stage == "refined":
                    # DIALS keeps excluded_for_refinement from earlier
                    # macrocycles even on rows the final cycle used or rejected
                    # as outliers (fix drafted upstream). quicken writes each
                    # row's final-cycle state.
                    final = (v & (USED | OUTLIER)) != 0
                    stale = (u & EXCLUDED != 0) & (v & EXCLUDED == 0) & final
                    u = np.where(stale, u & ~EXCLUDED, u)
                unequal = u != v
                if u.dtype.kind == "f":
                    unequal &= ~(np.isnan(u) & np.isnan(v))
                count += np.count_nonzero(unequal)
            if count:
                print(key, count, "different values")
                differences.append(key)
        if differences:
            raise ValueError(f"{stage} differs from reference")
        print("Models and reflection columns match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("stage", choices=["indexed", "refined"])
    parser.add_argument(
        "--static",
        action="store_true",
        help="allow roundoff in static model and prediction values",
    )
    args = parser.parse_args()
    compare(args.reference, args.candidate, args.stage, args.static)

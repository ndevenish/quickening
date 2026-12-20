"""Compare two symmetrized output directories, reading tables in blocks."""
import json
from pathlib import Path
import sys
import h5py
import hdf5plugin  # noqa: F401 - register reflection compression filters
import numpy as np


def compare(ref, test):
    a, b = [json.loads((p / "symmetrized.expt").read_text()) for p in (ref, test)]
    assert [e["identifier"] for e in a["experiment"]] == [
        e["identifier"] for e in b["experiment"]
    ]
    for x, y in zip(a["crystal"], b["crystal"], strict=True):
        print(x["space_group_hall_symbol"], y["space_group_hall_symbol"])
        assert x["space_group_hall_symbol"].strip() == y["space_group_hall_symbol"].strip()
        for key in ("real_space_a", "real_space_b", "real_space_c", "A_at_scan_points"):
            if key not in x and key not in y:
                continue
            u, v = np.asarray(x[key]), np.asarray(y[key])
            err = np.linalg.norm(u-v, axis=-1) / np.linalg.norm(u, axis=-1)
            print(key, err.max())
            assert err.max() < 1e-7
    with h5py.File(ref / "symmetrized.refl") as f, h5py.File(test / "symmetrized.refl") as g:
        x, y = [h["dials/processing/group_0"] for h in (f, g)]
        assert set(x) == set(y), set(x) ^ set(y)
        for attr in ("experiment_ids", "identifiers"):
            assert np.array_equal(x.attrs[attr], y.attrs[attr]), attr
        for key in x:
            assert x[key].shape == y[key].shape, key
            for start in range(0, len(x[key]), 262144):
                s = slice(start, start + 262144)
                assert np.array_equal(x[key][s], y[key][s], equal_nan=True), (key, start)
        print(len(x), "identical columns,", len(x["id"]), "rows")


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))

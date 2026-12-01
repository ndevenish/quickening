"""Compare Quickening's symmetry-group dump with a PAL DIALS run.

The dump (stdin) is JSON lines: a counts object, then one
`[table, pair, row, h_asu, k_asu, l_asu]` row per suitable (table 0) and fit
(table 1) observation. Row offsets are translated through `parity_source_row`.
The DIALS checkpoints `groups-global.npy` and `groups-fit.npy` are
`(n, 5)` int64 arrays `[pair, source_row, h_asu, k_asu, l_asu]`.

For cold inputs the DIALS constructor runs a group-based outlier pass before
the first fit, so `groups-fit.npy` omits the rejected rows while Quickening's
fit candidates still include them (that mask is packet 5a). The checker
therefore drops the captured `initial_outlier` rows from the fit table before
comparing, mirroring the packet 2 prepared comparison.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from dials.array_family import flex
from dxtbx import flumpy


def translate(source_rows, rows):
    """Translate (pair, loaded_row) to (pair, parity_source_row)."""
    return [(pair, int(source_rows[pair][row]), h, k, l) for pair, row, h, k, l in rows]


def check(name, actual, expected):
    """Multiset-compare membership tuples and per-group multiplicities."""
    expected = [tuple(r) for r in expected.tolist()]
    actual = [tuple(r) for r in actual]
    if Counter(expected) != Counter(actual):
        missing = Counter(expected) - Counter(actual)
        extra = Counter(actual) - Counter(expected)
        raise AssertionError(
            f"{name}: membership mismatch. "
            f"missing={list(missing)[:5]}, extra={list(extra)[:5]}"
        )
    exp_groups = Counter((h, k, l) for *_, h, k, l in expected)
    act_groups = Counter((h, k, l) for *_, h, k, l in actual)
    assert exp_groups == act_groups, f"{name}: group multiplicities differ"
    n_keys = len(set((pair, row) for pair, row, *_, in expected))
    print(
        f"{name}: matched {len(expected)} rows, {n_keys} unique keys, "
        f"{len(exp_groups)} groups (max multiplicity {max(exp_groups.values())})"
    )


def compare(fixture, checkpoint, dump):
    n_pairs = len(json.loads((fixture / "subset.json").read_text()))
    tables = [
        flex.reflection_table.from_file(fixture / f"input-{pair}.refl")
        for pair in range(n_pairs)
    ]
    source_rows = [flumpy.to_numpy(t["parity_source_row"]) for t in tables]
    expected = {
        0: np.load(checkpoint / "groups-global.npy"),
        1: np.load(checkpoint / "groups-fit.npy"),
    }
    # Rows the DIALS cold-start group-based outlier pass rejected before the
    # first fit; Quickening reproduces that mask in packet 5a.
    with np.load(checkpoint / "prepared.npz") as prepared:
        prepared_keys = [tuple(r) for r in prepared["key"].tolist()]
        prepared_outlier = np.asarray(prepared["initial_outlier"]).astype(bool)
    cold_outliers = {key for key, outlier in zip(prepared_keys, prepared_outlier) if outlier}
    counts = None
    actual = {0: [], 1: []}
    for line in dump:
        record = json.loads(line)
        if isinstance(record, dict):
            counts = record
            continue
        table, pair, row, h, k, l = record
        assert table in (0, 1), table
        actual[table].append((pair, row, h, k, l))
    fit_rows = translate(source_rows, actual[1])
    fit_rows = [row for row in fit_rows if (row[0], row[1]) not in cold_outliers]
    removed = len(actual[1]) - len(fit_rows)
    check(f"{fixture.name}/global", translate(source_rows, actual[0]), expected[0])
    check(f"{fixture.name}/fit", fit_rows, expected[1])
    if removed:
        print(f"{fixture.name}: fit table drops {removed} captured cold-start outliers")
    # The counts must agree with the checkpoint row counts.
    assert counts["suitable"] == expected[0].shape[0], counts
    assert counts["fit"] == len(actual[1]), counts
    assert counts["fit"] - removed == expected[1].shape[0], counts
    assert counts["groups"] == len({tuple(r[2:]) for r in expected[0].tolist()}), counts
    assert counts["observations"] >= counts["suitable"] >= counts["fit"], counts
    print(
        f"{fixture.name}: files={counts['files']} crystals={counts['crystals']} "
        f"observations={counts['observations']} suitable={counts['suitable']} "
        f"fit={counts['fit']} groups={counts['groups']} fit_groups={counts['fit_groups']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dump", type=argparse.FileType())
    args = parser.parse_args()
    compare(args.fixture, args.checkpoint, args.dump)

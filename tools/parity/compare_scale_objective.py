"""Compare Quickening's joint KB objective dump with a PAL DIALS run.

The dump (stdin) is JSON lines: a header object, then one
`[pair, row, h, k, l, intensity, g, w, ih, residual, w_r2]` per fit row in
Ih-table order, then one `[h, k, l, sum_gi, sum_gsq]` per group in joint ASU
position order. The DIALS checkpoints are `objective-{tag}.npz` (the same
order) and `objective-{tag}-total.json`. Rows and groups are compared in
order — the Ih-table layout is part of the contract; the dump's rows are
translated to the captured keys through `parity_source_row`. Fixed-vector
quantities match at rtol 1e-9 / atol 1e-8.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from dials.array_family import flex
from dxtbx import flumpy

RTOL = 1e-9
ATOL = 1e-8


def close(name, actual, expected):
    assert np.allclose(actual, expected, rtol=RTOL, atol=ATOL), (
        f"{name} differ: max rel "
        f"{np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1.0)):.3e}"
    )


def compare(fixture, checkpoint, tag, dump):
    n_pairs = len(json.loads((fixture / "subset.json").read_text()))
    tables = [
        flex.reflection_table.from_file(fixture / f"input-{pair}.refl")
        for pair in range(n_pairs)
    ]
    source_rows = [flumpy.to_numpy(t["parity_source_row"]) for t in tables]
    with np.load(checkpoint / f"objective-{tag}.npz") as cap:
        exp = {k: cap[k] for k in cap.files}
    total = json.loads((checkpoint / f"objective-{tag}-total.json").read_text())
    header = None
    rows = []
    groups = []
    for line in dump:
        record = json.loads(line)
        if isinstance(record, dict):
            assert header is None, "two header objects"
            header = record
        elif len(record) == 11:
            rows.append(record)
        else:
            groups.append(record)
    assert header is not None, "missing header object"
    rows = np.array(rows, dtype=np.float64)
    groups = np.array(groups, dtype=np.float64)
    # The dump's (pair, refl-file row) translated to the captured
    # (pair, source_row) keys; the row order itself is checked.
    keys = np.array(
        [(r[0], source_rows[int(r[0])][int(r[1])]) for r in rows], dtype=np.uint64
    )
    assert (keys[:, 0] == exp["key_pair"]).all(), "row order: pair mismatch"
    assert (keys[:, 1] == exp["key_source"]).all(), "row order: source-row mismatch"
    for name, col in (("h", 2), ("k", 3), ("l", 4)):
        assert (rows[:, col].astype(np.int64) == exp[name]).all(), f"row {name} mismatch"
    for name, col in (
        ("intensity", 5), ("g", 6), ("w", 7), ("ih", 8), ("residual", 9), ("w_r2", 10)
    ):
        close(f"row {name}", rows[:, col], exp[name])
    for name, col in (("grp_h", 0), ("grp_k", 1), ("grp_l", 2)):
        assert (groups[:, col].astype(np.int64) == exp[name]).all(), f"group {name} mismatch"
    for name, col in (("grp_sum_gi", 3), ("grp_sum_gsq", 4)):
        close(f"group {name}", groups[:, col], exp[name])
    assert header["n_rows"] == exp["key_pair"].shape[0], header
    assert header["n_datasets"] == total["n_active_params"] // 2, header
    close("f", np.array([header["f"]]), np.array([total["f"]]))
    close("gradient", np.array(header["gradient"]), np.array(total["gradient"]))
    close(
        "gradient_norm",
        np.array([header["gradient_norm"]]),
        np.array([total["gradient_norm"]]),
    )
    close("param", np.array(header["param"]), np.array(total["param"]))
    print(
        f"{fixture.name}/{tag}: matched {exp['key_pair'].shape[0]} rows, "
        f"{exp['grp_h'].shape[0]} groups, f={header['f']:.6f}, "
        f"gradient norm={header['gradient_norm']:.6f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tag")
    parser.add_argument("dump", type=argparse.FileType())
    args = parser.parse_args()
    compare(args.fixture, args.checkpoint, args.tag, args.dump)

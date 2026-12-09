"""Compare Quickening's first refinement pass with a PAL DIALS run.

The dump (stdin) is JSON lines: a header object (n_rows, n_blocks,
n_datasets, n_steps, reason, initial_param, final_param, function_calls),
one `[step, num_reflections, objective, rmsd, parameter_vector]` per
journal row, then one `[pair, row, h, k, l, g]` per fit row at the final
vector. The DIALS checkpoints are `refinery.json` and
`predictions-final.npz`.

The step count and stop reason must match exactly; the journal rows and the
fitted parameters match at rtol 1e-5 / atol 1e-7. The joint objective is
invariant under a global rescale of every k, so the fitted k are compared
through a gauge factor fitted in log space, and B and the per-row g are
compared against the gauge-corrected DIALS values.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from dials.array_family import flex
from dxtbx import flumpy

RTOL = 1e-5
ATOL = 1e-7


def close(name, actual, expected):
    assert np.allclose(actual, expected, rtol=RTOL, atol=ATOL), (
        f"{name} differ: max rel "
        f"{np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1.0)):.3e}"
    )


def compare(fixture, checkpoint, dump):
    n_pairs = len(json.loads((fixture / "subset.json").read_text()))
    tables = [
        flex.reflection_table.from_file(fixture / f"input-{pair}.refl")
        for pair in range(n_pairs)
    ]
    source_rows = [flumpy.to_numpy(t["parity_source_row"]) for t in tables]
    ref = json.loads((checkpoint / "refinery.json").read_text())
    with np.load(checkpoint / "predictions-final.npz") as cap:
        exp_key = np.column_stack([cap["key_pair"], cap["key_source"]])
        exp_g = cap["g"]
    header = None
    steps = []
    final = []
    for line in dump:
        record = json.loads(line)
        if isinstance(record, dict):
            header = record
        elif len(record) == 5 and isinstance(record[4], list):
            steps.append(record)
        else:
            final.append(record)
    assert header is not None, "missing header object"
    assert header["n_steps"] == ref["n_steps"], (header["n_steps"], ref["n_steps"])
    assert header["reason"] == ref["reason"], (header["reason"], ref["reason"])
    assert header["n_rows"] == ref["steps"][0]["num_reflections"], header
    close("initial_param", np.array(header["initial_param"]), np.array(ref["initial_param"]))
    for actual, expected in zip(steps, ref["steps"]):
        assert actual[0] == expected["step"], (actual[0], expected["step"])
        assert actual[1] == expected["num_reflections"], (actual, expected)
        close(f"step {expected['step']} objective", np.array([actual[2]]), np.array([expected["objective"]]))
        close(f"step {expected['step']} rmsd", np.array([actual[3]]), np.array([expected["rmsd"]]))
        close(
            f"step {expected['step']} params",
            np.array(actual[4]),
            np.array(expected["parameter_vector"]),
        )
    assert len(steps) == len(ref["steps"]), (len(steps), len(ref["steps"]))
    # The joint objective is invariant under k -> c*k for every dataset:
    # fit the gauge c in log space and compare through it.
    exp_final = np.array(ref["final_param"])
    act_final = np.array(header["final_param"])
    c = float(np.exp(np.mean(np.log(act_final[0::2]) - np.log(exp_final[0::2]))))
    close("k (gauge-corrected)", act_final[0::2] / (c * exp_final[0::2]), np.ones(exp_final[0::2].shape))
    close("B", act_final[1::2], exp_final[1::2])
    # The per-row g at the final vector, in Ih-table order and gauge-corrected.
    keys = np.array(
        [(r[0], source_rows[int(r[0])][int(r[1])]) for r in final], dtype=np.uint64
    )
    assert (keys == exp_key).all(), "final-row order mismatch"
    close(
        "per-row g (gauge-corrected)",
        np.array([r[5] for r in final]) / (c * exp_g),
        np.ones(exp_g.shape),
    )
    print(
        f"{fixture.name}: {ref['n_steps']} steps, gauge c={c:.6f}, "
        f"reason={ref['reason']!r}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dump", type=argparse.FileType())
    args = parser.parse_args()
    compare(args.fixture, args.checkpoint, args.dump)

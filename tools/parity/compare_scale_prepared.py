"""Compare Quickening's preparation dump with a PAL DIALS run."""

import argparse
import json
from pathlib import Path

import numpy as np
from dials.array_family import flex
from dxtbx import flumpy


def compare(fixture, checkpoint, dump):
    tables = [
        flex.reflection_table.from_file(fixture / f"input-{pair}.refl")
        for pair in range(len(json.loads((fixture / "subset.json").read_text())))
    ]
    source_rows = [flumpy.to_numpy(t["parity_source_row"]) for t in tables]
    ids = [flumpy.to_numpy(t["id"]) for t in tables]
    names = [dict(t.experiment_identifiers()) for t in tables]
    expected_ids = json.loads((checkpoint / "datasets.json").read_text())
    models = json.loads((checkpoint / "initial-models.json").read_text())
    actual_ids = []
    rows = {}
    dropped = None
    for line in dump:
        record = json.loads(line)
        if isinstance(record, dict):
            if "dropped" in record:
                dropped = set(record["dropped"])
                continue
            model = models[len(actual_ids)]
            identifier = record["identifier"]
            actual_ids.append(identifier)
            warm = record["warm"]
            for field, component in (("k", "scale"), ("b", "decay")):
                np.testing.assert_allclose(
                    record[field], model[component]["parameters"][0],
                    atol=1e-12, rtol=1e-12, err_msg=identifier,
                )
        else:
            pair, row, *values = record
            key = (pair, int(source_rows[pair][row]))
            assert key not in rows, key
            assert names[pair][int(ids[pair][row])] == identifier, key
            rows[key] = (*values, warm)

    assert actual_ids == expected_ids
    assert dropped == set().union(*(set(n.values()) for n in names)) - set(expected_ids)
    with np.load(checkpoint / "prepared.npz") as expected:
        keys = list(map(tuple, expected["key"]))
        assert rows.keys() == set(keys), (
            f"missing {sorted(set(keys) - rows.keys())[:10]}, "
            f"unexpected {sorted(rows.keys() - set(keys))[:10]}"
        )
        ordered = [rows[key] for key in keys]
        warm = np.array([row[-1] for row in ordered])
        if not warm.all():
            print("Applying captured cold-start outlier mask for fit comparison")
        fields = (
            "miller_index", "flags", "intensity", "variance", "d",
            "inverse_scale_factor", "suitable", "initial_outlier", "fit",
        )
        for index, name in enumerate(fields):
            actual = np.array([row[index] for row in ordered])
            target = expected[name]
            # The DIALS constructor also runs group-based rejection on cold
            # inputs. Packet 2 hands its fit candidates to that later stage.
            if name == "initial_outlier":
                target = target & warm
            if name == "fit":
                actual &= warm | ~expected["initial_outlier"]
            if target.dtype.kind == "f":
                match = np.isclose(actual, target, atol=1e-12, rtol=1e-12)
                delta = np.abs(actual - target)
                worst = np.argmax(delta)
                print(f"{name}: max absolute difference {delta[worst]:.6g} at {keys[worst]}")
            else:
                match = actual == target
            if not match.all():
                offender = np.argwhere(~match)[0][0]
                raise AssertionError(
                    f"{name} at {keys[offender]}: {actual[offender]} != {target[offender]}"
                )
        np.testing.assert_array_equal(expected["Esq"], np.ones(len(keys)))
    print(f"{fixture.name}: matched {len(keys)} rows in {len(actual_ids)} datasets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dump", type=argparse.FileType())
    args = parser.parse_args()
    compare(args.fixture, args.checkpoint, args.dump)

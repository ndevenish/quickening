"""Write the DIALS cold-start group-outlier mask as "pair row" lines.

For cold inputs the DIALS constructor runs a group-based outlier pass before
the first fit, so the DIALS fit table omits the rejected rows that Quickening
still lists as fit candidates (the group comparator drops them the same way).
This helper recovers the mask from the captured `prepared.npz`
(`suitable` and `initial_outlier`) and translates the (pair, source_row) keys
to reflection-file rows via `parity_source_row`, for the scale examples'
`--drop-mask`. Warm inputs get an empty mask.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from dials.array_family import flex
from dxtbx import flumpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    checkpoint = args.fixture / "run-1"
    n_pairs = len(json.loads((args.fixture / "subset.json").read_text()))
    with np.load(checkpoint / "prepared.npz") as prepared:
        keys = [tuple(r) for r in prepared["key"].tolist()]
        suitable = np.asarray(prepared["suitable"]).astype(bool)
        outlier = np.asarray(prepared["initial_outlier"]).astype(bool)
    drop = {key for key, s, o in zip(keys, suitable, outlier) if s and o}
    lines = []
    for pair in range(n_pairs):
        table = flex.reflection_table.from_file(args.fixture / f"input-{pair}.refl")
        source_rows = flumpy.to_numpy(table["parity_source_row"])
        for row, source_row in enumerate(source_rows):
            if (pair, int(source_row)) in drop:
                lines.append(f"{pair} {row}")
    text = "\n".join(lines) + ("\n" if lines else "")
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
    print(f"{args.fixture.name}: {len(lines)} dropped rows", file=sys.stderr)


if __name__ == "__main__":
    main()

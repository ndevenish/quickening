"""Make a parity fixture with combined partials from an existing one.

    make_partials_fixture.py <source-fixture> <output-fixture> [--seed N]

The stills fixtures have no `partial_id` column, so DIALS' and quicken's
partial combination (`sum_partial_reflections`) never runs on them. This
copies `<source-fixture>` (its `input-N.expt`, `scale.phil`, `subset.json`)
and rewrites each `input-N.refl`, adding synthetic `intensity.prf.*`
columns (0.95 × and 0.9 × the summed ones). Every row gets a unique `partial_id`, then
selected rows are split into parts that share their `partial_id`. The parts
are appended to the table, so the original row stays the first (representative)
member. Intensities, variances and partiality are split by fractions summing
to one, so a combined reflection is the original one. The cases, per pair:

- `two`: split in two;
- `three`: split in three;
- `bad_variance`: split in two, the part with variance -1 (not combined);
- `bad_prf_variance`: split in two, the part with profile variance 0 (not
  combined);
- `zero_prf`: split in two, both profile intensities 0 (the profile
  weights sum to zero);
- `full`: split in two, the part with partiality 0.995 (not combined);
- `low_part`: split in two, the part below the 0.25 partiality cut (still
  combined; DIALS sums before applying the flags);
- `low_rep`: split in two, the representative below the cut;
- `cross`: a copy assigned to another experiment with the same `partial_id`
  (not combined: DIALS combines within one experiment's table).

New rows get `parity_source_row` values above the source's maximum.
`partials.json` records the case of every split row.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from dials.array_family import flex
from dxtbx import flumpy

CASES = {
    "two": 40,
    "three": 15,
    "bad_variance": 6,
    "bad_prf_variance": 6,
    "zero_prf": 4,
    "full": 6,
    "low_part": 6,
    "low_rep": 6,
    "cross": 4,
}
SPLIT = (
    "intensity.sum.value",
    "intensity.sum.variance",
    "intensity.prf.value",
    "intensity.prf.variance",
    "partiality",
)


def split(table, rows, fractions):
    """Copies of `rows` for each fraction after the first; scale the split columns."""
    parts = []
    for k, fraction in enumerate(fractions[1:], start=1):
        part = table.select(flex.size_t(rows))
        for name in SPLIT:
            part[name] = part[name] * fraction
        parts.append(part)
    for name in SPLIT:
        column = table[name]
        for r in rows:
            column[r] = column[r] * fractions[0]
        table[name] = column
    return parts


def make(table, rng):
    n = len(table)
    table["partial_id"] = flex.size_t(range(n))
    # Profile-fitted columns (the stills have none): only the partial
    # selection and combination read them, as intensity_choice is sum.
    table["intensity.prf.value"] = table["intensity.sum.value"] * 0.95
    table["intensity.prf.variance"] = table["intensity.sum.variance"] * 0.9
    # Candidate rows: integrated, positive variance and a partiality that
    # splits into parts that are all partial (< 0.99) and above the cut.
    flags = flumpy.to_numpy(table["flags"])
    ok = (
        (flags & int(table.flags.integrated_sum) != 0)
        & (flumpy.to_numpy(table["intensity.sum.variance"]) > 0)
        & (flumpy.to_numpy(table["partiality"]) > 0.6)
        & (flumpy.to_numpy(table["id"]) >= 0)
    )
    candidates = rng.permutation(np.flatnonzero(ok))
    taken = iter(candidates.tolist())
    record = {}
    new = []
    for case, count in CASES.items():
        rows = [next(taken) for _ in range(count)]
        for r in rows:
            record[int(r)] = case
        if case == "three":
            new.extend(split(table, rows, [0.5, 0.3, 0.2]))
            continue
        parts = split(table, rows, [0.6, 0.4])[0]
        if case == "bad_variance":
            parts["intensity.sum.variance"] = flex.double(len(parts), -1.0)
        elif case == "bad_prf_variance":
            parts["intensity.prf.variance"] = flex.double(len(parts), 0.0)
        elif case == "zero_prf":
            parts["intensity.prf.value"] = flex.double(len(parts), 0.0)
            column = table["intensity.prf.value"]
            for r in rows:
                column[r] = 0.0
            table["intensity.prf.value"] = column
        elif case == "full":
            parts["partiality"] = flex.double(len(parts), 0.995)
        elif case == "low_part":
            parts["partiality"] = flex.double(len(parts), 0.1)
        elif case == "low_rep":
            column = table["partiality"]
            for r in rows:
                column[r] = 0.1
            table["partiality"] = column
        elif case == "cross":
            ids = sorted(set(table["id"]))
            remap = {i: ids[(ids.index(i) + 1) % len(ids)] for i in ids}
            parts["id"] = flex.int([remap[i] for i in parts["id"]])
        new.append(parts)
    next_source = int(flex.max(table["parity_source_row"])) + 1
    for parts in new:
        parts["parity_source_row"] = flex.size_t(range(next_source, next_source + len(parts)))
        next_source += len(parts)
        table.extend(parts)
    return table, record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    records = {}
    pair = 0
    while (args.source / f"input-{pair}.refl").exists():
        shutil.copy(args.source / f"input-{pair}.expt", args.output / f"input-{pair}.expt")
        table = flex.reflection_table.from_file(args.source / f"input-{pair}.refl")
        table, record = make(table, rng)
        table.as_file(args.output / f"input-{pair}.refl")
        records[pair] = record
        pair += 1
    for name in ("scale.phil", "subset.json"):
        shutil.copy(args.source / name, args.output / name)
    (args.output / "partials.json").write_text(json.dumps(records, indent=1) + "\n")
    print(f"{pair} pairs, {sum(len(r) for r in records.values())} split rows")


if __name__ == "__main__":
    main()

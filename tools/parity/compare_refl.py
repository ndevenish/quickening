"""Compare a quicken reflection file with a DIALS one, through DIALS' own decoder
(docs/validation.md §2).

Usage: libtbx.python compare_refl.py QUICKEN.refl DIALS.refl

Restricts the DIALS table to the images (floor of z) present in the quicken table, then
requires the same columns (apart from DIALS' shoebox) with identical values, row for row.
Exits non-zero on any difference.
"""

import sys

from dials.array_family import flex


def main():
    qpath, dpath = sys.argv[1:]
    q = flex.reflection_table.from_file(qpath)
    d = flex.reflection_table.from_file(dpath)
    if "shoebox" in d:
        del d["shoebox"]
    frames = {int(z) for z in q["xyzobs.px.value"].parts()[2]}
    dz = d["xyzobs.px.value"].parts()[2]
    sel = flex.bool([int(z) in frames for z in dz])
    d = d.select(sel)
    problems = []
    if sorted(q.keys()) != sorted(d.keys()):
        problems.append(f"columns: quicken {sorted(q.keys())}, DIALS {sorted(d.keys())}")
    if len(q) != len(d):
        problems.append(f"rows: quicken {len(q)}, DIALS {len(d)}")
    for key in sorted(set(q.keys()) & set(d.keys())):
        if type(q[key]) is not type(d[key]):
            problems.append(f"{key}: type {type(q[key]).__name__} vs {type(d[key]).__name__}")
            continue
        if len(q) == len(d) and list(q[key]) != list(d[key]):
            n = sum(a != b for a, b in zip(q[key], d[key]))
            problems.append(f"{key}: {n} rows differ")
    print(f"{len(q)} rows over {len(frames)} images, {len(list(q.keys()))} columns")
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    print("identical")


if __name__ == "__main__":
    main()

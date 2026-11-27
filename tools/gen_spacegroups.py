"""Generate quicken-index's space-group table and its test fixture from gemmi.

Run with a Python that has gemmi (e.g. DIALS' `dials.python`):

    dials.python tools/gen_spacegroups.py

Writes crates/index/src/data/spacegroups.txt (number|xhm|short|hall, one setting per
line, in gemmi's table order) and crates/index/tests/data/spacegroups_gemmi.txt
(hall|order|ops hash|absences hash), which the Rust tests compare against.
"""

import itertools
import pathlib

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLE = ROOT / "crates/index/src/data/spacegroups.txt"
FIXTURE = ROOT / "crates/index/tests/data/spacegroups_gemmi.txt"
DEN = gemmi.Op.DEN  # 24


def fnv(values):
    """FNV-1a 64 over the values as signed bytes (the Rust test does the same)."""
    h = 0xCBF29CE484222325
    for v in values:
        h ^= v & 0xFF
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def ops_hash(group):
    ops = []
    for op in group:
        rot = [v // DEN for row in op.rot for v in row]
        tran = [t % DEN for t in op.tran]
        ops.append(tuple(rot + tran))
    ops.sort()
    return len(ops), fnv(v for op in ops for v in op)


def absences_hash(group):
    absent = [
        h
        for h in itertools.product(range(-6, 7), repeat=3)
        if h != (0, 0, 0) and group.is_systematically_absent(list(h))
    ]
    return len(absent), fnv(v for h in absent for v in h)


def main():
    table = [
        "# Space-group settings from gemmi "
        + gemmi.__version__
        + " (tools/gen_spacegroups.py): number|xhm|short|hall"
    ]
    fixture = ["# hall|order|ops fnv|n absent|absent fnv (h in [-6,6]^3)"]
    for sg in gemmi.spacegroup_table():
        table.append(f"{sg.number}|{sg.xhm()}|{sg.short_name()}|{sg.hall}")
        ops = sg.operations()
        n, oh = ops_hash(ops)
        na, ah = absences_hash(ops)
        fixture.append(f"{sg.hall}|{n}|{oh:016x}|{na}|{ah:016x}")
    TABLE.write_text("\n".join(table) + "\n")
    FIXTURE.write_text("\n".join(fixture) + "\n")


if __name__ == "__main__":
    main()

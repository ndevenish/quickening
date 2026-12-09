"""Generate quicken-index's space-group table and its test fixture from gemmi.

Run with a Python that has gemmi (e.g. DIALS' `dials.python`):

    dials.python tools/gen_spacegroups.py

Writes crates/index/src/data/spacegroups.txt (number|xhm|short|hall|ccp4|point
group|symop order, one setting per line, in gemmi's table order) and
crates/index/tests/data/spacegroups_gemmi.txt (hall|order|ops hash|absences hash|CCP4
number|point group|primitive ops|triplets hash of the setting gemmi's
find_spacegroup_by_ops gives for those operations), which the Rust tests compare against.

The symop order is gemmi's: its primitive operations (`GroupOps.sym_ops`, in the order
gemmi generates them), each given as an index into the setting's sorted operations
(wrapped translations, the order quicken-index sorts them in). gemmi writes an MTZ's
SYMM records in this order, each primitive operation once per centring vector (outer).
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


def op_key(op):
    rot = [v // DEN for row in op.rot for v in row]
    tran = [t % DEN for t in op.tran]
    return tuple(rot + tran)


def sorted_ops(group):
    return sorted(op_key(op) for op in group)


def ops_hash(group):
    ops = sorted_ops(group)
    return len(ops), fnv(v for op in ops for v in op)


# Centring vectors of each Hall lattice symbol, in 1/DEN, after the zero vector: the
# order of quicken-index's `centring`, checked against gemmi's `cen_ops`.
CENTRING = {
    "P": [],
    "A": [[0, 12, 12]],
    "B": [[12, 0, 12]],
    "C": [[12, 12, 0]],
    "I": [[12, 12, 12]],
    "R": [[16, 8, 8], [8, 16, 16]],
    "S": [[8, 8, 16], [16, 16, 8]],
    "T": [[8, 16, 8], [16, 8, 16]],
    "F": [[0, 12, 12], [12, 0, 12], [12, 12, 0]],
}


def symop_order(sg):
    """gemmi's primitive operations as indices into the sorted operations."""
    ops = sg.operations()
    lattice = sg.hall.strip().lstrip("-")[0].upper()
    cen = [list(c) for c in ops.cen_ops]
    assert cen == [[0, 0, 0]] + CENTRING[lattice], sg.hall
    full = [op.triplet() for op in ops]
    assert full == [s.translated(c).wrap().triplet() for c in ops.cen_ops for s in ops.sym_ops]
    index = {key: i for i, key in enumerate(sorted_ops(ops))}
    return [index[op_key(op.wrap())] for op in (gemmi.Op(s.triplet()) for s in ops.sym_ops)]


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
        + " (tools/gen_spacegroups.py): number|xhm|short|hall|ccp4|point group|symop order"
    ]
    fixture = [
        "# hall|order|ops fnv|n absent|absent fnv (h in [-6,6]^3)"
        "|ccp4|point group|n primitive|fnv of gemmi's triplets in its order, '\\n'-joined"
    ]
    for sg in gemmi.spacegroup_table():
        order = ",".join(str(i) for i in symop_order(sg))
        pg = sg.point_group_hm()
        table.append(
            f"{sg.number}|{sg.xhm()}|{sg.short_name()}|{sg.hall}|{sg.ccp4}|{pg}|{order}"
        )
        ops = sg.operations()
        n, oh = ops_hash(ops)
        na, ah = absences_hash(ops)
        # What an MTZ gets for this group: DIALS passes gemmi the operations, and
        # find_spacegroup_by_ops returns the first setting with the same ones.
        mtz = gemmi.find_spacegroup_by_ops(ops)
        mtz_ops = mtz.operations()
        triplets = "\n".join(op.triplet() for op in mtz_ops).encode()
        fixture.append(
            f"{sg.hall}|{n}|{oh:016x}|{na}|{ah:016x}"
            f"|{mtz.ccp4}|{mtz.point_group_hm()}|{len(mtz_ops.sym_ops)}|{fnv(triplets):016x}"
        )
    TABLE.write_text("\n".join(table) + "\n")
    FIXTURE.write_text("\n".join(fixture) + "\n")


if __name__ == "__main__":
    main()

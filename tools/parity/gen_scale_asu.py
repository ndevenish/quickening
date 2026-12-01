"""Capture DIALS's map-to-ASU parameters and an oracle for every setting.

Writes:
  crates/index/src/data/scale_asu.txt
      One line per setting (in spacegroups.txt order):
      hall | pred | centric | cb0 cb1 ... cb8 | nrots | rot0...rot8 rot9...rot18 ...
      where pred is the reference-ASU predicate id, centric is 0/1, and the cb
      fields are 2 x cb_op().c_inv().r() (row-major; the factor of 2 makes the
      entries integral). The rots are the ordered Laue-group rotations (the
      sgtbx smx coset followed by its negatives).
  crates/index/tests/data/scale_asu_oracle.npy
      Shape (n_settings, 343, 3) int8: the non-anomalous ASU representative for
      the fixed probe grid h,k,l in [-3, 3].
  crates/index/tests/data/scale_asu_oracle.raw
      The same array as flat int8 bytes; the form the scale_asu unit test reads
      with include_bytes!.
"""

import sys
from pathlib import Path

import numpy as np
from cctbx import crystal, miller, sgtbx
from dials.array_family import flex

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "crates/index/src/data/spacegroups.txt"
OUT_TXT = ROOT / "crates/index/src/data/scale_asu.txt"
OUT_NPY = ROOT / "crates/index/tests/data/scale_asu_oracle.npy"
OUT_RAW = ROOT / "crates/index/tests/data/scale_asu_oracle.raw"

# The 10 distinct reference-ASU predicates, keyed by their as_string() text.
PREDICATES = {
    "l>0 or (l==0 and (h>0 or (h==0 and k>=0)))": 0,
    "k>=0 and (l>0 or (l==0 and h>=0))": 1,
    "h>=0 and k>=0 and l>=0": 2,
    "l>=0 and ((h>=0 and k>0) or (h==0 and k==0))": 3,
    "h>=k and k>=0 and l>=0": 4,
    "(h>=0 and k>0) or (h==0 and k==0 and l>=0)": 5,
    "h>=k and k>=0 and (k>0 or l>=0)": 6,
    "h>=k and k>=0 and (h>k or l>=0)": 7,
    "h>=0 and ((l>=h and k>h) or (l==h and k==h))": 8,
    "k>=l and l>=h and h>=0": 9,
}


def rows(m):
    """Row-major 9-int flattening of 2x a 3x3 rational matrix.

    cb_op().c_inv().r() is integral up to a factor of 2 (the reference-ASU
    change of basis); the factor of 2 makes every entry an integer, and the
    reference-ASU predicate uses only order comparisons, which a common
    positive scale preserves.
    """
    out = []
    for v in m.as_double():
        s = 2.0 * v
        assert abs(s - round(s)) < 1e-9, f"cb not dyadic: {s!r}"
        out.append(int(round(s)))
    return out


def hall_symbols():
    halls = []
    for line in TABLE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        halls.append(line.split("|")[3])
    return halls


def laue_rotations(sg):
    """Ordered Laue-group rotations: the smx coset, then its negatives."""

    def flat(mx):
        return [int(round(v)) for v in mx]

    smx = [flat(list(op.r().as_double())) for op in sg.smx()]
    out = list(smx)
    out += [[-v for v in mx] for mx in smx]
    # De-duplicate in order (centric groups repeat the coset).
    seen = set()
    uniq = []
    for r in out:
        key = tuple(r)
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def probe_grid():
    return [(h, k, l) for h in range(-3, 4) for k in range(-3, 4) for l in range(-3, 4)]


def main():
    halls = hall_symbols()
    grid = probe_grid()
    oracles = []
    lines = []
    for hall in halls:
        sg = sgtbx.space_group(hall_symbol=hall)
        sgt = sgtbx.space_group_type(sg)
        asu = sgtbx.reciprocal_space_asu(sgt)
        pred_str = asu.reference_as_string()
        if pred_str not in PREDICATES:
            raise SystemExit(f"unrecognised reference ASU for {hall}: {pred_str}")
        pred = PREDICATES[pred_str]
        centric = int(sg.is_centric())
        cb = rows(sgt.cb_op().c_inv().r())
        rots = laue_rotations(sg)
        cs = crystal.symmetry(space_group=sg)
        reps = np.zeros((len(grid), 3), dtype=np.int8)
        for i, (h, k, l) in enumerate(grid):
            ms = miller.set(
                crystal_symmetry=cs,
                indices=flex.miller_index([(h, k, l)]),
                anomalous_flag=False,
            )
            a = ms.map_to_asu().indices()[0]
            reps[i] = (int(a[0]), int(a[1]), int(a[2]))
        oracles.append(reps)
        rot_flat = " ".join(str(v) for r in rots for v in r)
        cb_flat = " ".join(str(v) for v in cb)
        lines.append(f"{hall}|{pred}|{centric}|{cb_flat}|{len(rots)}|{rot_flat}")
    OUT_TXT.write_text("\n".join(lines) + "\n")
    oracle = np.stack(oracles).astype(np.int8)
    np.save(OUT_NPY, oracle)
    oracle.tofile(OUT_RAW)
    print(
        f"{len(halls)} settings -> {OUT_TXT}\n"
        f"{len(halls)}x{len(grid)}x3 -> {OUT_NPY} and {OUT_RAW}"
    )


if __name__ == "__main__":
    sys.exit(main())

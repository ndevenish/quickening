"""Verify the epsilon count (sgtbx/miller.cpp:132-142) against cctbx.

Epsilon(h) = 1 + the number of non-identity operations in the smx_ table
whose rotation maps h -> h, plus (for centric groups) the operations that
map h -> -h. That is the pure integer count `space_group.epsilon(indices)`
returns; the comparison is bit-exact (==). Exits non-zero if any mismatch
is found or if no space group could be constructed.

Convention: the C++ applies `miller_index * smx_[i].r()` where
miller_index is a ROW vector, i.e. the operation applied to h is R^T (in
column-vector terms): hr[j] = sum_k h[k] * R[k][j]. For groups whose
rotation matrices are all symmetric (P1, D2, D2h) this coincides with R,
but for e.g. hexagonal groups it differs.
"""
import sys
from cctbx import sgtbx
from cctbx.array_family import flex

def my_epsilon(sg, h):
    # sgtbx/miller.cpp:132-142, over the smx_ table (identity is index 0).
    result = 1
    centric = sg.is_centric()
    for i, op in enumerate(sg.smx()):
        if i == 0:
            continue
        m = op.as_int_array()  # flat 3x3 rotation part, row-major
        hr = tuple(sum(h[k] * m[k * 3 + j] for k in range(3)) for j in range(3))
        if hr == h or (centric and hr == (-h[0], -h[1], -h[2])):
            result += 1
    return result

_test = [(1, 2, 3), (1, 1, 0), (2, 0, 0), (0, 2, 2), (1, 1, 1), (1, 0, 0),
         (3, 2, 1), (1, 1, -2), (4, 0, 0), (2, 2, 0), (1, 3, 5), (0, 1, 1),
         (3, 3, 3), (1, 2, -4)]
test_indices = flex.miller_index()
for h in _test:
    test_indices.append(h)

mism = 0
verified = 0
for sym in ["P1", "P-1", "P21", "P212121", "P4", "P4212", "P-4", "P21/c", "C2/c",
            "I41/a", "P422", "P312", "R32", "P6/mmm", "I213", "Fm3m", "P4_122"]:
    sg = sgtbx.space_group(sgtbx.space_group_symbols(sym))
    verified += 1
    cctbx_vals = sg.epsilon(test_indices)
    for i, h in enumerate(test_indices):
        h = tuple(h)
        mine = my_epsilon(sg, h)
        if mine != int(cctbx_vals[i]):
            mism += 1
            print(f"MISMATCH {sym} h={h} cctbx={int(cctbx_vals[i])} mine={mine}")
print(f"epsilon: {verified} space groups x {len(_test)} reflections, mismatches: {mism}")
sys.exit(1 if (mism or not verified) else 0)

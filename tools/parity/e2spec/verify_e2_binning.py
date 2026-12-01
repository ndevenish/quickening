"""Verify binning limits, get_i_bin scan, and interpolate formula bit-exactly.

Exits non-zero if any section reports a mismatch.
"""
import sys
import numpy as np
from cctbx import sgtbx, uctbx, miller, crystal
from cctbx.array_family import flex

rng = np.random.RandomState(42)
total = 0

# ---- build a test miller.set ----
uc = uctbx.unit_cell((31.7, 42.3, 55.9, 91.2, 88.7, 94.1))
sg = sgtbx.space_group(sgtbx.space_group_symbols("P212121"))
# random acentric-ish indices (use asu via reciprocal space asu? no: just raw ints, P212121)
hs = []
for i in range(300):
    h = (int(rng.randint(-6, 7)), int(rng.randint(-6, 7)), int(rng.randint(-6, 7)))
    if any(h):
        hs.append(h)
mi = flex.miller_index()
for h in hs:
    mi.append(h)

# dedupe for a set
seen = set(); uniq = []
for h in hs:
    if h not in seen:
        seen.add(h); uniq.append(h)
mi = flex.miller_index()
for h in uniq:
    mi.append(h)

mset = miller.set(crystal_symmetry=crystal.symmetry(unit_cell=uc, space_group=sg, assert_is_compatible_unit_cell=False),
                  indices=mi, anomalous_flag=False)

qs = flex.double()
for h in uniq:
    qs.append(uc.d_star_sq(h))
q_min0 = flex.min(qs); q_max0 = flex.max(qs)
span = q_max0 - q_min0
q_min = q_min0 - span * 1e-6
q_max = q_max0 + span * 1e-6
step = (q_max - q_min) / 10

mset.setup_binner_d_star_sq_step(auto_binning=False,
                                 d_min=uctbx.d_star_sq_as_d(q_min),
                                 d_max=uctbx.d_star_sq_as_d(q_max),
                                 d_star_sq_step=step)
binner = mset.binner()

# ---- 1. limits: expect [q_min + k*step, k=0..K], K = smallest with q_min+K*step >= q_max
# Note: cctbx computes q_max_bin = 1.0/(d_min*d_min) where d_min = d_star_sq_as_d(q_min)!
# so the actual limits use 1/sqrt(d_star_sq_as_d(q_min)) etc. Compute that path:
# DIALS passes d_min=d_star_sq_as_d(q_min) [large d], d_max=d_star_sq_as_d(q_max) [small d];
# setup_binner_d_star_sq_step sorts them; binning then computes:
d_large = uctbx.d_star_sq_as_d(q_min)   # large d (from small q)
d_small = uctbx.d_star_sq_as_d(q_max)   # small d (from large q)
qq_min = 1.0/(d_large*d_large)
qq_max = 1.0/(d_small*d_small)
print("qq_min vs q_min:", repr(float(qq_min)), repr(float(q_min)), qq_min == q_min)
print("qq_max vs q_max:", repr(float(qq_max)), repr(float(q_max)), qq_max == q_max)

# expected limits
exp_limits = []
k = 0
while True:
    v = qq_min + k * step
    exp_limits.append(v)
    k += 1
    if v >= qq_max:
        break
lims = binner.limits()
print("n limits:", lims.size(), "expected:", len(exp_limits))
bad = 0
for i in range(lims.size()):
    if float(lims[i]) != exp_limits[i]:
        bad += 1
        if bad < 5: print("limit mismatch", i, repr(float(lims[i])), repr(exp_limits[i]))
print("limits mismatches:", bad)
total += bad

# ---- 2. get_i_bin == linear scan ----
def scan(q):
    if q < exp_limits[0]:
        return 0
    for i in range(1, len(exp_limits)):
        if q < exp_limits[i]:
            return i
    return len(exp_limits)

# test all reflection q's
bad = 0
for i, h in enumerate(uniq):
    q = uc.d_star_sq(h)
    if int(binner.get_i_bin(float(q))) != scan(float(q)):
        bad += 1
        if bad < 5: print("scan mismatch", h, float(q))
print("scan mismatches (reflections):", bad)
total += bad

# boundary probes
probes = [exp_limits[0], exp_limits[0] * (1 - 1e-9), exp_limits[0] * (1 + 1e-9),
          exp_limits[-1], exp_limits[-1] * (1 + 1e-9)]
for i in range(len(exp_limits) - 1):
    probes.append((exp_limits[i] + exp_limits[i+1]) * 0.5)
    probes.append(exp_limits[i])
bad = 0
for p in probes:
    c = int(binner.get_i_bin(float(p)))
    m = scan(float(p))
    if c != m:
        bad += 1
        if bad < 10: print("probe mismatch", repr(p), "cctbx:", c, "scan:", m)
print("probe mismatches:", bad, "of", len(probes))
total += bad
# check overflow bins: any reflection with q >= limits[-1]?
n_too_small = sum(1 for h in uniq if uc.d_star_sq(h) >= float(lims[-1]))
n_too_large = sum(1 for h in uniq if uc.d_star_sq(h) < float(lims[0]))
print("n_too_small:", n_too_small, "n_too_large:", n_too_large)

# ---- 3. bin_indices == get_i_bin scan of the SET's own d_star_sq ----
# bins.cpp:144-146: bin_indices_ is built at setup time by applying
# get_i_bin to the set's own d_star_sq (ASU-reduced indices), not to the
# raw input indices. A raw index whose ASU representative has a different
# d_star_sq therefore gets the ASU bin.
# The set's unit cell is the symmetry-AVERAGED cell: crystal.symmetry
# defaults to force_compatible_unit_cell=True, which replaces the cell with
# space_group().average_unit_cell(unit_cell) (verified bit-exactly by
# verify_e2_unit_cell.py). The binner computes all d_star_sq from THAT cell.
set_hs = [tuple(mset.indices()[i]) for i in range(mset.size())]
uc_avg = mset.unit_cell()
qs_set = [uc_avg.d_star_sq(h) for h in set_hs]
bis = binner.bin_indices()
bad = 0
for i in range(mset.size()):
    if int(bis[i]) != scan(float(qs_set[i])):
        bad += 1
        if bad < 5:
            print("set-scan mismatch", set_hs[i], float(qs_set[i]))
print("bin_indices vs scan(set d_star_sq) mismatches:", bad)
total += bad
n_asu_diff = sum(
    1 for i in range(mset.size())
    if uc_avg.d_star_sq(set_hs[i]) != uc_avg.d_star_sq(uniq[i]))
print("raw vs ASU d_star_sq differences (informational):", n_asu_diff)

# ---- 4. interpolate (bins.h:193) ----
# x comes from the binner's own unit_cell_ + miller_indices_ (the set's
# ASU indices); i_bin from the precomputed bin_indices_.
n_bins_used = binner.n_bins_used()
print("n_bins_used:", n_bins_used, "limits size:", lims.size())
# random per-bin values
v = [float(rng.uniform(0.5, 5)) for _ in range(n_bins_used)]
fv = flex.double(v)
res = binner.interpolate(fv, 1)

# manual reimplementation of bins.h
import math
def d_star_to_the(q, p):
    if p == 1: return math.sqrt(q)
    if p == 2: return q
    return q ** (p / 2)

# bin_centers: a = dstar(lims[0]); for i_bin in 1..n_used: b = dstar(lims[i_bin]); push a+(b-a)/2; a=b
centers = []
a = d_star_to_the(float(lims[0]), 1)
for i_bin in range(1, lims.size()):
    b = d_star_to_the(float(lims[i_bin]), 1)
    centers.append(a + (b - a) / 2)
    a = b

def lin_interp(x, x1, x2, y1, y2):
    dx = x2 - x1
    dy = y2 - y1
    return y1 + dy * (x - x1) / dx

manual = []
for i in range(mset.size()):
    i_bin = int(bis[i])
    assert 0 < i_bin < lims.size()
    x = d_star_to_the(float(qs_set[i]), 1)
    c = centers[i_bin - 1]
    if x < c:
        l_bin = max(i_bin - 1, 1)
    else:
        l_bin = i_bin
    s_bin = min(l_bin + 1, lims.size() - 1)
    l_bin = s_bin - 1
    assert l_bin > 0
    manual.append(lin_interp(x, centers[l_bin - 1], centers[s_bin - 1], v[l_bin - 1], v[s_bin - 1]))

bad = 0
for i in range(len(manual)):
    if float(res[i]) != manual[i]:
        bad += 1
        if bad < 6:
            print("interp mismatch", i, repr(float(res[i])), repr(manual[i]))
print("interpolate mismatches:", bad, "of", len(manual))
total += bad
sys.exit(1 if total else 0)

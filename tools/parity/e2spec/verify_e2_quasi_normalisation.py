"""End-to-end bit-exact verification of the E2 quasi-normalisation pipeline.

Exits non-zero if any trial reports a mismatch.
"""
import numpy as np, math, sys
from cctbx import sgtbx, uctbx, miller, crystal
from cctbx.array_family import flex

def my_d_star_sq(h, r):
    # uctbx.h:792-803 exact order
    return ((((( (h[0]*h[0])*r[0] ) + ((h[1]*h[1])*r[1]) ) + ((h[2]*h[2])*r[2]) )
            + ((2*h[0]*h[1])*r[3]) ) + ((2*h[0]*h[2])*r[4]) ) + ((2*h[1]*h[2])*r[5])

def my_flex_mean(x):
    # ref_reductions.h:181-189
    r = x[0]
    for i in range(1, len(x)):
        r += x[i]
    return r * (1.0 / len(x))

def my_lin_interp(x, x1, x2, y1, y2):
    # scitbx linear_interpolation.h
    dx = x2 - x1
    dy = y2 - y1
    return y1 + dy * (x - x1) / dx

def my_epsilon(sg, h):
    # sgtbx/miller.cpp:132-142. C++ applies `index * smx.r()` with the
    # index as a ROW vector, i.e. R^T in column terms: hr[j] = sum_k h[k]R[k][j].
    result = 1
    ops = list(sg.smx())  # matches C++ smx_
    centric = sg.is_centric()
    for i in range(1, len(ops)):
        m = ops[i].as_int_array()  # flat 3x3 rotation part, row-major
        hr = tuple(sum(h[k] * m[k * 3 + j] for k in range(3)) for j in range(3))
        if hr == h or (centric and hr == (-h[0], -h[1], -h[2])):
            result += 1
    return result

def quasi_normalisation_manual(ma, r_metr, sg):
    """Reimplement quasi_normalisation bit-exactly. ma: miller.array (already averaged uc)."""
    n = ma.size()
    # work data with negatives -> 0
    data = [float(x) for x in ma.data()]
    work_data = [0.0 if d < 0.0 else d for d in data]
    hs = [tuple(ma.indices()[i]) for i in range(n)]
    # d_star_sq of the (averaged) cell
    qs = [my_d_star_sq(h, r_metr) for h in hs]
    # flex.min / flex.max
    q_min0 = qs[0]
    for q in qs[1:]:
        if q_min0 > q: q_min0 = q
    q_max0 = qs[0]
    for q in qs[1:]:
        if q_max0 < q: q_max0 = q
    if n > 20000: nsh = 20
    elif n > 15000: nsh = 15
    else: nsh = 10
    span = q_max0 - q_min0
    q_min = q_min0 - span * 1e-6
    q_max = q_max0 + span * 1e-6
    step = (q_max - q_min) / nsh
    # cctbx path: d args then round-trip
    # d_star_sq_as_d(q) = 1.0/sqrt(q)
    d_of_qmin = 1.0 / math.sqrt(q_min)
    d_of_qmax = 1.0 / math.sqrt(q_max)
    # sorted((d_min_arg, d_max_arg)) with d_min_arg=d_of_qmin (large), d_max_arg=d_of_qmax (small)
    a, b = (d_of_qmin, d_of_qmax)
    if a > b: a, b = b, a
    d_min_c, d_max_c = a, b
    qq_min = 1.0 / (d_max_c * d_max_c)
    qq_max = 1.0 / (d_min_c * d_min_c)
    # limits
    limits = []
    k = 0
    while True:
        v = qq_min + k * step
        limits.append(v)
        k += 1
        if v >= qq_max:
            break
    nlim = len(limits)
    # bin index: linear scan get_i_bin (bins.cpp:125-134)
    def get_i_bin(q):
        if q < limits[0]: return 0
        for i in range(1, nlim):
            if q < limits[i]: return i
        return nlim
    bins = [get_i_bin(q) for q in qs]
    # epsilons
    eps = [my_epsilon(sg, h) for h in hs]
    # per-bin mean of I/eps over range_used = 1..n_bins_used (all bins)
    n_bins_used = nlim - 1
    per_bin = []
    for ib in range(1, n_bins_used + 1):
        vals = [work_data[i] / float(eps[i]) for i in range(n) if bins[i] == ib]
        if vals:
            per_bin.append(my_flex_mean(vals))
        else:
            per_bin.append(0.0)
    # interpolate (bins.h:191-232)
    # bin centers
    centers = []
    av = math.sqrt(limits[0])
    for ib in range(1, nlim):
        bv = math.sqrt(limits[ib])
        centers.append(av + (bv - av) / 2)
        av = bv
    out = []
    for i in range(n):
        i_bin = bins[i]
        assert 0 < i_bin < nlim
        x = math.sqrt(qs[i])
        c = centers[i_bin - 1]
        if x < c:
            l_bin = max(i_bin - 1, 1)
        else:
            l_bin = i_bin
        s_bin = min(l_bin + 1, nlim - 1)
        l_bin = s_bin - 1
        assert l_bin > 0
        out.append(my_lin_interp(x, centers[l_bin - 1], centers[s_bin - 1],
                                 per_bin[l_bin - 1], per_bin[s_bin - 1]))
    return out

rng = np.random.RandomState(7)
total = 0
for trial, (sym, params) in enumerate([
    ("P212121", (31.7, 42.3, 55.9, 91.2, 88.7, 94.1)),
    ("P1", (50.1, 51.3, 52.7, 87.5, 94.2, 102.9)),
    ("P21/c", (45.0, 55.0, 65.0, 90.0, 110.0, 90.0)),
]):
    sg = sgtbx.space_group(sgtbx.space_group_symbols(sym))
    uc_in = uctbx.unit_cell(params)
    n = 400
    hs = []
    while len(hs) < n:
        h = (int(rng.randint(-8, 9)), int(rng.randint(-8, 9)), int(rng.randint(-8, 9)))
        if any(h): hs.append(h)
    mi = flex.miller_index()
    for h in hs: mi.append(h)
    mset = miller.set(crystal_symmetry=crystal.symmetry(unit_cell=uc_in, space_group=sg, assert_is_compatible_unit_cell=False),
                      indices=mi, anomalous_flag=False)
    # data: random intensities (some negative) and sigmas
    data = [float(rng.normal(100, 30)) for _ in range(n)]
    sig = [abs(float(rng.normal(10, 3))) + 0.1 for _ in range(n)]
    ma = miller.array(mset, data=flex.double(data))
    ma.set_observation_type_xray_intensity()
    ma.set_sigmas(flex.double(sig))
    # cctbx pipeline
    work = ma.deep_copy()
    work.data().set_selected(work.data() < 0.0, 0.0)
    r_metr = [float(x) for x in ma.unit_cell().reciprocal_metrical_matrix()]
    # set up binner exactly as dials.util.normalisation.quasi_normalisation does
    dq = work.d_star_sq().data()
    qmn = flex.min(dq); qmx = flex.max(dq)
    sp = qmx - qmn
    qmn -= sp * 1e-6
    qmx += sp * 1e-6
    if work.size() > 20000: nsh_ = 20
    elif work.size() > 15000: nsh_ = 15
    else: nsh_ = 10
    work.setup_binner_d_star_sq_step(
        d_min=uctbx.d_star_sq_as_d(qmn),
        d_max=uctbx.d_star_sq_as_d(qmx),
        d_star_sq_step=(qmx - qmn) / nsh_,
        auto_binning=False)
    # check my d_star_sq formula matches cctbx
    qs_cctbx = [ma.unit_cell().d_star_sq(hs[i]) for i in range(n)]
    assert all(my_d_star_sq(hs[i], r_metr) == qs_cctbx[i] for i in range(n)), "d_star_sq formula mismatch"
    my_norm = quasi_normalisation_manual(ma, r_metr, sg)
    cctbx_norm = work.intensity_quasi_normalisations().data()
    bad = 0
    for i in range(n):
        if float(cctbx_norm[i]) != my_norm[i]:
            bad += 1
            if bad <= 3:
                print(f"  mismatch i={i} h={hs[i]} cctbx={float(cctbx_norm[i])!r} mine={my_norm[i]!r}")
    print(f"trial {trial} {sym}: n={n} mismatches={bad}")
    total += bad
sys.exit(1 if total else 0)

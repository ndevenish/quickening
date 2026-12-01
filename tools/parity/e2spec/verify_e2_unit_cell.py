"""Verify the unit cell symmetry-averaging chain bit-exactly.

Chain in C++ (sgtbx space_group.h:540-553 -> uctbx.cpp):
  G_in = uc.metrical_matrix()
  G_avg = average_tensor(smx_, G_in, false)          # (1/m) sum U^T G U
  uc2 = unit_cell(G_avg)                             # ctor from uc_sym_mat3:
      params = parameters_from_metrical_matrix(G_avg)
      initialize():
          cos/sin from deg_as_rad(params[3:6])
          init_volume, init_reciprocal (r_params, raw r_cos,
              a_rad=acos(raw), r_params_deg=rad_as_deg(a_rad),
              r_cos=cos(a_rad) DIRECT, r_sin=sin(a_rad))
          init_metrical_matrices:
              metr_mx_ = construct_metrical_matrix(params, cos_ang)
              r_metr_mx_ = construct_metrical_matrix(r_params, r_cos)

So uc2.metrical_matrix() is NOT G_avg: it is the G rebuilt from the
re-parameterised cell (a 1-ulp round trip in general).
"""
import math
import sys
from cctbx import sgtbx, uctbx

PI_180 = math.atan(1.0) / 45.0  # scitbx constants.h

def metrical_from(a, b, c, cosa, cosb, cosg):
    # construct_metrical_matrix (uctbx.cpp:63-76), left-assoc order
    return (a * a, b * b, c * c,
            a * b * cosg,
            a * c * cosb,
            b * c * cosa)

def ttt(t, c):
    # sym_mat3.h:297-318 exact order
    ctt = (
        c[0]*t[0]+c[3]*t[3]+c[6]*t[4],
        c[3]*t[1]+c[0]*t[3]+c[6]*t[5],
        c[6]*t[2]+c[0]*t[4]+c[3]*t[5],
        c[1]*t[0]+c[4]*t[3]+c[7]*t[4],
        c[4]*t[1]+c[1]*t[3]+c[7]*t[5],
        c[7]*t[2]+c[1]*t[4]+c[4]*t[5],
        c[2]*t[0]+c[5]*t[3]+c[8]*t[4],
        c[5]*t[1]+c[2]*t[3]+c[8]*t[5],
        c[8]*t[2]+c[2]*t[4]+c[5]*t[5])
    return (
        ctt[0]*c[0]+ctt[1]*c[3]+ctt[2]*c[6],
        ctt[3]*c[1]+ctt[4]*c[4]+ctt[5]*c[7],
        ctt[6]*c[2]+ctt[7]*c[5]+ctt[8]*c[8],
        ctt[0]*c[1]+ctt[1]*c[4]+ctt[2]*c[7],
        ctt[0]*c[2]+ctt[1]*c[5]+ctt[2]*c[8],
        ctt[3]*c[2]+ctt[4]*c[5]+ctt[5]*c[8])

def average_tensor(smx_ops, t):
    # rt_mx.h average_tensor: result(0,0,0,0,0,0); += per op; / n
    res = [0.0] * 6
    for op in smx_ops:
        f = op.as_int_array()
        c = [float(f[i]) for i in range(9)]
        term = ttt(t, c)
        for i in range(6):
            res[i] += term[i]
    return [r / len(smx_ops) for r in res]

def params_from_metrical_matrix(G):
    # uctbx.cpp:49-62
    a = math.sqrt(G[0]); b = math.sqrt(G[1]); c = math.sqrt(G[2])
    def acos_deg(x): return math.acos(x) / PI_180
    return (a, b, c,
            acos_deg(G[5] / b / c),
            acos_deg(G[4] / c / a),
            acos_deg(G[3] / a / b))

def rebuild(params):
    """initialize() chain: return (G_mine, r_metr_mine) from params (a,b,c,al,be,ga)."""
    a, b, c, al, be, ga = params
    cosa = math.cos(al * PI_180); sina = math.sin(al * PI_180)
    cosb = math.cos(be * PI_180); sinb = math.sin(be * PI_180)
    cosg = math.cos(ga * PI_180); sing = math.sin(ga * PI_180)
    d = 1.
    for cv in (cosa, cosb, cosg):
        d -= cv * cv
    d += 2. * cosa * cosb * cosg
    volume = a * b * c * math.sqrt(d)
    rp = (b * c * sina / volume,
          c * a * sinb / volume,
          a * b * sing / volume)
    rc_raw = ((cosb * cosg - cosa) / (sinb * sing),
              (cosg * cosa - cosb) / (sing * sina),
              (cosa * cosb - cosg) / (sina * sinb))
    rpar = list(rp)
    rcos = []
    for i in range(3):
        rad = math.acos(rc_raw[i])
        rpar.append(rad / PI_180)
        rcos.append(math.cos(rad))   # cos applied DIRECTLY to the rad value
    G = metrical_from(a, b, c, cosa, cosb, cosg)
    r_metr = metrical_from(rpar[0], rpar[1], rpar[2], rcos[0], rcos[1], rcos[2])
    return G, r_metr

import numpy as np
rng = np.random.RandomState(3)
fails = 0
for trial, sym in enumerate(["P1", "P212121", "P21/c", "P4", "P422", "I4132"]):
    sg = sgtbx.space_group(sgtbx.space_group_symbols(sym))
    base = tuple(float(x) for x in rng.uniform(20, 80, 3))
    angles = tuple(75 + float(rng.uniform(10, 15)) for _ in range(3))
    params = base + angles
    uc = uctbx.unit_cell(params)
    # (a) construct_metrical_matrix + initialize
    G_cctbx = [float(x) for x in uc.metrical_matrix()]
    a, b, c, al, be, ga = params
    G_mine = metrical_from(a, b, c, math.cos(al * PI_180), math.cos(be * PI_180), math.cos(ga * PI_180))
    if G_mine != tuple(G_cctbx):
        fails += 1
        print(f"trial {trial} {sym}: (a) metrical_matrix mismatch")
        for i in range(6):
            print("   ", i, repr(G_mine[i]), repr(G_cctbx[i]))
    # (b) average_tensor + parameters_from_metrical_matrix vs uc2.parameters()
    smx_ops = list(sg.smx())
    G_avg = average_tensor(smx_ops, G_cctbx)
    uc2 = sg.average_unit_cell(uc)
    p_cctbx = tuple(float(x) for x in uc2.parameters())
    p_mine = params_from_metrical_matrix(G_avg)
    if p_mine != p_cctbx:
        fails += 1
        print(f"trial {trial} {sym}: (b) averaged parameters mismatch")
        for i in range(6):
            print("   ", i, repr(p_mine[i]), repr(p_cctbx[i]))
    # (c) initialize() rebuild vs uc2.metrical_matrix()
    G2_mine, r_mine = rebuild(p_mine)
    G2_cctbx = [float(x) for x in uc2.metrical_matrix()]
    if G2_mine != tuple(G2_cctbx):
        fails += 1
        print(f"trial {trial} {sym}: (c) rebuilt G mismatch")
        for i in range(6):
            print("   ", i, repr(G2_mine[i]), repr(G2_cctbx[i]))
    # (d) init_reciprocal + r_metr_mx_ vs uc2.reciprocal_metrical_matrix()
    r_cctbx = [float(x) for x in uc2.reciprocal_metrical_matrix()]
    if r_mine != tuple(r_cctbx):
        fails += 1
        print(f"trial {trial} {sym}: (d) r_metr mismatch")
        for i in range(6):
            print("   ", i, repr(r_mine[i]), repr(r_cctbx[i]))
    else:
        print(f"trial {trial} {sym}: OK  (G_avg[3..5] = {[repr(x) for x in G_avg[3:]]})")
print("total mismatches:", fails)
sys.exit(1 if fails else 0)

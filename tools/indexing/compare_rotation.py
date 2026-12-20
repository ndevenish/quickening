"""Compare native rotation indexing with a DIALS reference (docs/indexing.md §4.5).

Run in DIALS Python with the reference and candidate .expt/.refl prefixes, e.g.
``compare_rotation.py ref/indexed quicken/indexed``. Rows are matched by
imageset and observed pixel centroid. Each experiment's crystal is aligned with
the reference by the integer change of basis that best maps its Miller indices.

Gates (proposed in docs/indexing.md §4.5): indexed-set intersection over union
≥ 0.99, hkl agreement ≥ 0.999 on common rows, same experiment count.
"""

import argparse
import json
import sys

import numpy as np
from dials.array_family import flex


def load(prefix):
    expts = json.load(open(prefix + ".expt"))
    refl = flex.reflection_table.from_file(prefix + ".refl")
    return expts, refl


def keys(refl):
    iset = refl["imageset_id"].as_numpy_array()
    xyz = refl["xyzobs.px.value"].as_numpy_array()
    return {
        (int(i), round(x, 6), round(y, 6), round(z, 6)): n
        for n, (i, (x, y, z)) in enumerate(zip(iset, xyz))
    }


def cell(crystal):
    a, b, c = (np.array(crystal[k]) for k in ("real_space_a", "real_space_b", "real_space_c"))
    n = [np.linalg.norm(v) for v in (a, b, c)]
    ang = lambda u, v: np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))
    return n + [ang(b, c), ang(a, c), ang(a, b)], np.array([a, b, c])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("--iou", type=float, default=0.99)
    p.add_argument("--hkl", type=float, default=0.999)
    a = p.parse_args()
    (ea, ra), (eb, rb) = load(a.reference), load(a.candidate)
    ka, kb = keys(ra), keys(rb)
    common = sorted(set(ka) & set(kb), key=lambda k: ka[k])
    if len(common) != len(ka) or len(ka) != len(kb):
        print(f"row sets differ: {len(ka)} reference, {len(kb)} candidate, {len(common)} common")
    ia = np.array([ka[k] for k in common])
    ib = np.array([kb[k] for k in common])
    ida = ra["id"].as_numpy_array()[ia]
    idb = rb["id"].as_numpy_array()[ib]
    ha = np.array(list(ra["miller_index"]))[ia]
    hb = np.array(list(rb["miller_index"]))[ib]
    ok = True
    if len(ea["experiment"]) != len(eb["experiment"]):
        print("experiment counts differ", len(ea["experiment"]), len(eb["experiment"]))
        ok = False
    for e in range(len(ea["experiment"])):
        in_a, in_b = ida == e, idb == e
        union = np.count_nonzero(in_a | in_b)
        both = in_a & in_b
        iou = np.count_nonzero(both) / union if union else 1.0
        # Align the candidate basis with the reference by least squares on hkl.
        m, *_ = np.linalg.lstsq(hb[both].astype(float), ha[both].astype(float), rcond=None)
        m = np.rint(m)
        mapped = np.rint(hb[both] @ m).astype(int)
        agree = np.mean(np.all(mapped == ha[both], axis=1)) if both.any() else 0.0
        ca, _ = cell(ea["crystal"][ea["experiment"][e]["crystal"]])
        cb, vb = cell(eb["crystal"][eb["experiment"][e]["crystal"]])
        _, va = cell(ea["crystal"][ea["experiment"][e]["crystal"]])
        vb_aligned = np.linalg.inv(m).T @ vb if abs(np.linalg.det(m)) > 0.5 else vb
        dv = np.max(np.abs(vb_aligned - va))
        print(
            f"experiment {e}: reference {np.count_nonzero(in_a)} indexed, candidate "
            f"{np.count_nonzero(in_b)}, IoU {iou:.5f}, hkl agreement {agree:.5f} "
            f"(basis change {m.astype(int).tolist()}), max |Δ basis| {dv:.4f} Å"
        )
        print("  reference cell", np.round(ca, 3).tolist())
        print("  candidate cell", np.round(cb, 3).tolist())
        if iou < a.iou or agree < a.hkl:
            ok = False
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

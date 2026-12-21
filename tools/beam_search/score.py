"""Score corpus runs (docs/quicken-beam-search-plan.md §4.3).

Run in DIALS Python:

    score.py CORPUS TOOL [--json OUT.json] [--dataset ID ...]

For every case of ``CORPUS/manifest.json`` this reads ``<case>/<TOOL>/``: the
indexing from the search's output (``indexed.expt``/``.refl``), the search's report
(quicken ``output.json``) and the ``*.time`` files. A case succeeds when every sweep

* indexes to the reference cell (Niggli cells within 1% and 1° after a unimodular
  basis change),
* with no hkl offset against the reference indexing: the rows both indexed, matched
  by pixel centroid, map onto the reference Miller indices by one integer change of
  basis for at least 95% of them, and
* has its refined beam centre within 0.5 px of the reference (``refined.expt``).

Unverified headers count separately. Failures are quicken confidence ``failed``, or a
DIALS search that exits with an error (the header is then kept, as xia2 does). A
false accept is an accepted case that fails the test; an honest failure is a
reported failure.
"""

import argparse
import json
import math
import multiprocessing
import os
from collections import Counter, defaultdict

import numpy as np
from cctbx import uctbx
from dials.array_family import flex
from dxtbx.model.experiment_list import ExperimentListFactory

CELL_LENGTH = 0.01
CELL_ANGLE = 1.0
HKL_AGREEMENT = 0.95
CENTRE_PX = 0.5


class _Column(np.ndarray):
    def as_numpy_array(self):
        return np.asarray(self)


class Slim:
    """slim.py's indexed.npz, read like the reflection table it replaced."""

    def __init__(self, path):
        z = np.load(path)
        self.c = {
            "id": z["id"],
            "imageset_id": z["imageset_id"],
            "xyzobs.px.value": z["xyz"],
            "miller_index": z["hkl"],
        }

    def __getitem__(self, k):
        return self.c[k].view(_Column)


def read_indexed(d):
    npz = os.path.join(d, "indexed.npz")
    if os.path.exists(npz):
        return Slim(npz)
    return flex.reflection_table.from_file(os.path.join(d, "indexed.refl"))


def read_time(path):
    try:
        wall, rss, status = open(path).read().split()[-3:]
        return float(wall), int(rss), int(status)
    except (OSError, ValueError):
        return None, None, None


def centre_px(expt):
    panel = expt.detector[0]
    return panel.millimeter_to_pixel(panel.get_beam_centre(expt.beam.get_s0()))


def keys(refl):
    """One int64 key per row: imageset and pixel centroid to 10⁻³ px."""
    iset = refl["imageset_id"].as_numpy_array().astype(np.int64)
    xyz = np.rint(refl["xyzobs.px.value"].as_numpy_array() * 1000).astype(np.int64)
    k = iset
    for c in range(3):
        k = k * 100_000_000 + xyz[:, c]
    return k


def hkl_check(ref, refl, e_ref, e):
    """Fraction of common indexed rows of experiment e mapped onto the reference by one
    integer change of basis, and that basis change's offset."""
    ka, ida, ha = ref
    kb = keys(refl)
    _, ia, ib = np.intersect1d(ka, kb, return_indices=True)
    use = (ida[ia] == e_ref) & (refl["id"].as_numpy_array()[ib] == e)
    if np.count_nonzero(use) < 10:
        return 0.0, None
    ha = ha[ia[use]]
    hb = np.array(list(refl["miller_index"]), dtype=float)[ib[use]]
    a = np.hstack([hb, np.ones((len(hb), 1))])
    m, *_ = np.linalg.lstsq(a, ha, rcond=None)
    m = np.rint(m)
    mapped = a @ m
    agree = float(np.mean(np.all(mapped == ha, axis=1)))
    return agree, m[3].astype(int).tolist()


def decision_path(sweep):
    if sweep.get("verified_by_sauter_poon"):
        return "sauter_poon"
    if sweep["confidence"] != "header_verified":
        return sweep["confidence"]
    if sweep["friedel_check"]["result"] != "passed":
        return "header_symmetry"
    if sweep["point_symmetry_check"]["result"] == "passed":
        return "header_both"
    return "header_friedel"


def audit_headers(corpus, tool, baseline, rows):
    """Compare verified headers with the same sweep's archived M19 estimate."""
    counts = Counter()
    for row in rows:
        case = os.path.join(corpus, row["dataset"], row["case"])
        if not any(p.startswith("header_") for p in row.get("paths", [])):
            continue
        with open(os.path.join(case, tool, "output.json")) as f:
            current = json.load(f)["sweeps"]
        with open(os.path.join(case, baseline, "output.json")) as f:
            previous = json.load(f)["sweeps"]
        for sweep in current:
            if sweep["confidence"] != "header_verified":
                continue
            k = sweep["experiment"]
            old = previous[k]
            if old["header_px"] != sweep["header_px"] or old["spots"] != sweep["spots"]:
                raise ValueError(f"Different input for {case} sweep {k}")
            peaks = old["point_symmetry"]
            sigma = peaks[0]["sigma_px"] if peaks else None
            if sigma is None or sigma > 1:
                counts["unavailable"] += 1
                continue
            distance = math.dist(sweep["centre_px"], peaks[0]["centre_px"])
            limit = 3 * math.hypot(max(sigma, 0.25), 0.25) + 0.5
            if distance > limit:
                print(f"{case} sweep {k}: {distance:.3f} px exceeds {limit:.3f} px")
                counts["disagree"] += 1
            else:
                counts["agree"] += 1
    print("Header audit against", baseline, dict(counts))


def score_case(m, tool, refs):
    d = os.path.join(m["corpus"], m["dataset"], m["case"], tool)
    out = {"dataset": m["dataset"], "case": m["case"], "kind": m["kind"], "shift_mm": m["shift_mm"]}
    out["search_s"], out["search_rss_kb"], status = read_time(os.path.join(d, "search.time"))
    out["index_s"], out["index_rss_kb"], _ = read_time(os.path.join(d, "index.time"))
    report = os.path.join(d, "output.json")
    if os.path.exists(report):
        r = json.load(open(report))
        out["confidence"] = r.get("confidence")
        out["accepted"] = r.get("confidence") in ("agreed", "single", "header_verified")
        out["paths"] = [decision_path(s) for s in r.get("sweeps", [])]
        # The driver reuses this fit. Standalone reindexing can hide a bad decision.
        out["header_errors_px"] = {
            str(s["experiment"]): math.dist(
                s["centre_px"], centre_px(refs[2][s["experiment"]])
            )
            for s in r.get("sweeps", [])
            if s["confidence"] == "header_verified"
        }
    else:
        out["confidence"] = None
        out["accepted"] = status == 0
    ref_expts, ref_refl, ref_refined = refs
    reasons = []
    try:
        expts = ExperimentListFactory.from_json_file(
            os.path.join(d, "indexed.expt"), check_format=False
        )
        refl = read_indexed(d)
        refl["id"]
    except Exception:
        out.update(success=False, reasons=["not indexed"])
        return out
    # A sweep that fails to index is dropped: match experiments to sweeps by the
    # imageset_id of their reflections.
    ids = refl["id"].as_numpy_array()
    isets = refl["imageset_id"].as_numpy_array()
    by_iset = {}
    for i in range(len(expts)):
        v = isets[ids == i]
        if len(v):
            by_iset[int(np.bincount(v).argmax())] = i
    distances = []
    for k, (er, ef) in enumerate(zip(ref_expts, ref_refined)):
        i = by_iset.get(k)
        if i is None or expts[i].crystal is None:
            reasons.append(f"sweep {k} not indexed")
            continue
        e = expts[i]
        ca = er.crystal.get_unit_cell().niggli_cell()
        cb = e.crystal.get_unit_cell().niggli_cell()
        # Niggli cells near a reduction boundary (8BXT: 60° against 120°) differ in form,
        # so look for a unimodular basis change that makes them similar.
        if not ca.similarity_transformations(cb, CELL_LENGTH, CELL_ANGLE, 1).size():
            reasons.append(f"sweep {k} cell {cb.parameters()}")
        agree, offset = hkl_check(ref_refl, refl, k, i)
        if agree < HKL_AGREEMENT:
            reasons.append(f"sweep {k} hkl agreement {agree:.3f} offset {offset}")
        dist = math.dist(centre_px(e), centre_px(ef))
        distances.append(dist)
        if dist > CENTRE_PX:
            reasons.append(f"sweep {k} centre {dist:.2f} px off")
    out["centre_error_px"] = max(distances) if distances else None
    out["success"] = not reasons
    out["reasons"] = reasons
    return out


_refs = {}


def load_refs(work):
    if work not in _refs:
        r = flex.reflection_table.from_file(os.path.join(work, "indexed.refl"))
        _refs[work] = (
            ExperimentListFactory.from_json_file(os.path.join(work, "indexed.expt"), check_format=False),
            (keys(r), r["id"].as_numpy_array(), np.array(list(r["miller_index"]), dtype=float)),
            ExperimentListFactory.from_json_file(os.path.join(work, "refined.expt"), check_format=False),
        )
    return _refs[work]


def score_one(m, tool):
    return score_case(m, tool, load_refs(m["work"]))


def shift_bin(r):
    return r["kind"] if r["kind"] != "radial" else f"{r['shift_mm']:g} mm"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus")
    p.add_argument("tool")
    p.add_argument("--json")
    p.add_argument("--audit-against", help="M19 results directory name for point-symmetry audit")
    p.add_argument("--dataset", nargs="*")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--from-json", help="print the tables of an earlier --json instead of scoring")
    a = p.parse_args()
    if a.from_json:
        rows = json.load(open(a.from_json))
    else:
        manifest = json.load(open(os.path.join(a.corpus, "manifest.json")))
        jobs = []
        for m in manifest:
            if a.dataset and m["dataset"] not in a.dataset:
                continue
            m["corpus"] = a.corpus
            jobs.append(m)
        with multiprocessing.Pool(a.jobs) as pool:
            rows = pool.starmap(score_one, [(m, a.tool) for m in jobs])
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)

    if a.audit_against:
        audit_headers(a.corpus, a.tool, a.audit_against, rows)

    def failed(r):
        return not r["accepted"] and r.get("confidence") != "unverified"

    def table(group):
        t = defaultdict(lambda: [0, 0, 0, 0, 0])
        for r in rows:
            g = group(r)
            t[g][0] += 1
            t[g][1] += r["success"]
            t[g][2] += r["accepted"] and not r["success"]
            t[g][3] += failed(r)
            t[g][4] += r.get("confidence") == "unverified"
        return t

    order = ["control"] + [f"{s:g} mm" for s in (0.5, 1, 2, 4, 8, 16, 32)] + ["metadata"]
    datasets = sorted({r["dataset"] for r in rows})
    print(f"{a.tool}: success / cases (false accepts, failures, unverified)")
    print("| Bin | " + " | ".join(datasets) + " | All |")
    print("|---|" + "---:|" * (len(datasets) + 1))
    by = table(lambda r: (r["dataset"], shift_bin(r)))
    tot = table(shift_bin)
    for b in order:
        cells = []
        for ds in datasets + [None]:
            n, s, fa, hf, uv = (tot if ds is None else by)[b if ds is None else (ds, b)]
            cells.append(f"{s}/{n} ({fa}, {hf}, {uv})" if n else "")
        print(f"| {b} | " + " | ".join(cells) + " |")
    n = len(rows)
    print(
        f"overall {sum(r['success'] for r in rows)}/{n}, false accepts "
        f"{sum(r['accepted'] and not r['success'] for r in rows)}, honest failures "
        f"{sum(map(failed, rows))}"
    )
    for label, subset in (
        ("accepted", [r for r in rows if r["accepted"]]),
        ("unverified", [r for r in rows if r.get("confidence") == "unverified"]),
        ("failed", list(filter(failed, rows))),
    ):
        print(f"{label}: {len(subset)}, correct {sum(r['success'] for r in subset)}")
    print("Sweep decisions", dict(Counter(p for r in rows for p in r.get("paths", []))))
    errors = [d for r in rows for d in r.get("header_errors_px", {}).values()]
    if errors:
        print(f"Verified headers before reindexing: {len(errors)}, "
              f"{sum(d > CENTRE_PX for d in errors)} beyond {CENTRE_PX} px, "
              f"max {max(errors):.3f} px")
    for name in ("search_s", "index_s"):
        v = [r[name] for r in rows if r[name] is not None]
        if v:
            print(f"{name}: median {np.median(v):.1f}, max {max(v):.1f}")
    rss = [r["search_rss_kb"] for r in rows if r["search_rss_kb"]]
    if rss:
        print(f"search peak RSS: median {np.median(rss) / 1e3:.0f} MB, max {max(rss) / 1e3:.0f} MB")


if __name__ == "__main__":
    main()

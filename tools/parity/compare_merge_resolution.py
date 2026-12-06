"""quicken's CC½ resolution fit against DIALS', fed DIALS' own per-shell CC½
(merge plan, packet 5).

  compare_merge_resolution.py <merge_resolution example> <capture>...

Each capture (`fixtures/<f>/merge-1/<entry>` from merge_pal.py) gives the cases:
DIALS' own fit (`resolution_fits[0]`: the shells' d_min and CC½, with the CC½ pairs
of `stats_calls[0]`), and, with `seeds.npz`, each reseeded trial's CC½ and pairs on
the same shells with the trial's suggested limit (`suggested_d_min`, or
`fit_error` where `resolution_cc_half` raised). For each case:

- the outcome is the same: a limit, no limit, or a failed fit;
- a limit agrees within rtol 1e-8 (the plan's bar; MINPACK's iterates are followed, so
  the agreement is in fact near rounding, and the worst is printed);
- for DIALS' own fit, d*² is identical and the fitted values within rtol 1e-8.

More cases are fitted by DIALS' own `resolution_fit` here (this runs in DIALS'
python): the anomalous statistics' shells, the cut statistics' shells, and DIALS'
shells with all but two shells' pairs set to 3, where the fit must fail ("Not
enough reflections for fitting"; no fixture's own fit fails).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

RTOL = 1e-8


def cases_of(capture):
    data = json.loads((capture / "checkpoints.json").read_text())
    fits = data["resolution_fits"]
    if not fits:
        return []
    fit = fits[0]
    bins = data["stats_calls"][0]["stats"]["bins"]
    d_min = fit["input_d_min"]
    out = [{
        "name": f"{capture.parent.parent.name}/{capture.name} DIALS",
        "d_min": d_min,
        "cc_one_half": fit["input_cc_one_half"],
        "n_refl": [b["cc_one_half_n_refl"] for b in bins],
        "want": {"d_min": fit["d_min"], "d_star_sq": fit["d_star_sq"], "y_fit": fit["y_fit"]},
    }]
    seeds = capture / "seeds.npz"
    if seeds.exists():
        for t in json.loads(str(np.load(seeds)["trials"]))[1:]:
            out.append({
                "name": f"{capture.parent.parent.name}/{capture.name} seed {t['seed']}",
                "d_min": d_min,
                "cc_one_half": [b["cc_one_half"] for b in t["bins"]],
                "n_refl": [b["cc_one_half_n_refl"] for b in t["bins"]],
                "want": {"d_min": t["suggested_d_min"], "error": t.get("fit_error")},
            })
    return out


def dials_fit(case):
    """DIALS' resolution_cc_half on a case's shells, called directly."""
    from cctbx import uctbx
    from dials.array_family import flex
    from dials.util.resolution_analysis import resolution_fit, tanh_fit

    y = flex.double(case["cc_one_half"]).reversed()
    n = flex.double(case["n_refl"]).reversed()
    x = flex.double(uctbx.d_as_d_star_sq(d) for d in case["d_min"]).reversed()
    try:
        return {"d_min": resolution_fit(x, y, tanh_fit, 0.3, n).d_min}
    except RuntimeError as e:
        return {"d_min": None, "error": str(e)}


def live_cases(capture):
    """The anomalous and cut statistics' shells, and a fit with too few pairs."""
    data = json.loads((capture / "checkpoints.json").read_text())
    tag = f"{capture.parent.parent.name}/{capture.name}"
    out = []
    for k, call in enumerate(data["stats_calls"]):
        for key in ("stats", "anom_stats"):
            if call.get(key) is None:
                continue
            bins = call[key]["bins"]
            out.append({"name": f"{tag} {'cut ' if k else ''}{key}",
                        "d_min": [b["d_min"] for b in bins],
                        "cc_one_half": [b["cc_one_half"] for b in bins],
                        "n_refl": [b["cc_one_half_n_refl"] for b in bins]})
    if out:
        few = dict(out[0], name=f"{tag} too few pairs")
        few["n_refl"] = [n if i < 2 else min(n, 3) for i, n in enumerate(few["n_refl"])]
        out.append(few)
    for c in out:
        c["want"] = dials_fit(c)
    return out


def outcome(r):
    if r.get("error") is not None:
        return "failed fit"
    return "no limit" if r["d_min"] is None else "a limit"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("example", type=Path)
    ap.add_argument("captures", type=Path, nargs="+")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    cases = [c for capture in args.captures for c in cases_of(capture) + live_cases(capture)]
    run = subprocess.run([str(args.example)], input=json.dumps(
        [{k: c[k] for k in ("name", "d_min", "cc_one_half", "n_refl")} for c in cases]),
        capture_output=True, text=True, check=True)
    got = {r["name"]: r for r in json.loads(run.stdout)}
    failures, worst, counts = [], (0.0, None), {}
    for c in cases:
        want, mine = c["want"], got[c["name"]]
        counts[outcome(want)] = counts.get(outcome(want), 0) + 1
        if outcome(want) != outcome(mine):
            failures.append(f"{c['name']}: DIALS {outcome(want)} ({want.get('error') or want['d_min']}), "
                            f"quicken {outcome(mine)} ({mine.get('error') or mine['d_min']})")
            continue
        if want["d_min"] is not None and want.get("error") is None:
            rel = abs(mine["d_min"] - want["d_min"]) / abs(want["d_min"])
            if rel > worst[0]:
                worst = (rel, c["name"])
            if rel > RTOL:
                failures.append(f"{c['name']}: d_min {mine['d_min']!r} vs {want['d_min']!r} (rel {rel:.2e})")
            elif args.verbose:
                print(f"  ok    {c['name']}: d_min rel {rel:.2e}")
        if "y_fit" in want and mine.get("y_fit") is not None:
            if mine["d_star_sq"] != want["d_star_sq"]:
                failures.append(f"{c['name']}: d*² differs")
            y_rel = max(abs(a - b) / max(abs(b), 1e-300) for a, b in zip(mine["y_fit"], want["y_fit"]))
            if y_rel > RTOL:
                failures.append(f"{c['name']}: fitted CC½ rel {y_rel:.2e}")
            elif args.verbose:
                print(f"  ok    {c['name']}: fitted CC½ rel {y_rel:.2e}, MINPACK info {mine['info']}, "
                      f"{mine['nfev']} evaluations")
    for f in failures:
        print(f"  FAIL  {f}")
    summary = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
    print(f"  resolution fit: {len(cases)} cases ({summary}); worst d_min rel {worst[0]:.2e}"
          + (f" ({worst[1]})" if worst[1] else ""))
    if failures:
        print(f"FAILED {len(failures)} of {len(cases)} fit cases")
        sys.exit(1)
    print(f"all {len(cases)} fit cases match")


if __name__ == "__main__":
    main()

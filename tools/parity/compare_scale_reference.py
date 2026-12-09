"""Compare `quicken scale` against a reference with a DIALS capture, pass by pass.

    compare_scale_reference.py <capture-dir> <quicken-checkpoints-dir> [--fixture DIR]

Run with `cctbx.python` (it reads the fixture tables). The capture is
`scale_reference.py capture` output (by default under
`<fixture>/reference/<run>`); the checkpoints are
`quicken scale scaling_options.reference=… output.checkpoints=<dir>` on the same
fixture inputs. Final outputs are compared by `compare_scale_full.py`; this
checks the steps between:

- `small_scale_cutoff` (Auto against a reference): exact;
- every per-crystal fit, in order: the crystal, the fit rows ((pair, row) keys,
  in order, quicken's rows translated through `parity_source_row`), their
  intensity and reference Ih (exact) and weight (exact, or rtol 1e-5 under the
  fitted error model, which carries its own rounding), and the initial,
  per-step and final parameters (rtol 1e-5, reported as the largest relative
  difference);
- the cold-start outlier masks and each round against the reference, per
  (pair, row) key: exact;
- each error-model fit's (a, b): rtol 1e-5.

The exit status is non-zero if an exact check fails or a fitted value is
beyond rtol.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from compare_scale_pipeline import source_rows, to_keys

RTOL = 1e-5
# A model reference's intensities are not bit-exact (cctbx's FFT and mask code
# fuse multiply-adds), so its Ih is compared to this relative tolerance.
MODEL_IH_RTOL = 1e-9
# Error-model parameters at the noise floor (b ~ 1e-11) are compared absolutely.
ERROR_MODEL_ATOL = 1e-12


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = np.maximum(np.abs(a), np.abs(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(scale > 0, np.abs(a - b) / scale, 0.0)
    return float(r.max()) if r.size else 0.0


def load_checkpoints(directory):
    summary = json.loads((directory / "checkpoints.json").read_text())
    fits = [json.loads((directory / f"fit-{n}.json").read_text()) for n in range(summary["n_fits"])]
    rounds = [
        json.loads((directory / f"outlier-{n}.json").read_text())
        for n in range(summary["n_outlier_rounds"])
    ]
    errors = [
        json.loads((directory / f"error-{n}.json").read_text())
        for n in range(summary["n_error_fits"])
    ]
    return summary, fits, rounds, errors


def masks_by_key(keys, mask):
    keys = np.asarray(keys).reshape(-1, 2)
    return {(int(p), int(r)): bool(m) for (p, r), m in zip(keys, mask)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--fixture", type=Path, help="default: the capture's grandparent")
    args = parser.parse_args()
    rows = source_rows(args.fixture or args.capture.parent.parent)
    model = "reference = " in (args.capture / "scale.phil").read_text() and any(
        line.strip().startswith("reference =") and line.strip().endswith(".pdb")
        for line in (args.capture / "scale.phil").read_text().splitlines()
    )
    if model:
        print(f"model reference: Ih compared to rtol {MODEL_IH_RTOL}")
    failures = []
    summary, fits, rounds, errors = load_checkpoints(args.checkpoints)

    reference = np.load(args.capture / "reference.npz")
    cutoff = float(reference["small_scale_cutoff"])
    ok = summary.get("small_scale_cutoff") == cutoff
    print(f"small_scale_cutoff: DIALS {cutoff!r}, quicken {summary.get('small_scale_cutoff')!r}")
    if not ok:
        failures.append("small_scale_cutoff")

    dials_fits = json.loads((args.capture / "fits.json").read_text())
    arrays = np.load(args.capture / "fits.npz")
    print(f"fits: DIALS {len(dials_fits)}, quicken {len(fits)}")
    if len(dials_fits) != len(fits):
        failures.append("fit count")
    worst = {"initial": 0.0, "steps": 0.0, "final": 0.0}
    row_failures = 0
    for n, (d, q) in enumerate(zip(dials_fits, fits)):
        if d["dataset"] != q["dataset"]:
            failures.append(f"fit {n}: crystal {q['dataset']} != {d['dataset']}")
            continue
        keys = arrays[f"keys_{n}"].astype(np.int64)
        qkeys = to_keys(q["rows"]["pair"], q["rows"]["row"], rows).astype(np.int64)
        same = keys.shape == qkeys.shape and (keys == qkeys).all()
        same = same and np.array_equal(arrays[f"intensity_{n}"], np.asarray(q["rows"]["intensity"]))
        ih = np.asarray(q["rows"]["ih"])
        if model:
            same = same and arrays[f"ih_{n}"].shape == ih.shape and rel(arrays[f"ih_{n}"], ih) <= MODEL_IH_RTOL
        else:
            same = same and np.array_equal(arrays[f"ih_{n}"], ih)
        weight = np.asarray(q["rows"]["weight"])
        if q["policy"] == [1.0, 0.02]:
            same = same and np.array_equal(arrays[f"weight_{n}"], weight)
        else:
            same = same and arrays[f"weight_{n}"].shape == weight.shape
            worst["weight"] = max(worst.get("weight", 0.0), rel(arrays[f"weight_{n}"], weight))
        if not same:
            row_failures += 1
            if row_failures <= 5:
                print(f"  fit {n}: rows differ ({len(keys)} DIALS, {len(qkeys)} quicken)")
        worst["initial"] = max(worst["initial"], rel(d["initial"], q["initial_param"]))
        worst["final"] = max(worst["final"], rel(d["final"], q["final_param"]))
        qsteps = [s["parameter_vector"] for s in q["steps"]]
        if len(qsteps) != len(d["steps"]):
            failures.append(f"fit {n}: {len(qsteps)} steps, DIALS {len(d['steps'])}")
        else:
            worst["steps"] = max(worst["steps"], rel(d["steps"], qsteps))
    print(f"  fit rows (keys, intensity, basic weights exact; Ih exact for data): {row_failures} fits differ")
    print(f"  largest relative parameter difference: {worst}")
    if row_failures:
        failures.append("fit rows")
    if max(worst.values()) > RTOL:
        failures.append("fit parameters")

    datasets = json.loads((args.capture / "datasets.json").read_text())
    initial = np.load(args.capture / "initial.npz")
    outliers = np.load(args.capture / "outliers.npz")
    keys = {d: initial[f"keys_{i}"] for i, d in enumerate(datasets)}
    cold = {}
    target = []
    for r in rounds:
        mask = masks_by_key(to_keys(r["pair"], r["row"], rows), r["outlier"])
        if r["scope"] == "dataset":
            cold[r["dataset"]] = mask
        elif r["scope"] == "target":
            target.append(mask)
    differ = 0
    for i, d in enumerate(datasets):
        dials = masks_by_key(keys[d], initial[f"outlier_{i}"])
        mine = cold.get(d, {k: False for k in dials})
        differ += sum(dials[k] != mine.get(k, False) for k in dials)
    print(f"cold-start outliers: {differ} rows differ")
    if differ:
        failures.append("cold-start outliers")
    n_rounds = len({k.split("_")[0] for k in outliers.keys()})
    print(f"outlier rounds against the reference: DIALS {n_rounds}, quicken {len(target)}")
    if n_rounds != len(target):
        failures.append("outlier round count")
    for r in range(min(n_rounds, len(target))):
        differ = 0
        compared = 0
        for i, d in enumerate(datasets):
            name = f"round{r}_{i}"
            if name not in outliers:
                continue
            dials = masks_by_key(keys[d], outliers[name])
            for k, v in dials.items():
                compared += 1
                differ += v != target[r].get(k, False)
        print(f"  round {r}: {differ} of {compared} rows differ")
        if differ:
            failures.append(f"outlier round {r}")

    dials_errors = json.loads((args.capture / "error-models.json").read_text())
    mine = [[e["a"], e["b"]] for e in errors]
    ok = len(mine) == len(dials_errors) and all(
        abs(x - y) <= max(RTOL * max(abs(x), abs(y)), ERROR_MODEL_ATOL)
        for a, b in zip(dials_errors, mine)
        for x, y in zip(a, b)
    )
    worst = rel(dials_errors, mine) if len(mine) == len(dials_errors) else float("inf")
    print(f"error models: DIALS {dials_errors}, quicken {mine}; largest relative difference {worst:.3g}")
    if not ok:
        failures.append("error models")

    if failures:
        print("FAILED: " + ", ".join(failures))
        sys.exit(1)
    print("all checks pass")


if __name__ == "__main__":
    main()

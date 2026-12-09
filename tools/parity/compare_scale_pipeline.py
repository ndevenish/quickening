"""Compare a full `quicken scale` run with the DIALS captures, pass by pass.

    compare_scale_pipeline.py <fixture> <quicken-output-dir>

The quicken run must have written `scaled.{expt,refl}` and
`output.checkpoints=<quicken-output-dir>/checkpoints`. The DIALS side is the
fixture's `cap5a/` (every outlier round), `capfits/` (every refinement pass)
and `run-1/` (the scaled outputs). Checks, in pipeline order:

- each outlier round: scope, row keys (exact), weights (rtol 1e-12), g, and
  the outlier mask (exact);
- each refinement pass: fit-row keys in Ih-table order (exact), weights
  (rtol 1e-12), starting vector, step count, stop reason (exact) and per-step
  objective and parameters, then the final vector;
- the final error model, and the scaled outputs: row keys and flags (exact),
  `inverse_scale_factor`, `intensity.scale.value` and
  `intensity.scale.variance`; then the column set (exact) and every other
  column (rtol 1e-12; integers and NaN patterns exact).

Fitted values use the parity budget for fitted predictions, rtol 1e-5 /
atol 1e-7. Every check is reported with its worst discrepancy; the exit
status is non-zero if any fails, and the first failure is named last.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from dials.array_family import flex
from dxtbx import flumpy
from dxtbx.serialize import load

FIT_RTOL, FIT_ATOL = 1e-5, 1e-7
FITTED_COLUMNS = ("inverse_scale_factor", "intensity.scale.value", "intensity.scale.variance")
WEIGHT_RTOL = 1e-12


class Report:
    def __init__(self):
        self.failures = []
        self.n = 0

    def check(self, name, ok, detail=""):
        self.n += 1
        status = "ok  " if ok else "FAIL"
        print(f"  {status} {name}{': ' + detail if detail else ''}")
        if not ok:
            self.failures.append(name)
        return ok

    def close(self, name, actual, expected, rtol, atol=0.0):
        actual = np.asarray(actual, dtype=float).ravel()
        expected = np.asarray(expected, dtype=float).ravel()
        if actual.shape != expected.shape:
            return self.check(name, False, f"shape {actual.shape} != {expected.shape}")
        if actual.size == 0:
            return self.check(name, True, "empty")
        err = np.abs(actual - expected)
        bad = err > atol + rtol * np.abs(expected)
        rel = err / np.maximum(np.abs(expected), 1e-300)
        worst = int(np.argmax(rel))
        return self.check(
            name,
            not bad.any(),
            f"max rel {rel[worst]:.2e} at {worst}, {int(bad.sum())} beyond tolerance",
        )

    def equal(self, name, actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        if actual.shape != expected.shape:
            return self.check(name, False, f"shape {actual.shape} != {expected.shape}")
        diff = int((actual != expected).reshape(len(actual), -1).any(axis=1).sum()) if len(actual) else 0
        return self.check(name, diff == 0, f"{diff} differ" if diff else "")


def source_rows(fixture):
    rows = []
    pair = 0
    while (fixture / f"input-{pair}.refl").exists():
        table = flex.reflection_table.from_file(fixture / f"input-{pair}.refl")
        rows.append(flumpy.to_numpy(table["parity_source_row"]).astype(np.uint64))
        pair += 1
    return rows


def to_keys(pair, row, rows):
    pair = np.asarray(pair, dtype=np.int64)
    row = np.asarray(row, dtype=np.int64)
    source = np.empty(len(pair), dtype=np.uint64)
    for p, table_rows in enumerate(rows):
        m = pair == p
        source[m] = table_rows[row[m]]
    return np.column_stack([pair.astype(np.uint64), source])


def key_order(keys):
    return np.lexsort((keys[:, 1], keys[:, 0]))


def compare_outliers(report, fixture, qdir, rows):
    print("outlier rounds")
    cap = fixture / "cap5a"
    n_cap = len(json.loads((cap / "outlier-passes.json").read_text())["passes"])
    n_q = json.loads((qdir / "checkpoints.json").read_text())["n_outlier_rounds"]
    if not report.check("round count", n_cap == n_q, f"quicken {n_q}, DIALS {n_cap}"):
        return
    for n in range(n_cap):
        q = json.loads((qdir / f"outlier-{n}.json").read_text())
        rec = json.loads((cap / f"outlier-pass-{n}.json").read_text())
        expected_scope = {"single": "dataset", "multi": "joint"}[rec["scope"]]
        if not report.check(f"round {n} scope", q["scope"] == expected_scope, q["scope"]):
            continue
        with np.load(cap / f"outlier-pass-{n}.npz") as d:
            dkeys = np.column_stack([d["key_pair"], d["key_source"]])
            dw, dg = d["w"], d["g"]
        qkeys = to_keys(q["pair"], q["row"], rows)
        oq, od = key_order(qkeys), key_order(dkeys)
        if not report.equal(f"round {n} row keys", qkeys[oq], dkeys[od]):
            continue
        tag = f"round {n} ({q['scope']}, policy {q['policy']})"
        report.close(f"{tag} weights", np.array(q["weight"])[oq], dw[od], WEIGHT_RTOL)
        report.close(f"{tag} g", np.array(q["g"])[oq], dg[od], FIT_RTOL, FIT_ATOL)
        q_union = qkeys[np.array(q["outlier"], dtype=bool)]
        d_union = np.array(rec["union"], dtype=np.uint64).reshape(-1, 2)
        report.equal(
            f"{tag} outliers ({len(d_union)})",
            q_union[key_order(q_union)],
            d_union[key_order(d_union)],
        )


def compare_fits(report, fixture, qdir, rows):
    print("refinement passes")
    cap = fixture / "capfits"
    n_cap = json.loads((cap / "fits.json").read_text())["n_fits"]
    n_q = json.loads((qdir / "checkpoints.json").read_text())["n_fits"]
    if not report.check("pass count", n_cap == n_q, f"quicken {n_q}, DIALS {n_cap}"):
        return
    for n in range(n_cap):
        q = json.loads((qdir / f"fit-{n}.json").read_text())
        ref = json.loads((cap / f"fit-{n}.json").read_text())
        tag = f"pass {n + 1}"
        with np.load(cap / f"fit-{n}.npz") as d:
            dkeys = np.column_stack([d["key_pair"], d["key_source"]])
            dw = d["weight"]
        qkeys = to_keys(q["rows"]["pair"], q["rows"]["row"], rows)
        if report.equal(f"{tag} fit-row keys, Ih-table order ({len(dkeys)})", qkeys, dkeys):
            report.close(f"{tag} weights (policy {q['policy']})", q["rows"]["weight"], dw, WEIGHT_RTOL)
        report.close(f"{tag} initial parameters", q["initial_param"], ref["initial_param"], FIT_RTOL, FIT_ATOL)
        report.check(
            f"{tag} steps", q["n_steps"] == ref["n_steps"], f"quicken {q['n_steps']}, DIALS {ref['n_steps']}"
        )
        report.check(f"{tag} stop reason", q["reason"] == ref["reason"])
        for qs, ds in zip(q["steps"], ref["steps"]):
            report.close(
                f"{tag} step {ds['step']} objective, parameters",
                [qs["objective"], *qs["parameter_vector"]],
                [ds["objective"], *ds["parameter_vector"]],
                FIT_RTOL,
                FIT_ATOL,
            )
        report.close(f"{tag} final parameters", q["final_param"], ref["final_param"], FIT_RTOL, FIT_ATOL)


def compare_outputs(report, fixture, out):
    print("scaled outputs")
    ref_expts = load.experiment_list(fixture / "run-1" / "scaled.expt", check_format=False)
    q_expts = load.experiment_list(out / "scaled.expt", check_format=False)
    ref_em = {e.identifier: e.scaling_model.configdict["error_model_parameters"] for e in ref_expts}
    q_em = {e.identifier: e.scaling_model.configdict["error_model_parameters"] for e in q_expts}
    if report.check("experiment identifiers", set(ref_em) == set(q_em)):
        ids = sorted(ref_em)
        report.close(
            "final error model (a, b)",
            [q_em[i] for i in ids],
            [ref_em[i] for i in ids],
            FIT_RTOL,
            FIT_ATOL,
        )
    ref = flex.reflection_table.from_file(fixture / "run-1" / "scaled.refl")
    q = flex.reflection_table.from_file(out / "scaled.refl")

    def keyed(table):
        keys = np.column_stack(
            [flumpy.to_numpy(table[c]).astype(np.uint64) for c in ("parity_pair", "parity_source_row")]
        )
        return keys, key_order(keys)

    rk, ro = keyed(ref)
    qk, qo = keyed(q)
    if not report.equal("row keys", qk[qo], rk[ro]):
        return
    report.equal("flags", flumpy.to_numpy(q["flags"])[qo], flumpy.to_numpy(ref["flags"])[ro])
    for name in FITTED_COLUMNS:
        report.close(
            name,
            flumpy.to_numpy(q[name])[qo],
            flumpy.to_numpy(ref[name])[ro],
            FIT_RTOL,
            FIT_ATOL,
        )
    # Every other column: the same set, and the same values (rtol 1e-12; exact
    # for integer columns and NaN patterns).
    q_cols, ref_cols = set(q.keys()), set(ref.keys())
    report.check(
        "column set",
        q_cols == ref_cols,
        "" if q_cols == ref_cols else f"quicken only {sorted(q_cols - ref_cols)}, DIALS only {sorted(ref_cols - q_cols)}",
    )
    for name in sorted((q_cols & ref_cols) - set(FITTED_COLUMNS) - {"flags"}):
        a, b = column_values(q[name])[qo], column_values(ref[name])[ro]
        if a.dtype.kind in "iub" and b.dtype.kind in "iub":
            report.equal(name, a, b)
            continue
        a, b = a.reshape(len(a), -1).astype(float), b.reshape(len(b), -1).astype(float)
        nan_ok = np.array_equal(np.isnan(a), np.isnan(b))
        finite = ~np.isnan(b)
        err = np.abs(a[finite] - b[finite])
        bad = err > 1e-12 * np.abs(b[finite])
        report.check(
            name,
            nan_ok and not bad.any(),
            f"{int(bad.sum())} beyond rtol 1e-12, max abs {err.max() if err.size else 0:.2e}"
            + ("" if nan_ok else ", NaN pattern differs"),
        )


def column_values(column):
    """A flex column as a numpy array (shoeboxes are not supported)."""
    try:
        return flumpy.to_numpy(column)
    except ValueError:
        return np.array(list(column))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path, help="quicken output dir (scaled.*, checkpoints/)")
    args = parser.parse_args()
    rows = source_rows(args.fixture)
    qdir = args.output / "checkpoints"
    report = Report()
    print(f"== {args.fixture.name}")
    compare_outliers(report, args.fixture, qdir, rows)
    compare_fits(report, args.fixture, qdir, rows)
    compare_outputs(report, args.fixture, args.output)
    if report.failures:
        print(f"{args.fixture.name}: {len(report.failures)}/{report.n} checks failed; first: {report.failures[0]}")
        sys.exit(1)
    print(f"{args.fixture.name}: all {report.n} checks passed")


if __name__ == "__main__":
    main()

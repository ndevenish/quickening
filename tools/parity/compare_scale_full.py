"""Compare a full-size `quicken scale` output with DIALS', without loading whole tables.

    compare_scale_full.py <reference-dir> <candidate-dir> [--json out.json]

Each directory holds `scaled.expt` and `scaled.refl` (DIALS: the xia2
`data_reduction/scale/` output; quicken: `quicken scale` on the same inputs).
Unlike `compare_scale_pipeline.py`, this needs no fixture columns or captures:
rows are matched by (experiment identifier, `original_index`), which both
programs write the same way, and only the compared columns are read (h5py,
column by column), so it scales to 10^8 rows.

Reported (the exit status is non-zero if a hard check fails):

- experiments: identifier sets (hard); per-crystal k and B, and the error
  model (a, b), as relative-difference quantiles;
- reflections: row-key sets (hard); `flags` (hard, with the differing bits
  counted: outlier_in_scaling, excluded_for_scaling, scaled, ...);
  `inverse_scale_factor`, `intensity.scale.value` and
  `intensity.scale.variance` as relative-difference quantiles and the count
  beyond the fixture budget (rtol 1e-5 / atol 1e-7). Fitted values beyond
  budget are reported, not failed: the budget was set on 192-crystal
  fixtures, and this comparison is what tells whether it holds at full size.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the bitshuffle/LZ4 filter)
import numpy as np

RTOL, ATOL = 1e-5, 1e-7
FITTED = ("inverse_scale_factor", "intensity.scale.value", "intensity.scale.variance")
FLAG_BITS = {
    "integrated_sum": 1 << 8,
    "integrated_prf": 1 << 9,
    "user_excluded_in_scaling": 1 << 22,
    "outlier_in_scaling": 1 << 23,
    "excluded_for_scaling": 1 << 24,
    "scaled": 1 << 26,
}
QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)


def quantiles(rel):
    if rel.size == 0:
        return {}
    return {f"q{q:g}": float(v) for q, v in zip(QUANTILES, np.quantile(rel, QUANTILES))}


def relative(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = np.abs(a - b)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(b != 0, err / np.abs(b), err)
    beyond = int((err > ATOL + RTOL * np.abs(b)).sum())
    return rel, beyond


def read_expt(path):
    data = json.loads(path.read_text())
    out = {}
    for e in data["experiment"]:
        m = data["scaling_model"][e["scaling_model"]]
        out[e["identifier"]] = (
            m["scale"]["parameters"][0],
            m["decay"]["parameters"][0],
            *m["configuration_parameters"]["error_model_parameters"],
        )
    return out


class Table:
    """The columns of one `scaled.refl`, keyed by (identifier, original_index)."""

    def __init__(self, path):
        self.file = h5py.File(path, "r")
        self.group = self.file["dials/processing/group_0"]
        ids = self.group.attrs["experiment_ids"]
        names = [s.decode() if isinstance(s, bytes) else str(s) for s in self.group.attrs["identifiers"]]
        self.identifier_of = dict(zip((int(i) for i in ids), names))
        self.n = self.group["id"].shape[0]

    def column(self, name):
        return self.group[name][()]

    def keys(self, index_of_identifier):
        ids = self.column("id").astype(np.int64)
        lookup = np.full(max(self.identifier_of) + 2, -1, dtype=np.int64)
        for i, name in self.identifier_of.items():
            lookup[i] = index_of_identifier.get(name, -1)
        exp = np.where(ids >= 0, lookup[np.clip(ids, 0, None)], -1)
        original = self.column("original_index").astype(np.int64)
        if (exp < 0).any():
            raise SystemExit(f"rows with an unknown experiment id: {int((exp < 0).sum())}")
        return (exp << 40) | original


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json", type=Path, help="write the report here as well")
    args = parser.parse_args()
    report = {"hard_failures": []}

    def fail(name, detail):
        report["hard_failures"].append(name)
        print(f"  FAIL {name}: {detail}")

    print("experiments")
    ref_e, cand_e = read_expt(args.reference / "scaled.expt"), read_expt(args.candidate / "scaled.expt")
    report["experiments"] = {"reference": len(ref_e), "candidate": len(cand_e)}
    if set(ref_e) != set(cand_e):
        fail("identifiers", f"{len(set(ref_e) - set(cand_e))} only in DIALS, {len(set(cand_e) - set(ref_e))} only in quicken")
    common = sorted(set(ref_e) & set(cand_e))
    r = np.array([ref_e[i] for i in common], dtype=float).reshape(-1, 4)
    c = np.array([cand_e[i] for i in common], dtype=float).reshape(-1, 4)
    for j, name in enumerate(("k", "B", "error_model_a", "error_model_b")):
        rel, beyond = relative(c[:, j], r[:, j])
        report[name] = {"beyond_budget": beyond, **quantiles(rel)}
        print(f"  {name}: {beyond} of {len(common)} beyond budget; rel quantiles {quantiles(rel)}")

    print("reflections")
    ref, cand = Table(args.reference / "scaled.refl"), Table(args.candidate / "scaled.refl")
    index_of = {name: i for i, name in enumerate(sorted(set(ref.identifier_of.values()) | set(cand.identifier_of.values())))}
    rk, ck = ref.keys(index_of), cand.keys(index_of)
    ro, co = np.argsort(rk, kind="stable"), np.argsort(ck, kind="stable")
    rk, ck = rk[ro], ck[co]
    report["rows"] = {"reference": ref.n, "candidate": cand.n}
    print(f"  rows: DIALS {ref.n}, quicken {cand.n}")
    if (np.diff(rk) == 0).any() or (np.diff(ck) == 0).any():
        fail("row keys", "duplicate (identifier, original_index) keys")
    if not np.array_equal(rk, ck):
        only_ref = np.setdiff1d(rk, ck).size
        only_cand = np.setdiff1d(ck, rk).size
        fail("row keys", f"{only_ref} only in DIALS, {only_cand} only in quicken")
        # Compare the rows both have.
        both = np.intersect1d(rk, ck)
        ro = ro[np.searchsorted(rk, both)]
        co = co[np.searchsorted(ck, both)]
    del rk, ck

    rf, cf = ref.column("flags")[ro], cand.column("flags")[co]
    diff = rf != cf
    bits = {name: int(((rf ^ cf) & bit != 0).sum()) for name, bit in FLAG_BITS.items()}
    counts = {
        name: {"dials": int((rf & bit != 0).sum()), "quicken": int((cf & bit != 0).sum())}
        for name, bit in FLAG_BITS.items()
    }
    report["flags"] = {"rows_differing": int(diff.sum()), "differing_bits": bits, "set_counts": counts}
    print(f"  flags: {int(diff.sum())} rows differ; by bit {bits}")
    print(f"  flag counts (DIALS, quicken): { {k: (v['dials'], v['quicken']) for k, v in counts.items()} }")
    if diff.any():
        fail("flags", f"{int(diff.sum())} rows")
    del rf, cf, diff

    for name in FITTED:
        rel, beyond = relative(cand.column(name)[co], ref.column(name)[ro])
        report[name] = {"beyond_budget": beyond, **quantiles(rel)}
        print(f"  {name}: {beyond} beyond budget; rel quantiles {quantiles(rel)}")

    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    if report["hard_failures"]:
        print(f"hard failures: {report['hard_failures']}")
        sys.exit(1)
    print("no hard failures")


if __name__ == "__main__":
    main()

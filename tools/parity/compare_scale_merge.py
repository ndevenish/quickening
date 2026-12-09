"""Compare a `dials.merge` of quicken's scaled outputs with the DIALS reference.

    compare_scale_merge.py <reference-dir> <candidate-dir>

Each directory holds `merged.mtz` and the statistics JSON (`merge.json`, or
`merged.json` or `dials.merge.json`, the first found; a reference without one is
compared on the MTZ alone) from `dials.merge` run as in
the parity doc's replay commands (`combine_partials=False`,
`partiality_threshold=0.25`, `r_free_flags.generate=False`). The reference is
normally the fixture's `run-1/`. `quicken merge`'s own outputs (`merged.mtz`,
`merged.json`) compare the same way against a DIALS merge capture (merge plan,
packet 7; `merge_parity.sh`).

- MTZ: column labels, space group and cell exact; rows matched by HKL (exact
  set); per column, the NaN pattern exact and values at rtol 1e-5 / atol 1e-5.
- merge.json: `merging_stats` and `merging_stats_anom`, per shell and overall.
  Integers, booleans and missing values exact; floats at atol 1e-4 in their
  reported units.

Every check is printed with its worst discrepancy; the exit status is non-zero
if any fails.

`--informational NAME,...` reports the named MTZ columns or statistics (for
example `F,SIGF,completeness`) without failing on them. Use it only for items
known to be sensitive to the crystal model's last bits. quicken passes the
input crystal vectors through, while DIALS re-derives them. A change of a few
ULPs moves reflections across resolution-shell boundaries, which changes the
French-Wilson F/SIGF/DANO columns and shell completeness. DIALS versions
differ from each other in the same way (see the parity doc's packet 6
section).
"""

import argparse
import json
import sys
from pathlib import Path

import gemmi
import numpy as np

MTZ_RTOL, MTZ_ATOL = 1e-5, 1e-5
STATS_ATOL = 1e-4


class Report:
    def __init__(self, informational=()):
        self.failures = []
        self.noted = []
        self.n = 0
        self.informational = set(informational)

    def check(self, name, ok, detail=""):
        self.n += 1
        # "merging_stats.completeness" and "merging_stats_anom.completeness"
        # match "completeness"; MTZ checks are named by column label.
        info = name in self.informational or name.split(".")[-1] in self.informational
        status = "ok  " if ok else ("info" if info else "FAIL")
        print(f"  {status} {name}{': ' + detail if detail else ''}")
        if not ok:
            (self.noted if info else self.failures).append(name)


def mtz_rows(path):
    mtz = gemmi.read_mtz_file(str(path))
    data = np.array(mtz.array, copy=True)
    labels = mtz.column_labels()
    hkl = data[:, :3].astype(np.int64)
    order = np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0]))
    return mtz, labels, hkl[order], data[order]


def compare_mtz(report, ref_dir, cand_dir):
    print("merged.mtz")
    ref, ref_labels, ref_hkl, ref_data = mtz_rows(ref_dir / "merged.mtz")
    cand, cand_labels, cand_hkl, cand_data = mtz_rows(cand_dir / "merged.mtz")
    report.check("column labels", ref_labels == cand_labels, " ".join(cand_labels))
    report.check("space group", ref.spacegroup.xhm() == cand.spacegroup.xhm(), cand.spacegroup.xhm())
    ref_cell = np.array(ref.cell.parameters)
    cand_cell = np.array(cand.cell.parameters)
    report.check(
        "cell",
        np.array_equal(ref_cell, cand_cell),
        f"max abs {np.max(np.abs(ref_cell - cand_cell)):.2e}",
    )
    if ref_hkl.shape != cand_hkl.shape or not np.array_equal(ref_hkl, cand_hkl):
        report.check("HKL set", False, f"{len(cand_hkl)} rows vs {len(ref_hkl)}")
        return
    report.check("HKL set", True, f"{len(ref_hkl)} rows")
    if ref_labels != cand_labels:
        return
    for j, label in enumerate(ref_labels[3:], start=3):
        a, b = cand_data[:, j], ref_data[:, j]
        nan_diff = int((np.isnan(a) != np.isnan(b)).sum())
        both = ~np.isnan(a) & ~np.isnan(b)
        err = np.abs(a[both] - b[both])
        bad = int((err > MTZ_ATOL + MTZ_RTOL * np.abs(b[both])).sum())
        worst = float(err.max()) if err.size else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = float(np.nanmax(err / np.abs(b[both]))) if err.size else 0.0
        report.check(
            f"{label}",
            nan_diff == 0 and bad == 0,
            f"max abs {worst:.2e}, max rel {rel:.2e}, {bad} beyond tolerance, "
            f"{nan_diff} NaN-pattern differences",
        )


def stats_file(directory):
    for name in ("merge.json", "merged.json", "dials.merge.json"):
        if (directory / name).exists():
            return directory / name
    return None


def stats_block(path, key):
    data = json.loads(path.read_text())
    (wavelength,) = data.keys()
    return data[wavelength].get(key)


def compare_value(a, b):
    """(ok, abs difference or None) for one statistic; nested lists and dicts
    are compared element by element, giving their worst difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False, None
        results = [compare_value(a[k], b[k]) for k in b]
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, None
        results = [compare_value(x, y) for x, y in zip(a, b)]
    else:
        results = None
    if results is not None:
        diffs = [d for _, d in results if d is not None]
        return all(ok for ok, _ in results), max(diffs) if diffs else None
    if isinstance(b, bool) or b is None or isinstance(a, bool) or a is None:
        return a == b, None
    if isinstance(b, int) and isinstance(a, int):
        return a == b, abs(a - b)
    diff = abs(float(a) - float(b))
    return diff <= STATS_ATOL, diff


def compare_stats(report, ref_dir, cand_dir):
    print("merge.json")
    ref_file, cand_file = stats_file(ref_dir), stats_file(cand_dir)
    if ref_file is None:
        # dials.merge fails after the MTZ where xtriage does (ccp-small).
        print("  (the reference has no statistics JSON: MTZ only)")
        return
    report.check("statistics JSON present", cand_file is not None)
    if cand_file is None:
        return
    for key in ("merging_stats", "merging_stats_anom"):
        ref = stats_block(ref_file, key)
        cand = stats_block(cand_file, key)
        if ref is None or cand is None:
            report.check(f"{key} present", ref is None and cand is None)
            continue
        if not report_keys(report, key, ref, cand):
            continue
        for name in sorted(ref):
            if name == "overall":
                pairs = [(cand["overall"][s], ref["overall"][s], f"overall.{s}") for s in sorted(ref["overall"])]
            elif isinstance(ref[name], list):
                if len(ref[name]) != len(cand[name]):
                    report.check(f"{key}.{name} shells", False, f"{len(cand[name])} vs {len(ref[name])}")
                    continue
                pairs = [(c, r, f"{name}[{i}]") for i, (c, r) in enumerate(zip(cand[name], ref[name]))]
            else:
                pairs = [(cand[name], ref[name], name)]
            if name == "overall":
                for c, r, label in pairs:
                    ok, diff = compare_value(c, r)
                    report.check(
                        f"{key}.{label}",
                        ok,
                        "" if ok else (f"max abs {diff:.2e}" if diff is not None else "differs"),
                    )
                continue
            bad = [(label, c, r) for c, r, label in pairs if not compare_value(c, r)[0]]
            diffs = [d for c, r, _ in pairs if (d := compare_value(c, r)[1]) is not None]
            detail = f"max abs {max(diffs):.2e}" if diffs else "exact"
            if bad:
                detail += "; " + ", ".join(f"{label}: {c!r} vs {r!r}" for label, c, r in bad[:3])
            report.check(f"{key}.{name}", not bad, detail)


def report_keys(report, key, ref, cand):
    same = set(ref) == set(cand)
    report.check(f"{key} statistics", same, "" if same else f"{sorted(set(ref) ^ set(cand))}")
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--informational",
        default="",
        help="comma-separated MTZ columns or statistics to report without failing",
    )
    args = parser.parse_args()
    report = Report([n for n in args.informational.split(",") if n])
    compare_mtz(report, args.reference, args.candidate)
    compare_stats(report, args.reference, args.candidate)
    if report.failures:
        print(f"{len(report.failures)}/{report.n} checks failed; first: {report.failures[0]}")
        sys.exit(1)
    noted = f" ({len(report.noted)} informational differences)" if report.noted else ""
    print(f"all {report.n} checks passed{noted}")


if __name__ == "__main__":
    main()

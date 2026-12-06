"""Compare `quicken merge`'s reports, Wilson B and R-free flags with a DIALS merge
capture (merge plan, packet 7).

  compare_merge_outputs.py <capture> <checkpoints> <out> [--cut <out>] [-v]

`<capture>` is one entry point of a `merge_pal.py capture`; its DIALS outputs are
the entry point's own (`merged.json`, `merged.mtz`, `dials.merge.log`) or, for
xia2's merges, those in `work/` (`dials.merge.json`, `merged.mtz`,
`dials.merge.log`), and its `checkpoints.json` (`wilson_b`, and for xia2
`table_1_stats`). `<checkpoints>` is `quicken merge ... output.checkpoints=DIR` and
`<out>` a directory with the same run's `merged.json`, `merged.mtz` and log
(`merge.log`). `--cut <out>`: the outputs of a run at DIALS' suggested limit
(`merging.cut_d_min`), for table 1's suggested-limit columns.

Checks:

- **Wilson B** (`checkpoints.json`'s `wilson_b`): DIALS' value within rtol 1e-6
  with a floor of 1e-5 Å² (ccp-replicated's B is 0.08 Å²),
  or none where DIALS has none (a centric group, or no data in mmtbx's range).
- **Per-shell table** of the log (`Merging statistics by resolution bin`): the
  same columns and rows as DIALS' log, every word identical except the split's
  (r_splt, cc1/2 and cc_ano, which are reported).
- **Table 1** (`table_1_stats`): the same header and rows in the same order,
  every row's text identical except the split's (Rsplit, CC half and the anomalous
  correlations, with and without σ-weighting), which are reported. Where DIALS
  suggested a limit the comparison is with the `--cut` run, whose limit is
  DIALS'; the suggested limit of the full run depends on the split, so its
  table is only checked for xia2's two regular expressions.
- **xia2's parse**: `High resolution limit\\s+(\\d+(?:\\.\\d+)?)` on the second line
  of `merged.json`'s table 1 gives the suggested limit (`Suggested` in the
  header) and the first number of the log's `High resolution limit` line too;
  its fourth number, the full limit.
- **`scaling_tables`** of `merged.json` (keyed by the same wavelength): the same rows, headers and summary
  keys; every cell identical except the split's (R_split, CC½, CC_ano and the
  σ-weighted CCs; the summary's CC-half), which are reported.
- **R-free flags** (`rfree_*.npy`): flag values 0 to `flag_max`, with
  `flag_max` DIALS' largest FreeR_flag where DIALS wrote an MTZ;
  quicken's classes the partition cctbx's lattice symmetry makes (computed
  here with cctbx: Niggli cell, `lattice_symmetry.group`, map to its ASU with
  Friedel mates together); one flag per class; and the test-set size overall
  and in 20 equal-count resolution shells within 4 sd of its expectation
  (each class is in the test set with probability 1/(flag_max + 1)). DIALS'
  own flags are checked the same way, as a control.

The MTZ and `merging_stats` are compare_scale_merge.py's.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import gemmi
import numpy as np

XIA2_LIMIT = re.compile(r"High resolution limit\s+(\d+(?:\.\d+)?)")
# The words of the per-shell table and the rows of table 1 that the split moves.
SPLIT_COLUMNS = {"r_splt", "cc1/2", "cc_ano"}
SPLIT_ROWS = {
    "Rsplit(I)",
    "Rsplit(I) (σ-weighted)",
    "CC half",
    "CC half (σ-weighted)",
    "Anomalous correlation",
    "Anomalous correlation (σ-weighted)",
}
SPLIT_HEADERS = {
    "R<sub>split</sub>",
    "CC<sub>½</sub>",
    "CC<sub>ano</sub>",
    "CC<sub>½</sub>(σ-w)",
    "CC<sub>ano</sub>(σ-w)",
}
WILSON_RTOL, WILSON_ATOL = 1e-6, 1e-5  # Å²; table 1 shows 0.001
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PREFIX = re.compile(r"^\s*(INFO|WARN|ERROR|DEBUG)\s?")


class Report:
    def __init__(self, verbose):
        self.verbose = verbose
        self.n = 0
        self.failures = []
        self.notes = 0

    def ok(self, what, detail=""):
        self.n += 1
        if self.verbose:
            print(f"  ok    {what}{': ' + detail if detail else ''}")

    def fail(self, what, detail=""):
        self.n += 1
        self.failures.append(what)
        print(f"  FAIL  {what}{': ' + detail if detail else ''}")

    def note(self, what, detail=""):
        self.notes += 1
        if self.verbose:
            print(f"  note  {what}{': ' + detail if detail else ''}")

    def check(self, what, good, detail=""):
        (self.ok if good else self.fail)(what, detail)


def dials_outputs(capture):
    """(json, mtz, log) of DIALS' run of this entry point; None where missing."""
    base = capture / "work" if (capture / "work").is_dir() else capture
    names = ("merged.json", "dials.merge.json"), ("merged.mtz",), ("dials.merge.log",)
    found = []
    for options in names:
        path = next((base / n for n in options if (base / n).exists()), None)
        found.append(path)
    return found


def stats_block(path):
    data = json.loads(path.read_text())
    (wavelength,) = data.keys()
    return data[wavelength]


def log_lines(path):
    """The log's messages, without colour or the level prefix."""
    out = []
    for line in path.read_text().splitlines():
        line = ANSI.sub("", line)
        out.append(PREFIX.sub("", line, count=1))
    return out


def per_shell_table(lines):
    """The header words and rows of words of the last per-shell table."""
    starts = [i for i, l in enumerate(lines) if "Merging statistics by resolution bin" in l]
    if not starts:
        return None
    i = starts[-1] + 2
    header = lines[i].split()
    rows = []
    for line in lines[i + 1 :]:
        if not line.strip():
            break
        rows.append(line.split())
    return header, rows


def compare_wilson(report, capture, checkpoints):
    theirs = json.loads((capture / "checkpoints.json").read_text()).get("wilson_b")
    mine = json.loads((checkpoints / "checkpoints.json").read_text()).get("wilson_b")
    if theirs is None or mine is None:
        report.check("Wilson B", theirs is None and mine is None, f"{mine} vs DIALS {theirs}")
        return
    diff = abs(mine - theirs)
    report.check(
        "Wilson B",
        diff <= WILSON_RTOL * abs(theirs) + WILSON_ATOL,
        f"{mine!r} vs DIALS {theirs!r}, abs {diff:.1e}, rel {diff / abs(theirs):.1e}",
    )


def compare_per_shell(report, dials_log, out):
    theirs = per_shell_table(log_lines(dials_log))
    mine = per_shell_table(log_lines(out / "merge.log"))
    if theirs is None or mine is None:
        report.check("per-shell table in the log", theirs is None and mine is None)
        return
    (h1, r1), (h2, r2) = mine, theirs
    if h1 != h2 or len(r1) != len(r2):
        report.fail("per-shell table layout", f"{h1} ({len(r1)} rows) vs DIALS {h2} ({len(r2)} rows)")
        return
    bad, split = [], 0
    for i, (a, b) in enumerate(zip(r1, r2)):
        if len(a) != len(b):
            bad.append(f"row {i}: {len(a)} words vs {len(b)}")
            continue
        for name, x, y in zip(h1, a, b):
            if x == y:
                continue
            if name in SPLIT_COLUMNS:
                split += 1
            else:
                bad.append(f"row {i} {name}: {x} vs {y}")
    report.check(
        "per-shell table in the log",
        not bad,
        "; ".join(bad[:4]) if bad else f"{len(r1)} rows; {split} words differ with the split",
    )
    if split:
        report.note("per-shell table: split-dependent words", str(split))


def table_rows(text):
    lines = text.rstrip("\n").split("\n")
    return lines[0], [(l[:44].rstrip(), l[44:]) for l in lines[1:]]


def compare_table_1(report, theirs, mine, what):
    h1, r1 = table_rows(mine)
    h2, r2 = table_rows(theirs)
    report.check(f"{what}: header", h1 == h2, repr(h1) if h1 != h2 else "")
    k1, k2 = [k for k, _ in r1], [k for k, _ in r2]
    if k1 != k2:
        report.fail(f"{what}: rows", f"{k1} vs DIALS {k2}")
        return
    bad, split = [], []
    for (key, a), (_, b) in zip(r1, r2):
        if a == b:
            continue
        (split if key in SPLIT_ROWS else bad).append(f"{key}: {a.strip()!r} vs {b.strip()!r}")
    report.check(f"{what}: rows", not bad, "; ".join(bad[:4]) if bad else f"{len(r1)} rows")
    for s in split:
        report.note(f"{what}: split-dependent row", s)


def xia2_parse(report, table, log, what):
    second = table.split("\n")[1]
    match = XIA2_LIMIT.search(second)
    if not match:
        report.fail(f"{what}: xia2's regular expression on table 1", repr(second))
        return
    suggested = "Suggested" in table.split("\n")[0]
    numbers = second.split()[3:]
    lines = [l for l in log if XIA2_LIMIT.search(l)]
    if not lines:
        report.fail(f"{what}: xia2's regular expression on the log")
        return
    log_match = XIA2_LIMIT.search(lines[-1])
    log_numbers = lines[-1].split()[3:]
    report.check(
        f"{what}: xia2's parse of the log",
        log_match.group(1) == match.group(1) and log_numbers == numbers,
        f"limit {log_match.group(1)}, words {log_numbers}",
    )
    if suggested:
        report.check(
            f"{what}: suggested and full limits",
            len(numbers) == 4,
            f"suggested {numbers[0]}, full {numbers[-1]}" if len(numbers) == 4 else repr(second),
        )


def compare_scaling_tables(report, theirs, mine):
    what = "scaling_tables"
    t, m = theirs["scaling_tables"], mine["scaling_tables"]
    report.check(f"{what}: keys", set(t) == set(m), str(sorted(set(t) ^ set(m))))
    bad, split = [], 0
    labels = lambda rows: [r[0] for r in rows]  # noqa: E731
    if labels(t["overall"]) != labels(m["overall"]):
        bad.append(f"overall rows {labels(m['overall'])} vs {labels(t['overall'])}")
    else:
        for a, b in zip(m["overall"], t["overall"]):
            if a == b:
                continue
            if any(s in a[0] for s in ("split", "½")):
                split += 1
            else:
                bad.append(f"{a[0]}: {a[1:]} vs {b[1:]}")
    hm, ht = m["resolution_binned"][0], t["resolution_binned"][0]
    if hm != ht or len(m["resolution_binned"]) != len(t["resolution_binned"]):
        bad.append(f"resolution_binned headers {hm} vs {ht}")
    else:
        # What each cell holds: DIALS inserts the R_split header at a fixed offset from
        # the end, so in a centric group (no CC_ano column) it lands before R_anom
        # while the values stay in order.
        rs = "R<sub>split</sub>"
        fixed = [h for h in hm if h != rs][:11]  # resolution to R_anom
        held = fixed + [h for h in hm if h == rs] + [h for h in hm if h not in fixed and h != rs]
        for i, (a, b) in enumerate(zip(m["resolution_binned"][1:], t["resolution_binned"][1:])):
            for name, x, y in zip(held, a, b):
                if x == y:
                    continue
                if name in SPLIT_HEADERS:
                    split += 1
                else:
                    bad.append(f"bin {i} {name}: {x!r} vs {y!r}")
    sm, st = m["overall_summary_data"], t["overall_summary_data"]
    if list(sm) != list(st):
        bad.append(f"summary keys {list(sm)} vs {list(st)}")
    else:
        for k in st:
            if sm[k] != st[k]:
                if k == "CC-half":
                    split += 1
                else:
                    bad.append(f"summary {k}: {sm[k]!r} vs {st[k]!r}")
    report.check(f"{what}: cells", not bad, "; ".join(bad[:4]) if bad else "")
    if split:
        report.note(f"{what}: split-dependent cells", str(split))


def cctbx_classes(hkl, mtz_path):
    """cctbx's lattice-symmetry class of each index, as `generate_r_free_flags`
    (format ccp4, lattice symmetry, max_delta 5) forms them."""
    from cctbx import crystal, miller, sgtbx
    from cctbx.array_family import flex
    from cctbx.sgtbx import lattice_symmetry

    mtz = gemmi.read_mtz_file(str(mtz_path))
    symmetry = crystal.symmetry(
        unit_cell=tuple(mtz.cell.parameters),
        space_group_info=sgtbx.space_group_info(f"Hall: {mtz.spacegroup.hall}"),
    )
    indices = flex.miller_index([tuple(int(x) for x in h) for h in hkl])
    ms = miller.set(symmetry, indices, anomalous_flag=False)
    cb = ms.change_of_basis_op_to_niggli_cell()
    niggli = ms.change_basis(cb)
    group = lattice_symmetry.group(niggli.unit_cell(), max_delta=5.0)
    lattice = crystal.symmetry(
        unit_cell=niggli.unit_cell(), space_group=group, assert_is_compatible_unit_cell=False
    )
    mapped = niggli.customized_copy(crystal_symmetry=lattice).map_to_asu()
    return np.array(mapped.indices(), dtype=np.int64), group.order_p()


def same_partition(a, b):
    """Whether keys `a` and `b` (rows) partition the rows identically."""
    _, ia = np.unique(a, axis=0, return_inverse=True)
    _, ib = np.unique(b, axis=0, return_inverse=True)
    pairs = np.unique(np.stack([ia.ravel(), ib.ravel()], axis=1), axis=0)
    return len(pairs) == ia.max() + 1 == ib.max() + 1, ia.max() + 1, ib.max() + 1


def shell_counts(report, what, d, flags, classes, flag_max, n_shells=20):
    """The test set against its expectation, overall and per shell."""
    p = 1.0 / (flag_max + 1)
    _, cls, size = np.unique(classes, axis=0, return_inverse=True, return_counts=True)
    cls = cls.ravel()
    order = np.argsort(-d, kind="stable")
    worst = 0.0
    shells = np.array_split(order, n_shells)
    for name, rows in [("overall", order)] + [(f"shell {i}", s) for i, s in enumerate(shells)]:
        free = int((flags[rows] == 0).sum())
        # Each class is free as a whole: the variance of a sum of whole classes.
        c, n_in = np.unique(cls[rows], return_counts=True)
        mean = p * len(rows)
        sd = np.sqrt(p * (1 - p) * float((n_in.astype(float) ** 2).sum()))
        z = (free - mean) / sd if sd > 0 else 0.0
        worst = max(worst, abs(z))
        if abs(z) > 4:
            report.fail(f"{what}: test set, {name}", f"{free} vs {mean:.1f} ± {sd:.1f} (z {z:+.1f})")
        if name == "overall":
            overall = f"{free} free of {len(rows)} (expected {mean:.1f} ± {sd:.1f})"
    report.ok(f"{what}: test set within 4 sd", f"{overall}; worst |z| {worst:.2f} over {n_shells} shells")


def compare_rfree(report, checkpoints, dials_mtz):
    path = checkpoints / "rfree_flag.npy"
    if not path.exists():
        report.note("R-free flags", "none written")
        return
    hkl = np.load(checkpoints / "rfree_hkl.npy").astype(np.int64)
    flags = np.load(path)
    classes = np.load(checkpoints / "rfree_class.npy").astype(np.int64)
    info = json.loads((checkpoints / "checkpoints.json").read_text())["r_free_flags"]
    flag_max = info["flag_max"]
    report.check(
        "R-free: flags in 0..flag_max",
        flags.min() >= 0 and flags.max() <= flag_max,
        f"{flags.min()}..{flags.max()}, flag_max {flag_max}",
    )
    # One flag per class.
    _, inverse = np.unique(classes, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    lo = np.full(inverse.max() + 1, np.iinfo(np.int64).max)
    hi = np.full(inverse.max() + 1, np.iinfo(np.int64).min)
    np.minimum.at(lo, inverse, flags)
    np.maximum.at(hi, inverse, flags)
    report.check("R-free: one flag per class", np.array_equal(lo, hi))

    if dials_mtz is None:
        return
    mtz = gemmi.read_mtz_file(str(dials_mtz))
    if "FreeR_flag" not in mtz.column_labels():
        report.note("R-free", "DIALS wrote no FreeR_flag")
        return
    data = np.array(mtz.array)
    labels = mtz.column_labels()
    dials_hkl = data[:, :3].astype(np.int64)
    dials_flags = data[:, labels.index("FreeR_flag")].astype(np.int64)
    report.check(
        "R-free: flag_max is DIALS' largest flag",
        int(dials_flags.max()) == flag_max,
        f"{flag_max} vs {int(dials_flags.max())}",
    )
    # cctbx's classes on DIALS' reflections (the same set as quicken's).
    key = lambda h: h[:, 0] * 10**12 + h[:, 1] * 10**6 + h[:, 2]  # noqa: E731
    mine_order, theirs_order = np.argsort(key(hkl)), np.argsort(key(dials_hkl))
    if not np.array_equal(hkl[mine_order], dials_hkl[theirs_order]):
        report.fail("R-free: reflections", f"{len(hkl)} vs DIALS {len(dials_hkl)}")
        return
    reference, order_p = cctbx_classes(hkl, dials_mtz)
    same, n_mine, n_cctbx = same_partition(classes, reference)
    report.check(
        "R-free: classes are cctbx's lattice-symmetry classes",
        same,
        f"{n_mine} classes vs cctbx {n_cctbx}, lattice group order {order_p}",
    )
    report.check(
        "R-free: lattice symmetry order",
        info.get("lattice_symmetry_order") in (None, order_p),
        f"cctbx {order_p}",
    )
    # DIALS' flags are constant on cctbx's classes (the control for the above).
    theirs = np.empty_like(dials_flags)
    theirs[mine_order] = dials_flags[theirs_order]
    _, inv = np.unique(reference, axis=0, return_inverse=True)
    inv = inv.ravel()
    lo = np.full(inv.max() + 1, np.iinfo(np.int64).max)
    hi = np.full(inv.max() + 1, np.iinfo(np.int64).min)
    np.minimum.at(lo, inv, theirs)
    np.maximum.at(hi, inv, theirs)
    report.check("R-free: DIALS' flags one per cctbx class", np.array_equal(lo, hi))
    from cctbx import uctbx

    cell = uctbx.unit_cell(tuple(mtz.cell.parameters))
    from cctbx.array_family import flex

    d = np.array(cell.d(flex.miller_index([tuple(int(x) for x in h) for h in hkl])))
    shell_counts(report, "R-free (quicken)", d, flags, classes, flag_max)
    shell_counts(report, "R-free (DIALS, control)", d, theirs, reference, flag_max)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cut", type=Path)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    report = Report(args.verbose)
    dials_json, dials_mtz, dials_log = dials_outputs(args.capture)

    compare_wilson(report, args.capture, args.checkpoints)
    if dials_log is not None:
        compare_per_shell(report, dials_log, args.out)

    mine = stats_block(args.out / "merged.json")
    capture_json = json.loads((args.capture / "checkpoints.json").read_text())
    theirs_table = capture_json.get("table_1_stats")
    theirs = None
    if dials_json is not None:
        theirs = stats_block(dials_json)
        theirs_table = theirs_table or theirs.get("table_1_stats")
    log = log_lines(args.out / "merge.log")
    if "table_1_stats" in mine:
        xia2_parse(report, mine["table_1_stats"], log, "full run")
    if theirs_table is not None:
        suggested = "Suggested" in theirs_table.split("\n")[0]
        if suggested and args.cut is None:
            report.fail("table 1", "DIALS suggested a limit: --cut is needed")
        else:
            run = args.cut if suggested else args.out
            table = stats_block(run / "merged.json").get("table_1_stats")
            if suggested:
                xia2_parse(report, table, log_lines(run / "merge.log"), "run at DIALS' limit")
            if not suggested and "Suggested" in table.split("\n")[0]:
                report.note("table 1", "quicken suggested a limit where DIALS did not")
            else:
                compare_table_1(report, theirs_table, table, "table 1")
    if theirs is not None:
        (k1,) = json.loads((args.out / "merged.json").read_text())
        (k2,) = json.loads(dials_json.read_text())
        report.check("merged.json: wavelength key", k1 == k2, f"{k1} vs DIALS {k2}")
        compare_scaling_tables(report, theirs, mine)
    compare_rfree(report, args.checkpoints, dials_mtz)

    if report.failures:
        print(f"{len(report.failures)}/{report.n} checks failed; first: {report.failures[0]}")
        sys.exit(1)
    noted = f" ({report.notes} notes)" if report.notes else ""
    print(f"all {report.n} checks passed{noted}")


if __name__ == "__main__":
    main()

"""Compare a `quicken merge` checkpoint directory with a DIALS merge capture
(merge plan, packets 2 and 6).

  compare_merge.py <capture> <quicken-checkpoints>

`<capture>` is one entry point of a `merge_pal.py capture` (a directory holding
`checkpoints.npz`, e.g. `<fixture>/merge-1/command`); `<quicken-checkpoints>` is
`quicken merge ... output.checkpoints=DIR`, run on the same input with the same settings.

Checks, against the merge plan's parity bar:

- **Filtered rows**: the set of rows that passed the filter is identical. Rows are keyed
  by the fixtures' `parity_pair`/`parity_source_row` columns: quicken reports the row of
  its input file, which is looked up in that file's key columns (a scaled `.refl`), or is
  the DIALS filtered row itself (a `group_*` table, which xia2 wrote in filtered order).
  Row by row: the Miller index identical, the scaled intensity and σ within rtol 1e-14,
  the partiality identical, and d within rtol 1e-13 (see below).
- **Merged arrays**, normal and anomalous: identical HKL sets, multiplicities identical,
  intensity and σ within rtol 1e-12 (intensity with an absolute floor of 1e-12 σ).
- **Counts** in `checkpoints.json` against the capture's.
- **Amplitudes** (packet 6, French–Wilson): F/SIGF, F(+)/F(-) and their σ, DANO/SIGDANO:
  identical HKL sets, values within rtol 1e-10 (with an absolute floor of 1e-12 σ), the
  method (French–Wilson or the flat prior) and the rejected count identical. The number
  of values identical to the bit is reported.

d is compared loosely (rtol 1e-13): the median cell depends on whether dxtbx's build fuses
the multiply-adds in the cell lengths, which quicken follows by platform (parity record,
packets 2 and 6), so a capture made on another platform differs in the last bit.

Runs under the DIALS python (numpy, h5py, hdf5plugin). Exits non-zero on any failure.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RTOL_ROW = 1e-14
RTOL_D = 1e-13
RTOL_MERGED = 1e-12
RTOL_AMPLITUDES = 1e-10


class Report:
    def __init__(self):
        self.checks = 0
        self.failures = []

    def check(self, ok, what, detail=""):
        self.checks += 1
        if ok:
            print(f"  ok    {what}{': ' + detail if detail else ''}")
        else:
            print(f"  FAIL  {what}{': ' + detail if detail else ''}")
            self.failures.append(what)

    def close(self, a, b, rtol, what, floor=None):
        """|a - b| <= rtol |b| (+ floor); reports the largest relative difference."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != b.shape:
            return self.check(False, what, f"shapes {a.shape} and {b.shape}")
        if a.size == 0:
            return self.check(True, what, "empty")
        allowed = rtol * np.abs(b) + (0 if floor is None else floor)
        diff = np.abs(a - b)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(b != 0, diff / np.abs(b), diff)
        worst = int(np.argmax(diff - allowed))
        in_sigma = "" if floor is None else f", max |diff|/sigma {(diff * rtol / floor).max():.2e}"
        self.check(
            bool(np.all(diff <= allowed)),
            what,
            f"max rel {rel.max():.2e} (rtol {rtol:g}){in_sigma}; "
            f"worst at {worst}: {float(a[worst])!r} vs {float(b[worst])!r}",
        )


def load_quicken(directory):
    data = {p.stem: np.load(p) for p in sorted(directory.glob("*.npy"))}
    return data, json.loads((directory / "checkpoints.json").read_text())


def parity_keys(path):
    """(parity_pair, parity_source_row) per row of a fixture's scaled .refl, or None."""
    import h5py
    import hdf5plugin  # noqa: F401  (registers the bitshuffle filter)

    with h5py.File(path, "r") as f:
        group = f["dials/processing/group_0"]
        if "parity_pair" not in group:
            return None
        return np.stack([group["parity_pair"][()], group["parity_source_row"][()]], axis=1)


def hkl_order(hkl):
    return np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0]))


def compare_rows(report, dials, quicken, summary):
    n = len(quicken["rows_row"])
    if "filtered_parity_pair" not in dials:
        # A capture without the filter (xia2's second merge): the unmerged array only.
        report.check(
            n == len(dials["unmerged__hkl"]), "observation count",
            f"{n} vs {len(dials['unmerged__hkl'])}",
        )
        return
    want = np.stack([dials["filtered_parity_pair"], dials["filtered_parity_source_row"]], axis=1)
    got = np.zeros((n, 2), dtype=np.uint64)
    for source, path in enumerate(summary["inputs"]):
        sel = quicken["rows_source"] == source
        rows = quicken["rows_row"][sel]
        keys = parity_keys(path)
        # A group table has no key columns: its rows are DIALS' filtered rows, in order.
        got[sel] = want[rows] if keys is None else keys[rows]
    as_set = lambda keys: set(map(tuple, keys.tolist()))  # noqa: E731
    want_set, got_set = as_set(want), as_set(got)
    report.check(len(got_set) == n, "quicken rows are distinct", f"{n} rows")
    missing, extra = want_set - got_set, got_set - want_set
    report.check(
        not missing and not extra, "filtered row keys identical",
        f"{len(want_set)} DIALS, {len(got_set)} quicken, {len(missing)} missing, {len(extra)} extra"
        + (f"; e.g. missing {sorted(missing)[:3]} extra {sorted(extra)[:3]}" if missing or extra else ""),
    )
    if missing or extra:
        return
    # Align both to key order.
    order = lambda keys: np.lexsort((keys[:, 1], keys[:, 0]))  # noqa: E731
    d, q = order(want), order(got)
    report.check(
        np.array_equal(dials["filtered_hkl"][d], quicken["rows_hkl"][q]), "row Miller indices identical"
    )
    report.close(
        quicken["rows_intensity"][q], dials["filtered_intensity.scale.value"][d], RTOL_ROW,
        "row scaled intensity",
    )
    report.close(
        quicken["rows_sigma"][q], np.sqrt(dials["filtered_intensity.scale.variance"][d]), RTOL_ROW,
        "row sigma",
    )
    # The array DIALS merges is the filtered rows, in order.
    report.check(
        np.array_equal(dials["unmerged__data"], dials["filtered_intensity.scale.value"])
        and np.array_equal(dials["unmerged__hkl"], dials["filtered_hkl"]),
        "DIALS merges exactly its filtered rows",
    )
    report.close(quicken["rows_sigma"][q], dials["unmerged__sigma"][d], RTOL_ROW, "row sigma as merged")
    if "filtered_partiality" in dials and not summary["inputs"][0].endswith(
        tuple(f"group_{i}_{j}.refl" for i in range(10) for j in range(10))
    ):
        report.check(
            np.array_equal(dials["filtered_partiality"][d], quicken["rows_partiality"][q]),
            "row partiality identical",
        )
    report.close(quicken["rows_d"][q], dials["filtered_d"][d], RTOL_D, "row d")


def compare_merged(report, dials, quicken, prefix, label):
    if f"{prefix}_hkl" not in dials:
        report.check(f"{prefix}_hkl" not in quicken, f"{label}: absent from both")
        return
    if f"{prefix}_hkl" not in quicken:
        report.check(False, f"{label}: missing from quicken")
        return
    d_hkl, q_hkl = dials[f"{prefix}_hkl"], quicken[f"{prefix}_hkl"]
    d, q = hkl_order(d_hkl), hkl_order(q_hkl)
    same = d_hkl.shape == q_hkl.shape and np.array_equal(d_hkl[d], q_hkl[q])
    report.check(same, f"{label}: HKL sets identical", f"{len(d_hkl)} DIALS, {len(q_hkl)} quicken")
    if not same:
        return
    report.check(
        np.array_equal(dials[f"{prefix}_n"][d], quicken[f"{prefix}_n"][q].astype(np.int64)),
        f"{label}: multiplicities identical",
        f"max {int(dials[f'{prefix}_n'].max())}",
    )
    sigma = dials[f"{prefix}_sigma"][d]
    report.close(
        quicken[f"{prefix}_intensity"][q], dials[f"{prefix}_data"][d], RTOL_MERGED,
        f"{label}: intensity", floor=RTOL_MERGED * sigma,
    )
    report.close(quicken[f"{prefix}_sigma"][q], sigma, RTOL_MERGED, f"{label}: sigma")


def compare_amplitudes(report, fw, quicken, summary, captured):
    """French-Wilson output: the capture's `fw0_*` against quicken's `fw_*`."""
    truncated = summary.get("truncate")
    calls = captured.get("truncate", [])
    if not calls:
        report.check(truncated is None, "amplitudes: absent from both")
        return
    if truncated is None:
        report.check(False, "amplitudes: missing from quicken (truncate)")
        return
    call = calls[0]
    flat = call["n_input"] < call["kwargs"].get("min_reflections", 200)
    report.check(
        truncated["method"] == ("flat_prior" if flat else "french_wilson"),
        "amplitudes: method", f"{truncated['method']}, {call['n_input']} reflections",
    )
    report.check(
        truncated["n_input"] == call["n_input"] and truncated["n_rejected"] == call["n_rejected"],
        "amplitudes: rejected count identical",
        f"{truncated['n_rejected']} of {truncated['n_input']} vs {call['n_rejected']} of {call['n_input']}",
    )
    for dials_name, quicken_name, label in [
        ("fw0_F", "fw_F", "F"), ("fw0_Fanom", "fw_Fanom", "F(+/-)"), ("fw0_dano", "fw_dano", "DANO"),
    ]:
        if f"{dials_name}_hkl" not in fw:
            report.check(f"{quicken_name}_hkl" not in quicken, f"{label}: absent from both")
            continue
        if f"{quicken_name}_hkl" not in quicken:
            report.check(False, f"{label}: missing from quicken")
            continue
        d_hkl, q_hkl = fw[f"{dials_name}_hkl"], quicken[f"{quicken_name}_hkl"]
        d, q = hkl_order(d_hkl), hkl_order(q_hkl)
        same = d_hkl.shape == q_hkl.shape and np.array_equal(d_hkl[d], q_hkl[q])
        report.check(same, f"{label}: HKL sets identical", f"{len(d_hkl)} DIALS, {len(q_hkl)} quicken")
        if not same:
            continue
        sigma = fw[f"{dials_name}_sigma"][d]
        for what, want, got in [
            ("value", fw[f"{dials_name}_data"][d], quicken[f"{quicken_name}_f"][q]),
            ("sigma", sigma, quicken[f"{quicken_name}_sigma"][q]),
        ]:
            exact = int(np.sum(want == got))
            report.close(
                got, want, RTOL_AMPLITUDES, f"{label}: {what} ({exact} of {len(want)} bit-identical)",
                floor=1e-12 * sigma,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path)
    parser.add_argument("quicken", type=Path)
    args = parser.parse_args()
    with np.load(args.capture / "checkpoints.npz") as z:
        dials = {name: z[name] for name in z.files if not name.startswith(("stats", "fw"))}
        fw = {name: z[name] for name in z.files if name.startswith("fw0_")}
    captured = json.loads((args.capture / "checkpoints.json").read_text())
    quicken, summary = load_quicken(args.quicken)
    report = Report()
    print(f"{args.capture} vs {args.quicken}")

    if "n_filtered" in captured:
        report.check(
            summary["rows_in_resolution"] == captured["n_filtered"], "filtered count",
            f"{summary['rows_in_resolution']} vs {captured['n_filtered']}",
        )
        kwargs = captured["filter_kwargs"]
        if not summary["inputs"][0].endswith("scaled.refl"):
            pass  # a group table: xia2 has filtered it already
        else:
            report.check(
                summary["partiality_threshold"] == kwargs["partiality_threshold"]
                and summary["combine_partials"] == kwargs.get("combine_partials", True)
                and summary["d_min"] == kwargs.get("d_min")
                and summary["d_max"] == kwargs.get("d_max"),
                "filter settings match the capture's",
                json.dumps({k: kwargs.get(k) for k in ("partiality_threshold", "combine_partials", "d_min", "d_max")}),
            )
    if "best_unit_cell" in captured:
        report.close(summary["unit_cell"], captured["best_unit_cell"], RTOL_D, "unit cell")
    report.check(
        summary["dynamic_range_reflections"] == 0, "no reflection beyond cctbx's sigma dynamic range",
        str(summary["dynamic_range_reflections"]),
    )
    compare_rows(report, dials, quicken, summary)
    compare_merged(report, dials, quicken, "merged", "merged")
    compare_merged(report, dials, quicken, "merged_anom", "merged anomalous")
    compare_amplitudes(report, fw, quicken, summary, captured)

    if report.failures:
        print(f"{len(report.failures)} of {report.checks} checks FAILED: {', '.join(report.failures)}")
        sys.exit(1)
    print(f"all {report.checks} checks passed")


if __name__ == "__main__":
    main()

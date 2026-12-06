"""Compare `quicken merge`'s merging statistics with a DIALS merge capture
(merge plan, packet 4).

  compare_merge_stats.py <capture> <quicken-checkpoints> [--r-factors-off <dir>] [--cut <dir>]
                         [--copies] [-v]

`<capture>` is one entry point of a `merge_pal.py capture` (`checkpoints.json`,
`checkpoints.npz`, and `seeds.npz` for the command and xia2 entry points);
`<quicken-checkpoints>` is `quicken merge ... output.checkpoints=DIR` on the same input
with the same settings (`statistics.json`, `merged_*.npy`, `half_*.npy`).

Checks, against the merge plan's parity bar, for the normal and the anomalous
statistics, every bin and overall:

- **Split-independent** values (counts, d range, completeness, multiplicity, ⟨I⟩,
  ⟨I/σ⟩, Rmerge/Rmeas/Rpim, Ranom, the σ-τ CC½ and its critical value, the anomalous
  completeness, signal, ⟨|ΔI|⟩/⟨σ(ΔI)⟩ and probability plots): within rtol 1e-10 with
  an absolute floor (1e-12 × ⟨σ⟩ for ⟨I⟩, 1e-12 otherwise); counts, histograms and
  flags identical.
- **Split-dependent** values (CC½, CCano, Rsplit, weighted Rsplit, weighted CC½ and
  CCano): within the mean ± 4 sd of DIALS' 50 reseeded splits (`seeds.npz`). quicken's
  default split (`merging.split=balanced`) is DIALS' estimator, n/2 observations of each
  group to each half, so the CC½ pairs (`cc_one_half_n_refl`) must equal DIALS' exactly.
  A value outside the window is reported, not failed, in a small bin: fewer than 20
  pairs (DIALS' CC½ pairs; quicken's Bijvoet pairs for the anomalous differences, the
  rule of the parity record, packet 1) or fewer than 20 groups of three or more
  observations (a group of two always splits one and one, so only the larger groups
  vary between splits, and with few of them the distribution over splits is lumpy and
  heavy-tailed; parity record, packet 4), or anywhere with `--copies` (ccp-replicated,
  whose input repeats every measurement in a fixed period, so that a split of
  consecutive pairs divides a measurement's copies less evenly than cctbx's random
  subset; parity record, packet 4). Rsplit and the weighted Rsplit are ratios
  over ½Σ(I₁ + I₂): in a bin with ⟨I⟩/⟨σ⟩ < 1 that is near zero, the ratio heavy-tailed
  (DIALS reports negative values there) and only reported. Without DIALS seeds (the cut
  and combine-partials captures) they are reported only. `cc_star` and the CC½ and
  CCano significance follow the split and are reported only.
- **Complete-set ties**: a bin's completeness off by exactly one expected reflection
  (and its anomalous completeness by as little) is reported and listed, not failed:
  a reflection whose d ties the bin's highest-resolution d to the last bits, decided
  by the ulps cctbx's repeated cell averaging moves the cell (parity record, packet 4).
- **Formulas**: the overall CC½, Rsplit, weighted Rsplit and weighted CC½ recomputed
  from quicken's own half datasets with DIALS' and iotbx's definitions (ported below
  from `calc_rsplit`, `weighted_cchalf` and `merging_stats`), rows with both halves,
  within rtol 1e-10. With these pinned, a gap between quicken and DIALS is the split.
- **Half datasets** (`IHALF`/`NHALF`): one row per reflection with at least two
  observations (DIALS' rows), NHALF1 + NHALF2 = N, and the halves' weighted mean
  equals IMEAN within rtol 1e-12 (floor 1e-12 σ).

With `--r-factors-off <dir>`: a second quicken run with `merging.r_factors=False` must
have the same `statistics.json` except the R factors, which are null.

The resolution limit (packet 5; `statistics.json`'s `resolution`): where DIALS fitted
CC½, quicken fitted on shells of the same d*² (rtol 1e-10), and its limit follows packet 1's rule
against DIALS' reseeded limits (none if every reseed gave none; one within the mean
± 4 sd if every reseed gave one; otherwise either, a limit within the window). Where
DIALS was given d_min (xia2's second merge), quicken took it and fitted nothing. Cut
statistics are made exactly where quicken's limit lies > 0.005 Å inside the data (or
fail there as iotbx's would, for a shell with no reflection expected). The fit
itself, fed DIALS' CC½, is compare_merge_resolution.py's.

With `--cut <dir>`: a run with `merging.cut_d_min` at DIALS' limit; its cut statistics
against DIALS' second statistics call, by the rules above (no seeds there, so the
split-dependent values are reported only).

Runs under the DIALS python (numpy). Exits non-zero on any failure.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

RTOL = 1e-10
FLOOR = 1e-12
WINDOW_SD = 4
MIN_PAIRS = 20

# Split-independent per-bin values: (key, floor-scale key or None).
EXACT = ["n_obs", "n_uniq", "cc_one_half_sigma_tau_n_refl", "cc_one_half_sigma_tau_significance",
         "n_neg_sigmas", "n_zero_sigmas", "n_rejected_before_merge", "n_rejected_after_merge"]
CLOSE = ["d_max", "d_min", "completeness", "anom_completeness", "anom_signal",
         "delta_i_mean_over_sig_delta_i_mean", "mean_redundancy", "i_mean", "sigi_mean",
         "i_over_sigma_mean", "i_mean_over_sigi_mean", "unmerged_i_over_sigma_mean",
         "r_merge", "r_meas", "r_pim", "r_anom", "cc_one_half_sigma_tau",
         "cc_one_half_sigma_tau_critical_value"]
PLOTS = ["anom_probability_plot_all_data", "anom_probability_plot_expected_delta"]
SPLIT = ["cc_one_half", "cc_anom"]
REPORTED = ["cc_star", "cc_one_half_significance", "cc_anom_significance"]
R_FACTORS = {"r_merge", "r_meas", "r_pim"}


class Report:
    def __init__(self, verbose):
        self.checks = 0
        self.failures = []
        self.notes = []
        self.verbose = verbose
        self.worst = {}
        self.small = []
        self.copied = []
        self.copies = False
        self.ties = []
        self.tie_bins = {}

    def ok(self, what, detail=""):
        self.checks += 1
        if self.verbose:
            print(f"  ok    {what}{': ' + detail if detail else ''}")

    def fail(self, what, detail=""):
        self.checks += 1
        print(f"  FAIL  {what}{': ' + detail if detail else ''}")
        self.failures.append(what)

    def note(self, what, detail=""):
        self.notes.append(f"{what}: {detail}")
        if self.verbose:
            print(f"  note  {what}{': ' + detail if detail else ''}")

    def track(self, key, rel):
        if rel > self.worst.get(key, 0.0):
            self.worst[key] = rel


def close(report, what, key, mine, theirs, floor):
    if theirs is None or mine is None:
        if mine is None and theirs is None:
            return report.ok(what)
        return report.fail(what, f"{mine!r} vs {theirs!r}")
    a, b = float(mine), float(theirs)
    if math.isnan(b) or math.isinf(b):
        return (report.ok if (a == b or (math.isnan(a) and math.isnan(b))) else report.fail)(
            what, f"{a!r} vs {b!r}")
    diff = abs(a - b)
    report.track(key, diff / abs(b) if b else diff)
    if diff <= RTOL * abs(b) + floor:
        report.ok(what)
    else:
        report.fail(what, f"{a!r} vs {b!r} (relative {diff / abs(b) if b else diff:.2e})")


def compare_bin(report, label, mine, theirs, r_factors):
    for key in EXACT:
        if theirs.get(key) is None and key not in mine:
            continue
        if mine.get(key) == theirs.get(key):
            report.ok(f"{label} {key}")
        else:
            report.fail(f"{label} {key}", f"{mine.get(key)!r} vs {theirs.get(key)!r}")
    if {str(k): v for k, v in mine["redundancies"].items()} == {
        str(k): v for k, v in theirs["redundancies"].items()
    }:
        report.ok(f"{label} redundancies")
    else:
        report.fail(f"{label} redundancies")
    sigma_scale = abs(theirs.get("sigi_mean") or 0.0)
    for key in CLOSE:
        if key in R_FACTORS and not r_factors:
            continue
        if key in ("completeness", "anom_completeness") and complete_set_tie(
                report, f"{label} {key}", key, mine, theirs):
            continue
        floor = FLOOR * sigma_scale if key == "i_mean" else FLOOR
        close(report, f"{label} {key}", key, mine.get(key), theirs.get(key), floor)
    for key in PLOTS:
        a, b = mine.get(key), theirs.get(key)
        if a is None or b is None:
            (report.ok if a is None and b is None else report.fail)(f"{label} {key}", f"{a} vs {b}")
            continue
        for sub in ("slope", "intercept"):
            close(report, f"{label} {key}.{sub}", f"plot.{sub}", a[sub], b[sub], FLOOR)
        for sub in ("n_pairs", "expected_delta"):
            (report.ok if a[sub] == b[sub] else report.fail)(
                f"{label} {key}.{sub}", f"{a[sub]} vs {b[sub]}")


def complete_set_tie(report, what, key, mine, theirs):
    """A completeness off by one expected reflection (two in the anomalous statistics,
    where an acentric reflection counts for I+ and I−): a reflection whose d
    equals the bin's highest-resolution d to the last bits, kept by one side's
    `complete_set()` and not the other's. cctbx rebuilds `crystal.symmetry` on each
    `customized_copy`, re-averaging the cell, so the cell of iotbx's per-bin complete
    sets is a few ulps from the merged array's (parity record, packet 4). Reported."""
    a, b = mine.get(key), theirs.get(key)
    if a is None or b is None or a == b or not a or not b:
        return False
    if key == "completeness":
        n_a, n_b = mine["n_uniq"] / a, theirs["n_uniq"] / b
    else:
        return abs(a - b) <= 1e-3 * b and report.tie_bins.get(what.rsplit(" ", 1)[0]) is not None
    if abs(n_a - round(n_a)) > 1e-6 or abs(n_b - round(n_b)) > 1e-6 or abs(round(n_a) - round(n_b)) > (2 if what.startswith("anomalous") else 1):
        return False
    report.tie_bins[what.rsplit(" ", 1)[0]] = (round(n_a), round(n_b))
    report.ties.append(f"{what}: {round(n_a)} vs {round(n_b)} expected reflections")
    report.note(what, f"complete-set tie: {round(n_a)} vs {round(n_b)} expected reflections")
    return True


class Window:
    """DIALS' reseeded mean ± 4 sd of a value."""

    def __init__(self, values):
        values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
        self.n = len(values)
        a = np.array(values, dtype=float)
        self.mean = a.mean() if self.n else float("nan")
        self.sd = a.std(ddof=1) if self.n > 1 else 0.0

    def __str__(self):
        return f"{self.mean:.4f} ± {self.sd:.4f} (n={self.n})"

    def check(self, report, what, value, pairs, varying, dials):
        detail = (f"{value!r}; DIALS {dials!r}, reseeded {self}, pairs {pairs}"
                  + (f", groups of 3 or more {varying}" if varying is not None else ""))
        if value is None or self.n == 0:
            if value is None and self.n == 0:
                return report.ok(what)
            return report.note(what, "undefined on one side: " + detail)
        if self.sd == 0:
            return report.note(what, "reseeded sd 0: " + detail)
        z = (value - self.mean) / self.sd
        if abs(z) <= WINDOW_SD:
            return report.ok(what, f"z {z:+.2f}")
        if (pairs is not None and pairs < MIN_PAIRS) or (varying is not None and varying < MIN_PAIRS):
            report.small.append(f"{what}: z {z:+.2f}, {detail}")
            return report.note(what, f"z {z:+.2f}, outside in a small bin: " + detail)
        if report.copies:
            report.copied.append(f"{what}: z {z:+.2f}, {detail}")
            return report.note(what, f"z {z:+.2f}, outside with copied observations: " + detail)
        report.fail(what, f"z {z:+.2f}: " + detail)


def get(d, *path):
    for p in path:
        if d is None:
            return None
        d = d[p] if isinstance(p, int) else d.get(p)
    return d


def compare_split(report, label, mine, theirs, trials, anom, n_bins):
    """The split-dependent values against the reseeded trials (or just reported)."""
    side = (lambda t: t["anom"]) if anom else (lambda t: t)
    pairs_binned = [b["cc_one_half_n_refl"] for b in theirs["bins"]]
    pairs_overall = theirs["overall"]["cc_one_half_n_refl"]
    # The groups a split can change: those of 3 or more (a pair always splits 1 + 1).
    def varying(b):
        return sum(v for k, v in b["redundancies"].items() if int(k) >= 3)
    varying_binned = [varying(b) for b in theirs["bins"]]
    varying_overall = varying(theirs["overall"])
    # The anomalous differences' pairs: quicken's Bijvoet pairs with both halves.
    anom_binned = [b["cc_anom_n_pairs"] for b in mine["bins"]]
    anom_overall = mine["overall"]["cc_anom_n_pairs"]
    # A balanced split has DIALS' CC½ pairs: every group of two or more.
    for i, (a, b) in enumerate(zip(mine["bins"] + [mine["overall"]], theirs["bins"] + [theirs["overall"]])):
        where = f"bin {i + 1}" if i < n_bins else "overall"
        (report.ok if a["cc_one_half_n_refl"] == b["cc_one_half_n_refl"] else report.fail)(
            f"{label} {where} cc_one_half_n_refl", f"{a['cc_one_half_n_refl']} vs {b['cc_one_half_n_refl']}")

    def check(what, value, dials, path, pairs, varying=None, weak=False):
        if weak:
            report.note(f"{label} {what}", f"{value!r} (DIALS {dials!r}; ⟨I⟩/⟨σ⟩ < 1)")
            return None
        if trials is None:
            report.note(f"{label} {what}", f"{value!r} (DIALS {dials!r}; no reseeded trials)")
            return None
        window = Window([get(side(t), *path) for t in trials])
        window.check(report, f"{label} {what}", value, pairs, varying, dials)
        return window

    for key in SPLIT:
        if anom and key == "cc_anom":
            continue  # the same pairs as the normal statistics'
        diff = key == "cc_anom"
        for i in range(n_bins):
            check(f"bin {i + 1} {key}", mine["bins"][i][key], theirs["bins"][i][key],
                  ("bins", i, key), anom_binned[i] if diff else pairs_binned[i],
                  None if diff else varying_binned[i])
        check(f"overall {key}", mine["overall"][key], theirs["overall"][key], ("overall", key),
              anom_overall if diff else pairs_overall, None if diff else varying_overall)
    for name in ("r_split", "weighted_r_split", "weighted_cc_data", "weighted_cc_anom_data"):
        if mine.get(name) is None or theirs.get(name) is None:
            if (mine.get(name) is None) != (theirs.get(name) is None):
                report.fail(f"{label} {name}", "present on one side only")
            continue
        if anom and name == "weighted_cc_anom_data":
            continue
        diff = name == "weighted_cc_anom_data"
        ratio = name in ("r_split", "weighted_r_split")
        for i in range(n_bins):
            weak = ratio and not theirs["bins"][i]["i_mean_over_sigi_mean"] >= 1
            check(f"bin {i + 1} {name}", mine[name]["value_binned"][i],
                  theirs[name]["value_binned"][i], (name, "value_binned", i),
                  anom_binned[i] if diff else pairs_binned[i],
                  None if diff else varying_binned[i], weak=weak)
        check(f"overall {name}", mine[name]["value"], theirs[name]["value"], (name, "value"),
              anom_overall if diff else pairs_overall, None if diff else varying_overall)
    # The CC½ of the bins, weighted by their pairs.
    if trials is not None:
        def weighted(t):
            bins = side(t)["bins"]
            n = sum(b["cc_one_half_n_refl"] for b in bins)
            return sum(b["cc_one_half"] * b["cc_one_half_n_refl"] for b in bins) / n if n else None
        Window([weighted(t) for t in trials]).check(
            report, f"{label} cc_one_half_overall", mine["cc_one_half_overall"], pairs_overall,
            varying_overall, theirs.get("cc_one_half_overall"))
    for i, (a, b) in enumerate(zip(mine["bins"] + [mine["overall"]], theirs["bins"] + [theirs["overall"]])):
        where = f"bin {i + 1}" if i < n_bins else "overall"
        report.note(f"{label} {where} split-derived",
                    ", ".join(f"{k} {a.get(k)!r} (DIALS {b.get(k)!r})" for k in REPORTED))


def compare_halves(report, quicken, capture_npz, seed0):
    merged_hkl = np.load(quicken / "merged_hkl.npy")
    merged_n = np.load(quicken / "merged_n.npy")
    merged_i = np.load(quicken / "merged_intensity.npy")
    merged_s = np.load(quicken / "merged_sigma.npy")
    hkl = np.load(quicken / "half_hkl.npy")
    i1, i2 = np.load(quicken / "half_intensity1.npy"), np.load(quicken / "half_intensity2.npy")
    s1, s2 = np.load(quicken / "half_sigma1.npy"), np.load(quicken / "half_sigma2.npy")
    n1, n2 = np.load(quicken / "half_n1.npy"), np.load(quicken / "half_n2.npy")
    key = {tuple(h): k for k, h in enumerate(merged_hkl)}
    rows = np.array([key[tuple(h)] for h in hkl])
    want = {tuple(h) for h, n in zip(merged_hkl, merged_n) if n >= 2}
    dials = {tuple(h) for h in capture_npz["stats0_half1_hkl"]}
    (report.ok if {tuple(h) for h in hkl} == want else report.fail)(
        "half datasets: one row per reflection with N ≥ 2", f"{len(hkl)} rows")
    (report.ok if want == dials else report.fail)(
        "half datasets: the same reflections as DIALS'", f"{len(dials)} rows")
    total = n1 + n2
    (report.ok if np.array_equal(total, merged_n[rows]) else report.fail)("NHALF1 + NHALF2 = N")
    if seed0 is not None and seed0.get("nhalf_total") is not None:
        (report.ok if int(total.sum()) == seed0["nhalf_total"] else report.fail)(
            "Σ NHALF equals DIALS'", f"{int(total.sum())} vs {seed0['nhalf_total']}")
    w1 = np.where(n1 > 0, 1 / np.where(n1 > 0, s1, 1.0) ** 2, 0.0)
    w2 = np.where(n2 > 0, 1 / np.where(n2 > 0, s2, 1.0) ** 2, 0.0)
    combined = (np.where(n1 > 0, w1 * i1, 0.0) + np.where(n2 > 0, w2 * i2, 0.0)) / (w1 + w2)
    diff = np.abs(combined - merged_i[rows])
    allowed = 1e-12 * np.abs(merged_i[rows]) + 1e-12 * merged_s[rows]
    (report.ok if np.all(diff <= allowed) else report.fail)(
        "IHALF combine to IMEAN", f"max |Δ|/σ {np.max(diff / merged_s[rows]):.1e}")
    sigma = 1 / np.sqrt(w1 + w2)
    (report.ok if np.allclose(sigma, merged_s[rows], rtol=1e-12, atol=0) else report.fail)(
        "SIGIHALF combine to SIGIMEAN")
    one_sided = int(np.sum((n1 == 0) | (n2 == 0)))
    (report.ok if np.all(np.isnan(i1) == (n1 == 0)) and np.all(np.isnan(i2) == (n2 == 0))
     else report.fail)("IHALF missing exactly where NHALF is 0")
    report.note("half datasets", f"{one_sided} of {len(hkl)} reflections have one half empty "
                f"(all their observations from crystals of one half)")


def check_formulas(report, quicken, normal):
    """The overall split statistics from quicken's half datasets, by DIALS' and
    iotbx's definitions, against quicken's values."""
    i1, i2 = np.load(quicken / "half_intensity1.npy"), np.load(quicken / "half_intensity2.npy")
    s1, s2 = np.load(quicken / "half_sigma1.npy"), np.load(quicken / "half_sigma2.npy")
    n1, n2 = np.load(quicken / "half_n1.npy"), np.load(quicken / "half_n2.npy")
    both = (n1 > 0) & (n2 > 0)
    x, y, sx, sy = i1[both], i2[both], s1[both], s2[both]
    # iotbx merging_stats: the linear correlation of the half means.
    cc = np.sum((x - x.mean()) * (y - y.mean())) / math.sqrt(
        np.sum((x - x.mean()) ** 2) * np.sum((y - y.mean()) ** 2))
    # DIALS calc_rsplit, plain and weighted.
    r_split = (1 / math.sqrt(2)) * np.sum(np.abs(x - y)) / (0.5 * np.sum(x + y))
    jv = sx ** 2 + sy ** 2
    weighted_r_split = math.sqrt(2) * np.sum(np.abs(x - y) / jv) / np.sum((x + y) / jv)
    # DIALS weighted_cchalf, variance floor 0.01 × median.
    v = sx ** 2 + sy ** 2
    w = 1 / (v + 0.01 * np.median(v))
    w = w / w.sum()
    dx, dy = x - np.sum(x * w), y - np.sum(y * w)
    weighted_cc = np.sum(dx * dy * w) / math.sqrt(np.sum(dx * dx * w) * np.sum(dy * dy * w))
    neff = 1 / np.sum(w * w)
    (report.ok if normal["overall"]["cc_one_half_n_refl"] == int(both.sum()) else report.fail)(
        "formula: CC½ pairs are the rows with both halves",
        f"{normal['overall']['cc_one_half_n_refl']} vs {int(both.sum())}")
    for what, mine, want in (
        ("CC½", normal["overall"]["cc_one_half"], cc),
        ("Rsplit", normal["r_split"]["value"], r_split),
        ("weighted Rsplit", normal["weighted_r_split"]["value"], weighted_r_split),
        ("weighted CC½", normal["weighted_cc_data"]["value"], weighted_cc),
        ("weighted CC½ neff", normal["weighted_cc_data"]["neff"], neff),
    ):
        close(report, f"formula: overall {what} from the half datasets", f"formula {what}",
              mine, want, FLOOR)


def compare_r_factors_off(report, on, off):
    a = json.loads((on / "statistics.json").read_text())
    b = json.loads((off / "statistics.json").read_text())

    def strip(d, expect_null):
        if isinstance(d, dict):
            out = {}
            for k, v in d.items():
                if k in R_FACTORS:
                    if expect_null and v is not None:
                        report.fail(f"r_factors=False: {k} is {v!r}, not null")
                    continue
                out[k] = strip(v, expect_null)
            return out
        if isinstance(d, list):
            return [strip(v, expect_null) for v in d]
        return d

    (report.ok if strip(a, False) == strip(b, True) else report.fail)(
        "merging.r_factors=False: every other value identical")


def compare_statistics(report, prefix, call, mine, trials, r_factors):
    """One statistics call: normal and anomalous, every shell and overall."""
    for label, key, anom in (("normal", "stats", False), ("anomalous", "anom_stats", True)):
        label = prefix + label
        theirs, ours = call[key], mine[key]
        if theirs is None or ours is None:
            (report.ok if theirs is None and ours is None else report.fail)(
                f"{label} statistics present on both sides or neither")
            continue
        n_bins = len(theirs["bins"])
        if len(ours["bins"]) != n_bins:
            report.fail(f"{label}: {len(ours['bins'])} bins vs {n_bins}")
            continue
        for i in range(n_bins):
            compare_bin(report, f"{label} bin {i + 1}", ours["bins"][i], theirs["bins"][i], r_factors)
        compare_bin(report, f"{label} overall", ours["overall"], theirs["overall"], r_factors)
        close(report, f"{label} cc_one_half_sigma_tau_overall", "cc_one_half_sigma_tau_overall",
              ours["cc_one_half_sigma_tau_overall"], theirs["cc_one_half_sigma_tau_overall"], FLOOR)
        compare_split(report, label, ours, theirs, trials, anom, n_bins)


def compare_resolution(report, capture, mine, trials):
    """The resolution limit: how it was chosen, the fit's inputs, the limit
    against DIALS' reseeded limits (packet 1's rule) and whether the cut
    statistics follow it."""
    res = mine.get("resolution")
    if res is None:
        return report.fail("resolution: missing from statistics.json")
    fits = capture["resolution_fits"]
    if not fits:
        # A d_min was given (xia2's second merge): DIALS fits nothing.
        (report.ok if res["source"] == "d_min" else report.fail)(
            "resolution: d_min given, no fit", res["source"])
    else:
        (report.ok if res["source"] == "cc_half_fit" else report.fail)(
            "resolution: from the CC½ fit", res["source"])
        theirs = fits[0]
        fit = res["fit"] or {}
        if "error" in fit:
            report.note("resolution fit", f"failed: {fit['error']}")
        else:
            # The fit's inputs: the shells' d*², as the shell limits (packet 4,
            # rtol 1e-10; in practice a few ulps, from cctbx's cell copies).
            for i, (q, d) in enumerate(zip(fit["d_star_sq"], theirs["d_star_sq"])):
                close(report, f"resolution fit shell {i + 1} d*²", "fit d*²", q, d, FLOOR)
        check_limit(report, res["d_min"], theirs["d_min"], trials)
    last = mine["stats"]["bins"][-1]["d_min"]
    inside = res["d_min"] is not None and res["d_min"] - last > 0.005
    tried = res["cut"] is not None or res.get("cut_error") is not None
    (report.ok if inside == tried else report.fail)(
        "cut statistics exactly where the limit is > 0.005 Å inside the data",
        f"limit {res['d_min']}, last shell {last}, cut {res['cut'] is not None}")
    if res.get("cut_error"):
        report.note("cut statistics", f"failed, as DIALS' would: {res['cut_error']}")
    report.note("cut statistics",
                f"quicken {'yes' if res['cut'] is not None else 'no'}, "
                f"DIALS {'yes' if dials_cut(capture) is not None else 'no'}")


def dials_cut(capture):
    """DIALS' cut statistics call, or None: none made, or it raised (iotbx's
    StatisticsError, for a shell with no reflection expected; DIALS goes on
    without cut statistics)."""
    calls = capture["stats_calls"]
    return calls[1] if len(calls) > 1 and "error" not in calls[1] else None


def check_limit(report, value, dials, trials):
    """Packet 1's rule for the suggested limit: if every reseed gave none, none;
    if none failed, one within the reseeded mean ± 4 sd; if some failed, either,
    and a limit given within the mean ± 4 sd."""
    what = "suggested d_min"
    if trials is None:
        return report.note(what, f"{value!r} (DIALS {dials!r}; no reseeded trials)")
    limits = [t["suggested_d_min"] for t in trials]
    given = [d for d in limits if d is not None]
    detail = f"{value!r}; DIALS {dials!r}, {len(given)} of {len(limits)} reseeds give one"
    if not given:
        return (report.ok if value is None else report.fail)(what + ": none, as every reseed", detail)
    mean, sd = float(np.mean(given)), float(np.std(given, ddof=1)) if len(given) > 1 else 0.0
    detail += f", reseeded {mean:.4f} ± {sd:.4f}"
    if value is None:
        if len(given) == len(limits):
            return report.fail(what + ": every reseed gives one", detail)
        return report.ok(what + ": none, as some reseeds", detail)
    z = (value - mean) / sd if sd > 0 else 0.0
    (report.ok if abs(z) <= WINDOW_SD else report.fail)(what + f": z {z:+.2f}", detail)
    print(f"  suggested d_min: {detail}, quicken z {z:+.2f}")


def compare_cut(report, capture, run, r_factors):
    """A run with merging.cut_d_min at DIALS' limit: its cut statistics against
    DIALS' second statistics call (split-dependent values reported: no seeds)."""
    res = json.loads((run / "statistics.json").read_text()).get("resolution") or {}
    dials = capture["resolution_fits"][0]["d_min"]
    (report.ok if res.get("source") == "cut_d_min" and res.get("d_min") == dials else report.fail)(
        "cut run: at DIALS' limit", f"{res.get('source')} {res.get('d_min')!r} vs {dials!r}")
    theirs = dials_cut(capture)
    if theirs is None or res.get("cut") is None:
        return (report.ok if theirs is None and res.get("cut") is None else report.fail)(
            "cut statistics on both sides or neither",
            f"DIALS {theirs is not None}, quicken {res.get('cut') is not None}")
    compare_statistics(report, "cut ", theirs, res["cut"], None, r_factors)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", type=Path)
    ap.add_argument("quicken", type=Path)
    ap.add_argument("--r-factors-off", type=Path)
    ap.add_argument("--cut", type=Path,
                    help="a run with merging.cut_d_min at DIALS' limit, for the cut statistics")
    ap.add_argument("--copies", action="store_true",
                    help="the input repeats each measurement in a fixed period (ccp-replicated)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    report = Report(args.verbose)
    report.copies = args.copies
    capture = json.loads((args.capture / "checkpoints.json").read_text())
    call = capture["stats_calls"][0]
    mine = json.loads((args.quicken / "statistics.json").read_text())
    r_factors = mine["stats"]["overall"]["r_merge"] is not None
    trials = None
    seeds = args.capture / "seeds.npz"
    if seeds.exists():
        trials = json.loads(str(np.load(seeds)["trials"]))
        seed0, trials = trials[0], trials[1:]
    else:
        seed0 = None
    compare_statistics(report, "", call, mine, trials, r_factors)
    compare_resolution(report, capture, mine, trials)
    if args.cut:
        compare_cut(report, capture, args.cut, r_factors)
    if (args.quicken / "half_hkl.npy").exists():
        with np.load(args.capture / "checkpoints.npz") as z:
            compare_halves(report, args.quicken, z, seed0)
        if mine["stats"].get("r_split") is not None:
            check_formulas(report, args.quicken, mine["stats"])
    elif call["kwargs"].get("additional_stats"):
        report.fail("half datasets: DIALS wrote them (additional_stats), quicken did not")
    if args.r_factors_off:
        compare_r_factors_off(report, args.quicken, args.r_factors_off)
    worst = ", ".join(f"{k} {v:.1e}" for k, v in sorted(report.worst.items(), key=lambda x: -x[1])[:4])
    print(f"  worst relative differences: {worst}")
    outside = report.small
    for tie in report.ties:
        print(f"  complete-set tie: {tie}")
    for small in report.small:
        print(f"  outside the window in a small bin: {small}")
    if report.copied:
        print(f"  {len(report.copied)} split-dependent values outside the window with copied "
              "observations (--copies)")
    if report.failures:
        print(f"FAILED {len(report.failures)} of {report.checks} checks "
              f"({len(report.notes)} reported, {len(outside)} outside the window in small bins)")
        sys.exit(1)
    print(f"all {report.checks} checks pass ({len(report.notes)} reported only)")


if __name__ == "__main__":
    main()

"""Compare `quicken merge`'s merging statistics with a DIALS merge capture
(merge plan, packet 4).

  compare_merge_stats.py <capture> <quicken-checkpoints> [--seeds <capture with seeds.npz>]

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
  CCano; quicken splits by crystal, DIALS by observation): within 4 sd of the mean of
  DIALS' 50 reseeded splits (`seeds.npz`), the sd combining DIALS' spread over its
  splits with quicken's over its own (`--quicken-seeds`: quicken runs with
  `merging.split_seed` 1 to N, one `seed-N/statistics.json` each). A split by crystal
  is much noisier than one by observation when there are few crystals, so DIALS'
  spread alone is not the yardstick (parity record, packet 4). Without
  `--quicken-seeds`, DIALS' spread alone. Where the combined sd is 0 the value is
  reported. A value outside the window in a bin with fewer than 20 pairs (DIALS' CC½
  pairs; quicken's Bijvoet pairs for the anomalous differences) is reported, not
  failed (the rule of the parity record, packet 1). A value outside DIALS' window but
  inside 4 sd of quicken's own reseeded mean is a **crystal-split offset**: the two
  splits' estimators differ (quicken's leaves out the reflections with one half empty,
  and a crystal's copies in a replicated data set share a half), so it is reported and
  listed, not failed, provided the formula checks below pass. Rsplit and the weighted Rsplit are
  ratios over ½Σ(I₁ + I₂): in a bin with ⟨I⟩/⟨σ⟩ < 1 that is near zero, the ratio
  heavy-tailed (DIALS reports negative values there) and only reported. Without DIALS seeds (the cut and
  combine-partials captures) they are reported only. The means over splits are
  printed for the overall CC½ and CCano. `cc_one_half_n_refl`, `cc_star` and the CC½
  and CCano significance follow the split and are reported only.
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
REPORTED = ["cc_one_half_n_refl", "cc_star", "cc_one_half_significance", "cc_anom_significance"]
R_FACTORS = {"r_merge", "r_meas", "r_pim"}


class Report:
    def __init__(self, verbose):
        self.checks = 0
        self.failures = []
        self.notes = []
        self.verbose = verbose
        self.worst = {}
        self.offsets = []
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


class Spread:
    """The mean and sd of a value over reseeded splits."""

    def __init__(self, values):
        values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
        self.n = len(values)
        a = np.array(values, dtype=float)
        self.mean = a.mean() if self.n else float("nan")
        self.sd = a.std(ddof=1) if self.n > 1 else 0.0

    def __str__(self):
        return f"{self.mean:.4f} ± {self.sd:.4f} (n={self.n})"


class Window(Spread):
    """DIALS' reseeded mean ± 4 sd, the sd combined with quicken's own spread."""

    def check(self, report, what, value, pairs, dials, quicken=None):
        sd = math.hypot(self.sd, quicken.sd) if quicken is not None and quicken.n > 1 else self.sd
        ours = f", quicken reseeded {quicken}" if quicken is not None else ""
        detail = (f"{value!r}; DIALS {dials!r}, reseeded {self}{ours}, pairs {pairs}")
        if value is None or self.n == 0:
            if value is None and self.n == 0:
                return report.ok(what)
            return report.note(what, "undefined on one side: " + detail)
        if sd == 0:
            return report.note(what, "reseeded sd 0: " + detail)
        z = (value - self.mean) / sd
        if abs(z) <= WINDOW_SD:
            return report.ok(what, f"z {z:+.2f}")
        if pairs is not None and pairs < MIN_PAIRS:
            return report.note(what, f"z {z:+.2f}, outside with < {MIN_PAIRS} pairs: " + detail)
        if quicken is not None and quicken.n > 1 and abs(value - quicken.mean) <= WINDOW_SD * quicken.sd:
            report.offsets.append(f"{what}: quicken {quicken.mean:.4f} ± {quicken.sd:.4f}, "
                                  f"DIALS {self.mean:.4f} ± {self.sd:.4f}")
            return report.note(what, f"z {z:+.2f}, crystal-split offset: " + detail)
        report.fail(what, f"z {z:+.2f}: " + detail)


def get(d, *path):
    for p in path:
        if d is None:
            return None
        d = d[p] if isinstance(p, int) else d.get(p)
    return d


def compare_split(report, label, mine, theirs, trials, anom, n_bins, ours):
    """The split-dependent values against the reseeded trials (or just reported).
    `ours`: quicken's reseeded statistics of the same data set, or None."""
    side = (lambda t: t["anom"]) if anom else (lambda t: t)
    pairs_binned = [b["cc_one_half_n_refl"] for b in theirs["bins"]]
    pairs_overall = theirs["overall"]["cc_one_half_n_refl"]
    # The anomalous differences' pairs: quicken's Bijvoet pairs with both halves.
    anom_binned = [b["cc_anom_n_pairs"] for b in mine["bins"]]
    anom_overall = mine["overall"]["cc_anom_n_pairs"]

    def check(what, value, dials, path, pairs, quicken_path=None, weak=False):
        if weak:
            report.note(f"{label} {what}", f"{value!r} (DIALS {dials!r}; ⟨I⟩/⟨σ⟩ < 1)")
            return None
        if trials is None:
            report.note(f"{label} {what}", f"{value!r} (DIALS {dials!r}; no reseeded trials)")
            return None
        quicken = None
        if ours is not None:
            quicken = Spread([get(q, *(quicken_path or path)) for q in ours])
        window = Window([get(side(t), *path) for t in trials])
        window.check(report, f"{label} {what}", value, pairs, dials, quicken)
        return window, quicken

    for key in SPLIT:
        if anom and key == "cc_anom":
            continue  # the same pairs as the normal statistics'
        bins = anom_binned if key == "cc_anom" else pairs_binned
        for i in range(n_bins):
            check(f"bin {i + 1} {key}", mine["bins"][i][key], theirs["bins"][i][key],
                  ("bins", i, key), bins[i])
        spreads = check(f"overall {key}", mine["overall"][key], theirs["overall"][key],
                        ("overall", key), anom_overall if key == "cc_anom" else pairs_overall)
        if spreads is not None and spreads[1] is not None:
            print(f"  {label} overall {key} over splits: DIALS {spreads[0]}, quicken {spreads[1]};"
                  f" quicken's split 0: {mine['overall'][key]:.4f}")
    for name in ("r_split", "weighted_r_split", "weighted_cc_data", "weighted_cc_anom_data"):
        if mine.get(name) is None or theirs.get(name) is None:
            if (mine.get(name) is None) != (theirs.get(name) is None):
                report.fail(f"{label} {name}", "present on one side only")
            continue
        if anom and name == "weighted_cc_anom_data":
            continue
        bins = anom_binned if name == "weighted_cc_anom_data" else pairs_binned
        ratio = name in ("r_split", "weighted_r_split")
        for i in range(n_bins):
            weak = ratio and not theirs["bins"][i]["i_mean_over_sigi_mean"] >= 1
            check(f"bin {i + 1} {name}", mine[name]["value_binned"][i],
                  theirs[name]["value_binned"][i], (name, "value_binned", i), bins[i], weak=weak)
        check(f"overall {name}", mine[name]["value"], theirs[name]["value"],
              (name, "value"), anom_overall if name == "weighted_cc_anom_data" else pairs_overall)
    # The CC½ of the bins, weighted by their pairs.
    if trials is not None:
        def weighted(t):
            bins = side(t)["bins"]
            n = sum(b["cc_one_half_n_refl"] for b in bins)
            return sum(b["cc_one_half"] * b["cc_one_half_n_refl"] for b in bins) / n if n else None
        quicken = Spread([q["cc_one_half_overall"] for q in ours]) if ours is not None else None
        Window([weighted(t) for t in trials]).check(
            report, f"{label} cc_one_half_overall", mine["cc_one_half_overall"], pairs_overall,
            theirs.get("cc_one_half_overall"), quicken)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", type=Path)
    ap.add_argument("quicken", type=Path)
    ap.add_argument("--r-factors-off", type=Path)
    ap.add_argument("--quicken-seeds", type=Path,
                    help="a directory of seed-N/statistics.json (merging.split_seed=N)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    report = Report(args.verbose)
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
    reseeded = None
    if args.quicken_seeds:
        reseeded = [json.loads(p.read_text())
                    for p in sorted(args.quicken_seeds.glob("seed-*/statistics.json"))]
        if not reseeded:
            sys.exit(f"no seed-*/statistics.json in {args.quicken_seeds}")
    for label, key, anom in (("normal", "stats", False), ("anomalous", "anom_stats", True)):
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
        compare_split(report, label, ours, theirs, trials, anom, n_bins,
                      [q[key] for q in reseeded] if reseeded else None)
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
    outside = [n for n in report.notes if "outside" in n]
    for tie in report.ties:
        print(f"  complete-set tie: {tie}")
    for offset in report.offsets:
        print(f"  crystal-split offset: {offset}")
    if report.failures:
        print(f"FAILED {len(report.failures)} of {report.checks} checks "
              f"({len(report.notes)} reported, {len(outside)} outside the window in small bins)")
        sys.exit(1)
    print(f"all {report.checks} checks pass ({len(report.notes)} reported only)")


if __name__ == "__main__":
    main()

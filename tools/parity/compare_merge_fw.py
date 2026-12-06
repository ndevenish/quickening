"""quicken's French-Wilson amplitudes against DIALS', fed DIALS' own merged intensities
(merge plan, packet 6).

  compare_merge_fw.py <merge_french_wilson example> <capture>...

Each capture (`fixtures/<f>/merge-1/<entry>` from merge_pal.py) gives DIALS' input to
`truncate` (`fw0_input_*`) and its output (`fw0_F_*`, `fw0_Fanom_*`, `fw0_dano_*`). The
cell is DIALS' (the median cell of the capture's `.expt`, or the capture's
`best_unit_cell`), made compatible with the space group as cctbx does. Cases:

- **captured**: DIALS' input as captured. DIALS' `truncate` is rerun here on it first,
  which must reproduce the captured output to the bit (so the cell is DIALS'); then
  quicken's amplitudes, F(+/-) and DANO are compared with it;
- **normal**: the capture's merged (non-anomalous) intensities, `truncate`'s other path;
- **flat prior**: the first 150 rows of the captured input (cctbx's
  `enforce_positive_amplitudes`), and the same with `fallback_to_flat_prior=False`,
  where both must fail.

Every case: the same outcome and rejected count, identical HKL sets, values within
rtol 1e-10 (the plan's bar). The number of values identical to the bit is printed; with
`--exact`, any value that is not fails.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

RTOL = 1e-10


def symmetry_of(capture):
    from cctbx import crystal, uctbx
    from dials.algorithms.scaling.scaling_library import determine_best_unit_cell
    from dxtbx.model.experiment_list import ExperimentListFactory

    data = json.loads((capture / "checkpoints.json").read_text())
    entry = capture.name if capture.name != "cut" else "xia2"
    root = capture.parent if capture.name != "cut" else capture.parent.parent
    if entry == "xia2":
        expt = root / "xia2" / "work" / "group_0_0.expt"
        cell = uctbx.unit_cell(json.loads((root / "xia2" / "checkpoints.json").read_text())["best_unit_cell"])
    else:
        args = json.loads((capture / "args.json").read_text())
        expt = next(Path(a) for a in args if a.endswith(".expt"))
        cell = None
    experiments = ExperimentListFactory.from_json_file(str(expt), check_format=False)
    if cell is None:
        cell = determine_best_unit_cell(experiments)
    del data
    return crystal.symmetry(unit_cell=cell, space_group=experiments[0].crystal.get_space_group())


def miller_array(symmetry, hkl, data, sigma, anomalous):
    from cctbx import miller
    from cctbx.array_family import flex

    indices = flex.miller_index([tuple(int(x) for x in h) for h in hkl])
    ms = miller.set(symmetry, indices, anomalous_flag=anomalous)
    return miller.array(ms, flex.double(data), flex.double(sigma)).set_observation_type_xray_intensity()


def as_numpy(array):
    if array is None:
        return None
    return {
        "hkl": np.array(array.indices(), dtype=np.int64).reshape(-1, 3),
        "f": np.array(array.data()),
        "sigma": np.array(array.sigmas()),
    }


def dials_truncate(array, min_reflections, fallback):
    from dials.algorithms.merging.merge import truncate

    try:
        F, Fanom, dano = truncate(array, min_reflections=min_reflections, fallback_to_flat_prior=fallback)
    except ValueError as e:
        return {"error": str(e)}
    n_rejected = array.size() - (Fanom or F).size()
    return {
        "n_rejected": n_rejected,
        "flat": array.size() < min_reflections,
        "F": as_numpy(F),
        "Fanom": as_numpy(Fanom),
        "dano": as_numpy(dano),
    }


def order(hkl):
    return np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0]))


class Report:
    def __init__(self, exact, verbose):
        self.exact, self.verbose = exact, verbose
        self.checks = 0
        self.failures = []
        self.inexact = 0
        self.values = 0

    def check(self, ok, what, detail=""):
        self.checks += 1
        if not ok:
            self.failures.append(what)
        if self.verbose or not ok:
            print(f"  {'ok  ' if ok else 'FAIL'}  {what}{': ' + detail if detail else ''}")

    def arrays(self, name, want, got):
        if want is None or got is None:
            self.check(want is None and got is None, f"{name}: present in both or neither")
            return
        d, q = order(want["hkl"]), order(np.asarray(got["hkl"], dtype=np.int64).reshape(-1, 3))
        q_hkl = np.asarray(got["hkl"], dtype=np.int64).reshape(-1, 3)
        same = len(d) == len(q) and np.array_equal(want["hkl"][d], q_hkl[q])
        self.check(same, f"{name}: HKL sets identical", f"{len(d)} DIALS, {len(q)} quicken")
        if not same:
            return
        sigma = want["sigma"][d]
        for what in ("f", "sigma"):
            w, g = want[what][d], np.asarray(got[what], dtype=float)[q]
            exact = int(np.sum(w == g))
            self.values += len(w)
            self.inexact += len(w) - exact
            diff = np.abs(g - w)
            ok = bool(np.all(diff <= RTOL * np.abs(w) + 1e-12 * sigma))
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(w != 0, diff / np.abs(w), diff)
            detail = f"{exact} of {len(w)} bit-identical, max rel {rel.max() if len(w) else 0:.2e}"
            self.check(ok and (exact == len(w) or not self.exact), f"{name}: {what}", detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("example", type=Path)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--exact", action="store_true", help="fail any value not bit-identical")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    report = Report(args.exact, args.verbose)
    cases, wants = [], []
    for capture in args.captures:
        with np.load(capture / "checkpoints.npz") as z:
            npz = {k: z[k] for k in z.files if k.startswith(("fw0_", "merged_"))}
        if "fw0_input_hkl" not in npz:
            continue
        calls = json.loads((capture / "checkpoints.json").read_text())["truncate"]
        anomalous = calls[0]["anomalous"]
        symmetry = symmetry_of(capture)
        hall = symmetry.space_group().type().hall_symbol()
        cell = list(symmetry.unit_cell().parameters())
        name = f"{capture.parent.parent.name}/{capture.name}" if capture.name != "cut" else (
            f"{capture.parent.parent.parent.name}/xia2/cut")
        inputs = [
            ("captured", npz["fw0_input_hkl"], npz["fw0_input_data"], npz["fw0_input_sigma"],
             anomalous, 200, True),
            ("normal", npz["merged_hkl"], npz["merged_data"], npz["merged_sigma"], False, 200, True),
            ("flat prior", npz["fw0_input_hkl"][:150], npz["fw0_input_data"][:150],
             npz["fw0_input_sigma"][:150], anomalous, 200, True),
            ("no fallback", npz["fw0_input_hkl"][:150], npz["fw0_input_data"][:150],
             npz["fw0_input_sigma"][:150], anomalous, 200, False),
        ]
        for label, hkl, data, sigma, anom, min_refl, fallback in inputs:
            array = miller_array(symmetry, hkl, data, sigma, anom)
            want = dials_truncate(array, min_refl, fallback)
            if label == "captured":
                same = all(
                    want[k] is not None and np.array_equal(want[k]["hkl"], npz[f"fw0_{k}_hkl"])
                    and np.array_equal(want[k]["f"], npz[f"fw0_{k}_data"])
                    and np.array_equal(want[k]["sigma"], npz[f"fw0_{k}_sigma"])
                    if f"fw0_{k}_hkl" in npz else want[k] is None
                    for k in ("F", "Fanom", "dano")
                ) and want["n_rejected"] == calls[0]["n_rejected"]
                report.check(same, f"{name}: DIALS' truncate rerun reproduces the capture")
            cases.append({
                "name": f"{name} {label}", "unit_cell": cell, "space_group_hall": hall,
                "anomalous": anom, "min_reflections": min_refl, "fallback_to_flat_prior": fallback,
                "hkl": np.asarray(hkl).tolist(), "intensity": np.asarray(data).tolist(),
                "sigma": np.asarray(sigma).tolist(),
            })
            wants.append(want)
    result = subprocess.run([str(args.example)], input=json.dumps(cases), capture_output=True,
                            text=True, check=True)
    gots = json.loads(result.stdout)
    for case, want, got in zip(cases, wants, gots):
        name = case["name"]
        if "error" in want or "error" in got:
            report.check("error" in want and "error" in got, f"{name}: both fail",
                         f"DIALS {want.get('error')!r}, quicken {got.get('error')!r}")
            continue
        method = "flat_prior" if want["flat"] else "french_wilson"
        report.check(got["method"] == method, f"{name}: method", got["method"])
        report.check(got["n_rejected"] == want["n_rejected"], f"{name}: rejected count",
                     f"{got['n_rejected']} vs {want['n_rejected']}")
        for k, label in (("F", "F"), ("Fanom", "F(+/-)"), ("dano", "DANO")):
            report.arrays(f"{name}: {label}", want[k], got[k])
    print(f"{len(cases)} cases; {report.values - report.inexact} of {report.values} values "
          f"bit-identical")
    if report.failures:
        print(f"{len(report.failures)} of {report.checks} checks FAILED")
        sys.exit(1)
    print(f"all {report.checks} checks passed")


if __name__ == "__main__":
    main()

"""Extract xia2's decisions from baseline runs (docs/quicken-xia2-plan.md §5).

Run in DIALS Python:

    extract.py RUN_DIR [RUN_DIR ...] [--json OUT.json]

Each RUN_DIR is a ``run_baselines.sh`` output (``<ID>-default`` or ``<ID>-p1``). Per
run this reads xia2's working directories and logs, and prints one Markdown row per
run plus table 1. Recorded per sweep: the blank regions (``*_blanks.json``), the beam
centre before and after ``dials.search_beam_position``, and every ``dials.index``
run; per run: the resolution limits, the space group, the cell, table 1 (overall and
outer shell from ``dials.merge``), wall time and peak RSS.
"""

import argparse
import glob
import json
import os
import re

from dxtbx.model.experiment_list import ExperimentListFactory


def centre_px(path):
    out = []
    for e in ExperimentListFactory.from_json_file(path, check_format=False):
        p = e.detector[0]
        c = p.millimeter_to_pixel(p.get_beam_centre(e.beam.get_s0()))
        out.append([round(v, 2) for v in c])
    return out


def step(path):
    m = re.match(r"(\d+)_", os.path.basename(path))
    return int(m.group(1)) if m else -1


def latest(pattern):
    """The file matching pattern with the highest xia2 step number."""
    files = [f for f in glob.glob(pattern) if step(f) >= 0]
    return max(files, key=step) if files else None


def index_runs(index_dir):
    """Every dials.index run of a sweep: step, method, indexed count, RMSDs."""
    runs = []
    for log in sorted(glob.glob(os.path.join(index_dir, "*_dials.index.log")), key=step):
        text = open(log).read()
        m = re.search(r"indexing\.method=(\w+)", text) or re.search(
            r"^\s*method\s*=\s*(fft3d|fft1d|real_space_grid_search)", text, re.M
        )
        rows = re.findall(
            r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text
        )
        last = rows[-1] if rows else None
        runs.append(
            {
                "step": step(log),
                "method": m.group(1) if m else None,
                "indexed": int(last[1]) if last else None,
                "rmsd": [float(x) for x in last[2:]] if last else None,
            }
        )
    return runs


def merge_table(log):
    """Table 1 (overall, low, high) from a dials.merge log."""
    t = {}
    if not log:
        return t
    text = open(log).read()
    block = text[text.rfind("Overall    Low     High") :]
    for line in block.splitlines()[1:40]:
        m = re.match(r"(.+?)\s{2,}([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$", line)
        if m:
            t[m.group(1).strip()] = [float(m.group(i)) for i in (2, 3, 4)]
    return t


def time_file(path):
    wall = rss = None
    for line in open(path):
        if "Elapsed (wall clock)" in line:
            v = line.rsplit(" ", 1)[1].strip().split(":")
            wall = sum(float(x) * 60**i for i, x in enumerate(reversed(v)))
        if "Maximum resident" in line:
            rss = int(line.rsplit(" ", 1)[1])
    return wall, rss


def extract(run):
    r = {"run": os.path.basename(os.path.normpath(run))}
    stdout = open(os.path.join(run, "stdout.txt")).read()
    r["space_group"] = (re.findall(r"Most likely space group: (.+)", stdout) or [None])[-1]
    cell = re.findall(r"Overall:\s+" + r"\s+".join([r"([\d.]+)"] * 6), stdout)
    r["cell"] = [float(x) for x in cell[-1]] if cell else None
    r["resolution"] = {
        s: float(d) for s, d in re.findall(r"Resolution for sweep (\S+): ([\d.]+)", stdout)
    }
    r["wall_s"], r["peak_rss_kb"] = time_file(os.path.join(run, "time.txt"))
    sweeps = []
    for d in sorted(glob.glob(os.path.join(run, "DEFAULT", "*", "SWEEP*"))):
        if not os.path.isdir(d):
            continue
        idx = os.path.join(d, "index")
        s = {"sweep": os.path.basename(d)}
        b = latest(os.path.join(idx, "*_blanks.json"))
        if b:
            s["blank_regions"] = json.load(open(b)).get("strong", {}).get("blank_regions")
        imp = os.path.join(idx, f"{os.path.basename(d)}_import.expt")
        opt = latest(os.path.join(idx, "*_optimised.expt"))
        if os.path.exists(imp):
            s["header_px"] = centre_px(imp)[0]
        if opt:
            s["searched_px"] = centre_px(opt)[0]
        s["index_runs"] = index_runs(idx)
        sweeps.append(s)
    r["sweeps"] = sweeps
    scale = os.path.join(run, "DEFAULT", "scale")
    r["table1"] = merge_table(latest(os.path.join(scale, "*_dials.merge.log")))
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--json")
    a = p.parse_args()
    rows = [extract(run) for run in a.runs]
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    print(
        "| Run | Space group | Cell | d_min per sweep (Å) | Blank regions | "
        "Search moved (px) | dials.index methods | Wall (s) | Peak RSS (GB) |"
    )
    print("|---|---|---|---|---|---|---|---:|---:|")
    for r in rows:
        shifts, blanks, methods = [], [], []
        for s in r["sweeps"]:
            if "header_px" in s and "searched_px" in s:
                h, o = s["header_px"], s["searched_px"]
                shifts.append(f"{((h[0] - o[0]) ** 2 + (h[1] - o[1]) ** 2) ** 0.5:.2f}")
            blanks.append(str(s.get("blank_regions")))
            methods.append("+".join(str(x["method"]) for x in s["index_runs"]))
        cell = " ".join(f"{x:g}" for x in r["cell"]) if r["cell"] else ""
        res = ", ".join(f"{v:g}" for v in r["resolution"].values())
        print(
            f"| {r['run']} | {r['space_group']} | {cell} | {res} | {'; '.join(blanks)} | "
            f"{', '.join(shifts)} | {'; '.join(methods)} | {r['wall_s']:.0f} | "
            f"{r['peak_rss_kb'] / 1e6:.1f} |"
        )
    print()
    print("Table 1, overall / outer shell (dials.merge):")
    print()
    print("| Run | d_min | CC½ | Completeness | Multiplicity | I/σ | Rpim(I) |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        t = r["table1"]

        def f(k):
            return " / ".join(f"{t[k][i]:g}" for i in (0, 2)) if k in t else ""

        d = f"{t['High resolution limit'][0]:g}" if "High resolution limit" in t else ""
        print(
            f"| {r['run']} | {d} | {f('CC half')} | {f('Completeness')} | "
            f"{f('Multiplicity')} | {f('I/sigma')} | {f('Rpim(I)')} |"
        )


if __name__ == "__main__":
    main()

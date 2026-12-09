#!/usr/bin/env python3
"""Compare quicken scale's timing report against the DIALS reference run-1 logs.

Usage: compare_scale_timing.py <fixtures-dir> <timing-dir>

`<fixtures-dir>` is the parity bundle (e.g. /home/nickd/quicken-parity/fixtures);
`<timing-dir>` holds the quicken timing reports, one subdirectory per fixture
(e.g. scratch/timing/<fixture>/timing.json). For each fixture with both, prints
a side-by-side table:

  - quicken: wall (command start -> output write), peak RSS (Linux only),
    per-stage breakdown and machine/SIMD details from timing.json
  - DIALS: wall from run-1.time (`/usr/bin/time -v`, wrapped in the
    `scale_pal.py run` harness), peak RSS, user/sys time, and the internal
    totals from run-1/scale.log ("Total time taken" and per-refinement times)

Caveats carried through the output:
  - DIALS wall includes `scale_pal.py` startup and checkpoint dumping; the
    like-for-like comparison for quicken wall is DIALS' internal "Total time
    taken" (plus refinement times, which are a subset of the internal total).
  - DIALS ran on a PAL 20-CPU worker (see docs/quicken-scale-parity.md);
    quicken ran on this machine. Speed comparisons across machines are
    indicative, not a controlled measurement.
  - DIALS logs report experiments/crystals; quicken reports input pairs and
    observations; identical in these fixtures, reported as-is.
"""

import json
import re
import sys
from pathlib import Path

PAIRWISE = ["ccp", "helsinki", "ccp-error-fit", "helsinki-error-fit"]


def parse_time_file(path):
    """Parse run-1.time (/usr/bin/time -v) -> dict."""
    text = Path(path).read_text()
    out = {}

    def grab(pat):
        m = re.search(pat, text)
        return m.group(1) if m else None

    m = grab(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (.+)")
    if m:
        if ":" in m:
            parts = m.strip().split(":")
            s = 0.0
            for p in parts:
                s = s * 60 + float(p)
            out["wall_seconds"] = s
        else:
            out["wall_seconds"] = float(m.strip())
    m = grab(r"Maximum resident set size \(kbytes\): (\d+)")
    if m:
        out["max_rss_mb"] = int(m) / 1024.0
    m = grab(r"User time \(seconds\): ([0-9.]+)")
    if m:
        out["user_seconds"] = float(m)
    m = grab(r"System time \(seconds\): ([0-9.]+)")
    if m:
        out["sys_seconds"] = float(m)
    return out


def parse_scale_log(path):
    """Parse run-1/scale.log -> {total_seconds, refinements[float]}."""
    text = Path(path).read_text()
    refinements = [float(m) for m in re.findall(r"Time taken for refinement ([0-9.]+)", text)]
    m = re.search(r"Total time taken: ([0-9.]+)s", text)
    total = float(m.group(1)) if m else None
    return {"total_seconds": total, "refinements": refinements}


def fmt_s(s):
    return f"{s:.2f}s" if s is not None else "—"


def fmt_mb(mb):
    return f"{mb:.1f} MB" if mb is not None else "—"


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    fixtures = Path(sys.argv[1])
    timing = Path(sys.argv[2])

    names = sorted(p.name for p in fixtures.iterdir() if p.is_dir())
    if not names:
        print(f"no fixtures found in {fixtures}", file=sys.stderr)
        return 2

    rows = []
    for name in names:
        fast = timing / name / "timing.json"
        time_file = fixtures / name / "run-1.time"
        scale_log = fixtures / name / "run-1" / "scale.log"
        if not fast.exists():
            print(f"=== {name} — quicken timing report not found at {fast} (skipped)")
            continue
        if not time_file.exists():
            print(f"=== {name} — run-1.time not found in {fixtures / name} (skipped)")
            continue
        q = json.loads(fast.read_text())
        t = parse_time_file(time_file)
        d = parse_scale_log(scale_log) if scale_log.exists() else {}
        rows.append((name, q, t, d))

    if not rows:
        print("no fixtures had both a quicken timing report and a DIALS reference")
        return 1

    for name, q, t, d in rows:
        print(f"=== {name} ===")
        print(f"  quicken   wall {q['wall_seconds']:.2f}s   peak RSS {fmt_mb(q.get('peak_rss_mb'))}"
              f"   machine: {q['machine']['arch']} ({q['machine']['cpu'] or '?'})"
              f"   simd {q['simd']}")
        print(f"  quicken   data: {q['data']['n_input_pairs']} pairs,"
              f" {q['data']['n_datasets']} datasets, {q['data']['n_observations']} observations")
        print(f"  DIALS     wall {fmt_s(t.get('wall_seconds'))}"
              f"   peak RSS {fmt_mb(t.get('max_rss_mb'))}"
              f"   user {fmt_s(t.get('user_seconds'))} sys {fmt_s(t.get('sys_seconds'))}")
        refine = d.get("refinements", [])
        total = d.get("total_seconds")
        refine_sum = sum(refine) if refine else None
        print(f"  DIALS     scale.log: total {fmt_s(total)}"
              + (f"  refinements {fmt_s(refine_sum)} ({', '.join(f'{r:.2f}' for r in refine)}s)" if refine else ""))
        wall = t.get("wall_seconds")
        qwall = q["wall_seconds"]
        print(f"  delta wall: quicken / DIALS(wall incl. harness) = {qwall / wall:.2f}x" if wall else "")
        if total:
            print(f"  delta wall: quicken / DIALS(internal total)   = {qwall / total:.2f}x")
        stage_sum = sum(s["seconds"] for s in q["stages"])
        print(f"  quicken stages ({len(q['stages'])}): sum {stage_sum:.2f}s, peak RSS {fmt_mb(q.get('peak_rss_mb'))}")
        for s in q["stages"]:
            pct = 100.0 * s["seconds"] / stage_sum if stage_sum else 0.0
            print(f"    {s['name']:16s} {s['seconds']:8.3f}s  {pct:5.1f}%")
        print()

    print("Caveats:")
    print("  - DIALS wall wraps the scale_pal.py harness (interpreter startup + checkpoint")
    print("    dumping); the like-for-like wall comparison is against DIALS' internal")
    print("    'Total time taken' (a subset of the run-1.time wall).")
    print("  - DIALS ran on a PAL 20-CPU worker (see docs/quicken-scale-parity.md);")
    print("    quicken ran on this machine. Speeds are indicative, not controlled.")
    print("  - quicken peak RSS is Linux-only (/proc/self/status VmHWM); null elsewhere.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

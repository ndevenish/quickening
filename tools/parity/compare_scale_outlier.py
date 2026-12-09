"""Compare the Quickening outlier-rejection masks to the DIALS capture (5a).

Usage: compare_scale_outlier.py <cap5a-dir> <scale_outlier-binary>

For each captured pass, runs the Quickening `scale_outlier` example on the
pass input and compares every emitted outlier mask to the DIALS-captured mask
for that pass. Masks are compared as sets of (pair, source_row) keys. Reports
a per-mask summary and the first mismatch, if any.
"""

import json
import os
import subprocess
import sys


def keys(mask):
    return sorted(tuple(x) for x in mask)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    cap, ex = sys.argv[1], sys.argv[2]
    totals = {}
    first_mismatch = None
    for f in sorted(os.listdir(cap)):
        if not f.endswith("-input.json"):
            continue
        idx = f.replace("-input.json", "")
        d = json.load(open(os.path.join(cap, idx + ".json")))
        out = subprocess.run([ex, os.path.join(cap, f)], capture_output=True, text=True)
        if out.returncode != 0:
            sys.exit(f"ERROR {idx}: {out.stderr}")
        q = json.loads(out.stdout)
        for mask, qm in q.items():
            if mask not in d or not isinstance(qm, list):
                continue
            qk, dk = keys(qm), keys(d[mask])
            n, m = totals.get(mask, (0, 0))
            totals[mask] = (n + 1, m + (qk != dk))
            if qk != dk and first_mismatch is None:
                first_mismatch = (
                    idx, mask, d["scope"],
                    sorted(set(qk) - set(dk)), sorted(set(dk) - set(qk)),
                )
    for mask, (n, m) in sorted(totals.items()):
        print(f"{mask}: {n - m}/{n} passes match")
    if first_mismatch:
        idx, mask, scope, qonly, donly = first_mismatch
        print(
            f"FIRST MISMATCH {mask} at pass {idx} (scope={scope}): "
            f"quickening-only={qonly} dials-only={donly}"
        )
        sys.exit(1)
    print("All emitted masks match the DIALS capture.")


if __name__ == "__main__":
    main()

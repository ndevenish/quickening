"""Plot `quicken screen output.cells=... cell.histogram=True`: the pooled 1/d histogram
over its smooth background, with each candidate's powder lines (docs/indexing.md §2.4).

    python tools/plot_cells.py cells.json [-o cells.png] [--d-min 4]

Needs matplotlib (e.g. DIALS' `dials.python`).
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cells", help="output.cells JSON")
    ap.add_argument("-o", "--output", default="cells.png")
    ap.add_argument("--d-min", type=float, help="plot up to this resolution (Å)")
    ap.add_argument("--rebin", type=int, default=4, help="merge this many histogram bins")
    a = ap.parse_args()
    r = json.load(open(a.cells))
    h = r.get("histogram")
    if h is None:
        raise SystemExit(
            f"{a.cells}: no histogram (status {r['status']}); "
            "rerun screen with cell.histogram=True"
        )
    lines = {x["name"]: x for x in h["lines"]}
    q_hi = 1 / a.d_min if a.d_min else h["q_range"][1]
    keep = [i for i, q in enumerate(h["q"]) if q <= q_hi]
    q, ratio = [], []
    for k in range(0, len(keep) - a.rebin + 1, a.rebin):
        idx = keep[k : k + a.rebin]
        q.append(sum(h["q"][i] for i in idx) / len(idx))
        bg = sum(h["background"][i] for i in idx)
        ratio.append(sum(h["count"][i] for i in idx) / max(bg, 1e-9))
    # The histogram has the given candidates' lines, not the decoys'.
    cands = [c for c in r["candidates"] if c["name"] in lines]
    fig, axes = plt.subplots(
        len(cands) + 1,
        1,
        sharex=True,
        figsize=(12, 2.2 + 1.0 * len(cands)),
        gridspec_kw={"height_ratios": [4] + [1] * len(cands)},
    )
    axes[0].plot(q, ratio, lw=0.6, color="k")
    axes[0].axhline(1, color="0.6", lw=0.5)
    axes[0].set_ylabel("spots / background")
    axes[0].set_title(r["summary"], fontsize=9)
    for lo, hi in h["q_excluded"]:
        if lo < q_hi:
            for ax in axes:
                ax.axvspan(lo, min(hi, q_hi), color="0.9", lw=0)
    axes[0].set_xlim(h["q_range"][0], q_hi)
    for ax, c in zip(axes[1:], cands):
        lq = [x for x in lines[c["name"]]["q"] if x <= q_hi]
        ax.vlines(
            lq, 0, 1, lw=0.3, alpha=0.6, color="tab:blue"
        )
        ax.set_yticks([])
        post = c["posterior"]
        ax.set_ylabel(
            f"{c['name']}\nln LR {c['ln_lr']:.0f}"
            + (f"\np {post:.2f}" if post is not None else ""),
            rotation=0,
            ha="right",
            va="center",
            fontsize=8,
        )
    axes[-1].set_xlabel("1/d (Å⁻¹), at the best candidate's fitted geometry")
    fig.tight_layout()
    fig.savefig(a.output, dpi=150)
    print(f"Wrote {a.output}")


if __name__ == "__main__":
    main()

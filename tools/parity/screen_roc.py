"""Hit-classification ROC for `quicken screen` (docs/validation.md §3).

Usage: libtbx.python screen_roc.py TABLE.csv IMPORTED.expt STRONG.refl INDEXED.expt [MIN_SPOTS]

Ground truth: an image is a hit if `dials.ssx_index` indexed it (INDEXED.expt). Scores:
each numeric column of quicken's table (CSV), and DIALS' per-image strong-spot count
from `dials.find_spots` (STRONG.refl, experiments in IMPORTED.expt). Reports the AUC of
each score and the confusion matrix of the `n_spots >= MIN_SPOTS` (default 30) proxy for
quicken and for DIALS. Prints JSON.
"""

import json
import sys

import numpy as np
import pandas as pd
from dials.array_family import flex
from dxtbx.model.experiment_list import ExperimentListFactory


def images_of(expts):
    """1-based image number of each experiment (still sequences: one image each)."""
    return [e.scan.get_image_range()[0] for e in expts]


def auc(score, truth):
    """Area under the ROC curve (Mann-Whitney U with average ranks for ties)."""
    score = np.asarray(score, float)
    truth = np.asarray(truth, bool)
    score = np.where(np.isnan(score), -np.inf, score)
    ranks = pd.Series(score).rank(method="average").to_numpy()
    n_pos, n_neg = truth.sum(), (~truth).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[truth].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def confusion(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
    }


def main():
    table, imported, strong, indexed, *rest = sys.argv[1:]
    min_spots = int(rest[0]) if rest else 30
    t = pd.read_csv(table).set_index("image").sort_index()
    imported = ExperimentListFactory.from_json_file(imported, check_format=False)
    indexed = ExperimentListFactory.from_json_file(indexed, check_format=False)
    images = images_of(imported)
    hits = set(images_of(indexed))
    refl = flex.reflection_table.from_file(strong)
    counts = np.bincount(np.array(refl["id"]), minlength=len(imported))
    dials_n = pd.Series(counts, index=images).reindex(t.index).fillna(0)
    truth = np.array([i in hits for i in t.index])
    out = {
        "n_images": int(len(t)),
        "n_indexed": int(truth.sum()),
        "auc": {f"quicken.{c}": auc(t[c], truth) for c in t.columns},
        f"quicken.n_spots>={min_spots}": confusion(t["n_spots"] >= min_spots, truth),
        f"dials.n_spots>={min_spots}": confusion(dials_n >= min_spots, truth),
        "proxy_agreement": float(
            ((t["n_spots"] >= min_spots) == (dials_n >= min_spots)).mean()
        ),
        "spearman_n_spots": float(t["n_spots"].corr(dials_n, method="spearman")),
    }
    out["auc"]["dials.n_spots"] = auc(dials_n, truth)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

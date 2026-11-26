"""Photo-level bootstrap 95 % intervals for the perception metrics on the locked test set.

The test set is small (26 clean / 101 full photos), so a point value such as
detector AP 0.795 says little about its uncertainty. Photos (not cells) are
resampled with replacement, because the cells of one photo are correlated.
The point values reproduce results/test/test_models.json.

Reads  data/processed/test_episodes_ov2.npz, data/processed/test_clean.json
Writes results/test/test_ci.json
Usage: python scripts/test_ci.py [--n-boot 2000] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar import metrics as M  # noqa: E402
from sar.env import EpisodeData  # noqa: E402


def metric_set(prior, det, labels) -> dict:
    yb = (labels > 0).ravel()
    return {
        "overview_within_image_auc": M.within_image_auc(prior, labels),
        "overview_recall_at_8": M.recall_at_k(prior, labels, 8),
        "overview_found_at_8": M.found_at_k(prior, labels, 8),
        "detector_ap": float(average_precision_score(yb, det.ravel())),
        "detector_roc_auc": float(roc_auc_score(yb, det.ravel())),
    }


def bootstrap(prior, det, labels, n_boot: int, rng) -> dict:
    point = metric_set(prior, det, labels)
    n = len(labels)
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if (labels[idx] > 0).sum() == 0:
            continue
        for k, v in metric_set(prior[idx], det[idx], labels[idx]).items():
            draws[k].append(v)
    out = {}
    for k, v in point.items():
        lo, hi = np.nanpercentile(draws[k], [2.5, 97.5])
        out[k] = {"value": round(v, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=REPO / "data/processed/test_episodes_ov2.npz")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = EpisodeData.load(args.episodes)
    clean = set(json.loads((REPO / "data/processed/test_clean.json").read_text())["test_clean"])
    is_clean = np.array([str(i) in clean for i in d.ids])
    labels = d.cell_people
    rng = np.random.default_rng(args.seed)

    res = {"method": f"photo-level bootstrap, {args.n_boot} resamples, percentile 95% CI", "seed": args.seed}
    for part, mask in (("clean", is_clean), ("all", np.ones(len(d.ids), bool))):
        res[part] = {"n_photos": int(mask.sum()),
                     **bootstrap(d.prior_logit[mask], d.det_logit[mask], labels[mask], args.n_boot, rng)}
    out = REPO / "results/test/test_ci.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

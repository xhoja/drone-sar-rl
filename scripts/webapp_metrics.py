#!/usr/bin/env python3
"""Headline numbers for the web app (landing + about page) -> webapp/metrics.json.

Everything is recomputed from committed results, cross-validation (out-of-fold, unseen sites) next to
the locked test set of notebook 06:
  models : overview prior (within-image and pooled ROC-AUC, recall@8), cell detector and block detector
           (ROC-AUC, AP, accuracy, balanced accuracy, recall, false-positive rate, and the accuracy of
           answering "no person" everywhere, which shows why accuracy misleads at 3-10 % positives)
  search : share of people found per strategy at batteries 16 / 24 / 32 (CV folds 1-4; test full / clean)
  sard   : second dataset (notebooks 08-08b): zero-shot transfer, then recalibrated and fine-tuned detectors,
           all judged on the 42 held-out SARD video blocks (results/sard/adapt/)

    python scripts/webapp_metrics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.env import EpisodeData  # noqa: E402

LEVELS = (16, 24, 32)
STRATS = ["lawnmower", "greedy_distance", "greedy_posterior", "rollout", "ppo", "oracle"]


def r3(x):
    return round(float(x), 3)


def labels(d, m):
    return (d.cell_people[m] > 0).reshape(int(m.sum()), -1).astype(int)


def classifier(y, z, pred):
    y1, z1, p1 = y.ravel(), z.ravel(), pred.ravel()
    tpr = (p1 & (y1 == 1)).sum() / (y1 == 1).sum()
    tnr = (~p1 & (y1 == 0)).sum() / (y1 == 0).sum()
    return {"n": int(len(y1)), "positive_rate": r3(y1.mean()), "roc_auc": r3(roc_auc_score(y1, z1)),
            "ap": r3(average_precision_score(y1, z1)), "accuracy": r3((p1 == y1).mean()),
            "balanced_accuracy": r3((tpr + tnr) / 2), "recall": r3(tpr), "fpr": r3(1 - tnr),
            "accuracy_all_negative": r3(1 - y1.mean())}


def sard() -> dict:
    """SARD (second dataset): perception + search per detector variant on the held-out test blocks."""
    ad = REPO / "results" / "sard" / "adapt"
    a = json.loads((ad / "summary.json").read_text())
    zs = json.loads((REPO / "results" / "sard" / "summary.json").read_text())["framings"]["native"]
    t = pd.read_csv(ad / "search_table.csv")
    t = t[t.detector == "cnn"]
    variants = ["zero_shot", "recal", "finetune"]
    perc = {p["variant"]: {"ap": r3(p["ap"]), "roc_auc": r3(p["roc_auc"]), "recall": r3(p["recall"]), "fpr": r3(p["fpr"])}
            for p in a["perception"]}
    search = {v: {pol: [r3(t[(t.variant == v) & (t.policy == pol) & (t.level == L)].share.iloc[0]) for L in LEVELS]
                  for pol in ("lawnmower", "greedy_posterior", "greedy_distance", "ppo", "oracle")} for v in variants}
    gain = {g["variant"]: {"gain": r3(g["gain"]), "ci": [r3(g["ci_lo"]), r3(g["ci_hi"])]}
            for g in a["gain_vs_zero_shot"] if g["policy"] == "ppo" and g["level"] == 32}
    return {"variants": variants, "perception": perc, "search": search, "ppo_gain_b32": gain,
            "data": {"frames": zs["units"], "people": zs["people"], "blocks": zs["blocks"],
                     "split_blocks": {k: len(a["split"][k]) for k in ("train", "calib", "test")},
                     "test_frames": a["perception"][0]["test_frames"]},
            "zero_shot_overview_within_auc": r3(zs["perception"]["overview_within_image_auc"]["value"])}


def main() -> None:
    pool = EpisodeData.load(REPO / "data" / "processed" / "episodes_ov2.npz")
    test = EpisodeData.load(REPO / "data" / "processed" / "test_episodes_ov2.npz")
    clean = set(test.meta["clean_ids"])
    sets = {"cv": (pool, np.ones(len(pool), bool)),
            "test_clean": (test, np.isin(test.ids.astype(str), list(clean))),
            "test_full": (test, np.ones(len(test), bool))}
    blk_src = {"cv": REPO / "results" / "block_detector" / "blk_r18" / "oof.npz",
               "test_clean": REPO / "data" / "processed" / "test_blocks.npz", "test_full": REPO / "data" / "processed" / "test_blocks.npz"}
    models = {"overview": {}, "detector": {}, "block_detector": {}}
    for name, (d, m) in sets.items():
        y = labels(d, m)
        z = d.prior_logit[m].reshape(y.shape)
        within = [roc_auc_score(a, b) for a, b in zip(y, z) if 0 < a.sum() < len(a)]
        top8 = np.take_along_axis((d.cell_people[m] > 0).reshape(y.shape[0], -1), np.argsort(-z, 1)[:, :8], 1)
        people = d.cell_people[m].reshape(y.shape[0], -1)
        rec8 = np.take_along_axis(people, np.argsort(-z, 1)[:, :8], 1).sum() / max(people.sum(), 1)
        models["overview"][name] = {"within_image_roc_auc": r3(np.mean(within)), "pooled_roc_auc": r3(roc_auc_score(y.ravel(), z.ravel())),
                                    "precision_at_8": r3(top8.mean()), "people_in_top8_cells": r3(rec8)}
        zd = d.det_logit[m].reshape(y.shape)
        models["detector"][name] = classifier(y, zd, zd >= d.det_thr[m][:, None])
        b = np.load(blk_src[name])
        pos = {str(i): k for k, i in enumerate(b["ids"])}
        j = [pos[str(i)] for i in d.ids[m]]
        zb = b["logits_calibrated"][j].reshape(len(j), -1)
        cp = d.cell_people[m] > 0
        R, C = cp.shape[1:]
        yb = cp.reshape(len(j), R // 2, 2, C // 2, 2).any((2, 4)).reshape(len(j), -1).astype(int)
        models["block_detector"][name] = classifier(yb, zb, zb >= 0)

    # search: share of people found (photos with people), PPO = mean over its seeds per photo
    cvb = pd.read_csv(REPO / "results" / "rl_ov2" / "baselines_episodes.csv.gz")
    cvb = cvb[(cvb.fold >= 1) & (cvb.n_people > 0) & (cvb.detector == "cnn")]
    cvp = pd.concat([pd.read_csv(f) for f in (REPO / "results" / "rl_ov2" / "final_ppo").glob("fold*_seed*/episodes.csv.gz")])
    tb = pd.read_csv(REPO / "results" / "test" / "baselines_test.csv.gz")
    tb = tb[(tb.n_people > 0) & (tb.detector == "cnn")]
    tp = pd.concat([pd.read_csv(f) for f in (REPO / "results" / "test" / "rl" / "final_ppo_all").glob("fold5_seed*/episodes.csv.gz")])
    tp = tp[tp.n_people > 0]

    def table(base, ppo, keep=None):
        if keep is not None:
            base, ppo = base[base.image_id.isin(keep)], ppo[ppo.image_id.isin(keep)]
        out = {}
        for s in STRATS:
            src = ppo.groupby(["image_id", "level"]).share_found.mean().reset_index() if s == "ppo" else base[base.policy == s]
            out[s] = [r3(src[src.level == L].share_found.mean()) for L in LEVELS]
        return out

    search = {"levels": list(LEVELS), "cv": table(cvb, cvp), "test_full": table(tb, tp), "test_clean": table(tb, tp, clean),
              "n_photos": {"cv": int(cvb.image_id.nunique()), "test_full": int(tb.image_id.nunique()),
                           "test_clean": int(tb[tb.image_id.isin(clean)].image_id.nunique())}}
    v3 = json.loads((REPO / "results" / "test" / "v3_summary.json").read_text())["main"]
    a3 = {r["policy"].replace("A3 ", ""): [r3(r["B16"]), r3(r["B24"]), r3(r["B32"])] for r in v3["full"] if r["policy"].startswith("A3")}
    out = {"sard": sard(),
           "models": models, "search": search, "a3_test_full": a3,
           "a3_cv": {"greedy_posterior": [0.713, 0.769, 0.782], "ppo_fa": [0.722, 0.781, 0.804], "distilled+ppo": [0.724, 0.800, 0.814]},
           "data": {"pool_photos": int(len(pool)), "test_photos": int(len(test)), "test_people": int(test.n_people.sum()),
                    "clean_test_photos": len(clean), "grid": [6, 8], "duplicates_found": 75},
           "notes": {"a3_cv": "notebook 05c, folds 1-4, Holm-significant; test: same sign, not significant after Holm (06 §11)",
                     "test_prior": "mean of 7 of the 15 overview fold models (8 checkpoints never saved)"}}
    (REPO / "webapp" / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out["search"][k]["ppo"] for k in ("cv", "test_full", "test_clean")}),
          "| detector test_clean", out["models"]["detector"]["test_clean"]["roc_auc"])


if __name__ == "__main__":
    main()

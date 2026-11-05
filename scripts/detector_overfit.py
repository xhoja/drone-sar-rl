#!/usr/bin/env python3
"""Generalisation gap of the cell detector: training-fold AP vs early-stopping AP vs held-out AP.

For each experiment tag and outer fold k, the saved fold model (Drive checkpoints/detector/<tag>/fold<k>.pt)
scores three cell sets, all with the same class mix (every positive + 4,000 random negatives) so the
average precisions are comparable (AP depends on the share of positives):

  train  the three training folds (cells the model was fitted on)
  inner  the early-stopping fold (k+1) mod 5 (used to pick the epoch, never fitted on)
  outer  fold k (never used for any decision), taken from the saved out-of-fold scores

train - inner = memorisation; inner - outer = optimism of early stopping + site shift.
Also reports the full-prevalence outer AP. Writes results/detector/overfit.json.

    python scripts/detector_overfit.py --ckpt-dir /content/drive/MyDrive/drone-sar-rl/checkpoints/detector
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.detector import DetectorConfig, make_model, predict_logits  # noqa: E402

K, ROWS, COLS = 5, 6, 8


def matched(z, y, n_neg, rng, draws=1):
    """AP / ROC-AUC on all positives + n_neg random negatives (mean over draws)."""
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    ap, auc = [], []
    for _ in range(draws):
        i = np.concatenate([pos, rng.choice(neg, size=min(n_neg, len(neg)), replace=False)])
        ap.append(average_precision_score(y[i], z[i]))
        auc.append(roc_auc_score(y[i], z[i]))
    return float(np.mean(ap)), float(np.mean(auc))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--tags", nargs="+", default=["r18_centre", "r18_overlap25", "r18_soft", "r18_soft_focal_hn"])
    ap.add_argument("--neg", type=int, default=4000)
    ap.add_argument("--data", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--results", type=Path, default=REPO / "results" / "detector")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    cells = pd.read_csv(args.data / "cells.csv")
    cells = cells[cells.split == "train"].sort_values(["image_id", "row", "col"]).reset_index(drop=True)
    paths = np.array([str(args.data / p) for p in cells.path])
    y = cells.overlap25.values > 0
    fold = cells.fold.values
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + ("" if device.type == "cuda" else
          "  WARNING: no GPU - each fold takes ~30 min on CPU instead of ~1 min; switch the runtime to T4"), flush=True)
    out = {"neg_per_set": args.neg, "target": "overlap25 > 0", "tta": not args.no_tta, "tags": {}}
    for tag in args.tags:
        m = json.loads((args.results / tag / "metrics.json").read_text())
        oof = np.load(args.results / tag / "oof.npz", allow_pickle=True)["logits"].reshape(-1)
        cfg = DetectorConfig(**{k: v for k, v in m["config"].items() if k in DetectorConfig.__dataclass_fields__})
        rows = []
        for outer in range(K):
            inner = (outer + 1) % K
            ck = args.ckpt_dir / tag / f"fold{outer}.pt"
            done = args.ckpt_dir / tag / f"overfit_fold{outer}.json"  # per-fold result on Drive: reruns resume
            if done.exists():
                rows.append(json.loads(done.read_text()))
                print(f"  [{tag}] fold {outer}: restored from {done.name}", flush=True)
                continue
            if not ck.exists():
                print(f"  [{tag}] fold {outer}: no checkpoint at {ck}, skipped")
                continue
            rng = np.random.default_rng(100 + outer)
            tr = np.flatnonzero((fold != outer) & (fold != inner))
            inn = np.flatnonzero(fold == inner)
            te = np.flatnonzero(fold == outer)
            sub = {}
            for name, idx in (("train", tr), ("inner", inn)):
                pos, neg = idx[y[idx]], idx[~y[idx]]
                sub[name] = np.sort(np.concatenate([pos, rng.choice(neg, size=min(args.neg, len(neg)), replace=False)]))
            model = make_model(cfg, pretrained=False).to(device)
            model.load_state_dict(torch.load(ck, map_location=device)["state_dict"])
            r = {"outer": outer, "inner": inner}
            for name, idx in sub.items():
                print(f"  [{tag}] fold {outer}: scoring {len(idx)} {name} cells ...", flush=True)
                z = predict_logits(model, paths[idx], device, cfg.input_size, workers=args.workers, tta=not args.no_tta)
                r[f"{name}_ap"] = float(average_precision_score(y[idx], z))
                r[f"{name}_auc"] = float(roc_auc_score(y[idx], z))
                r[f"{name}_n_pos"] = int(y[idx].sum())
            r["outer_ap"], r["outer_auc"] = matched(oof[te], y[te], args.neg, rng, draws=50)
            r["outer_ap_full"] = float(average_precision_score(y[te], oof[te]))
            r["gap_train_inner"] = r["train_ap"] - r["inner_ap"]
            r["gap_inner_outer"] = r["inner_ap"] - r["outer_ap"]
            r["gap_train_outer"] = r["train_ap"] - r["outer_ap"]
            rows.append(r)
            done.write_text(json.dumps(r) + "\n")
            print(f"  [{tag}] fold {outer}: AP train {r['train_ap']:.3f}  inner {r['inner_ap']:.3f}  outer {r['outer_ap']:.3f} "
                  f"(full {r['outer_ap_full']:.3f}) | gap train-outer {r['gap_train_outer']:+.3f}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if rows:
            mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("outer", "inner") and not k.endswith("n_pos")}
            out["tags"][tag] = {"folds": rows, "mean": mean}
            print(f"  [{tag}] mean AP train {mean['train_ap']:.3f}  inner {mean['inner_ap']:.3f}  outer {mean['outer_ap']:.3f}")
    (args.results / "overfit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.results / 'overfit.json'}")


if __name__ == "__main__":
    main()

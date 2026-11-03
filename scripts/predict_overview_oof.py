#!/usr/bin/env python3
"""Rebuild the overview model's out-of-fold predictions from its five saved fold checkpoints.

Outer-fold model k predicts the photos of fold k (which it never saw), exactly as in training, and
cross-fitted Platt scaling is re-estimated. Used when the training session's result files were lost
(Colab disks are temporary) and by later notebooks that need the overview prior.

    python scripts/predict_overview_oof.py --tag reg_128 --size 128 96 --ckpt-dir /content/drive/MyDrive/drone-sar-rl/checkpoints/overview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar import metrics as M  # noqa: E402
from sar.overview import OverviewFCN, fit_platt, predict_logits, sigmoid  # noqa: E402

K = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="reg_128")
    ap.add_argument("--size", type=int, nargs=2, default=(128, 96))
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "overview")
    args = ap.parse_args()

    d = np.load(args.data / f"overviews_{args.size[0]}x{args.size[1]}.npz")
    keep = d["fold"] >= 0
    images, labels, ids, fold = d["images"][keep], d["labels"][keep], d["ids"][keep], d["fold"][keep]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.full(labels.shape, np.nan, np.float32)
    for k in range(K):
        ck = torch.load(args.ckpt_dir / args.tag / f"fold{k}.pt", map_location=device)
        model = OverviewFCN(labels.shape[1:], pretrained=False, dropout=ck["config"]["dropout"]).to(device)
        model.load_state_dict(ck["state_dict"])
        z[fold == k] = predict_logits(model, images[fold == k], device, tuple(ck["config"]["input_size"]))
    platt = [fit_platt(z[fold != f], labels[fold != f]) for f in range(K)]
    cal = z.copy()
    for f in range(K):
        cal[fold == f] = platt[f][0] * z[fold == f] + platt[f][1]
    out = args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "oof.npz", logits=z, logits_calibrated=cal, labels=labels, ids=ids, fold=fold)
    s = M.search_metrics(z, labels)
    print(f"[{args.tag}] rebuilt OOF from checkpoints: within-AUC {s['within_image_auc']:.3f}, recall@8 {s['recall_at_8']:.3f}, "
          f"ECE after Platt {M.ece(sigmoid(cal), labels):.3f} -> {out / 'oof.npz'}")


if __name__ == "__main__":
    main()

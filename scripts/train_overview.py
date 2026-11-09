#!/usr/bin/env python3
"""Train and evaluate the overview model with nested 5-fold site-grouped cross-validation.

Writes results/overview/<tag>/:
    oof.npz        out-of-fold logits (calibrated and raw), labels, ids, folds
    metrics.json   per-fold metrics, mean +- std over folds, pooled OOF metrics with cluster-bootstrap
                   95% CIs, centre-prior and random baselines (computed out-of-fold the same way),
                   cross-fitted Platt scaling and calibration error
and appends one row to results/runs.csv.

    python scripts/train_overview.py --size 128 96 --tag reg_128
    python scripts/train_overview.py --size 128 96 --tag naive_128 --naive
    python scripts/train_overview.py --size 128 96 --tag lc25_128 --train-frac 0.25
    # v2 (notebook 02b): labels = the search's "found" rule (cells holding >= 25% of a box), other backbones, TTA
    python scripts/train_overview.py --size 128 96 --tag ov25_r34 --labels overlap25 --arch resnet34 --tta
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar import metrics as M  # noqa: E402
from sar.overview import ARCHS, OverviewConfig, fit_platt, nested_cv, sigmoid  # noqa: E402
from sar.registry import log_run  # noqa: E402

K = 5
BUDGETS = (8, 12, 16)


def bundle(scores, labels):
    """Fold-free summary: search metrics + cluster-bootstrap CIs of the per-image metrics."""
    out = M.search_metrics(scores, labels, BUDGETS)
    for name, per in (("within_image_auc", M.per_image_auc(scores, labels)),
                      ("recall_at_8", M.per_image_recall_at_k(scores, labels, 8))):
        mean, lo, hi = M.cluster_bootstrap_ci(per)
        out[f"{name}_ci95"] = [lo, hi]
    return out


def per_fold(scores, labels, fold):
    rows = [M.search_metrics(scores[fold == f], labels[fold == f], BUDGETS) for f in range(K)]
    keys = rows[0].keys()
    return rows, {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, nargs=2, default=(128, 96), metavar=("W", "H"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--naive", action="store_true", help="no augmentation, dropout, smoothing or early stopping; 15 epochs")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--input-size", type=int, nargs=2, default=(512, 384))
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--arch", choices=ARCHS, default="resnet18")
    ap.add_argument("--labels", choices=("centre", "overlap25"), default="centre",
                    help="centre: person in the cell holding its box centre; overlap25: cells holding >= 25%% of the box "
                         "(the search environment's 'found' rule, read from episodes.npz)")
    ap.add_argument("--episodes", type=Path, default=REPO / "data" / "processed" / "episodes.npz")
    ap.add_argument("--tta", action="store_true", help="average out-of-fold logits over the 4 flips")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="save the 5 outer-fold models here (e.g. on Drive)")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "overview")
    args = ap.parse_args()

    cfg = OverviewConfig(input_size=tuple(args.input_size), pretrained=not args.no_pretrained, seed=args.seed,
                         arch=args.arch, tta_oof=args.tta)
    if args.naive:
        cfg.augment, cfg.dropout, cfg.label_smoothing, cfg.patience, cfg.max_epochs = False, 0.0, 0.0, 0, 15
    if args.max_epochs:
        cfg.max_epochs = args.max_epochs

    d = np.load(args.data / f"overviews_{args.size[0]}x{args.size[1]}.npz")
    keep = d["fold"] >= 0  # the test lockbox is never loaded into training or evaluation here
    images, labels, ids, fold = d["images"][keep], d["labels"][keep], d["ids"][keep], d["fold"][keep]
    if args.labels == "overlap25":
        from sar.env import EpisodeData

        ep = EpisodeData.load(args.episodes)
        pos = {str(i): k for k, i in enumerate(ep.ids)}
        missing = [i for i in ids.astype(str) if i not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} overview photos missing from {args.episodes}, e.g. {missing[:3]}")
        labels = ep.cell_people[[pos[i] for i in ids.astype(str)]].astype(np.int32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.tag}] overview {args.size[0]}x{args.size[1]} -> input {cfg.input_size} | {len(images)} photos | "
          f"device {device} | config {asdict(cfg)} | train_frac {args.train_frac}")

    t0 = time.time()
    ckpt = args.ckpt_dir / args.tag if args.ckpt_dir else None
    res = nested_cv(images, labels, fold, cfg, device, K, args.train_frac, ckpt_dir=ckpt)
    z = res["oof_logits"]

    # Cross-fitted Platt scaling: (a, b) for fold f is fitted on the OOF logits of the other folds,
    # so the calibration of every photo is estimated without that photo.
    platt = [fit_platt(z[fold != f], labels[fold != f]) for f in range(K)]
    z_cal = z.copy()
    for f in range(K):
        a, b = platt[f]
        z_cal[fold == f] = a * z[fold == f] + b

    # Baselines, out-of-fold: centre prior = cell frequency in the other folds; random = seeded noise.
    prior = np.zeros_like(z)
    for f in range(K):
        prior[fold == f] = (labels[fold != f] > 0).mean(axis=0)
    rand = np.random.default_rng(args.seed).random(z.shape).astype(np.float32)

    fold_rows, fold_summary = per_fold(z, labels, fold)
    result = {
        "tag": args.tag, "overview_size": list(args.size), "config": asdict(cfg), "train_frac": args.train_frac,
        "labels": args.labels,
        "n_photos": int(len(images)), "minutes": (time.time() - t0) / 60, "torch": torch.__version__, "device": str(device),
        "model": {"per_fold": fold_rows, "mean_std_over_folds": fold_summary, "pooled_oof": bundle(z, labels)},
        "centre_prior": {"mean_std_over_folds": per_fold(prior, labels, fold)[1], "pooled_oof": bundle(prior, labels)},
        "random": {"mean_std_over_folds": per_fold(rand, labels, fold)[1], "pooled_oof": bundle(rand, labels)},
        "calibration": {"method": "cross-fitted Platt scaling", "platt_a_b_per_fold": platt,
                        "ece_before": M.ece(sigmoid(z), labels), "ece_after": M.ece(sigmoid(z_cal), labels)},
        "folds": [{k: v for k, v in r.items() if k != "history"} | {"history": r["history"]} for r in res["folds"]],
    }
    out = args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    np.savez_compressed(out / "oof.npz", logits=z, logits_calibrated=z_cal, labels=labels, ids=ids, fold=fold)

    ms = fold_summary
    log_run({"stage": "overview", "tag": args.tag, "overview": f"{args.size[0]}x{args.size[1]}", "naive": args.naive,
             "train_frac": args.train_frac, "seed": args.seed,
             "within_auc_mean": ms["within_image_auc"][0], "within_auc_std": ms["within_image_auc"][1],
             "recall8_mean": ms["recall_at_8"][0], "recall8_std": ms["recall_at_8"][1],
             "pooled_auc_mean": ms["pooled_auc"][0],
             "mean_best_epoch": float(np.mean([r["best_epoch"] for r in res["folds"]])),
             "mean_final_train_loss": float(np.mean([r["final_train_loss"] for r in res["folds"]])),
             "ece_after": result["calibration"]["ece_after"], "minutes": result["minutes"]})

    p = result["centre_prior"]["mean_std_over_folds"]
    print(f"\n[{args.tag}] mean ± std over 5 outer folds")
    print(f"  {'':14s} {'within-AUC':>16s} {'recall@8':>16s} {'recall@12':>16s} {'pooled AUC':>16s}")
    for name, s in (("model", ms), ("centre prior", p), ("random", result["random"]["mean_std_over_folds"])):
        print(f"  {name:14s} " + " ".join(f"{s[k][0]:9.3f} ± {s[k][1]:.3f}" for k in
                                          ("within_image_auc", "recall_at_8", "recall_at_12", "pooled_auc")))
    c = result["model"]["pooled_oof"]
    print(f"  pooled OOF recall@8 {c['recall_at_8']:.3f} (95% CI {c['recall_at_8_ci95'][0]:.3f}-{c['recall_at_8_ci95'][1]:.3f}); "
          f"ECE {result['calibration']['ece_before']:.3f} -> {result['calibration']['ece_after']:.3f} after Platt scaling")
    print(f"  wrote {out}/metrics.json, oof.npz ({result['minutes']:.1f} min)")


if __name__ == "__main__":
    main()

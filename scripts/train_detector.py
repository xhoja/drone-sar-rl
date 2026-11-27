#!/usr/bin/env python3
"""Train and evaluate the cell detector with nested 5-fold site-grouped cross-validation.

Every model, whatever its training rule, is evaluated against the same target: a cell is positive
if it holds at least 25% of a person's box (overlap25), which is also the search environment's
definition of "found". For outer fold k: train on three folds, early-stop on a fixed subsample of
the inner fold (all its positives + up to 4,000 negatives), choose the 5%-FPR threshold on that
inner subsample, and predict every cell of fold k (with flip/transpose test-time augmentation).

Writes results/detector/<tag>/{metrics.json, oof.npz} and one row of results/runs.csv.

    python scripts/train_detector.py --tag r18_centre
    python scripts/train_detector.py --tag scratch_centre --arch scratch --lr-head 3e-3
    python scripts/train_detector.py --tag r18_overlap25 --rule overlap25
    python scripts/train_detector.py --tag r18_overlap25_focal_hn --rule overlap25 --loss focal --hard-negatives
    # v3 (notebook 03c): mid-altitude block detector on 3x4 blocks of 2x2 cells
    python scripts/train_detector.py --tag blk_r18 --table blocks.csv --grid 3 4 --out results/block_detector
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar import metrics as M  # noqa: E402
from sar.detector import DetectorConfig, config_dict, make_model, predict_logits, threshold_at_fpr, train_fold  # noqa: E402
from sar.overview import fit_platt, sigmoid  # noqa: E402
from sar.registry import log_run  # noqa: E402

K, ROWS, COLS = 5, 6, 8


def cell_metrics(z, y, thr):
    yb = y > 0
    pred = z >= thr
    tp, fp, fn = int((pred & yb).sum()), int((pred & ~yb).sum()), int((~pred & yb).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"ap": float(average_precision_score(yb, z)), "roc_auc": float(roc_auc_score(yb, z)),
            "recall_at_thr": rec, "precision_at_thr": prec, "f1_at_thr": 2 * prec * rec / max(prec + rec, 1e-9),
            "fpr_at_thr": fp / max(int((~yb).sum()), 1)}


def main() -> None:
    global ROWS, COLS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", default="resnet18", choices=("resnet18", "scratch"))
    ap.add_argument("--rule", default="centre", choices=("centre", "overlap25", "soft"))
    ap.add_argument("--loss", default="bce", choices=("bce", "focal"))
    ap.add_argument("--hard-negatives", action="store_true")
    ap.add_argument("--lr-head", type=float, default=None)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--inner-neg", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--data", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--table", default="cells.csv", help="label table in --data (blocks.csv for the block detector)")
    ap.add_argument("--grid", type=int, nargs=2, default=(ROWS, COLS), metavar=("ROWS", "COLS"))
    ap.add_argument("--ckpt-dir", type=Path, default=None,
                    help="Drive folder: fold checkpoints + finished-fold results; reruns resume from it")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "detector")
    args = ap.parse_args()
    ROWS, COLS = args.grid

    cfg = DetectorConfig(arch=args.arch, rule=args.rule, loss=args.loss, hard_negatives=args.hard_negatives,
                         input_size=args.input_size, workers=args.workers, seed=args.seed)
    if args.lr_head:
        cfg.lr_head = args.lr_head
    if args.max_epochs:
        cfg.max_epochs = args.max_epochs

    cells = pd.read_csv(args.data / args.table)
    cells = cells[cells.split == "train"].sort_values(["image_id", "row", "col"]).reset_index(drop=True)  # lockbox excluded
    ids = cells.image_id.values[::ROWS * COLS]
    assert len(cells) == len(ids) * ROWS * COLS
    paths = np.array([str(args.data / p) for p in cells.path])
    target = cells[cfg.rule].values.astype(np.float32)
    target = np.clip(target, 0, 1) if cfg.rule == "soft" else (target > 0).astype(np.float32)
    y_eval = cells.overlap25.values
    fold = cells.fold.values
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.tag}] {len(ids)} photos, {len(cells)} cells, {int((y_eval > 0).sum())} positive (overlap25) | "
          f"device {device} | {config_dict(cfg)}")

    t0 = time.time()
    rng = np.random.default_rng(args.seed + 7)
    oof = np.full(len(cells), np.nan, np.float32)
    folds = []
    for outer in range(K):
        inner = (outer + 1) % K
        tr = np.where((fold != outer) & (fold != inner))[0]
        inn = np.where(fold == inner)[0]
        inn_sub = np.sort(np.concatenate([inn[y_eval[inn] > 0],
                                          rng.choice(inn[y_eval[inn] == 0], size=min(args.inner_neg, int((y_eval[inn] == 0).sum())), replace=False)]))
        te = np.where(fold == outer)[0]
        print(f"  outer fold {outer}: train {len(tr)} cells ({int((target[tr] > 0).sum())} pos) | "
              f"early-stop on fold {inner} subsample ({len(inn_sub)}) | evaluate fold {outer} ({len(te)})")
        work = args.ckpt_dir / args.tag if args.ckpt_dir is not None else None
        done_json = work / f"fold{outer}.json" if work else None
        if done_json is not None and done_json.exists() and (work / f"fold{outer}_oof.npy").exists():
            # resume: this fold finished in an earlier session
            rec = json.loads(done_json.read_text())
            oof[te] = np.load(work / f"fold{outer}_oof.npy")
            folds.append(rec)
            print(f"  -> fold {outer}: restored from {done_json} (AP {rec['ap']:.3f})")
            continue
        ck_path = work / f"fold{outer}.pt" if work else None
        if ck_path is not None and ck_path.exists():
            # resume: trained in an earlier session, predictions not saved yet -> reuse the checkpoint
            ck = torch.load(ck_path, map_location=device)
            model = make_model(cfg, pretrained=False).to(device)
            model.load_state_dict(ck["state_dict"])
            hist = ck.get("history", [])
            print(f"  reusing checkpoint {ck_path} ({len(hist)} epochs of history)")
        else:
            model, hist = train_fold(paths[tr], target[tr], paths[inn_sub], y_eval[inn_sub], cfg, device)
            if ck_path is not None:
                ck_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "config": config_dict(cfg), "history": hist}, ck_path)
        z_inner = predict_logits(model, paths[inn_sub], device, cfg.input_size, workers=cfg.workers, tta=not args.no_tta)
        thr = threshold_at_fpr(z_inner[y_eval[inn_sub] == 0], 0.05)
        oof[te] = predict_logits(model, paths[te], device, cfg.input_size, workers=cfg.workers, tta=not args.no_tta)
        cm = cell_metrics(oof[te], y_eval[te], thr)
        zi = oof[te].reshape(-1, ROWS, COLS)
        sm = M.search_metrics(zi, cells.centre.values[te].reshape(-1, ROWS, COLS))
        folds.append({"outer": outer, "inner": inner, "threshold": thr, "epochs_run": len(hist),
                      "best_epoch": int(max(hist, key=lambda h: h["inner_ap"])["epoch"]) if hist else None,
                      **cm, **{f"search_{k}": v for k, v in sm.items()}, "history": hist})
        print(f"  -> fold {outer}: AP {cm['ap']:.3f}  ROC-AUC {cm['roc_auc']:.3f}  recall@5%FPR {cm['recall_at_thr']:.3f}  "
              f"precision {cm['precision_at_thr']:.3f}  within-image AUC {sm['within_image_auc']:.3f}")
        if work is not None:
            np.save(work / f"fold{outer}_oof.npy", oof[te])
            done_json.write_text(json.dumps(folds[-1], default=float) + "\n")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    platt = [fit_platt(oof[fold != f], y_eval[fold != f]) for f in range(K)]
    cal = oof.copy()
    for f in range(K):
        cal[fold == f] = platt[f][0] * oof[fold == f] + platt[f][1]
    keys = ["ap", "roc_auc", "recall_at_thr", "precision_at_thr", "f1_at_thr", "fpr_at_thr",
            "search_within_image_auc", "search_recall_at_8", "search_pooled_auc"]
    summary = {k: [float(np.mean([f[k] for f in folds])), float(np.std([f[k] for f in folds]))] for k in keys}
    per_img_auc = M.per_image_auc(oof.reshape(-1, ROWS, COLS), cells.centre.values.reshape(-1, ROWS, COLS))
    result = {
        "tag": args.tag, "config": config_dict(cfg), "tta": not args.no_tta, "minutes": (time.time() - t0) / 60,
        "torch": torch.__version__, "device": str(device), "evaluation_target": "overlap25 > 0",
        "mean_std_over_folds": summary,
        "pooled_oof": {"ap": float(average_precision_score(y_eval > 0, oof)),
                       "within_image_auc_ci95": list(M.cluster_bootstrap_ci(per_img_auc)[1:])},
        "calibration": {"method": "cross-fitted Platt scaling", "platt_a_b_per_fold": platt,
                        "ece_before": M.ece(sigmoid(oof), y_eval), "ece_after": M.ece(sigmoid(cal), y_eval)},
        "folds": folds,
    }
    out = args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    np.savez_compressed(out / "oof.npz", logits=oof.reshape(-1, ROWS, COLS), logits_calibrated=cal.reshape(-1, ROWS, COLS),
                        ids=ids.astype(str), fold=fold[:: ROWS * COLS], centre=cells.centre.values.reshape(-1, ROWS, COLS),
                        overlap25=y_eval.reshape(-1, ROWS, COLS))
    if args.ckpt_dir is not None:  # a copy on Drive, so notebooks 03d-06 can recover it without the export zip
        import shutil

        final = args.ckpt_dir / args.tag / "final"
        final.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.json", "oof.npz"):
            shutil.copy(out / name, final / name)
    s = summary
    log_run({"stage": "detector", "tag": args.tag, "arch": cfg.arch, "rule": cfg.rule, "loss": cfg.loss,
             "hard_negatives": cfg.hard_negatives, "seed": args.seed,
             "ap_mean": s["ap"][0], "ap_std": s["ap"][1], "recall_at_5fpr_mean": s["recall_at_thr"][0],
             "precision_at_5fpr_mean": s["precision_at_thr"][0], "within_auc_mean": s["search_within_image_auc"][0],
             "mean_best_epoch": float(np.mean([f["best_epoch"] for f in folds if f["best_epoch"] is not None] or [np.nan])),
             "ece_after": result["calibration"]["ece_after"], "minutes": result["minutes"]})
    print(f"\n[{args.tag}] mean ± std over 5 outer folds (target: overlap25)")
    for k in keys:
        print(f"  {k:26s} {s[k][0]:.3f} ± {s[k][1]:.3f}")
    print(f"  ECE {result['calibration']['ece_before']:.3f} -> {result['calibration']['ece_after']:.3f} (Platt); "
          f"{result['minutes']:.1f} min; wrote {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Score the lockbox test photos with the frozen models and write the test episodes (notebook 06).

Nothing is trained or tuned here. Every model was chosen on the training pool only:
- overview prior: the chosen v2 ensemble (results/overview_v2/choice_v2.json, ConvNeXt-T, 3 seeds).
  Each of its 15 fold models (5 outer folds x 3 seeds) scores every test photo with the 4-flip TTA;
  the test logit is their mean. The ensemble spread (v3 extension E) is the sd over the 3 seeds
  within each outer fold, averaged over the 5 folds, times the Platt slope, matching the
  out-of-fold spread of scripts/build_uncertainty.py (sd over 3 seeds of one fold model each).
  Platt scaling is fitted once on the training pool's out-of-fold
  ensemble logits (all 5 folds) and applied unchanged to the test logits.
- cell detector: results/detector/choice.json (ResNet-18). Its 5 fold models score every test cell
  with TTA; the test logit is their mean and the threshold is the mean of the 5 fold thresholds
  (5% FPR on each inner fold). Platt scaling: fitted on the pool's out-of-fold logits.
- block detector (v3 extension C, notebook 03c; skipped without --blk-ckpt): ResNet-18 on 2x2-cell
  blocks at half resolution. A test block image is built exactly as in scripts/build_blocks.py: the
  four 256 px cell crops (JPEG 92) stitched to 512x512, resized to 256x256, JPEG 92. Its 5 fold models
  score every block with TTA; the test logit is their mean; Platt scaling fitted on the pool's
  out-of-fold block logits.
- people: the test VOC boxes -> cells holding >= 25% of each box (same rule as training).

Outputs
    data/processed/test_episodes_ov2.npz   EpisodeData of the 101 test photos, fold = 5
    results/test/test_models.json          overview and detector metrics on the test photos (all / clean)
    data/processed/test_blocks.npz         block-detector logits of the test photos (ids, fold, logits,
                                           logits_calibrated; same layout as results/block_detector/*/oof.npz)

    python scripts/score_test.py --root /content/data/raw \\
        --ov-ckpt /content/drive/MyDrive/drone-sar-rl/checkpoints/overview_v2 \\
        --det-ckpt /content/drive/MyDrive/drone-sar-rl/checkpoints/detector \\
        --blk-ckpt /content/drive/MyDrive/drone-sar-rl/checkpoints/block_detector
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar import metrics as M  # noqa: E402
from sar.data import crop_cells, image_path, load_heridal  # noqa: E402
from sar.detector import DetectorConfig, make_model, predict_logits as det_predict  # noqa: E402
from sar.env import COLS, ROWS, EpisodeData, person_cells_from_boxes  # noqa: E402
from sar.overview import OverviewFCN, fit_platt, predict_logits as ov_predict, sigmoid  # noqa: E402

K = 5
LOCKBOX_FOLD = 5


def overview_scores(images, ov_ckpt: Path, tags, device):
    """Mean logit of the available len(tags) x K fold models, and the per-fold sd over seeds averaged over folds.

    A missing checkpoint (e.g. lost to a full Drive) is skipped and reported: the test logit is then the
    mean over the models that exist, and the spread uses the seeds available per fold (>= 2 needed).
    """
    zs = np.full((len(tags), K, len(images), ROWS, COLS), np.nan, np.float32)
    missing = []
    for s, tag in enumerate(tags):
        for k in range(K):
            f = ov_ckpt / tag / f"fold{k}.pt"
            if not f.exists():
                missing.append(f"{tag}/fold{k}.pt")
                continue
            ck = torch.load(f, map_location=device)
            cfg = ck["config"]
            model = OverviewFCN((ROWS, COLS), pretrained=False, dropout=cfg["dropout"], arch=cfg.get("arch", "resnet18")).to(device)
            model.load_state_dict(ck["state_dict"])
            zs[s, k] = ov_predict(model, images, device, tuple(cfg["input_size"]), tta=True)
            del model
    have = ~np.isnan(zs[:, :, 0, 0, 0])
    if not have.any(axis=0).all():
        raise FileNotFoundError(f"no overview model at all for folds {np.flatnonzero(~have.any(axis=0)).tolist()}: {missing}")
    print(f"  overview: mean of {int(have.sum())} of {zs.shape[0] * K} fold models ({', '.join(tags)}), 4-flip TTA"
          + (f"; MISSING {missing}" if missing else ""))
    sd = np.nanmean(np.stack([np.nanstd(zs[:, k], axis=0, ddof=1) for k in range(K) if have[:, k].sum() >= 2]), axis=0)
    return np.nanmean(zs, axis=(0, 1)), sd, missing


def cell_crops(root: Path, ids) -> list[str]:
    """Every test cell as a 256 px JPEG, same crop + JPEG settings as scripts/build_patches.py (row-major per photo)."""
    tmp = Path(tempfile.mkdtemp(prefix="test_cells_"))
    paths = []
    for i in ids:
        for k, cell in enumerate(crop_cells(image_path(root, i), 256)):
            r, c = divmod(k, COLS)
            p = tmp / f"{i}_r{r}c{c}.jpg"
            Image.fromarray(cell).save(p, quality=92)
            paths.append(str(p))
    return paths


def block_crops(cell_paths: list[str], n_photos: int, size: int = 256) -> list[str]:
    """Every test block as in scripts/build_blocks.py: 4 cell JPEGs stitched to 512x512, resized, JPEG 92."""
    tmp = Path(tempfile.mkdtemp(prefix="test_blocks_"))
    cp = np.array(cell_paths).reshape(n_photos, ROWS, COLS)
    out = []
    for n in range(n_photos):
        for br in range(ROWS // 2):
            for bc in range(COLS // 2):
                t = [np.asarray(Image.open(cp[n, 2 * br + i, 2 * bc + j]).convert("RGB")) for i in (0, 1) for j in (0, 1)]
                big = np.concatenate([np.concatenate(t[:2], 1), np.concatenate(t[2:], 1)], 0)
                p = tmp / f"{n}_b{br}{bc}.jpg"
                Image.fromarray(big).resize((size, size), Image.Resampling.BILINEAR).save(p, quality=92)
                out.append(str(p))
    return out


def fold_model_scores(paths, ckpt: Path, tag: str, metrics: dict, device, workers=2):
    """Mean logit of the K fold models of a detector run (cell or block detector) over image paths."""
    z = np.zeros(len(paths), np.float32)
    for k in range(K):
        ck = torch.load(ckpt / tag / f"fold{k}.pt", map_location=device)
        cfg = DetectorConfig(**{f: v for f, v in ck.get("config", {}).items() if f in DetectorConfig.__dataclass_fields__})
        model = make_model(cfg, pretrained=False).to(device)
        model.load_state_dict(ck["state_dict"])
        z += det_predict(model, paths, device, cfg.input_size, workers=workers, tta=metrics.get("tta", True))
        del model
    return z / K


def detector_scores(paths, ids, det_ckpt: Path, tag: str, device, workers=2):
    metrics = json.loads((REPO / "results" / "detector" / tag / "metrics.json").read_text())
    thr = {f["outer"]: f["threshold"] for f in metrics["folds"]}
    z = fold_model_scores(paths, det_ckpt, tag, metrics, device, workers)
    print(f"  detector {tag}: mean of {K} fold models, TTA {metrics.get('tta', True)}, {len(paths)} cells")
    return z.reshape(len(ids), ROWS, COLS), float(np.mean(list(thr.values()))), thr


def block_metrics(z, labels, mask):
    """Block AP / ROC-AUC over test blocks (positive = a cell of the block holds >= 25% of a person)."""
    yb = (labels[mask] > 0).reshape(-1, ROWS // 2, 2, COLS // 2, 2).any(axis=(2, 4)).ravel()
    s = z[mask].ravel()
    return {"ap": float(average_precision_score(yb, s)), "roc_auc": float(roc_auc_score(yb, s)),
            "positive_blocks": float(yb.mean())}


def model_metrics(prior, det, thr, labels, mask):
    y, s_p, s_d = labels[mask], prior[mask], det[mask]
    yb = (y > 0).ravel()
    pred = (s_d >= thr).ravel()
    return {
        "n_photos": int(mask.sum()),
        "overview": {**M.search_metrics(s_p, y), "ece_calibrated": M.ece(sigmoid(s_p), y)},
        "detector": {"ap": float(average_precision_score(yb, s_d.ravel())), "roc_auc": float(roc_auc_score(yb, s_d.ravel())),
                     "recall_at_thr": float((pred & yb).sum() / max(yb.sum(), 1)),
                     "precision_at_thr": float((pred & yb).sum() / max(pred.sum(), 1)),
                     "fpr_at_thr": float((pred & ~yb).sum() / max((~yb).sum(), 1)),
                     "false_alarm_cells_per_photo": float((pred & ~yb).sum() / mask.sum())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ov-ckpt", type=Path, required=True, help="checkpoints/overview_v2 (one folder per tag)")
    ap.add_argument("--det-ckpt", type=Path, required=True, help="checkpoints/detector (one folder per tag)")
    ap.add_argument("--blk-ckpt", type=Path, default=None, help="checkpoints/block_detector (03c); omit to skip blocks")
    ap.add_argument("--blk-tag", default="blk_r18")
    ap.add_argument("--blocks-out", type=Path, default=REPO / "data" / "processed" / "test_blocks.npz")
    ap.add_argument("--ov-tags", nargs="+", default=None, help="default: the 3 seeds of choice_v2.json")
    ap.add_argument("--det-tag", default=None, help="default: results/detector/choice.json")
    ap.add_argument("--overviews", type=Path, default=REPO / "data" / "processed" / "overviews_128x96.npz")
    ap.add_argument("--train-episodes", type=Path, default=REPO / "data" / "processed" / "episodes_ov2.npz")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "processed" / "test_episodes_ov2.npz")
    ap.add_argument("--metrics-out", type=Path, default=REPO / "results" / "test" / "test_models.json")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    choice = json.loads((REPO / "results" / "overview_v2" / "choice_v2.json").read_text())
    base = choice["chosen"].removesuffix("_ens3")
    ov_tags = args.ov_tags or [base, f"{base}_s1", f"{base}_s2"]
    det_tag = args.det_tag or json.loads((REPO / "results" / "detector" / "choice.json").read_text())["tag"]

    # test photos and people
    ov = np.load(args.overviews)
    test = ov["split"] == "test"
    ids, images = ov["ids"][test].astype(str), ov["images"][test]
    anns = {a.image_id: a for a in load_heridal(args.root, "test", require_images=False, read_sizes=True)}
    missing = [i for i in ids if i not in anns]
    assert not missing, f"test photos without annotation: {missing[:3]}"
    npeople = np.array([anns[i].n_people for i in ids])
    print(f"{len(ids)} test photos, {int(npeople.sum())} people, {int((npeople == 0).sum())} empty | device {device}")

    # calibration maps from the training pool (out-of-fold)
    pool = EpisodeData.load(args.train_episodes)
    y_pool = pool.cell_people
    pos = {i: k for k, i in enumerate(pool.ids.astype(str))}
    def oof_logits(path):
        o = np.load(path)
        z = np.full(y_pool.shape, np.nan, np.float32)
        z[[pos[i] for i in o["ids"].astype(str)]] = o["logits"]
        return z
    ens_oof = np.mean([oof_logits(REPO / "results" / "overview_v2" / t / "oof.npz") for t in ov_tags], axis=0)
    a_ov, b_ov = fit_platt(ens_oof, y_pool)
    dz = np.load(REPO / "results" / "detector" / det_tag / "oof.npz", allow_pickle=True)
    a_det, b_det = fit_platt(dz["logits"], dz["overlap25"])

    prior_raw, prior_sd_raw, ov_missing = overview_scores(images, args.ov_ckpt, ov_tags, device)
    cells = cell_crops(args.root, ids)
    det_raw, det_thr, fold_thr = detector_scores(cells, ids, args.det_ckpt, det_tag, device, args.workers)
    blk_raw = blk_cal = None
    if args.blk_ckpt is not None:
        bdir = REPO / "results" / "block_detector" / args.blk_tag
        bo = np.load(bdir / "oof.npz", allow_pickle=True)
        a_blk, b_blk = fit_platt(bo["logits"], bo["overlap25"])
        bpaths = block_crops(cells, len(ids))
        blk_raw = fold_model_scores(bpaths, args.blk_ckpt, args.blk_tag, json.loads((bdir / "metrics.json").read_text()),
                                    device, args.workers).reshape(len(ids), ROWS // 2, COLS // 2)
        blk_cal = a_blk * blk_raw + b_blk
        np.savez_compressed(args.blocks_out, ids=ids, fold=np.full(len(ids), LOCKBOX_FOLD), logits=blk_raw.astype(np.float32),
                            logits_calibrated=blk_cal.astype(np.float32), platt=np.array([a_blk, b_blk]))
        print(f"  block detector {args.blk_tag}: mean of {K} fold models, {len(bpaths)} blocks -> {args.blocks_out.name}")
    prior = a_ov * prior_raw + b_ov
    det_cal = a_det * det_raw + b_det

    slots = max(int(npeople.max()), 1)
    pc = np.stack([person_cells_from_boxes(anns[i].boxes, anns[i].width, anns[i].height, slots) for i in ids])
    clean = set(json.loads((REPO / "data" / "processed" / "test_clean.json").read_text())["test_clean"])
    meta = {"overview_tag": f"{base}_ens3 (15 fold models, TTA)", "detector_tag": f"{det_tag} (5 fold models, TTA)",
            "people_rule": "cells holding >= 25% of the box", "split": "test lockbox", "fold": LOCKBOX_FOLD,
            "n_photos": int(len(ids)), "n_people": int(npeople.sum()), "clean_ids": sorted(str(i) for i in ids if i in clean),
            "platt_overview": [float(a_ov), float(b_ov)], "platt_detector": [float(a_det), float(b_det)],
            "detector_threshold": float(det_thr),
            "prior_std": "Platt slope x (sd over seeds within each fold model, mean over 5 folds)",
            "overview_missing_checkpoints": ov_missing}
    d = EpisodeData(ids, np.full(len(ids), LOCKBOX_FOLD), prior.astype(np.float32), det_raw.astype(np.float32),
                    det_cal.astype(np.float32), np.full(len(ids), det_thr, np.float32), pc, npeople, meta,
                    prior_std=(abs(a_ov) * prior_sd_raw).astype(np.float32))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    d.save(args.out)

    labels = d.cell_people
    is_clean = np.array([i in clean for i in ids])
    res = {"meta": {k: v for k, v in meta.items() if k != "clean_ids"}, "n_clean": int(is_clean.sum()),
           "fold_thresholds": fold_thr, "minutes": (time.time() - t0) / 60,
           "all": model_metrics(prior, det_raw, det_thr, labels, np.ones(len(ids), bool)),
           "clean": model_metrics(prior, det_raw, det_thr, labels, is_clean)}
    if blk_raw is not None:
        res["all"]["block_detector"] = block_metrics(blk_raw, labels, np.ones(len(ids), bool))
        res["clean"]["block_detector"] = block_metrics(blk_raw, labels, is_clean)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    for part in ("clean", "all"):
        r = res[part]
        print(f"  {part:5s} ({r['n_photos']} photos): overview within-AUC {r['overview']['within_image_auc']:.3f}, "
              f"recall@8 {r['overview']['recall_at_8']:.3f}, ECE {r['overview']['ece_calibrated']:.3f} | detector AP "
              f"{r['detector']['ap']:.3f}, recall {r['detector']['recall_at_thr']:.3f}, FPR {r['detector']['fpr_at_thr']:.3f}")
    print(f"wrote {args.out} and {args.metrics_out} ({res['minutes']:.1f} min)")


if __name__ == "__main__":
    main()

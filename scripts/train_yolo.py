#!/usr/bin/env python3
"""Tiled YOLO person detector with the same nested site-grouped 5-fold protocol as the CNN detector.

Three steps (notebook 03d runs them; each is resumable because outputs go to Drive):

    # 1. cut training tiles (all tiles with people + `--empty-per-photo` empty tiles per photo)
    python scripts/train_yolo.py tiles --root /content/data/raw --tiles /content/yolo
    # 2. for outer fold k: fit on 3 folds, early-stop on fold (k+1)%5, then predict the photos of
    #    folds k (evaluation) and (k+1)%5 (threshold choice) with overlapping tiles
    python scripts/train_yolo.py fold --k 0 --root /content/data/raw --tiles /content/yolo --work /drive/.../yolo
    # 3. cell scores, 5%-FPR thresholds, box AP50, calibration -> results/detector/<tag>/
    python scripts/train_yolo.py collect --root /content/data/raw --work /drive/.../yolo

Outputs of `collect` use the cell detector's format, so `build_episodes.py --detector-tag <tag>`
gives a YOLO-driven search environment without code changes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar import yolo as Y  # noqa: E402
from sar.data import cell_labels, image_path, load_heridal  # noqa: E402

K = 5


def training_pool(root, folds_path):
    folds = json.loads(Path(folds_path).read_text())
    fold_of = {i: f["fold"] for f in folds["folds"] for i in f["images"]}
    anns = [a for a in load_heridal(root, "train", require_images=True, read_sizes=True) if a.image_id in fold_of]
    anns.sort(key=lambda a: a.image_id)
    return anns, np.array([fold_of[a.image_id] for a in anns])


def cmd_tiles(args):
    from PIL import Image

    anns, fold = training_pool(args.root, args.folds)
    img_dir, lab_dir = args.tiles / "images", args.tiles / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows, t0 = [], time.time()
    for n, (a, f) in enumerate(zip(anns, fold)):
        tiles = []
        for x, y in Y.tile_origins(a.width, a.height):
            tb = Y.boxes_in_tile(a.boxes, x, y)
            tiles.append((x, y, tb))
        pos = [t for t in tiles if len(t[2])]
        neg = [t for t in tiles if not len(t[2])]
        pick = rng.choice(len(neg), size=min(args.empty_per_photo, len(neg)), replace=False) if neg else []
        keep = pos + [neg[i] for i in pick]
        with Image.open(image_path(args.root, a.image_id)) as im:
            im = im.convert("RGB")
            for x, y, tb in keep:
                stem = f"{a.image_id}_{x}_{y}"
                p = img_dir / f"{stem}.jpg"
                if not p.exists():
                    im.crop((x, y, x + Y.TILE, y + Y.TILE)).save(p, quality=92)
                (lab_dir / f"{stem}.txt").write_text(Y.yolo_label_lines(tb))
                rows.append(f"{p},{a.image_id},{f},{len(tb)}")
        if (n + 1) % 100 == 0 or n + 1 == len(anns):
            sys.stderr.write(f"\r  {n + 1}/{len(anns)} photos, {len(rows)} tiles, {time.time() - t0:.0f}s")
    sys.stderr.write("\n")
    (args.tiles / "tiles.csv").write_text("path,image_id,fold,n_boxes\n" + "\n".join(rows) + "\n")
    n_pos = sum(int(r.rsplit(",", 1)[1]) > 0 for r in rows)
    print(f"wrote {len(rows)} tiles ({n_pos} with people) to {args.tiles}")


def cmd_fold(args):
    import pandas as pd
    from PIL import Image
    from ultralytics import YOLO

    k, inner = args.k, (args.k + 1) % K
    work = args.work / args.tag
    work.mkdir(parents=True, exist_ok=True)
    ckpt = work / f"fold{k}.pt"
    tiles = pd.read_csv(args.tiles / "tiles.csv")
    if not ckpt.exists():
        tr = tiles[~tiles.fold.isin([k, inner])]
        va = tiles[tiles.fold == inner]
        lists = args.tiles / "lists"
        lists.mkdir(exist_ok=True)
        (lists / f"train_{k}.txt").write_text("\n".join(tr.path) + "\n")
        (lists / f"val_{k}.txt").write_text("\n".join(va.path) + "\n")
        yaml = lists / f"data_{k}.yaml"
        yaml.write_text(f"path: {args.tiles}\ntrain: {lists / f'train_{k}.txt'}\nval: {lists / f'val_{k}.txt'}\n"
                        "names:\n  0: person\n")
        print(f"[fold {k}] train {len(tr)} tiles ({int((tr.n_boxes > 0).sum())} with people) | "
              f"early-stop on fold {inner}: {len(va)} tiles")
        t0 = time.time()
        run = work / "runs" / f"fold{k}"  # on Drive: last.pt survives a lost session
        last, best = run / "weights" / "last.pt", run / "weights" / "best.pt"
        # Ultralytics marks a finished run by stripping the optimizer and setting epoch = -1 in last.pt.
        # Resuming a finished run would silently START A NEW ONE with default settings, so check first.
        finished = False
        if last.exists():
            import torch

            ck = torch.load(last, map_location="cpu", weights_only=False)
            finished = ck.get("optimizer") is None or ck.get("epoch", -1) == -1
            del ck
        if finished and best.exists():
            print(f"[fold {k}] training had finished in an earlier session; using {best}")
        elif last.exists():
            print(f"[fold {k}] resuming interrupted training from {last}")
            YOLO(str(last)).train(resume=True)
        else:
            YOLO(args.model).train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                                   patience=args.patience, project=str(work / "runs"), name=f"fold{k}", exist_ok=True,
                                   single_cls=True, fliplr=0.5, flipud=0.5, degrees=0.0, mosaic=1.0, cos_lr=True,
                                   seed=args.seed, workers=args.workers, plots=False, verbose=False)
        shutil.copy(best, ckpt)
        csv = run / "results.csv"
        if csv.exists():
            shutil.copy(csv, work / f"fold{k}_train_log.csv")
        print(f"[fold {k}] trained in {(time.time() - t0) / 60:.1f} min -> {ckpt}")
    else:
        print(f"[fold {k}] checkpoint exists, skipping training: {ckpt}")

    preds = work / f"fold{k}_preds.npz"
    if preds.exists():
        print(f"[fold {k}] predictions exist: {preds}")
        return
    anns, fold = training_pool(args.root, args.folds)
    model = YOLO(str(ckpt))
    partial = work / f"fold{k}_preds_partial.npz"
    ids, boxes, scores = [], [], []
    if partial.exists():  # predictions of an interrupted session
        d = np.load(partial)
        for j, i in enumerate(d["ids"].astype(str)):
            m = d["photo"] == j
            ids.append(i)
            boxes.append(d["boxes"][m])
            scores.append(d["scores"][m])
        print(f"[fold {k}] resuming predictions: {len(ids)} photos already done")

    def dump(path):
        np.savez_compressed(path, ids=np.array(ids), boxes=np.concatenate(boxes) if boxes else np.zeros((0, 4)),
                            scores=np.concatenate(scores) if scores else np.zeros(0),
                            photo=np.concatenate([np.full(len(s_), j) for j, s_ in enumerate(scores)]) if scores
                            else np.zeros(0, int))

    done = set(ids)
    sel = [n for n, f in enumerate(fold) if f in (k, inner) and anns[n].image_id not in done]
    t0 = time.time()
    for j, n in enumerate(sel):
        a = anns[n]
        with Image.open(image_path(args.root, a.image_id)) as im:
            arr = np.asarray(im.convert("RGB"))
        b, s_ = Y.predict_photo(model, arr, imgsz=args.imgsz)
        ids.append(a.image_id)
        boxes.append(b)
        scores.append(s_)
        if (j + 1) % 100 == 0:
            dump(partial)
        if (j + 1) % 50 == 0 or j + 1 == len(sel):
            sys.stderr.write(f"\r  [fold {k}] predicted {len(ids)} photos ({j + 1} this session), {time.time() - t0:.0f}s")
    sys.stderr.write("\n")
    dump(preds)
    partial.unlink(missing_ok=True)
    print(f"[fold {k}] wrote {preds}")


def load_preds(path):
    d = np.load(path)
    out = {}
    for j, i in enumerate(d["ids"].astype(str)):
        m = d["photo"] == j
        out[i] = (d["boxes"][m], d["scores"][m])
    return out


def cmd_collect(args):
    from sklearn.metrics import average_precision_score, roc_auc_score

    from sar import metrics as M
    from sar.detector import threshold_at_fpr
    from sar.overview import fit_platt, sigmoid
    from sar.registry import log_run

    anns, fold = training_pool(args.root, args.folds)
    ids = np.array([a.image_id for a in anns])
    y25 = np.stack([cell_labels(a.boxes, "overlap25", a.width, a.height) for a in anns])
    centre = np.stack([cell_labels(a.boxes, "centre", a.width, a.height) for a in anns])
    work = args.work / args.tag
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    oof = np.full(y25.shape, np.nan, np.float32)
    folds = []
    done = [k for k in range(K) if (work / f"fold{k}_preds.npz").exists()]
    if not done:
        raise SystemExit(f"no fold predictions in {work}: run `fold --k <k>` first")
    if len(done) < K:
        print(f"PARTIAL RUN: outer folds {done} only (exploratory; the CNN is compared on the same folds)")
    for k in done:
        inner = (k + 1) % K
        pr = load_preds(work / f"fold{k}_preds.npz")
        sc = {a.image_id: Y.cell_scores(*pr[a.image_id], a.width, a.height) for a in anns if a.image_id in pr}
        te, inn = np.where(fold == k)[0], np.where(fold == inner)[0]
        z_te = np.stack([logit(np.clip(sc[ids[n]], 1e-4, 1 - 1e-4)) for n in te])
        z_in = np.stack([logit(np.clip(sc[ids[n]], 1e-4, 1 - 1e-4)) for n in inn])
        # most cells hold no box and sit at the floor score: never let the floor itself fire
        thr = max(threshold_at_fpr(z_in[y25[inn] == 0], 0.05), float(logit(1e-4)) + 1e-6)
        oof[te] = z_te
        yb, zt = y25[te].ravel() > 0, z_te.ravel()
        pred = zt >= thr
        tp, fp, fn = int((pred & yb).sum()), int((pred & ~yb).sum()), int((~pred & yb).sum())
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        box_ap = Y.average_precision([pr[ids[n]] for n in te], [anns[n].boxes for n in te])
        sm = M.search_metrics(z_te, centre[te])
        folds.append({"outer": k, "inner": inner, "threshold": float(thr), "box_ap50": box_ap,
                      "ap": float(average_precision_score(yb, zt)), "roc_auc": float(roc_auc_score(yb, zt)),
                      "recall_at_thr": rec, "precision_at_thr": prec,
                      "f1_at_thr": 2 * prec * rec / max(prec + rec, 1e-9), "fpr_at_thr": fp / max(int((~yb).sum()), 1),
                      **{f"search_{a}": v for a, v in sm.items()}})
        print(f"  fold {k}: box AP50 {box_ap:.3f}  cell AP {folds[-1]['ap']:.3f}  recall@5%FPR {rec:.3f}  precision {prec:.3f}")
    have = np.isin(fold, done)  # photos with out-of-fold scores
    cal = oof.copy()
    if len(done) > 1:  # cross-fitted Platt: each fold calibrated on the other scored folds
        platt = {f: fit_platt(oof[have & (fold != f)], y25[have & (fold != f)]) for f in done}
        for f in done:
            cal[fold == f] = platt[f][0] * oof[fold == f] + platt[f][1]
    else:  # one fold: nothing to cross-fit on, leave uncalibrated
        platt = {}
    keys = ["box_ap50", "ap", "roc_auc", "recall_at_thr", "precision_at_thr", "f1_at_thr", "fpr_at_thr",
            "search_within_image_auc", "search_recall_at_8", "search_pooled_auc"]
    summary = {a: [float(np.mean([f[a] for f in folds])), float(np.std([f[a] for f in folds]))] for a in keys}
    res = {"tag": args.tag, "model": args.model, "imgsz": args.imgsz, "evaluation_target": "overlap25 > 0",
           "tiling": {"tile": Y.TILE, "train_stride": Y.TILE, "predict_stride": Y.TILE // 2},
           "outer_folds": done, "partial": len(done) < K,
           "mean_std_over_folds": summary,
           "pooled_oof": {"ap": float(average_precision_score(y25[have].ravel() > 0, oof[have].ravel()))},
           "calibration": {"method": "cross-fitted Platt scaling" if platt else "none (single fold)",
                           "platt_a_b_per_fold": {str(f): v for f, v in platt.items()},
                           "ece_before": M.ece(sigmoid(oof[have]), y25[have]), "ece_after": M.ece(sigmoid(cal[have]), y25[have])},
           "folds": folds}
    out = args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    np.savez_compressed(out / "oof.npz", logits=oof, logits_calibrated=cal, ids=np.asarray(ids).astype(str), fold=fold, centre=centre, overlap25=y25)
    final = work / "final"  # Drive copy: notebooks 04-06 recover it without the export zip
    final.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "oof.npz"):
        shutil.copy(out / name, final / name)
    s = summary
    log_run({"stage": "detector", "tag": args.tag, "arch": args.model, "rule": "boxes", "seed": args.seed,
             "ap_mean": s["ap"][0], "ap_std": s["ap"][1], "recall_at_5fpr_mean": s["recall_at_thr"][0],
             "precision_at_5fpr_mean": s["precision_at_thr"][0], "within_auc_mean": s["search_within_image_auc"][0],
             "box_ap50_mean": s["box_ap50"][0], "ece_after": res["calibration"]["ece_after"]})
    print(f"\n[{args.tag}] mean ± std over outer folds {done}")
    for a in keys:
        print(f"  {a:26s} {s[a][0]:.3f} ± {s[a][1]:.3f}")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, required=True)
    common.add_argument("--folds", type=Path, default=REPO / "data" / "processed" / "folds.json")
    common.add_argument("--tiles", type=Path, default=Path("/content/yolo"))
    common.add_argument("--work", type=Path, default=REPO / "checkpoints" / "yolo", help="checkpoints + predictions (Drive)")
    common.add_argument("--tag", default="yolo11s")
    common.add_argument("--model", default="yolo11s.pt")
    common.add_argument("--imgsz", type=int, default=1024)
    common.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("tiles", parents=[common])
    t.add_argument("--empty-per-photo", type=int, default=1)
    f = sub.add_parser("fold", parents=[common])
    f.add_argument("--k", type=int, required=True)
    f.add_argument("--epochs", type=int, default=20)
    f.add_argument("--patience", type=int, default=5)
    f.add_argument("--batch", type=int, default=8)
    f.add_argument("--workers", type=int, default=2)
    c = sub.add_parser("collect", parents=[common])
    c.add_argument("--out", type=Path, default=REPO / "results" / "detector")
    args = ap.parse_args()
    {"tiles": cmd_tiles, "fold": cmd_fold, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    main()

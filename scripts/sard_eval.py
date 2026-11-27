#!/usr/bin/env python3
"""External validation on SARD (a second dataset), zero-shot: no model is retrained or re-tuned.

SARD (Sambolek & Ivasic-Kos, University of Rijeka; CC BY 4.0, Zenodo record 24034563, DOI
10.21227/ahxm-k331): 1,981 labelled 1920x1080 frames from 35 minutes of drone video of actors
standing, walking, sitting and lying in grass, quarries, roads and forest shade.

Everything is frozen from the HERIDAL pipeline of notebook 06: the 7 overview models and 5 detector
folds with flip averaging, the Platt scalings fitted on the HERIDAL pool, the frozen detector
threshold, the belief model fitted on the pool labels, and the final test agents (PPO trained on all
five pool folds). Only the photos change.

Scale. SARD is flown lower: the median person is 56 px, 0.31 of a cell side on the native 8x6 grid,
against 0.12 in HERIDAL. Two framings separate "new site" from "new scale":
  native  each frame centre-cropped to 4:3 (1440x1080) and split 8x6, as the app does with any photo
  mosaic  2x2 mosaics of frames from different video blocks (2880x2160, 360 px cells): person/cell 0.16

Near-duplicates. Consecutive frames are near-identical, so intervals are cluster bootstraps over
blocks of 25 consecutive frame numbers (a mosaic belongs to the block of its first frame).

    python scripts/sard_eval.py score --framing native  [--device mps]   # ~25 min on an M-series GPU
    python scripts/sard_eval.py score --framing mosaic                   # ~12 min
    python scripts/sard_eval.py search --framing native                  # rules + PPO + oracle
    python scripts/sard_eval.py summarize                                # block-bootstrap tables (~35 min); figure in notebook 08

Reads   data/raw/sard/SARD/*.jpg, sard_person_labels.csv; webapp/models (weights, see weights/)
Writes  data/processed/sard_<framing>.npz (episode file), results/sard/*
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

SARD = REPO / "data" / "raw" / "sard" / "SARD"
PROC = REPO / "data" / "processed"
OUT = REPO / "results" / "sard"
FOLD = 6            # fold id of SARD photos (pool 0-4, HERIDAL test 5)
BLOCK = 25          # consecutive frame numbers per bootstrap cluster
LEVELS = (16, 24, 32)
CROP_W, CROP_H = 1440, 1080


def labels():
    import pandas as pd

    d = pd.read_csv(SARD / "sard_person_labels.csv")
    return {f: g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float) for f, g in d.groupby("filename")}


def frame_no(name: str) -> int:
    return int("".join(ch for ch in Path(name).stem if ch.isdigit()))


def units(framing: str, seed: int = 0) -> list[dict]:
    """Search areas: {'id', 'frames': [(file, x_off, y_off)], 'w', 'h', 'block'}; boxes are added later."""
    files = sorted(labels(), key=frame_no)  # frames with at least one person (all but 2)
    x0 = (1920 - CROP_W) // 2
    if framing == "native":
        return [{"id": f"sard_{Path(f).stem}", "frames": [(f, x0, 0)], "w": CROP_W, "h": CROP_H,
                 "block": frame_no(f) // BLOCK} for f in files]
    # mosaic: shuffle frames, then fill 2x2 mosaics with frames from four different blocks
    rng = np.random.default_rng(seed)
    pool = list(rng.permutation(files))
    out = []
    while len(pool) >= 4:
        pick = [pool.pop(0)]
        for f in list(pool):
            if len(pick) == 4:
                break
            if all(frame_no(f) // BLOCK != frame_no(p) // BLOCK for p in pick):
                pick.append(f)
                pool.remove(f)
        if len(pick) < 4:
            break
        out.append({"id": "sardm_" + "_".join(Path(p).stem.replace("gss", "") for p in pick),
                    "frames": [(p, x0, 0) for p in pick], "w": 2 * CROP_W, "h": 2 * CROP_H,
                    "block": frame_no(pick[0]) // BLOCK})
    return out


def render(u: dict):
    """The unit's image (PIL) and its person boxes in unit coordinates (clipped to the crop)."""
    from PIL import Image

    lab = labels()
    canvas = Image.new("RGB", (u["w"], u["h"]))
    boxes = []
    for k, (f, x0, y0) in enumerate(u["frames"]):
        ox, oy = (k % 2) * CROP_W, (k // 2) * CROP_H
        with Image.open(SARD / f) as im:
            canvas.paste(im.convert("RGB").crop((x0, y0, x0 + CROP_W, y0 + CROP_H)), (ox, oy))
        for b in lab[f]:
            bx = np.array([b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0])
            cx = np.clip(bx, [0, 0, 0, 0], [CROP_W, CROP_H, CROP_W, CROP_H])
            area = (bx[2] - bx[0]) * (bx[3] - bx[1])
            if (cx[2] - cx[0]) * (cx[3] - cx[1]) >= 0.5 * area:  # keep people at least half inside the crop
                boxes.append(cx + [ox, oy, ox, oy])
    return canvas, np.array(boxes).reshape(-1, 4)


# ---------------------------------------------------------------------------
# score: frozen perception models -> episode file
# ---------------------------------------------------------------------------

def stage_score(args) -> None:
    import torch
    from PIL import Image

    from sar.data import crop_cells, make_overview
    from sar.detector import predict_logits as det_predict
    from sar.env import COLS, ROWS, EpisodeData, person_cells_from_boxes
    from sar.overview import predict_logits as ov_predict
    from webapp import inference as I

    dev = torch.device(args.device)
    M = I._load()
    for m, _ in M["ov"] + M["det"]:
        m.to(dev)
    test = EpisodeData.load(PROC / "test_episodes_ov2.npz")
    a, b = test.meta["platt_overview"]
    ad, bd = test.meta["platt_detector"]
    thr = float(test.meta["detector_threshold"])
    tta_det = json.loads((REPO / "results" / "detector" / "r18_centre" / "metrics.json").read_text()).get("tta", True)

    U = units(args.framing)
    if args.limit:
        U = U[: args.limit]
    part = OUT / f"_score_{args.framing}.npz"  # resumable cache
    done = dict(np.load(part, allow_pickle=True))["rows"].item() if part.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="sard_"))
    t0, n_new = time.time(), 0
    for i, u in enumerate(U):
        if u["id"] in done:
            continue
        img, boxes = render(u)
        jpg = tmp / "unit.jpg"
        img.save(jpg, quality=95)
        ov = make_overview(jpg, (COLS * 16, ROWS * 16))[None]
        z_ov = np.mean([ov_predict(m, ov, dev, size, tta=True) for m, size in M["ov"]], axis=0)[0]
        paths = []
        for k, cell in enumerate(crop_cells(jpg, 256)):
            p = tmp / f"c{k:02d}.jpg"
            Image.fromarray(cell).save(p, quality=92)
            paths.append(str(p))
        z_det = np.mean([det_predict(m, paths, dev, size, workers=0, tta=tta_det) for m, size in M["det"]], axis=0)
        done[u["id"]] = {"z_ov": z_ov.astype(np.float32), "z_det": z_det.reshape(ROWS, COLS).astype(np.float32),
                         "boxes": boxes.astype(np.float32), "w": u["w"], "h": u["h"], "block": u["block"]}
        n_new += 1
        if n_new % 50 == 0 or i == len(U) - 1:
            np.savez(part, rows=np.array(done, dtype=object))
            rate = (time.time() - t0) / n_new
            print(f"  {len(done)}/{len(U)} units, {rate:.2f} s/unit, ~{rate * (len(U) - len(done)) / 60:.0f} min left", flush=True)
    np.savez(part, rows=np.array(done, dtype=object))

    ids = [u["id"] for u in U]
    R = [done[i] for i in ids]
    slots = max(1, max(len(r["boxes"]) for r in R))
    pc = np.stack([person_cells_from_boxes(r["boxes"], r["w"], r["h"], slots) for r in R])
    z_det = np.stack([r["z_det"] for r in R])
    data = EpisodeData(np.array(ids), np.full(len(ids), FOLD), np.stack([a * r["z_ov"] + b for r in R]).astype(np.float32),
                       z_det, (ad * z_det + bd).astype(np.float32), np.full(len(ids), thr, np.float32), pc,
                       np.array([len(r["boxes"]) for r in R]),
                       {"source": "SARD zero-shot", "framing": args.framing, "block": [int(r["block"]) for r in R],
                        "platt_overview": [a, b], "platt_detector": [ad, bd], "detector_threshold": thr,
                        "people_rule": "cells holding >= 25% of the box; boxes at least half inside the 4:3 crop"})
    data.save(PROC / f"sard_{args.framing}.npz")
    print(f"wrote data/processed/sard_{args.framing}.npz: {len(ids)} units, {int(data.n_people.sum())} people "
          f"({(time.time() - t0) / 60:.1f} min)")


# ---------------------------------------------------------------------------
# search: rules, final PPO agents, oracle (static world), belief fitted on the HERIDAL pool
# ---------------------------------------------------------------------------

def concat(a, b):
    """Pool + SARD episodes in one object, person slots padded (same as notebook 06)."""
    from sar.env import EpisodeData

    s = max(a.person_cells.shape[1], b.person_cells.shape[1])
    pad = lambda pc: np.concatenate([pc, np.zeros((len(pc), s - pc.shape[1]) + pc.shape[2:], bool)], 1)
    return EpisodeData(np.concatenate([a.ids, b.ids]), np.concatenate([a.fold, b.fold]),
                       *(np.concatenate([getattr(a, f), getattr(b, f)]) for f in ("prior_logit", "det_logit", "det_cal_logit", "det_thr")),
                       np.concatenate([pad(a.person_cells), pad(b.person_cells)]), np.concatenate([a.n_people, b.n_people]),
                       {"pool": a.meta, "sard": b.meta})


def stage_search(args) -> None:
    from sar.env import EpisodeData

    t0 = time.time()
    df = search_df(EpisodeData.load(PROC / f"sard_{args.framing}.npz"))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"search_{args.framing}.csv.gz", index=False)
    print(f"wrote results/sard/search_{args.framing}.csv.gz ({(time.time() - t0) / 60:.1f} min)")


def search_df(sard):
    """Rules (CNN + perfect detector) and the 3 final PPO agents on every SARD unit with fold == FOLD and people."""
    import pandas as pd

    from sar import baselines as B
    from sar.env import BeliefModel, EpisodeData
    from sar.rl import RLConfig, evaluate_policy, load_policy

    t0 = time.time()
    data = concat(EpisodeData.load(PROC / "episodes_ov2.npz"), sard)
    idx = np.flatnonzero((data.fold == FOLD) & (data.n_people > 0))
    rules = B.evaluate_baselines(data, detectors=("cnn", "oracle"), include_empty=False, log=lambda m: None, indices=idx,
                                 policies=lambda tl, s: [B.LawnmowerPolicy(), B.GreedyDistance(), B.GreedyPosterior(),
                                                         B.RolloutPolicy(), B.OraclePolicy()])
    print(f"  rules done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    belief = BeliefModel.fit(data.cell_people[data.fold != FOLD])
    rows = []
    for run in sorted((REPO / "results" / "test" / "rl" / "final_ppo_all").glob("fold*_seed*")):
        if not (run / "model.zip").exists():
            continue
        c = json.loads((run / "config.json").read_text())
        cfg = RLConfig(**{k: v for k, v in c.items() if k in RLConfig.__dataclass_fields__})
        cfg.channels, cfg.levels = tuple(cfg.channels), tuple(cfg.levels)
        pol, _ = load_policy(run)
        r = pd.DataFrame(evaluate_policy(pol, data, idx, cfg, belief))
        rows.append(r.assign(policy="ppo", seed=c["seed"], detector="cnn"))
    ppo = pd.concat(rows, ignore_index=True)
    print(f"  PPO done: {ppo.seed.nunique()} seeds ({(time.time() - t0) / 60:.1f} min)", flush=True)
    df = pd.concat([rules.assign(seed=0), ppo], ignore_index=True)
    blk = dict(zip(sard.ids, sard.meta["block"]))
    df["block"] = df.image_id.map(blk)
    for c in ("path", "find_battery"):
        if c in df:
            df[c] = df[c].map(lambda p: " ".join(map(str, p)) if isinstance(p, (list, tuple)) else p)
    return df


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------

def cluster_boot(values: np.ndarray, clusters: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    u = np.unique(clusters)
    groups = [values[clusters == c] for c in u]
    sums, cnts = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    pick = rng.integers(0, len(u), (n_boot, len(u)))
    bs = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(values.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def perception(data, blocks, n_boot, rng) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    from sar import metrics as M

    y = (data.cell_people > 0).astype(int)
    fires = data.det_logit >= data.det_thr[:, None, None]
    point = {"overview_within_image_auc": M.within_image_auc(data.prior_logit, y),
             "overview_found_at_8": M.found_at_k(data.prior_logit, y, 8),
             "detector_ap": float(average_precision_score(y.ravel(), data.det_logit.ravel())),
             "detector_roc_auc": float(roc_auc_score(y.ravel(), data.det_logit.ravel())),
             "detector_recall_at_thr": float(fires[y > 0].mean()), "detector_fpr_at_thr": float(fires[y == 0].mean()),
             "positive_cell_share": float(y.mean())}
    ub = np.unique(blocks)
    bs = {k: [] for k in point}
    for _ in range(n_boot):
        pick = np.concatenate([np.flatnonzero(blocks == c) for c in rng.choice(ub, len(ub))])
        yy, dd, pp, ff = y[pick], data.det_logit[pick], data.prior_logit[pick], fires[pick]
        if yy.sum() == 0:
            continue
        bs["overview_within_image_auc"].append(M.within_image_auc(pp, yy))
        bs["overview_found_at_8"].append(M.found_at_k(pp, yy, 8))
        bs["detector_ap"].append(average_precision_score(yy.ravel(), dd.ravel()))
        bs["detector_roc_auc"].append(roc_auc_score(yy.ravel(), dd.ravel()))
        bs["detector_recall_at_thr"].append(ff[yy > 0].mean())
        bs["detector_fpr_at_thr"].append(ff[yy == 0].mean())
        bs["positive_cell_share"].append(yy.mean())
    return {k: {"value": v, "ci": [float(np.quantile(bs[k], 0.025)), float(np.quantile(bs[k], 0.975))]} for k, v in point.items()}


def stage_summarize(args) -> None:
    import pandas as pd

    from sar.env import EpisodeData

    rng = np.random.default_rng(0)
    summary = {"framings": {}}
    tables = []
    for fr in ("native", "mosaic"):
        f = PROC / f"sard_{fr}.npz"
        if not f.exists():
            continue
        d = EpisodeData.load(f)
        blocks = np.array(d.meta["block"])
        S = {"units": len(d), "people": int(d.n_people.sum()), "blocks": int(len(np.unique(blocks))),
             "perception": perception(d, blocks, args.n_boot, rng)}
        sf = OUT / f"search_{fr}.csv.gz"
        if sf.exists():
            s = pd.read_csv(sf)
            s = s[s.n_people > 0]
            per = s.groupby(["detector", "policy", "level", "image_id"], as_index=False).agg(share=("share_found", "mean"), block=("block", "first"))
            res = {}
            for (det, pol, L), g in per.groupby(["detector", "policy", "level"]):
                m, lo, hi = cluster_boot(g.share.values, g.block.values, args.n_boot, rng)
                res[f"{det}|{pol}|{L}"] = {"share": m, "ci": [lo, hi], "n": len(g)}
                tables.append({"framing": fr, "detector": det, "policy": pol, "level": L, "share": m, "ci_lo": lo, "ci_hi": hi})
            # paired: PPO and greedy-distance vs greedy-posterior, cnn detector
            w = per[per.detector == "cnn"].pivot_table(index=["level", "image_id"], columns="policy", values="share").reset_index()
            w["block"] = w.image_id.map(dict(zip(per.image_id, per.block)))
            pairs = {}
            for other in ("ppo", "greedy_distance", "rollout", "lawnmower"):
                for L in LEVELS:
                    g = w[w.level == L]
                    m, lo, hi = cluster_boot((g[other] - g["greedy_posterior"]).values, g.block.values, args.n_boot, rng)
                    pairs[f"{other}-greedy_posterior|{L}"] = {"diff": m, "ci": [lo, hi]}
            res["paired"] = pairs
            S["search"] = res
        summary["framings"][fr] = S
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    if tables:
        pd.DataFrame(tables).to_csv(OUT / "search_table.csv", index=False)
    print(json.dumps({fr: {k: (v if k != "search" else "...") for k, v in S.items()} for fr, S in summary["framings"].items()}, indent=1))
    if tables:
        t = pd.DataFrame(tables)
        print(t[t.detector == "cnn"].pivot_table(index=["framing", "policy"], columns="level", values="share").round(3).to_string())


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("score", "search", "summarize"))
    ap.add_argument("--framing", choices=("native", "mosaic"), default="native")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N units (smoke test)")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    {"score": stage_score, "search": stage_search, "summarize": stage_summarize}[args.stage](args)


if __name__ == "__main__":
    main()

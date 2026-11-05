#!/usr/bin/env python3
"""Assemble the search episodes: one record per training-pool photo with everything the environment needs.

Inputs (all out-of-fold, so no photo is scored by a model that trained on it):
- overview prior   results/overview/<overview-tag>/oof.npz   (Platt-calibrated logits)
- cell detector    results/detector/<detector-tag>/oof.npz   (raw + calibrated logits) and the per-fold
                   5%-FPR thresholds in its metrics.json; tag defaults to results/detector/choice.json
- people           HERIDAL VOC boxes -> cells holding >= 25% of each person's box

Output: data/processed/episodes.npz (about 1 MB, committed, so notebooks 05-06 and RL run anywhere,
also on a laptop CPU without the dataset).

    python scripts/build_episodes.py --root /content/data/raw
    python scripts/build_episodes.py --root /content/data/raw --detector-tag none   # oracle-only episodes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.data import load_heridal  # noqa: E402
from sar.env import COLS, ROWS, EpisodeData, person_cells_from_boxes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="extracted HERIDAL folder (annotations are enough)")
    ap.add_argument("--overview-tag", default="reg_128")
    ap.add_argument("--detector-tag", default=None, help="default: results/detector/choice.json; 'none' = no detector")
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--folds", type=Path, default=REPO / "data" / "processed" / "folds.json")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "processed" / "episodes.npz")
    args = ap.parse_args()

    ov = np.load(args.results / "overview" / args.overview_tag / "oof.npz")
    ids = ov["ids"].astype(str)
    n = len(ids)
    fold_of = {i: f["fold"] for f in json.loads(args.folds.read_text())["folds"] for i in f["images"]}
    fold = np.array([fold_of[i] for i in ids])
    assert (fold == ov["fold"]).all(), "overview OOF folds disagree with folds.json"
    prior = ov["logits_calibrated"].astype(np.float32)
    assert not np.isnan(prior).any(), "overview OOF has NaNs"

    tag = args.detector_tag
    if tag is None:
        tag = json.loads((args.results / "detector" / "choice.json").read_text())["tag"]
    if tag == "none":
        det = det_cal = np.full((n, ROWS, COLS), np.nan, np.float32)
        thr = np.full(n, np.nan, np.float32)
    else:
        dz = np.load(args.results / "detector" / tag / "oof.npz", allow_pickle=True)  # ids: object array (own file)
        pos = {i: k for k, i in enumerate(dz["ids"].astype(str))}
        order = np.array([pos[i] for i in ids])
        det, det_cal = dz["logits"][order].astype(np.float32), dz["logits_calibrated"][order].astype(np.float32)
        m = json.loads((args.results / "detector" / tag / "metrics.json").read_text())
        thr_of = {f["outer"]: f["threshold"] for f in m["folds"]}
        thr = np.array([thr_of[f] for f in fold], np.float32)
        assert not np.isnan(det).any(), "detector OOF has NaNs"

    anns = {a.image_id: a for a in load_heridal(args.root, "train", require_images=False, read_sizes=True)}
    slots = max(anns[i].n_people for i in ids)
    pc = np.stack([person_cells_from_boxes(anns[i].boxes, anns[i].width, anns[i].height, slots) for i in ids])
    npeople = np.array([anns[i].n_people for i in ids])

    meta = {"overview_tag": args.overview_tag, "detector_tag": tag, "people_rule": "cells holding >= 25% of the box",
            "n_photos": int(n), "n_with_people": int((npeople > 0).sum()), "n_people": int(npeople.sum())}
    d = EpisodeData(ids, fold, prior, det, det_cal, thr, pc, npeople, meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    d.save(args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB): {meta}")


if __name__ == "__main__":
    main()

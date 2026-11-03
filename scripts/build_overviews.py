#!/usr/bin/env python3
"""Build overview images (whole photo downscaled) and per-cell labels for all splits.

Output: <out>/overviews_<W>x<H>.npz with
    images  (N, H, W, 3) uint8
    labels  (N, rows, cols) int32   people per grid cell (box centre rule)
    ids     (N,) str
    split   (N,) str                 train / val / test, from splits.json (v1 block split, kept for history)
    fold    (N,) int                 site-grouped CV fold from folds.json (-1 = test lockbox)

    python scripts/build_overviews.py --root /content/data/raw            # 512x384, ~1 GB, ~5 min on Colab
    python scripts/build_overviews.py --root /content/data/raw --size 256 192
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.data import cell_counts, image_path, load_heridal, load_splits, make_overview  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--splits", type=Path, default=REPO / "data" / "processed" / "splits.json")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--folds", type=Path, default=REPO / "data" / "processed" / "folds.json")
    ap.add_argument("--size", type=int, nargs=2, default=(512, 384), metavar=("W", "H"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    splits = load_splits(args.splits)
    anns = {a.image_id: a for s in ("train", "test") for a in load_heridal(args.root, s)}
    order = [(i, s) for s in ("train", "val", "test") for i in splits[s]]
    missing = [i for i, _ in order if i not in anns]
    if missing:
        raise SystemExit(f"{len(missing)} split ids not in the dataset, e.g. {missing[:3]}")

    size = tuple(args.size)
    t0 = time.time()

    def work(item):
        return make_overview(image_path(args.root, item[0]), size)

    images = np.empty((len(order), size[1], size[0], 3), dtype=np.uint8)
    with ThreadPoolExecutor(args.workers) as ex:  # PIL releases the GIL while decoding
        for k, im in enumerate(ex.map(work, order)):
            images[k] = im
            if (k + 1) % 100 == 0 or k + 1 == len(order):
                rate = (k + 1) / (time.time() - t0)
                sys.stderr.write(f"\r  {k + 1}/{len(order)}  {rate:.1f} img/s")
    sys.stderr.write("\n")

    labels = np.stack([cell_counts(anns[i].boxes, anns[i].width, anns[i].height) for i, _ in order])
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"overviews_{size[0]}x{size[1]}.npz"
    fold_of = {i: f["fold"] for f in json.loads(args.folds.read_text())["folds"] for i in f["images"]}
    np.savez(out, images=images, labels=labels, ids=np.array([i for i, _ in order]), split=np.array([s for _, s in order]),
             fold=np.array([fold_of.get(i, -1) for i, _ in order]))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB): "
          + ", ".join(f"{s} {sum(x == s for _, x in order)}" for s in ("train", "val", "test")))


if __name__ == "__main__":
    main()

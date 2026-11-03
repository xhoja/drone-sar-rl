#!/usr/bin/env python3
"""Cut every photo into its 8x6 grid cells (500x500 px) and save them as 256x256 JPEGs + a label table.

Output:
    <out>/patches_256/<image_id>_r<row>c<col>.jpg       (79k files, about 1 GB)
    <out>/cells.csv   image_id, split, fold, row, col, centre, overlap25, soft, path

fold is the site-grouped CV fold from folds.json (-1 for the test lockbox).

    python scripts/build_patches.py --root /content/data/raw
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.data import GRID_COLS, GRID_ROWS, cell_labels, crop_cells, image_path, load_heridal  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--folds", type=Path, default=REPO / "data" / "processed" / "folds.json")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    folds = json.loads(args.folds.read_text())
    site_to_fold = folds["site_to_fold"]
    anns = load_heridal(args.root, "train") + load_heridal(args.root, "test")
    pdir = args.out / f"patches_{args.size}"
    pdir.mkdir(parents=True, exist_ok=True)

    def work(a):
        cells = crop_cells(image_path(args.root, a.image_id), args.size)
        for k, cell in enumerate(cells):
            r, c = divmod(k, GRID_COLS)
            p = pdir / f"{a.image_id}_r{r}c{c}.jpg"
            if not p.exists():
                Image.fromarray(cell).save(p, quality=args.quality)
        return a

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for n, a in enumerate(ex.map(work, anns), 1):
            labs = {rule: cell_labels(a.boxes, rule, a.width, a.height) for rule in ("centre", "overlap25", "soft")}
            fold = -1 if a.split == "test" else site_to_fold[a.site]
            for r in range(GRID_ROWS):
                for c in range(GRID_COLS):
                    rows.append({
                        "image_id": a.image_id, "split": a.split, "fold": fold, "row": r, "col": c,
                        "centre": int(labs["centre"][r, c]), "overlap25": int(labs["overlap25"][r, c]),
                        "soft": round(float(labs["soft"][r, c]), 4),
                        "path": f"patches_{args.size}/{a.image_id}_r{r}c{c}.jpg",
                    })
            if n % 50 == 0 or n == len(anns):
                sys.stderr.write(f"\r  {n}/{len(anns)} images  {n / (time.time() - t0):.1f} img/s")
    sys.stderr.write("\n")

    with open(args.out / "cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_pos = {k: sum(r[k] > 0 for r in rows if r["split"] == "train") for k in ("centre", "overlap25", "soft")}
    print(f"wrote {len(rows)} cells to {pdir} and {args.out / 'cells.csv'}")
    print("positive train cells by rule: " + ", ".join(f"{k} {v}" for k, v in n_pos.items()))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Mid-altitude views for the altitude action (v3, notebook 03c): one image per 2x2 block of grid cells.

Each photo's 6x8 cells form 3x4 non-overlapping blocks of 2x2 cells (1000x1000 px of the photo). A
block image is the four 256 px cell patches of notebook 01 stitched to 512x512 and resized to
256x256, i.e. the drone sees four cells at half the resolution of a low pass, as if flying about
twice as high. Labels per block follow the cell labels: centre / overlap25 = number of positive
cells in the block (> 0 = person), soft = max over the four cells.

Output:
    <out>/blocks_256/<image_id>_b<r><c>.jpg
    <out>/blocks.csv   image_id, split, fold, row, col, centre, overlap25, soft, path   (block grid 3x4)

    python scripts/build_blocks.py            # needs data/processed/cells.csv + patches_256/ (notebook 01)
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
BR, BC = 3, 4  # block grid
QUALITY = 92


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cells = pd.read_csv(args.data / "cells.csv").sort_values(["image_id", "row", "col"])
    out_dir = args.data / f"blocks_{args.size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = list(cells.groupby("image_id", sort=True))

    def work(item):
        image_id, g = item
        g = g.set_index(["row", "col"])
        rows = []
        for br in range(BR):
            for bc in range(BC):
                rc = [(2 * br + i, 2 * bc + j) for i in (0, 1) for j in (0, 1)]
                p = out_dir / f"{image_id}_b{br}{bc}.jpg"
                if not p.exists():
                    tiles = [np.asarray(Image.open(args.data / g.loc[x, "path"]).convert("RGB")) for x in rc]
                    big = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
                    Image.fromarray(big).resize((args.size, args.size), Image.Resampling.BILINEAR).save(p, quality=QUALITY)
                sub = g.loc[rc]
                rows.append({"image_id": image_id, "split": sub.split.iloc[0], "fold": int(sub.fold.iloc[0]), "row": br, "col": bc,
                             "centre": int((sub.centre > 0).sum()), "overlap25": int((sub.overlap25 > 0).sum()),
                             "soft": float(sub.soft.max()), "path": f"blocks_{args.size}/{p.name}"})
        return rows

    out = []
    with ThreadPoolExecutor(args.workers) as ex:
        for n, rows in enumerate(ex.map(work, groups), 1):
            out += rows
            if n % 100 == 0 or n == len(groups):
                sys.stderr.write(f"\r  {n}/{len(groups)} photos")
    sys.stderr.write("\n")
    df = pd.DataFrame(out)
    df.to_csv(args.data / "blocks.csv", index=False)
    tr = df[df.split != "test"]
    print(f"wrote {len(df)} blocks ({BR}x{BC} per photo) to {out_dir}; training-pool positives: "
          f"centre {(tr.centre > 0).mean():.3f}, overlap25 {(tr.overlap25 > 0).mean():.3f} of blocks")


if __name__ == "__main__":
    main()

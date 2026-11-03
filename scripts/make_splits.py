#!/usr/bin/env python3
"""Write data/processed/splits.json: train/val from the HERIDAL train set, plus the untouched test list.

Val is 15% of train images, drawn as whole blocks of 20 consecutive frames (seed 42), so
overlapping neighbouring frames do not leak between train and val.

    python scripts/make_splits.py --root /content/data/raw
    python scripts/make_splits.py --root path/to/annotations_only --no-images
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.data import block_id, load_heridal, make_splits, save_splits  # noqa: E402

VAL_FRAC, SEED, BLOCK = 0.15, 42, 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "processed" / "splits.json")
    args = ap.parse_args()

    train = load_heridal(args.root, "train", require_images=not args.no_images)
    test = load_heridal(args.root, "test", require_images=not args.no_images)
    splits = make_splits(train, VAL_FRAC, SEED, BLOCK)

    by_id = {a.image_id: a for a in train}
    meta = {
        "source": "HERIDAL Zenodo 5662351, ImageSets/Main/trainval.txt + test.txt",
        "val_frac": VAL_FRAC, "seed": SEED, "block_size": BLOCK,
        "grouping": "site + flight (thousands digit) + block of 20 consecutive frame numbers",
        "excluded": "37 train JPEGs without XML (train_MED_1001-1036, train_BRK_2052): labels unknown",
    }
    for name in ("train", "val"):
        ids = splits[name]
        meta[f"{name}_images"] = len(ids)
        meta[f"{name}_with_people"] = sum(by_id[i].n_people > 0 for i in ids)
        meta[f"{name}_people"] = sum(by_id[i].n_people for i in ids)
        meta[f"{name}_blocks"] = len({block_id(i, BLOCK) for i in ids})
    meta["test_images"], meta["test_people"] = len(test), sum(a.n_people for a in test)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_splits(args.out, splits, [a.image_id for a in test], meta)
    for k, v in meta.items():
        if k.endswith(("images", "people", "blocks", "with_people")):
            print(f"{k:18s} {v}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

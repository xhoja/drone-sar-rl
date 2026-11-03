#!/usr/bin/env python3
"""Write data/processed/folds.json: site-grouped 5-fold CV over the HERIDAL train set + the test lockbox list.

No site appears in two folds, so neighbouring (overlapping) frames can never leak between train and
validation, and every validation fold contains only unseen sites, like the real test set.

    python scripts/make_folds.py --root /content/data/raw
    python scripts/make_folds.py --root path/to/annotations_only --no-images
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.data import load_heridal, make_site_folds  # noqa: E402

K = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "processed" / "folds.json")
    args = ap.parse_args()

    train = load_heridal(args.root, "train", require_images=not args.no_images)
    test = load_heridal(args.root, "test", require_images=not args.no_images)
    site_to_fold = make_site_folds(train, K)

    folds = []
    for f in range(K):
        an = [a for a in train if site_to_fold[a.site] == f]
        folds.append({
            "fold": f,
            "sites": sorted({a.site for a in an}),
            "n_images": len(an),
            "n_with_people": sum(a.n_people > 0 for a in an),
            "n_people": sum(a.n_people for a in an),
            "images": sorted(a.image_id for a in an),
        })
    payload = {
        "meta": {
            "k": K,
            "rule": "whole sites per fold; largest site first into the fold with fewest images (deterministic)",
            "source": "ImageSets/Main/trainval.txt (1,546 labelled train images); test = test.txt (lockbox)",
        },
        "site_to_fold": dict(sorted(site_to_fold.items())),
        "folds": folds,
        "test": sorted(a.image_id for a in test),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"{'fold':>4s} {'images':>7s} {'w/people':>9s} {'people':>7s}  sites")
    for f in folds:
        print(f"{f['fold']:4d} {f['n_images']:7d} {f['n_with_people']:9d} {f['n_people']:7d}  {', '.join(f['sites'])}")
    print(f"test lockbox: {len(test)} images. wrote {args.out}")


if __name__ == "__main__":
    main()

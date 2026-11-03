#!/usr/bin/env python3
"""Find official HERIDAL test photos that are copies of training photos; write the clean test subset.

Two independent signals, combined with OR:
1. Box match: a train photo with the same number of people whose sorted box centres all lie within
   TOL px of the test photo's (the same photo, annotated twice). Needs only the XML labels.
2. Image hash: difference hash of the 128x96 overview within THR bits of a train photo
   (needs data/processed/overviews_128x96.npz; skipped if absent).

Outputs
    results/data/test_overlap.json     every match with its evidence, per-site summary
    data/processed/test_clean.json     test photos with no match in train (committed)

    python scripts/test_overlap.py --root /content/data/raw
    python scripts/test_overlap.py --root path/to/annotations_only --no-images
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.data import dhash, hamming_matrix, load_heridal  # noqa: E402

TOL, THR = 10.0, 6


def centres(a) -> np.ndarray:
    c = np.c_[(a.boxes[:, 0] + a.boxes[:, 2]) / 2, (a.boxes[:, 1] + a.boxes[:, 3]) / 2]
    return c[np.lexsort((c[:, 1], c[:, 0]))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--overviews", type=Path, default=REPO / "data" / "processed" / "overviews_128x96.npz")
    args = ap.parse_args()

    train = load_heridal(args.root, "train", require_images=not args.no_images)
    test = load_heridal(args.root, "test", require_images=not args.no_images)

    by_n = collections.defaultdict(list)
    for a in train:
        if a.n_people:
            by_n[a.n_people].append((a, centres(a)))
    box_match = {}
    for t in test:
        ct = centres(t)
        best = min(((float(np.abs(ct - ca).max()), a.image_id) for a, ca in by_n.get(t.n_people, [])), default=None)
        if best and best[0] <= TOL:
            box_match[t.image_id] = {"train_id": best[1], "max_centre_shift_px": best[0]}

    hash_match = {}
    if args.overviews.exists():
        d = np.load(args.overviews)
        ids = list(d["ids"])
        H = np.stack([dhash(im) for im in d["images"]])
        D = hamming_matrix(H).astype(int)
        tr_i = [k for k, i in enumerate(ids) if i.startswith("train_")]
        for k, i in enumerate(ids):
            if i.startswith("test_"):
                j = tr_i[int(np.argmin(D[k, tr_i]))]
                if D[k, j] <= THR:
                    hash_match[i] = {"train_id": ids[j], "hamming_bits": int(D[k, j])}
    else:
        print(f"note: {args.overviews} not found, image-hash check skipped (box match only)")

    dup = sorted(set(box_match) | set(hash_match))
    clean = sorted(t.image_id for t in test if t.image_id not in dup)
    sites = sorted({t.site for t in test})
    per_site = {s: {"test": sum(t.site == s for t in test), "duplicated": sum(t.site == s for t in test if t.image_id in dup)} for s in sites}
    site_alias = collections.Counter((i.split("_")[1], m["train_id"].split("_")[1]) for i, m in {**hash_match, **box_match}.items())
    people = {t.image_id: t.n_people for t in test}
    report = {
        "method": {"box_centre_tolerance_px": TOL, "hash_threshold_bits": THR, "hash_used": bool(hash_match) or args.overviews.exists()},
        "test_photos": len(test), "duplicated": len(dup), "clean": len(clean),
        "clean_people": sum(people[i] for i in clean),
        "box_matches": len(box_match), "hash_matches": len(hash_match),
        "both": len(set(box_match) & set(hash_match)),
        "per_site": per_site,
        "test_site_to_train_site": {f"{a}->{b}": n for (a, b), n in sorted(site_alias.items())},
        "matches": {i: {"box": box_match.get(i), "hash": hash_match.get(i)} for i in dup},
    }
    (REPO / "results" / "data").mkdir(parents=True, exist_ok=True)
    (REPO / "results" / "data" / "test_overlap.json").write_text(json.dumps(report, indent=1) + "\n")
    (REPO / "data" / "processed" / "test_clean.json").write_text(json.dumps(
        {"meta": {"rule": "official test photos with no box match and no image-hash match in train", **report["method"]},
         "test_clean": clean}, indent=1) + "\n")
    print(f"duplicated test photos: {len(dup)}/{len(test)} (box {len(box_match)}, hash {len(hash_match)}, both {report['both']})")
    print(f"clean test subset: {len(clean)} photos, {report['clean_people']} people")
    print("per site (duplicated/total): " + ", ".join(f"{s} {v['duplicated']}/{v['test']}" for s, v in per_site.items()))
    print("test site -> train site:", report["test_site_to_train_site"])


if __name__ == "__main__":
    main()

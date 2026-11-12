#!/usr/bin/env python3
"""Per-person appearance features from box-prompted SAM masks (v3, extension D, notebook 08).

HERIDAL has boxes only. For every person in the training pool (the test lockbox is not used), a
square window around the box is cut from the full-resolution photo and Segment Anything (ViT-B,
Kirillov et al., 2023) is prompted with the box. From the mask and its surroundings:

    box_w, box_h, box_area      box size in photo pixels
    mask_area, fill             mask pixels; mask / box area (low = thin or partly hidden person)
    sam_iou                     SAM's own predicted mask quality
    L_in, L_bg, dL              mean CIE-L* lightness inside the mask, of the background ring, difference
    dE                          CIE-Lab colour distance between mask mean and background mean
    clutter_bg                  mean Sobel edge magnitude in the background ring (texture / clutter)
    neighbours_300              other people within 300 px (centre to centre)

The background ring is the box grown by 0.75 x its long side, minus the mask and minus other people's boxes.

Output: results/findability/person_features.csv (+ masks_sample.npz: 60 random crops with masks for a check by eye)

    python scripts/findability_features.py --root /content/data/raw --checkpoint /content/sam_vit_b_01ec64.pth
    python scripts/findability_features.py --root ... --mock      # no SAM: ellipse masks (tests only)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.data import image_path, load_heridal  # noqa: E402


def ellipse_mask(h, w, box):
    x1, y1, x2, y2 = box
    yy, xx = np.mgrid[:h, :w]
    cx, cy, rx, ry = (x1 + x2) / 2, (y1 + y2) / 2, max((x2 - x1) / 2, 1), max((y2 - y1) / 2, 1)
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None, help="SAM ViT-B weights (sam_vit_b_01ec64.pth)")
    ap.add_argument("--mock", action="store_true", help="ellipse masks instead of SAM (for tests)")
    ap.add_argument("--ids", type=Path, default=REPO / "data" / "processed" / "episodes_ov2.npz",
                    help="photos to use (the training pool's episode file)")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "findability")
    ap.add_argument("--limit", type=int, default=None, help="first N photos only (tests)")
    args = ap.parse_args()
    from skimage.color import rgb2lab
    from skimage.filters import sobel

    pool = set(np.load(args.ids, allow_pickle=False)["ids"].astype(str))
    anns = [a for a in load_heridal(args.root, "train", require_images=False, read_sizes=True) if a.image_id in pool and a.n_people]
    if args.limit:
        anns = anns[: args.limit]
    predictor = None
    if not args.mock:
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        sam = sam_model_registry["vit_b"](checkpoint=str(args.checkpoint)).to("cuda" if torch.cuda.is_available() else "cpu")
        predictor = SamPredictor(sam)
    rng = np.random.default_rng(0)
    n_total = sum(a.n_people for a in anns)
    sample_idx = set(rng.choice(n_total, size=min(60, n_total), replace=False).tolist())
    rows, sample, t0, n = [], {"crops": [], "masks": [], "keys": []}, time.time(), 0
    for a in anns:
        img = np.asarray(Image.open(image_path(args.root, a.image_id)).convert("RGB"))
        H, W = img.shape[:2]
        centres = np.c_[(a.boxes[:, 0] + a.boxes[:, 2]) / 2, (a.boxes[:, 1] + a.boxes[:, 3]) / 2]
        for p, box in enumerate(a.boxes.astype(float)):
            x1, y1, x2, y2 = box
            side = max(x2 - x1, y2 - y1)
            half = max(2 * side, 96)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half))
            X2, Y2 = int(min(W, cx + half)), int(min(H, cy + half))
            crop = img[Y1:Y2, X1:X2]
            b = np.array([x1 - X1, y1 - Y1, x2 - X1, y2 - Y1])
            h, w = crop.shape[:2]
            if predictor is None:
                mask, iou = ellipse_mask(h, w, b), float("nan")
            else:
                predictor.set_image(crop)
                m, s, _ = predictor.predict(box=b, multimask_output=False)
                mask, iou = m[0].astype(bool), float(s[0])
            g = 0.75 * side
            yy, xx = np.mgrid[:h, :w]
            ring = (xx >= b[0] - g) & (xx <= b[2] + g) & (yy >= b[1] - g) & (yy <= b[3] + g) & ~mask
            for q, ob in enumerate(a.boxes.astype(float)):
                if q != p:
                    ring &= ~((xx >= ob[0] - X1) & (xx <= ob[2] - X1) & (yy >= ob[1] - Y1) & (yy <= ob[3] - Y1))
            lab = rgb2lab(crop)
            edge = sobel(crop.mean(axis=2) / 255.0)
            m_in = mask if mask.any() else ellipse_mask(h, w, b)
            lab_in, lab_bg = lab[m_in].mean(0), lab[ring].mean(0) if ring.any() else lab[~m_in].mean(0)
            d = np.hypot(*(centres - centres[p]).T)
            rows.append({"image_id": a.image_id, "person": p, "site": a.site, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                         "width": a.width, "height": a.height,
                         "box_w": x2 - x1, "box_h": y2 - y1, "box_area": (x2 - x1) * (y2 - y1),
                         "mask_area": int(mask.sum()), "fill": mask.sum() / max((x2 - x1) * (y2 - y1), 1), "sam_iou": iou,
                         "L_in": lab_in[0], "L_bg": lab_bg[0], "dL": lab_in[0] - lab_bg[0],
                         "dE": float(np.linalg.norm(lab_in - lab_bg)),
                         "clutter_bg": float(edge[ring].mean()) if ring.any() else float("nan"),
                         "neighbours_300": int(((d > 0) & (d <= 300)).sum()), "photo_people": a.n_people})
            if n in sample_idx:
                sample["crops"].append(np.asarray(Image.fromarray(crop).resize((160, 160))))
                sample["masks"].append(np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((160, 160))) > 127)
                sample["keys"].append(f"{a.image_id}#{p}")
            n += 1
        if len(rows) and (len(rows) % 200 < a.n_people):
            sys.stderr.write(f"\r  {len(rows)}/{n_total} people, {len(rows) / (time.time() - t0):.1f}/s")
    sys.stderr.write("\n")
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "person_features.csv", index=False)
    np.savez_compressed(args.out / "masks_sample.npz", crops=np.stack(sample["crops"]), masks=np.stack(sample["masks"]),
                        keys=np.array(sample["keys"]))
    print(f"wrote {len(df)} people from {len(anns)} photos to {args.out} ({(time.time() - t0) / 60:.1f} min, "
          f"{'mock masks' if args.mock else 'SAM ViT-B'})")


if __name__ == "__main__":
    main()

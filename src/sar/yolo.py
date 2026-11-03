"""Tiled YOLO person detector (tier-2 extension and backup detector for the search).

HERIDAL photos are 4000x3000 px and a person is about 70 px long, so the photo cannot be fed to a
detector at once (it would shrink people to a few pixels). It is cut into 1000x1000 px tiles,
which a YOLO model sees at 1024 px, i.e. at native resolution.

- **Training tiles:** the non-overlapping 1000 px tiles (12 per photo). Every tile with a person is
  kept; up to `empty_per_photo` empty tiles per photo are sampled (background, the source of false
  alarms). A box cut by a tile border is kept if at least 40% of it is inside the tile.
- **Inference:** overlapping tiles (stride 500 px, 35 per photo), boxes mapped back to the photo
  and merged by non-maximum suppression.
- **Cell score:** the highest confidence among predicted boxes that put at least 25% of their area
  in the cell, the same >= 25% rule that defines "found" in the search environment. The scores are
  saved in the cell detector's format (results/detector/<tag>/{oof.npz, metrics.json}), so the
  search environment can use YOLO instead of the CNN without code changes.

Pure-numpy helpers here are unit-tested; ultralytics is imported only where needed.
"""

from __future__ import annotations

import numpy as np

TILE = 1000
CELL_ROWS, CELL_COLS = 6, 8


def tile_origins(width: int, height: int, tile: int = TILE, stride: int = TILE) -> list[tuple[int, int]]:
    """Top-left corners (x, y) covering the photo; the last row/column is shifted to end at the border."""

    def starts(n):
        s = list(range(0, max(n - tile, 0) + 1, stride))
        if s[-1] + tile < n:
            s.append(n - tile)
        return s

    return [(x, y) for y in starts(height) for x in starts(width)]


def boxes_in_tile(boxes: np.ndarray, x0: int, y0: int, tile: int = TILE, min_visible: float = 0.4) -> np.ndarray:
    """Boxes (xyxy, photo coords) clipped to a tile, in tile coords; keeps those >= min_visible inside."""
    if len(boxes) == 0:
        return np.zeros((0, 4), np.float64)
    b = boxes.astype(np.float64)
    c = np.stack([np.clip(b[:, 0] - x0, 0, tile), np.clip(b[:, 1] - y0, 0, tile),
                  np.clip(b[:, 2] - x0, 0, tile), np.clip(b[:, 3] - y0, 0, tile)], 1)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    vis = np.clip(c[:, 2] - c[:, 0], 0, None) * np.clip(c[:, 3] - c[:, 1], 0, None)
    return c[vis >= min_visible * np.maximum(area, 1e-9)]


def yolo_label_lines(tile_boxes: np.ndarray, tile: int = TILE) -> str:
    """YOLO txt format: class cx cy w h, normalised to the tile."""
    lines = []
    for x0, y0, x1, y1 in tile_boxes:
        lines.append(f"0 {(x0 + x1) / 2 / tile:.6f} {(y0 + y1) / 2 / tile:.6f} {(x1 - x0) / tile:.6f} {(y1 - y0) / tile:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.5) -> np.ndarray:
    """Indices kept by greedy non-maximum suppression (numpy; a few hundred boxes per photo)."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ov = box_iou(boxes[i : i + 1], boxes[rest])[0]
        order = rest[ov < iou]
    return np.array(keep, dtype=int)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def cell_scores(boxes: np.ndarray, conf: np.ndarray, width: int, height: int, floor: float = 1e-4) -> np.ndarray:
    """(rows, cols) max confidence of boxes holding >= 25% of their area in the cell (floor where none)."""
    from sar.data import cell_coverage

    out = np.full((CELL_ROWS, CELL_COLS), floor)
    if len(boxes):
        cov = cell_coverage(boxes, width, height, CELL_COLS, CELL_ROWS)
        for k in range(len(boxes)):
            m = cov[k] >= 0.25
            if not m.any():
                m = cov[k] == cov[k].max()
            out[m] = np.maximum(out[m], conf[k])
    return out


def average_precision(dets: list[tuple[np.ndarray, np.ndarray]], gts: list[np.ndarray], iou: float = 0.5) -> float:
    """Box AP at an IoU threshold, all-point interpolation (PASCAL VOC 2010+), pooled over photos.

    dets[i] = (boxes (M,4), scores (M,)); gts[i] = (G,4). Each GT matches at most one detection.
    """
    n_gt = sum(len(g) for g in gts)
    if n_gt == 0:
        return float("nan")
    rec = []
    for (b, s), g in zip(dets, gts):
        if len(b) == 0:
            continue
        order = np.argsort(-s)
        b, s = b[order], s[order]
        used = np.zeros(len(g), bool)
        ious = box_iou(b, g) if len(g) else np.zeros((len(b), 0))
        for k in range(len(b)):
            tp = False
            if len(g):
                cand = np.where(~used & (ious[k] >= iou))[0]
                if len(cand):
                    j = cand[np.argmax(ious[k, cand])]
                    used[j], tp = True, True
            rec.append((s[k], tp))
    if not rec:
        return 0.0
    rec.sort(key=lambda t: -t[0])
    tp = np.cumsum([t for _, t in rec])
    fp = np.cumsum([not t for _, t in rec])
    recall, precision = tp / n_gt, tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[1], precision, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def predict_photo(model, image_rgb: np.ndarray, imgsz: int = 1024, conf: float = 0.01, iou: float = 0.5,
                  tile: int = TILE, stride: int = TILE // 2):
    """Sliding-window YOLO on one photo: returns (boxes xyxy in photo coords, confidences) after NMS."""
    h, w = image_rgb.shape[:2]
    origins = tile_origins(w, h, tile, stride)
    crops = [np.ascontiguousarray(image_rgb[y : y + tile, x : x + tile, ::-1]) for x, y in origins]  # BGR for ultralytics
    res = model.predict(crops, imgsz=imgsz, conf=conf, iou=iou, verbose=False, batch=len(crops))
    boxes, scores = [], []
    for (x, y), r in zip(origins, res):
        if len(r.boxes):
            b = r.boxes.xyxy.cpu().numpy().astype(np.float64)
            b[:, [0, 2]] += x
            b[:, [1, 3]] += y
            boxes.append(b)
            scores.append(r.boxes.conf.cpu().numpy().astype(np.float64))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    keep = nms(boxes, scores, iou)
    return boxes[keep], scores[keep]

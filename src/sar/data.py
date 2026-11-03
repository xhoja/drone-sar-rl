"""HERIDAL loading: VOC parsing, grid cell labels, and train/val splits.

Facts about the Zenodo VOC copy (checked 2026-11-02 against the zip contents):

- The clean image lists are ``ImageSets/Main/trainval.txt`` (1,546 train images) and
  ``test.txt`` (101 images, 337 people). Every listed ID has both a JPEG and an XML.
- 37 train JPEGs have no XML (``train_MED_1001``..``1036`` and ``train_BRK_2052``) and are
  not in any list. Their labels are unknown, so they are excluded rather than assumed empty.
- 3 XMLs have no JPEG (``test_GRO_0005``, ``test_SB_0004``, ``train_BRK_2034``); ignored.
- 561 train XMLs contain zero objects and no ``<size>`` element: these are negative
  (no-person) images. Size then defaults to 4000x3000 unless the JPEG header is read.
- XML ``<filename>`` lacks the split prefix (``BLI_0001`` for ``test_BLI_0001``), so the
  image ID is taken from the file name, not from the XML.
- IDs look like ``train_<SITE>_<NNNN>``; consecutive numbers are consecutive frames of one
  flight, so neighbouring frames may overlap. Splits are therefore made over blocks of
  consecutive frames, never over single images.
"""

from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMG_W, IMG_H = 4000, 3000
GRID_COLS, GRID_ROWS = 8, 6  # 500x500 px cells on a 4000x3000 photo
DATASET_DIR = "heridal_keras_retinanet_voc"


@dataclass
class Annotation:
    image_id: str  # e.g. "train_VRD_3020"
    split: str  # "train" or "test" (the dataset's own split)
    width: int
    height: int
    boxes: np.ndarray = field(repr=False)  # (N, 4) int32: xmin, ymin, xmax, ymax

    @property
    def site(self) -> str:
        return self.image_id.split("_")[1]

    @property
    def frame(self) -> int:
        return int(self.image_id.split("_")[2])

    @property
    def n_people(self) -> int:
        return len(self.boxes)


def parse_voc(xml_path: str | Path) -> tuple[np.ndarray, tuple[int, int] | None]:
    """Return (boxes, (width, height) or None). Boxes are (N, 4) int32 xmin, ymin, xmax, ymax.

    Object order in the XML is not fixed (objects can follow <size>), so all <object>
    elements are collected. Only class "person" exists in HERIDAL; other names raise.
    """
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    wh = None
    if size is not None:
        wh = (int(float(size.findtext("width"))), int(float(size.findtext("height"))))
    boxes = []
    for obj in root.iter("object"):
        name = obj.findtext("name")
        if name != "person":
            raise ValueError(f"{xml_path}: unexpected class {name!r}")
        bb = obj.find("bndbox")
        boxes.append([int(round(float(bb.findtext(k)))) for k in ("xmin", "ymin", "xmax", "ymax")])
    arr = np.asarray(boxes, dtype=np.int32).reshape(-1, 4)
    return arr, wh


def _jpeg_size(path: Path) -> tuple[int, int]:
    from PIL import Image  # header read only, no decode

    with Image.open(path) as im:
        return im.size


def load_heridal(
    root: str | Path,
    split: str = "train",
    require_images: bool = True,
    read_sizes: bool = False,
) -> list[Annotation]:
    """Load annotations for the dataset's ``train`` (trainval.txt) or ``test`` split.

    root: the extracted ``heridal_keras_retinanet_voc`` folder (or its parent).
    require_images: raise if a listed JPEG is missing (set False for annotation-only copies).
    read_sizes: read width/height from JPEG headers when the XML has no <size>.
    """
    root = Path(root)
    if (root / DATASET_DIR).is_dir():
        root = root / DATASET_DIR
    list_name = {"train": "trainval.txt", "test": "test.txt"}[split]
    ids = (root / "ImageSets" / "Main" / list_name).read_text().split()

    out = []
    for image_id in ids:
        jpg = root / "JPEGImages" / f"{image_id}.jpg"
        if require_images and not jpg.exists():
            raise FileNotFoundError(jpg)
        boxes, wh = parse_voc(root / "Annotations" / f"{image_id}.xml")
        if wh is None:
            wh = _jpeg_size(jpg) if (read_sizes and jpg.exists()) else (IMG_W, IMG_H)
        if len(boxes):
            w, h = wh
            if (boxes[:, 0] < 0).any() or (boxes[:, 1] < 0).any() or (boxes[:, 2] > w).any() or (boxes[:, 3] > h).any():
                raise ValueError(f"{image_id}: box outside {w}x{h}")
            if ((boxes[:, 2] - boxes[:, 0]) <= 0).any() or ((boxes[:, 3] - boxes[:, 1]) <= 0).any():
                raise ValueError(f"{image_id}: empty box")
        out.append(Annotation(image_id, split, wh[0], wh[1], boxes))
    return out


def cell_counts(
    boxes: np.ndarray,
    width: int = IMG_W,
    height: int = IMG_H,
    cols: int = GRID_COLS,
    rows: int = GRID_ROWS,
) -> np.ndarray:
    """People per grid cell, shape (rows, cols). A person belongs to the cell holding its box centre."""
    counts = np.zeros((rows, cols), dtype=np.int32)
    if len(boxes) == 0:
        return counts
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    c = np.clip((cx * cols // width).astype(int), 0, cols - 1)
    r = np.clip((cy * rows // height).astype(int), 0, rows - 1)
    np.add.at(counts, (r, c), 1)
    return counts


def image_path(root: str | Path, image_id: str) -> Path:
    root = Path(root)
    if (root / DATASET_DIR).is_dir():
        root = root / DATASET_DIR
    return root / "JPEGImages" / f"{image_id}.jpg"


def make_overview(jpg_path: str | Path, size: tuple[int, int] = (512, 384)) -> np.ndarray:
    """Downscaled whole photo, (H, W, 3) uint8: what the drone sees from altitude.

    Uses JPEG draft mode (DCT-domain downscale) to decode 4000x3000 photos about 4x faster,
    then a Lanczos resize to the exact size. size is (width, height), keeping the 4:3 ratio.
    """
    from PIL import Image

    with Image.open(jpg_path) as im:
        im.draft("RGB", (size[0] * 2, size[1] * 2))  # decode at >= 2x target, never below it
        im = im.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def block_id(image_id: str, block_size: int = 20) -> str:
    """Group key for splitting: site + flight (thousands digit) + block of consecutive frames."""
    _, site, num = image_id.split("_")
    n = int(num)
    return f"{site}_{n // 1000}_{(n % 1000) // block_size}"


def make_splits(
    annotations: list[Annotation],
    val_frac: float = 0.15,
    seed: int = 42,
    block_size: int = 20,
) -> dict[str, list[str]]:
    """Split train annotations into train/val by blocks of consecutive frames.

    Blocks are shuffled with ``seed`` and added to val until it holds >= val_frac of images,
    so near-duplicate neighbouring frames never straddle train and val (except at block edges).
    """
    blocks: dict[str, list[str]] = defaultdict(list)
    for a in annotations:
        blocks[block_id(a.image_id, block_size)].append(a.image_id)
    keys = sorted(blocks)
    random.Random(seed).shuffle(keys)

    target = val_frac * len(annotations)
    val: list[str] = []
    val_blocks = set()
    for k in keys:
        if len(val) >= target:
            break
        val.extend(blocks[k])
        val_blocks.add(k)
    train = [i for k in keys if k not in val_blocks for i in blocks[k]]
    return {"train": sorted(train), "val": sorted(val)}


def save_splits(path: str | Path, splits: dict[str, list[str]], test_ids: list[str], meta: dict) -> None:
    payload = {"meta": meta, "train": splits["train"], "val": splits["val"], "test": sorted(test_ids)}
    Path(path).write_text(json.dumps(payload, indent=1) + "\n")


def load_splits(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# v2: cell labels by rule, site-grouped folds, near-duplicate hashing, cell crops
# ---------------------------------------------------------------------------

LABEL_RULES = ("centre", "overlap25", "soft")


def cell_coverage(
    boxes: np.ndarray, width: int = IMG_W, height: int = IMG_H, cols: int = GRID_COLS, rows: int = GRID_ROWS
) -> np.ndarray:
    """Fraction of each person's box area inside each cell, shape (N, rows, cols); rows sum to 1."""
    out = np.zeros((len(boxes), rows, cols), dtype=np.float32)
    cw, ch = width / cols, height / rows
    for n, (x0, y0, x1, y1) in enumerate(boxes.astype(np.float64)):
        area = max((x1 - x0) * (y1 - y0), 1e-9)
        for r in range(int(y0 // ch), min(int((y1 - 1e-9) // ch), rows - 1) + 1):
            iy = max(0.0, min(y1, (r + 1) * ch) - max(y0, r * ch))
            for c in range(int(x0 // cw), min(int((x1 - 1e-9) // cw), cols - 1) + 1):
                ix = max(0.0, min(x1, (c + 1) * cw) - max(x0, c * cw))
                out[n, r, c] = ix * iy / area
    return out


def cell_labels(boxes: np.ndarray, rule: str = "centre", width: int = IMG_W, height: int = IMG_H) -> np.ndarray:
    """Per-cell target, shape (rows, cols).

    centre    : people whose box centre is in the cell (int counts)
    overlap25 : people with >= 25% of their box area in the cell (int counts; a border person can count twice)
    soft      : summed box-area fraction in the cell, clipped to 1 (float target for soft-label training)
    """
    if rule == "centre":
        return cell_counts(boxes, width, height)
    cov = cell_coverage(boxes, width, height)
    if rule == "overlap25":
        return (cov >= 0.25).sum(axis=0).astype(np.int32)
    if rule == "soft":
        return np.clip(cov.sum(axis=0), 0, 1).astype(np.float32)
    raise ValueError(f"unknown rule {rule!r}; use one of {LABEL_RULES}")


def make_site_folds(annotations: list[Annotation], k: int = 5) -> dict[str, int]:
    """Assign whole sites to k folds, balancing image counts (largest site first to the emptiest fold).

    Deterministic (ties broken by fold index, then site name). Returns {site: fold}.
    """
    sizes: dict[str, int] = defaultdict(int)
    for a in annotations:
        sizes[a.site] += 1
    load = [0] * k
    assign = {}
    for site in sorted(sizes, key=lambda s: (-sizes[s], s)):
        f = min(range(k), key=lambda i: (load[i], i))
        assign[site] = f
        load[f] += sizes[site]
    return assign


def dhash(image: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Difference hash of an RGB uint8 image: (hash_size*hash_size,) bool. Robust to small shifts/brightness."""
    from PIL import Image

    g = Image.fromarray(image).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def hamming_matrix(hashes: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between bool hashes (N, B) -> (N, N) uint8."""
    h = hashes.astype(np.uint8)
    return (h[:, None, :] != h[None, :, :]).sum(axis=2).astype(np.uint8)


def crop_cells(jpg_path: str | Path, out_size: int = 256, cols: int = GRID_COLS, rows: int = GRID_ROWS) -> np.ndarray:
    """Decode the full photo once and return all grid cells resized to out_size: (rows*cols, S, S, 3) uint8, row-major."""
    from PIL import Image

    with Image.open(jpg_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        cw, ch = w / cols, h / rows
        cells = []
        for r in range(rows):
            for c in range(cols):
                box = (round(c * cw), round(r * ch), round((c + 1) * cw), round((r + 1) * ch))
                cells.append(np.asarray(im.crop(box).resize((out_size, out_size), Image.Resampling.BILINEAR)))
    return np.stack(cells)

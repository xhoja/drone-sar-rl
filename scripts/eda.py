#!/usr/bin/env python3
"""Exploratory analysis of HERIDAL labels -> results/eda/eda.json + figures/eda/*.png.

Uses only the XML annotations, so it also runs on an annotation-only copy (--no-images).

    python scripts/eda.py --root /content/data/raw
    python scripts/eda.py --root path/to/annotations_only --no-images
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.data import GRID_COLS, GRID_ROWS, cell_counts, load_heridal  # noqa: E402

# Reference palette (dataviz skill): light report surface, one hue per single-series chart.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def _bar(ax, x, y, color=BLUE, width=0.8, **kw):
    ax.bar(x, y, width=width, color=color, edgecolor=SURFACE, linewidth=2, **kw)


def summarize(anns) -> dict:
    boxes = np.concatenate([a.boxes for a in anns]) if anns else np.zeros((0, 4))
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    counts = np.stack([cell_counts(a.boxes, a.width, a.height) for a in anns])  # (N, rows, cols)
    pos_cells = (counts > 0).sum(axis=(1, 2))
    with_people = np.array([a.n_people > 0 for a in anns])

    # boxes crossing a cell boundary (person split across two or more cells)
    cw, ch = anns[0].width / GRID_COLS, anns[0].height / GRID_ROWS
    crosses = ((boxes[:, 0] // cw) != ((boxes[:, 2] - 1) // cw)) | ((boxes[:, 1] // ch) != ((boxes[:, 3] - 1) // ch))

    q = lambda v: {k: float(np.percentile(v, p)) for k, p in [("min", 0), ("p05", 5), ("median", 50), ("p95", 95), ("max", 100)]}  # noqa: E731
    return {
        "images": len(anns),
        "images_with_people": int(with_people.sum()),
        "images_empty": int((~with_people).sum()),
        "people": int(len(boxes)),
        "people_per_image_nonempty": q([a.n_people for a in anns if a.n_people]) if with_people.any() else None,
        "box_width_px": q(w),
        "box_height_px": q(h),
        "box_long_side_px": q(np.maximum(w, h)),
        "image_sizes": {f"{k[0]}x{k[1]}": v for k, v in Counter((a.width, a.height) for a in anns).items()},
        "grid": f"{GRID_COLS}x{GRID_ROWS}",
        "cell_px": [cw, ch],
        "positive_cell_fraction_all_images": float((counts > 0).mean()),
        "positive_cell_fraction_nonempty_images": float((counts[with_people] > 0).mean()) if with_people.any() else None,
        "positive_cells_per_nonempty_image": q(pos_cells[with_people]) if with_people.any() else None,
        "people_per_positive_cell_mean": float(counts[counts > 0].mean()) if (counts > 0).any() else None,
        "boxes_crossing_cell_border_frac": float(crosses.mean()) if len(boxes) else None,
        "sites": dict(sorted(Counter(a.site for a in anns).items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--no-images", action="store_true", help="annotation-only copy: skip JPEG checks")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "eda" / "eda.json")
    ap.add_argument("--figdir", type=Path, default=REPO / "figures" / "eda")
    args = ap.parse_args()

    req = not args.no_images
    train = load_heridal(args.root, "train", require_images=req, read_sizes=req)
    test = load_heridal(args.root, "test", require_images=req, read_sizes=req)
    stats = {"train": summarize(train), "test": summarize(test)}
    stats["test_only_sites"] = sorted(set(stats["test"]["sites"]) - set(stats["train"]["sites"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=1) + "\n")
    args.figdir.mkdir(parents=True, exist_ok=True)

    # 1. People per image (train), empty images included
    fig, ax = plt.subplots(figsize=(7, 3.2))
    c = Counter(min(a.n_people, 10) for a in train)
    xs = list(range(11))
    _bar(ax, xs, [c.get(x, 0) for x in xs])
    ax.set_xticks(xs, [str(x) for x in xs[:-1]] + ["10+"])
    ax.set_xlabel("people in image"); ax.set_ylabel("train images")
    ax.set_title(f"People per image, train ({stats['train']['images_empty']} of {len(train)} images have none)", loc="left")
    fig.tight_layout(); fig.savefig(args.figdir / "people_per_image.png", dpi=200); plt.close(fig)

    # 2. Box size (long side), with the 500 px cell for scale
    fig, ax = plt.subplots(figsize=(7, 3.2))
    long_side = np.concatenate([np.maximum(a.boxes[:, 2] - a.boxes[:, 0], a.boxes[:, 3] - a.boxes[:, 1]) for a in train if a.n_people])
    ax.hist(long_side, bins=np.arange(0, 200, 10), color=BLUE, edgecolor=SURFACE, linewidth=2)
    med = np.median(long_side)
    ax.axvline(med, color=INK2, lw=1, ls="--")
    ax.text(med + 3, ax.get_ylim()[1] * 0.92, f"median {med:.0f} px", color=INK2)
    ax.set_xlabel("box long side (px, in a 4000x3000 photo; a grid cell is 500 px)"); ax.set_ylabel("people")
    ax.set_title("Person size, train", loc="left")
    fig.tight_layout(); fig.savefig(args.figdir / "box_size.png", dpi=200); plt.close(fig)

    # 3. Where people are: share of train images with a person in each cell
    share = np.stack([cell_counts(a.boxes, a.width, a.height) > 0 for a in train]).mean(axis=0)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.grid(False)
    im = ax.imshow(share * 100, cmap=SEQ, vmin=0)
    for r in range(GRID_ROWS):
        for col in range(GRID_COLS):
            v = share[r, col] * 100
            ax.text(col, r, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if v > np.percentile(share * 100, 60) else INK)
    ax.set_xticks(range(GRID_COLS)); ax.set_yticks(range(GRID_ROWS))
    ax.set_xlabel("grid column"); ax.set_ylabel("grid row")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("% of train images with a person in the cell"); cb.outline.set_visible(False)
    ax.set_title("Where people appear (8x6 grid, train)", loc="left")
    fig.tight_layout(); fig.savefig(args.figdir / "cell_heatmap.png", dpi=200); plt.close(fig)

    # 4. Positive cells per non-empty image: how many of 48 cells hold someone
    pos = [int((cell_counts(a.boxes, a.width, a.height) > 0).sum()) for a in train if a.n_people]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    c = Counter(min(p, 10) for p in pos)
    xs = list(range(1, 11))
    _bar(ax, xs, [c.get(x, 0) for x in xs])
    ax.set_xticks(xs, [str(x) for x in xs[:-1]] + ["10+"])
    ax.set_xlabel(f"cells with at least one person (of {GRID_COLS * GRID_ROWS})"); ax.set_ylabel("train images")
    ax.set_title("How many cells a search must find, images with people", loc="left")
    fig.tight_layout(); fig.savefig(args.figdir / "positive_cells.png", dpi=200); plt.close(fig)

    # 5. Images per site, train vs test (two series: legend + fixed colour order)
    sites = sorted(set(stats["train"]["sites"]) | set(stats["test"]["sites"]))
    x = np.arange(len(sites))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    _bar(ax, x - 0.2, [stats["train"]["sites"].get(s, 0) for s in sites], width=0.4, label="train")
    _bar(ax, x + 0.2, [stats["test"]["sites"].get(s, 0) for s in sites], color=ORANGE, width=0.4, label="test")
    ax.set_xticks(x, sites, rotation=45)
    ax.set_ylabel("images"); ax.legend(frameon=False)
    ax.set_title("Images per site (test-only sites: " + ", ".join(stats["test_only_sites"]) + ")", loc="left")
    fig.tight_layout(); fig.savefig(args.figdir / "sites.png", dpi=200); plt.close(fig)

    t, s = stats["train"], stats["test"]
    print(f"train: {t['images']} images ({t['images_empty']} empty), {t['people']} people")
    print(f"test : {s['images']} images ({s['images_empty']} empty), {s['people']} people")
    print(f"box long side median {t['box_long_side_px']['median']:.0f} px; "
          f"{t['boxes_crossing_cell_border_frac']:.1%} of boxes cross a cell border")
    print(f"positive cells: {t['positive_cell_fraction_all_images']:.1%} of all train cells, "
          f"{t['positive_cell_fraction_nonempty_images']:.1%} within images that have people")
    print(f"test-only sites: {stats['test_only_sites']}")
    print(f"wrote {args.out} and {args.figdir}/*.png")


if __name__ == "__main__":
    main()

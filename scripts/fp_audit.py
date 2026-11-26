"""Audit of the detector's most confident false alarms on the test photos.

A false alarm is a cell where the detector fires (raw logit >= the photo's 5%-FPR
threshold) but no labelled person holds >= 25% of their box in it. Notebook 03
noticed that many confident false alarms look like real, unlabelled people;
this script makes the check countable.

Step 1 (sheets): write contact sheets of the top-K false alarms by detector logit.
    Each tile = the cell (red) with half a cell of context, from the 1600x1200
    test photos in webapp/thumbs; cells of labelled people in view are outlined green.
Step 2 (score): read a hand-made label file and report corrected precision.
    Label file: results/test/fp_audit_labels.csv with columns rank,label where label is
      person    an unlabelled person (or clearly a person's body/gear in use)
      partial   part of a labelled person whose box falls mainly in the next cell
      object    a person-like object (rock, stump, bag, shadow, ...)
      unclear   cannot tell at this resolution

    python scripts/fp_audit.py sheets [--k 50]
    python scripts/fp_audit.py score

Outputs: results/test/fp_audit_candidates.csv, figures/fp_audit/sheet_*.png, results/test/fp_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.env import COLS, ROWS, EpisodeData  # noqa: E402

EP = REPO / "data/processed/test_episodes_ov2.npz"
THUMBS = REPO / "webapp/thumbs"
OUT_CSV = REPO / "results/test/fp_audit_candidates.csv"
LABELS = REPO / "results/test/fp_audit_labels.csv"
FIG = REPO / "figures/fp_audit"


def candidates(d: EpisodeData, k: int) -> pd.DataFrame:
    people = d.cell_people > 0
    fires = d.det_logit >= d.det_thr[:, None, None]
    fp = fires & ~people
    n_i, r_i, c_i = np.nonzero(fp)
    df = pd.DataFrame({"photo": d.ids[n_i].astype(str), "row": r_i, "col": c_i,
                       "logit": d.det_logit[n_i, r_i, c_i], "n": n_i})
    df["prob"] = 1 / (1 + np.exp(-d.det_cal_logit[df.n, df.row, df.col]))
    # labelled people in the 8-neighbourhood: a fragment of their box may sit in this cell
    pad = np.pad(people, ((0, 0), (1, 1), (1, 1)))
    df["labelled_neighbour"] = [bool(pad[n, r:r + 3, c:c + 3].any()) for n, r, c in zip(df.n, df.row, df.col)]
    stats = {"fires": int(fires.sum()), "true_positives": int((fires & people).sum()), "false_alarms": int(fp.sum())}
    df = df.sort_values("logit", ascending=False).head(k).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df, stats


def tile(d: EpisodeData, row, scale: float = 1.6) -> Image.Image:
    im = Image.open(THUMBS / f"{row.photo}.jpg").convert("RGB")
    cw, ch = im.width / COLS, im.height / ROWS
    x0, y0 = row.col * cw - cw / 2, row.row * ch - ch / 2
    box = tuple(int(round(v)) for v in (x0, y0, x0 + 2 * cw, y0 + 2 * ch))
    crop = im.crop(box)
    crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
    dr = ImageDraw.Draw(crop)
    s = scale
    people = d.cell_people[row.n] > 0
    for r in range(max(0, row.row - 1), min(ROWS, row.row + 2)):
        for c in range(max(0, row.col - 1), min(COLS, row.col + 2)):
            if people[r, c]:
                rx, ry = (c * cw - x0) * s, (r * ch - y0) * s
                dr.rectangle([rx, ry, rx + cw * s, ry + ch * s], outline=(40, 220, 90), width=3)
    dr.rectangle([cw / 2 * s, ch / 2 * s, cw * 1.5 * s, ch * 1.5 * s], outline=(240, 40, 40), width=3)
    return crop


def sheets(k: int, per_sheet: int = 8, ncol: int = 4) -> None:
    d = EpisodeData.load(EP)
    df, stats = candidates(d, k)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="n").to_csv(OUT_CSV, index=False, float_format="%.4f")
    FIG.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for s0 in range(0, len(df), per_sheet):
        part = df.iloc[s0:s0 + per_sheet]
        tiles = [tile(d, r) for r in part.itertuples()]
        tw, th = tiles[0].size
        nrow = int(np.ceil(len(tiles) / ncol))
        sheet = Image.new("RGB", (ncol * (tw + 10) + 10, nrow * (th + 44) + 10), (24, 28, 34))
        dr = ImageDraw.Draw(sheet)
        for i, (t, r) in enumerate(zip(tiles, part.itertuples())):
            x, y = 10 + (i % ncol) * (tw + 10), 10 + (i // ncol) * (th + 44)
            dr.text((x, y), f"#{r.rank} {r.photo} r{r.row}c{r.col} p={r.prob:.2f}", fill=(235, 235, 235), font=font)
            sheet.paste(t, (x, y + 32))
        sheet.save(FIG / f"sheet_{s0 // per_sheet + 1}.png")
    print(json.dumps(stats), f"| top {len(df)} written to {OUT_CSV.relative_to(REPO)} and {FIG.relative_to(REPO)}/")
    print(f"with a labelled person in a neighbouring cell: {int(df.labelled_neighbour.sum())} of {len(df)}")


def score() -> None:
    d = EpisodeData.load(EP)
    _, stats = candidates(d, 0)
    lab = pd.read_csv(LABELS)
    cand = pd.read_csv(OUT_CSV).merge(lab, on="rank")
    counts = cand.label.value_counts().to_dict()
    tp, fires = stats["true_positives"], stats["fires"]
    person = counts.get("person", 0)
    partial = counts.get("partial", 0)
    res = {
        "audited": int(len(cand)), "of_false_alarms": stats["false_alarms"], "labels": counts,
        "precision_measured": tp / fires,
        "precision_if_unlabelled_people_count": (tp + person) / fires,
        "precision_if_people_and_partials_count": (tp + person + partial) / fires,
        "note": "lower bound on the correction: only the top audited false alarms were checked; "
                "unclear tiles count as false alarms",
        "by_labelled_neighbour": cand.groupby("labelled_neighbour").label.value_counts().unstack(fill_value=0).to_dict("index"),
    }
    (REPO / "results/test/fp_audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sheets", "score"])
    ap.add_argument("--k", type=int, default=50)
    args = ap.parse_args()
    sheets(args.k) if args.step == "sheets" else score()


if __name__ == "__main__":
    main()

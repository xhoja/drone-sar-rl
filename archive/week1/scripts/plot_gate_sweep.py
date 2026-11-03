#!/usr/bin/env python3
"""Summarise the overview-resolution sweep: table to stdout, figure to figures/gate/sweep.png.

Reads results/gate_sweep/gate_*.json (written by gate_overview.py with --out results/gate_sweep).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1, 2 (dataviz reference palette)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=REPO / "results" / "gate_sweep")
    ap.add_argument("--fig", type=Path, default=REPO / "figures" / "gate" / "sweep.png")
    args = ap.parse_args()

    runs = [json.load(open(p)) for p in sorted(glob.glob(str(args.dir / "gate_*.json")))]
    if not runs:
        raise SystemExit(f"no results in {args.dir}")
    rows = sorted(runs, key=lambda r: (r["split_mode"], r["input_size"][0]))

    print(f"{'split':6s} {'overview':>9s} {'AUC':>6s} {'found@8':>8s} {'found@12':>9s} {'found@16':>9s} "
          f"{'prior AUC':>10s} {'prior@8':>8s} {'random@8':>9s}  held-out sites")
    for r in rows:
        m, p, rnd = r["model_final_epoch"], r["centre_prior"], r["random"]
        print(f"{r['split_mode']:6s} {r['input_size'][0]:>4d}x{r['input_size'][1]:<4d} {m['auc_all_cells']:6.3f} "
              f"{m['found_at_8']:8.2f} {m['found_at_12']:9.2f} {m['found_at_16']:9.2f} "
              f"{p['auc_all_cells']:10.3f} {p['found_at_8']:8.2f} {rnd['found_at_8']:9.2f}  {r.get('held_out_sites') or ''}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, label in ((axes[0], "auc_all_cells", "val cell ROC-AUC"), (axes[1], "found_at_8", "share of people in the top-8 cells")):
        for mode, color in (("block", BLUE), ("site", ORANGE)):
            rs = [r for r in rows if r["split_mode"] == mode]
            if not rs:
                continue
            xs = [r["input_size"][0] for r in rs]
            ys = [r["model_final_epoch"][key] for r in rs]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec=SURFACE, mew=2,
                    label="block split" if mode == "block" else "site-held-out split")
            ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK2)
        prior = rows[0]["centre_prior"][key]
        ax.axhline(prior, color=INK2, lw=1, ls="--")
        ax.text(rows[0]["input_size"][0], prior, " centre prior (block split)", va="bottom", color=INK2, fontsize=9)
        ax.set_xscale("log", base=2)
        sizes = sorted({r["input_size"][0] for r in rows})
        ax.set_xticks(sizes, [f"{w}x{w * 3 // 4}" for w in sizes])
        ax.minorticks_off()
        ax.set_xlabel("overview resolution (lower = flying higher)")
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.02)
    axes[0].set_title("How well the overview ranks cells", loc="left")
    axes[1].set_title("Greedy search with budget 8", loc="left")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=200)
    print(f"wrote {args.fig}")


if __name__ == "__main__":
    main()

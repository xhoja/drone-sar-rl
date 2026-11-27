#!/usr/bin/env python3
"""Add the overview ensemble's spread to the search episodes (v3, extension E, notebook 05e).

The overview prior v2 is a mean of three ConvNeXt-T seeds (notebook 02b). For every training-pool
photo each seed has an out-of-fold logit per cell (results/overview_v2/<tag>/oof.npz; in each
seed the photo is scored by the fold model that did not train on it). The spread is

    prior_std = a_f * sd_s(z_s)          (sample sd over the 3 seeds, ddof = 1)

with a_f the Platt slope that calibrates the photo's fold in episodes_ov2.npz (fitted on the
other four folds, as in sar.overview.recalibrate_oof), so the spread is in the same units as the
calibrated prior logit. Everything else is copied from episodes_ov2.npz unchanged.

Output: data/processed/episodes_ov2u.npz (committed, about 1 MB)

    python scripts/build_uncertainty.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.env import EpisodeData  # noqa: E402
from sar.overview import fit_platt  # noqa: E402


def seed_logits(data: EpisodeData, tags, root: Path) -> np.ndarray:
    """(n_seeds, N, rows, cols) out-of-fold logits of each seed, aligned to data.ids."""
    pos = {i: k for k, i in enumerate(data.ids.astype(str))}
    out = []
    for t in tags:
        o = np.load(root / t / "oof.npz")
        idx = np.array([pos[i] for i in o["ids"].astype(str)])
        assert (o["fold"] == data.fold[idx]).all(), f"{t}: folds disagree with the episodes"
        z = np.full(data.prior_logit.shape, np.nan, np.float32)
        z[idx] = o["logits"]
        assert not np.isnan(z).any(), f"{t}: photos missing"
        out.append(z)
    return np.stack(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, default=REPO / "data" / "processed" / "episodes_ov2.npz")
    ap.add_argument("--overview", type=Path, default=REPO / "results" / "overview_v2")
    ap.add_argument("--tags", nargs="+", default=None, help="default: the 3 seeds of choice_v2.json")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "processed" / "episodes_ov2u.npz")
    args = ap.parse_args()

    d = EpisodeData.load(args.episodes)
    base = json.loads((args.overview / "choice_v2.json").read_text())["chosen"].removesuffix("_ens3")
    tags = args.tags or [base, f"{base}_s1", f"{base}_s2"]
    Z = seed_logits(d, tags, args.overview)
    mean, sd = Z.mean(0), Z.std(0, ddof=1)
    y = d.cell_people
    slope = np.empty(len(d), np.float32)
    for f in np.unique(d.fold):
        a, b = fit_platt(mean[d.fold != f], y[d.fold != f])
        slope[d.fold == f] = a
        # the episodes' prior must be exactly this recalibrated ensemble mean, else the spread is misaligned
        assert np.allclose(a * mean[d.fold == f] + b, d.prior_logit[d.fold == f], atol=1e-3), f"fold {f}: prior mismatch"
    d.prior_std = (slope[:, None, None] * sd).astype(np.float32)
    d.meta = {**d.meta, "prior_std": f"Platt slope x sd over seeds {tags} (out-of-fold), scripts/build_uncertainty.py"}
    d.save(args.out)
    q = np.percentile(d.prior_std, [50, 90, 99])
    print(f"wrote {args.out}: prior_std median {q[0]:.3f}, p90 {q[1]:.3f}, p99 {q[2]:.3f}; "
          f"positive cells {d.prior_std[y > 0].mean():.3f} vs negative {d.prior_std[y == 0].mean():.3f}")


if __name__ == "__main__":
    main()

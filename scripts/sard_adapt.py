#!/usr/bin/env python3
"""SARD with a few local labels: how much of the zero-shot loss can the detector win back?

The zero-shot run (scripts/sard_eval.py, notebook 08) showed that the overview prior and the search
transfer to SARD but the detector does not: at the threshold frozen on HERIDAL it fires on only about
half of SARD's people. Two adaptations, both on the native framing, both judged on the SAME held-out
half of SARD:

  recal     (fixes A + B) keep the HERIDAL detector; on 11 labelled video blocks (~250 frames) re-set the
            5%-FPR threshold and refit the Platt scaling that turns its logits into the belief map's
            probabilities. Laptop, seconds.
  finetune  (fix C) fine-tune the 5 HERIDAL detector folds on 31 other labelled blocks (notebook 08b, Colab),
            early-stop, threshold and Platt on the same 11 calibration blocks.

Split (by 25-frame video block, so near-duplicate frames never cross it): the 84 blocks in video order,
odd ranks = TEST (42 blocks, never used to fit anything), even ranks = ADAPT; of these every 4th
(rank % 8 == 0, 11 blocks) = CALIB, the rest (31 blocks) = TRAIN (fine-tuning only). Nothing else
changes: same overview prior, belief model, PPO agents and rules as notebooks 06 and 10.

    python scripts/sard_adapt.py split
    python scripts/sard_adapt.py search --variant zero_shot     # baseline on the test half
    python scripts/sard_adapt.py search --variant recal
    python scripts/sard_adapt.py search --variant finetune      # needs results/sard/adapt/finetune_logits.npz
    python scripts/sard_adapt.py summarize

Reads   data/processed/sard_native.npz, results/sard/adapt/finetune_logits.npz (from notebook 08b)
Writes  results/sard/adapt/{split.json, search_<variant>.csv.gz, perception.csv, search_table.csv, summary.json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import sard_eval as E  # noqa: E402

OUT = REPO / "results" / "sard" / "adapt"
VARIANTS = ("zero_shot", "recal", "finetune")
FPR = 0.05
OTHER = 8  # fold id for SARD units outside the test half (so the search skips them)


def split() -> dict:
    f = OUT / "split.json"
    if f.exists():
        return json.loads(f.read_text())
    from sar.env import EpisodeData

    d = EpisodeData.load(E.PROC / "sard_native.npz")
    ub = sorted(set(int(b) for b in d.meta["block"]))
    s = {"test": [b for r, b in enumerate(ub) if r % 2 == 1],
         "calib": [b for r, b in enumerate(ub) if r % 8 == 0],
         "train": [b for r, b in enumerate(ub) if r % 2 == 0 and r % 8 != 0],
         "rule": "84 blocks of 25 frames in video order; test = odd rank, calib = rank % 8 == 0, train = other even ranks"}
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(s, indent=1))
    return s


def variant(name: str):
    """SARD native episodes with the variant's detector logits, threshold and Platt; fold FOLD only on the test half."""
    from sar.env import EpisodeData
    from sar.overview import fit_platt

    d = EpisodeData.load(E.PROC / "sard_native.npz")
    s = split()
    blocks = np.array(d.meta["block"])
    test, cal = np.isin(blocks, s["test"]), np.isin(blocks, s["calib"])
    y = d.cell_people > 0
    z, thr, (ad, bd) = d.det_logit, float(d.det_thr[0]), d.meta["platt_detector"]
    if name == "finetune":
        ft = np.load(OUT / "finetune_logits.npz", allow_pickle=True)
        pos = {i: k for k, i in enumerate(ft["ids"])}
        z = np.stack([ft["z_det"][pos[i]] for i in d.ids]).astype(np.float32)
    if name in ("recal", "finetune"):
        thr = float(np.quantile(z[cal][~y[cal]], 1 - FPR))
        ad, bd = fit_platt(z[cal], y[cal])
    meta = dict(d.meta, variant=name, detector_threshold=thr, platt_detector=[ad, bd])
    return EpisodeData(d.ids, np.where(test, E.FOLD, OTHER), d.prior_logit, z, (ad * z + bd).astype(np.float32),
                       np.full(len(d), thr, np.float32), d.person_cells, d.n_people, meta)


def stage_search(args) -> None:
    t0 = time.time()
    df = E.search_df(variant(args.variant))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"search_{args.variant}.csv.gz", index=False)
    print(f"wrote results/sard/adapt/search_{args.variant}.csv.gz ({(time.time() - t0) / 60:.1f} min)")


def _boot_ratio(num, den, blocks, n_boot, rng):
    """Block-bootstrap 95% interval of sum(num) / sum(den), num/den per unit."""
    ub = np.unique(blocks)
    sn = np.array([num[blocks == b].sum() for b in ub])
    sd = np.array([den[blocks == b].sum() for b in ub])
    pick = rng.integers(0, len(ub), (n_boot, len(ub)))
    bs = sn[pick].sum(1) / np.maximum(sd[pick].sum(1), 1e-9)
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def stage_summarize(args) -> None:
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(0)
    names = [v for v in VARIANTS if (OUT / f"search_{v}.csv.gz").exists()]
    perc, tab, paired = [], [], []
    for v in names:
        d = variant(v)
        t = d.fold == E.FOLD
        blocks = np.array(d.meta["block"])[t]
        y = d.cell_people[t] > 0
        z = d.det_logit[t]
        fires = z >= d.det_thr[t][:, None, None]
        p = 1 / (1 + np.exp(-d.det_cal_logit[t]))
        tp, pos = (fires & y).sum((1, 2)), y.sum((1, 2))
        fp, neg = (fires & ~y).sum((1, 2)), (~y).sum((1, 2))
        rec_ci, fpr_ci = _boot_ratio(tp, pos, blocks, args.n_boot, rng), _boot_ratio(fp, neg, blocks, args.n_boot, rng)
        perc.append({"variant": v, "test_frames": int(t.sum()), "threshold": float(d.det_thr[0]),
                     "platt_a": d.meta["platt_detector"][0], "platt_b": d.meta["platt_detector"][1],
                     "ap": float(average_precision_score(y.ravel(), z.ravel())),
                     "roc_auc": float(roc_auc_score(y.ravel(), z.ravel())),
                     "recall": float(tp.sum() / pos.sum()), "recall_ci": rec_ci,
                     "fpr": float(fp.sum() / neg.sum()), "fpr_ci": fpr_ci,
                     "mean_prob": float(p.mean()), "positive_share": float(y.mean())})
        s = pd.read_csv(OUT / f"search_{v}.csv.gz", low_memory=False)
        s = s[s.n_people > 0]
        per = s.groupby(["detector", "policy", "level", "image_id"], as_index=False).agg(
            share=("share_found", "mean"), block=("block", "first"))
        for (det, pol, L), g in per.groupby(["detector", "policy", "level"]):
            m, lo, hi = E.cluster_boot(g.share.values, g.block.values, args.n_boot, rng)
            tab.append({"variant": v, "detector": det, "policy": pol, "level": L, "share": m, "ci_lo": lo, "ci_hi": hi,
                        "n": len(g)})
        w = per[per.detector == "cnn"].pivot_table(index=["level", "image_id"], columns="policy", values="share").reset_index()
        w["block"] = w.image_id.map(dict(zip(per.image_id, per.block)))
        for other in ("ppo", "greedy_distance", "lawnmower"):
            for L in E.LEVELS:
                g = w[w.level == L]
                m, lo, hi = E.cluster_boot((g[other] - g["greedy_posterior"]).values, g.block.values, args.n_boot, rng)
                paired.append({"variant": v, "comparison": f"{other} - greedy_posterior", "level": L, "diff": m,
                               "ci_lo": lo, "ci_hi": hi})
    T = pd.DataFrame(tab)
    # gain of each adaptation over zero-shot, same test frames, per policy
    base = T[T.variant == "zero_shot"].set_index(["detector", "policy", "level"])
    gains = []
    for v in names:
        if v == "zero_shot":
            continue
        a = pd.read_csv(OUT / f"search_{v}.csv.gz", low_memory=False).query("n_people > 0 and detector == 'cnn'")
        b = pd.read_csv(OUT / "search_zero_shot.csv.gz", low_memory=False).query("n_people > 0 and detector == 'cnn'")
        ka = a.groupby(["policy", "level", "image_id"]).agg(share=("share_found", "mean"), block=("block", "first"))
        kb = b.groupby(["policy", "level", "image_id"]).agg(share=("share_found", "mean"))
        j = ka.join(kb, rsuffix="_0").reset_index()
        for (pol, L), g in j.groupby(["policy", "level"]):
            m, lo, hi = E.cluster_boot((g.share - g.share_0).values, g.block.values, args.n_boot, rng)
            gains.append({"variant": v, "policy": pol, "level": L, "gain": m, "ci_lo": lo, "ci_hi": hi})
    P = pd.DataFrame(perc)
    OUT.mkdir(parents=True, exist_ok=True)
    P.to_csv(OUT / "perception.csv", index=False)
    T.to_csv(OUT / "search_table.csv", index=False)
    summary = {"split": split(), "perception": perc, "paired": paired, "gain_vs_zero_shot": gains,
               "note": "all numbers on the 42 held-out test blocks of SARD native; ceiling = greedy_posterior with the oracle detector"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(P[["variant", "threshold", "ap", "roc_auc", "recall", "fpr", "mean_prob", "positive_share"]].round(3).to_string(index=False))
    c = T[T.detector == "cnn"].pivot_table(index=["policy"], columns=["variant", "level"], values="share")
    print(c.round(3).to_string())
    if gains:
        print(pd.DataFrame(gains).round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("split", "search", "summarize"))
    ap.add_argument("--variant", choices=VARIANTS, default="recal")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    if args.stage == "split":
        s = split()
        print({k: (len(v) if isinstance(v, list) else v) for k, v in s.items()})
    else:
        {"search": stage_search, "summarize": stage_summarize}[args.stage](args)


if __name__ == "__main__":
    main()

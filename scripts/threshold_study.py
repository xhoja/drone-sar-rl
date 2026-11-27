#!/usr/bin/env python3
"""Detector-threshold study: one pooled 5%-FPR threshold instead of one per inner fold.

The detector fires when its raw logit passes a threshold chosen for a 5 % false-positive rate
on ONE inner fold. On new sites that rate turns into 1-20 % (outer folds) because the inner
fold is small and site-specific. Here the threshold is instead set on ALL pooled out-of-fold
negative cells of the training pool, and the search is re-run to see how much the results move.

Two questions:
1. Perception: false-positive rate and recall on each outer fold and each test site,
   per-fold threshold vs pooled threshold.
2. Search: share of people found by the rule baselines (lawnmower, greedy-distance,
   greedy-posterior) in the static world and the moving world (A3), CV folds 1-4 and the
   locked test set, per-fold threshold vs pooled threshold. Same photos, same seeds, so the
   difference is paired (photo bootstrap 95 % interval).

Note: the belief map is updated with the Platt-calibrated probability, not the threshold, so
in the static world the threshold changes only whether a visit with a person counts as a find
(and the false-alarm count). In the moving world a firing cell is also reset to the base rate
(found-aware belief), so there the route can change too. PPO is not retrained: in the static
world it agrees with greedy-posterior on 99 % of decisions, so greedy stands in for it.

Reads  data/processed/episodes_ov2.npz, data/processed/test_episodes_ov2.npz, data/processed/test_clean.json
Writes results/threshold/{perception.csv, search.csv.gz, paired.csv, summary.json}
Usage: python scripts/threshold_study.py [--jobs 4] [--n-boot 5000]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.env import EpisodeData  # noqa: E402

PROC = REPO / "data" / "processed"
LEVELS = (16, 24, 32)
POLICIES = ("lawnmower", "greedy_distance", "greedy_posterior")
WORLDS = {"static": {}, "A3": {"move_rate": 0.05, "found_aware": True}}
LOCKBOX = 5
FPR = 0.05


def pooled_threshold(pool: EpisodeData) -> float:
    y = (pool.cell_people > 0)
    return float(np.quantile(pool.det_logit[~y], 1 - FPR))


def with_threshold(d: EpisodeData, thr) -> EpisodeData:
    out = EpisodeData.__new__(EpisodeData)
    out.__dict__.update(d.__dict__)
    out.det_thr = np.broadcast_to(np.asarray(thr, np.float32), d.det_thr.shape).copy()
    return out


def rates(d: EpisodeData, mask: np.ndarray) -> dict:
    y = d.cell_people[mask] > 0
    fires = d.det_logit[mask] >= d.det_thr[mask][:, None, None]
    return {"cells_neg": int((~y).sum()), "cells_pos": int(y.sum()),
            "fpr": float(fires[~y].mean()), "recall": float(fires[y].mean()),
            "precision": float(fires[y].sum() / max(fires.sum(), 1))}


def concat(a: EpisodeData, b: EpisodeData) -> EpisodeData:
    """Pool + test episodes in one object (test photos get fold LOCKBOX), as in notebook 06."""
    out = EpisodeData.__new__(EpisodeData)
    for k, v in a.__dict__.items():
        w = b.__dict__[k]
        if isinstance(v, np.ndarray) and isinstance(w, np.ndarray):
            if v.ndim >= 2 and v.shape[1:] != w.shape[1:]:  # person slots differ: pad the narrower one
                s = max(v.shape[1], w.shape[1])
                pad = lambda x: np.concatenate([x, np.zeros((len(x), s - x.shape[1], *x.shape[2:]), x.dtype)], 1)
                v, w = (pad(v) if v.shape[1] < s else v), (pad(w) if w.shape[1] < s else w)
            out.__dict__[k] = np.concatenate([v, w])
        else:
            out.__dict__[k] = v
    return out


def _job(spec):
    sys.path.insert(0, str(REPO / "src"))
    import pandas as pd

    from sar import baselines as B
    from sar.env import BeliefModel, SearchEnv, lawnmower_battery

    data = spec["data"]
    f = spec["fold"]
    tr = data.fold != f if f != LOCKBOX else data.fold != LOCKBOX
    env = SearchEnv(data, battery=1.0, belief=BeliefModel.fit(data.cell_people[tr]), seed=f, **WORLDS[spec["world"]])
    pols = {p.name: p for p in B.baseline_policies(data.cell_people[tr], f) if p.name in POLICIES}
    idx = np.flatnonzero((data.fold == f) & (data.n_people > 0))
    rows = []
    for L in LEVELS:
        env.battery0 = lawnmower_battery(L)
        for name, pol in pols.items():
            for i in idx:
                r = B.run_episode(env, pol, int(i))
                rows.append({"image_id": r["image_id"], "fold": f, "n_people": r["n_people"], "found": r["found"],
                             "share_found": r["share_found"], "false_alarms": r["false_alarms"], "visits": r["visits"],
                             "policy": name, "level": L, "world": spec["world"], "threshold": spec["thr_name"]})
    return pd.DataFrame(rows)


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    d = a - b
    bs = rng.choice(d, (n_boot, len(d))).mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "threshold")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pool = EpisodeData.load(PROC / "episodes_ov2.npz")
    test = EpisodeData.load(PROC / "test_episodes_ov2.npz")
    clean = set(json.loads((PROC / "test_clean.json").read_text())["test_clean"]) if (PROC / "test_clean.json").exists() else set()
    thr_pool = pooled_threshold(pool)
    thr_fold = {int(f): float(pool.det_thr[pool.fold == f][0]) for f in np.unique(pool.fold)}
    thr_test = float(test.det_thr[0])
    print(f"pooled 5%-FPR threshold {thr_pool:.3f}; per-fold {thr_fold}; test (mean of folds) {thr_test:.3f}")

    variants = {"per_fold": (pool, test), "pooled": (with_threshold(pool, thr_pool), with_threshold(test, thr_pool))}

    # 1. perception: realised rates per outer fold and per test site
    prow = []
    for name, (p, t) in variants.items():
        for f in np.unique(p.fold):
            prow.append({"threshold": name, "set": "cv", "group": f"fold {f}", "thr": float(p.det_thr[p.fold == f][0]),
                         **rates(p, p.fold == f)})
        prow.append({"threshold": name, "set": "cv", "group": "all", "thr": np.nan, **rates(p, np.ones(len(p), bool))})
        sites = np.array([i.split("_")[1] for i in t.ids])
        for s in np.unique(sites):
            prow.append({"threshold": name, "set": "test", "group": s, "thr": float(t.det_thr[0]), **rates(t, sites == s)})
        prow.append({"threshold": name, "set": "test", "group": "all", "thr": float(t.det_thr[0]),
                     **rates(t, np.ones(len(t), bool))})
    perc = pd.DataFrame(prow)
    perc.to_csv(args.out / "perception.csv", index=False)
    print(perc.pivot_table(index=["set", "group"], columns="threshold", values=["fpr", "recall"]).round(3).to_string())

    # 2. search: rule baselines, both worlds, CV folds 1-4 + test, both thresholds
    specs = []
    for name, (p, t) in variants.items():
        both = concat(p, t)
        both.fold = np.concatenate([p.fold, np.full(len(t), LOCKBOX)])
        for world in WORLDS:
            specs += [{"data": p, "fold": f, "world": world, "thr_name": name} for f in (1, 2, 3, 4)]
            specs.append({"data": both, "fold": LOCKBOX, "world": world, "thr_name": name})
    parts = []
    with mp.get_context("spawn").Pool(args.jobs) as pool_:
        for df in pool_.imap_unordered(_job, specs):
            parts.append(df)
            print(f"  {df.threshold[0]:>8s} {df.world[0]:>6s} fold {df.fold[0]}: "
                  f"greedy-posterior {df[df.policy == 'greedy_posterior'].share_found.mean():.3f} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    S = pd.concat(parts, ignore_index=True)
    S.to_csv(args.out / "search.csv.gz", index=False)

    # paired differences: pooled - per-fold, same photo/policy/level/world
    rng = np.random.default_rng(0)
    S["part"] = np.where(S.fold == LOCKBOX, "test_full", "cv")
    S_clean = S[(S.fold == LOCKBOX) & S.image_id.isin(clean)].assign(part="test_clean")
    rows = []
    for (part, world, pol, L), g in pd.concat([S, S_clean]).groupby(["part", "world", "policy", "level"]):
        w = g.pivot_table(index="image_id", columns="threshold", values=["share_found", "false_alarms"])
        d, lo, hi = paired_ci(w["share_found"]["pooled"].values, w["share_found"]["per_fold"].values, args.n_boot, rng)
        rows.append({"part": part, "world": world, "policy": pol, "level": L, "n_photos": len(w),
                     "per_fold": w["share_found"]["per_fold"].mean(), "pooled": w["share_found"]["pooled"].mean(),
                     "diff": d, "ci_lo": lo, "ci_hi": hi,
                     "fa_per_fold": w["false_alarms"]["per_fold"].mean(), "fa_pooled": w["false_alarms"]["pooled"].mean()})
    P = pd.DataFrame(rows)
    P.to_csv(args.out / "paired.csv", index=False)
    print(P.round(4).to_string(index=False))

    # does the ranking of the rules change?  (greedy-posterior vs greedy-distance gap, per threshold)
    gap = (P.pivot_table(index=["part", "world", "level"], columns="policy", values=["per_fold", "pooled"]))
    gaps = {}
    for t_ in ("per_fold", "pooled"):
        gaps[t_] = (gap[t_]["greedy_posterior"] - gap[t_]["greedy_distance"]).round(4)
    G = pd.DataFrame(gaps)
    print("\ngreedy-posterior minus greedy-distance\n", G.to_string())

    cvp = perc[(perc.set == "cv") & (perc.group != "all")]
    summary = {
        "pooled_threshold": thr_pool, "per_fold_thresholds": thr_fold, "test_threshold_mean_of_folds": thr_test,
        "cv_fold_fpr_range": {t_: [float(cvp[cvp.threshold == t_].fpr.min()), float(cvp[cvp.threshold == t_].fpr.max())]
                              for t_ in variants},
        "cv_fold_recall_range": {t_: [float(cvp[cvp.threshold == t_].recall.min()), float(cvp[cvp.threshold == t_].recall.max())]
                                 for t_ in variants},
        "test_fpr": {t_: float(perc[(perc.set == "test") & (perc.group == "all") & (perc.threshold == t_)].fpr.iloc[0])
                     for t_ in variants},
        "max_abs_share_change": float(P["diff"].abs().max()),
        "max_abs_share_change_greedy_posterior": float(P[P.policy == "greedy_posterior"]["diff"].abs().max()),
        "rule_gap_greedy_posterior_minus_distance": {f"{k[0]}|{k[1]}|B{k[2]}": v for k, v in G.to_dict("index").items()},
        "minutes": (time.time() - t0) / 60,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "rule_gap_greedy_posterior_minus_distance"}, indent=1))


if __name__ == "__main__":
    main()

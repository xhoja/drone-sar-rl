#!/usr/bin/env python3
"""Robustness check: the locked test result with the full 15-model overview prior (notebook 02c).

The lockbox test (notebook 06) was scored with 7 of the 15 overview fold models, because 8 checkpoints
were lost to a full Drive. Notebook 02c retrained the 8 and they reproduce the original out-of-fold
predictions bit for bit (results/overview_retrain/comparison.json), so they are the lost models.

This script changes nothing in the locked result. It
1. scores the 101 test overviews with all 15 fold models (same TTA as scripts/score_test.py),
2. checks that the 7 models used in notebook 06 reproduce the locked test prior,
3. applies the same Platt map (fitted on the pool's out-of-fold ensemble, unchanged),
4. replays the rules and the 3 saved final PPO agents on both priors (same detector, same people),
5. reports perception and search metrics for 7 vs 15 models, with a paired photo bootstrap.

Reads  data/processed/{overviews_128x96,test_episodes_ov2,episodes_ov2}.npz, webapp/models/overview/<tag>/fold*.pt,
       results/test/rl/final_ppo_all/fold5_seed*/model.zip
Writes results/test/full_prior/{summary.json,search.csv.gz,test_episodes_ov2_full15.npz}
Usage: python scripts/test_full_prior.py [--ckpt webapp/models/overview] [--n-boot 5000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar import baselines as B  # noqa: E402
from sar import metrics as M  # noqa: E402
from sar.env import COLS, ROWS, BeliefModel, EpisodeData, SearchEnv, lawnmower_battery  # noqa: E402
from sar.overview import OverviewFCN, predict_logits  # noqa: E402
from sar.rl import LEVELS, RLConfig, evaluate_policy, load_policy  # noqa: E402

PROC = REPO / "data" / "processed"
OUT = REPO / "results" / "test" / "full_prior"
TAGS = ["ov25_cnx", "ov25_cnx_s1", "ov25_cnx_s2"]
K, LOCKBOX = 5, 5
RULES = ["lawnmower", "centre_first", "greedy_overview", "greedy_distance", "greedy_posterior", "rollout", "oracle"]


def score_all(images, ckpt: Path, device) -> np.ndarray:
    zs = np.zeros((len(TAGS), K, len(images), ROWS, COLS), np.float32)
    for s, tag in enumerate(TAGS):
        for k in range(K):
            ck = torch.load(ckpt / tag / f"fold{k}.pt", map_location="cpu", weights_only=False)
            cfg = ck["config"]
            model = OverviewFCN((ROWS, COLS), pretrained=False, dropout=cfg["dropout"], arch=cfg.get("arch", "resnet18"))
            model.load_state_dict(ck["state_dict"])
            zs[s, k] = predict_logits(model.to(device), images, device, tuple(cfg["input_size"]), tta=True)
            del model
            print(f"  {tag}/fold{k} scored", flush=True)
    return zs


def concat(a: EpisodeData, b: EpisodeData) -> EpisodeData:
    s = max(a.person_cells.shape[1], b.person_cells.shape[1])
    pad = lambda pc: np.concatenate([pc, np.zeros((len(pc), s - pc.shape[1]) + pc.shape[2:], bool)], 1)
    return EpisodeData(np.concatenate([a.ids, b.ids]), np.concatenate([a.fold, b.fold]),
                       *(np.concatenate([getattr(a, f), getattr(b, f)]) for f in ("prior_logit", "det_logit", "det_cal_logit", "det_thr")),
                       np.concatenate([pad(a.person_cells), pad(b.person_cells)]), np.concatenate([a.n_people, b.n_people]),
                       {"pool": a.meta, "test": b.meta})


def search(data: EpisodeData) -> pd.DataFrame:
    """Rules (CNN detector) and the 3 final PPO agents on the test photos with people, as in notebook 06."""
    labels, tr = data.cell_people, data.fold != LOCKBOX
    idx = np.flatnonzero((data.fold == LOCKBOX) & (data.n_people > 0))
    rows = []
    for L in LEVELS:
        env = SearchEnv(data, battery=lawnmower_battery(L), detector="cnn", belief=BeliefModel.fit(labels[tr]))
        for pol in B.baseline_policies(labels[tr], LOCKBOX) + [B.RolloutPolicy()]:
            rows += [{**r, "level": L, "seed": 0} for r in B.evaluate(env, pol, idx)]
    df = pd.DataFrame(rows)
    belief = BeliefModel.fit(labels[tr])
    for run in sorted((REPO / "results" / "test" / "rl" / "final_ppo_all").glob("fold5_seed*")):
        c = json.loads((run / "config.json").read_text())
        cfg = RLConfig(**{k: v for k, v in c.items() if k in RLConfig.__dataclass_fields__})
        cfg.channels, cfg.levels = tuple(cfg.channels), tuple(cfg.levels)
        pol, _ = load_policy(run)
        df = pd.concat([df, pd.DataFrame(evaluate_policy(pol, data, idx, cfg, belief)).assign(policy="ppo", seed=c["seed"])],
                       ignore_index=True)
    return df[["policy", "seed", "image_id", "level", "n_people", "found", "share_found"]]


def per_photo(df):
    return df.groupby(["policy", "level", "image_id"]).share_found.mean()


def paired(a: pd.Series, b: pd.Series, n_boot: int, rng) -> dict:
    d = (b - a).dropna().values
    bs = rng.choice(d, (n_boot, len(d))).mean(1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "photos_better": int((d > 1e-9).sum()), "photos_worse": int((d < -1e-9).sum()), "n_photos": len(d)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=REPO / "webapp" / "models" / "overview")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    locked = EpisodeData.load(PROC / "test_episodes_ov2.npz")
    a_ov, b_ov = locked.meta["platt_overview"]
    ov = np.load(PROC / "overviews_128x96.npz")
    test = ov["split"] == "test"
    ids, images = ov["ids"][test].astype(str), ov["images"][test]
    assert (ids == locked.ids.astype(str)).all()
    print(f"{len(ids)} test photos | device {device}")

    zs = score_all(images, args.ckpt, device)
    have7 = np.ones((len(TAGS), K), bool)
    for m in locked.meta["overview_missing_checkpoints"]:
        tag, f = m.split("/")
        have7[TAGS.index(tag), int(f[4])] = False
    prior7 = a_ov * zs[have7].mean(0) + b_ov
    prior15 = a_ov * zs.reshape(-1, *zs.shape[2:]).mean(0) + b_ov
    repro = float(np.abs(prior7 - locked.prior_logit).max())
    print(f"7-model subset vs locked prior: max abs diff {repro:.2e}")
    assert repro < 0.05, "the 7-model subset does not reproduce the locked test prior"
    sd15 = abs(a_ov) * np.mean([zs[:, k].std(0, ddof=1) for k in range(K)], 0)

    full = EpisodeData(locked.ids, locked.fold, prior15.astype(np.float32), locked.det_logit, locked.det_cal_logit,
                       locked.det_thr, locked.person_cells, locked.n_people,
                       {**locked.meta, "overview_tag": "ov25_cnx_ens3 (all 15 fold models, TTA; notebook 02c retrain)",
                        "overview_missing_checkpoints": []}, prior_std=sd15.astype(np.float32))
    OUT.mkdir(parents=True, exist_ok=True)
    full.save(OUT / "test_episodes_ov2_full15.npz")

    clean = set(locked.meta["clean_ids"])
    is_clean = np.array([i in clean for i in ids])
    perc = {}
    for part, mask in (("all", np.ones(len(ids), bool)), ("clean", is_clean)):
        perc[part] = {name: {k: float(v) for k, v in M.search_metrics(p[mask], locked.cell_people[mask]).items()}
                      for name, p in (("models7", locked.prior_logit), ("models15", prior15))}
    print("overview within-image AUC (all):", {k: round(v["within_image_auc"], 4) for k, v in perc["all"].items()})

    pool = EpisodeData.load(PROC / "episodes_ov2.npz")
    rows = []
    for name, d in (("models7", locked), ("models15", full)):
        df = search(concat(pool, d)).assign(prior=name)
        rows.append(df)
        print(f"  search on {name} prior done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    S = pd.concat(rows, ignore_index=True)
    S.to_csv(OUT / "search.csv.gz", index=False)

    # check the replay on the locked prior against the numbers notebook 06 logged
    base = pd.read_csv(REPO / "results" / "test" / "baselines_test.csv.gz").query("detector == 'cnn'")
    ref = base.groupby(["policy", "level"]).share_found.mean()
    from sar import rl_eval as E
    ref_ppo = E.per_photo(E.load_runs(REPO / "results" / "test" / "rl", "final_ppo_all")).groupby("level").share_found.mean()
    got = S[S.prior == "models7"]
    gp = got.groupby(["policy", "level", "image_id"]).share_found.mean().groupby(["policy", "level"]).mean()
    replay_err = max(max(abs(gp[(q, L)] - ref[(q, L)]) for q in RULES for L in LEVELS),
                     max(abs(gp[("ppo", L)] - ref_ppo[L]) for L in LEVELS))
    print(f"replay on the locked prior vs notebook 06: max abs diff in mean share {replay_err:.2e}")

    rng = np.random.default_rng(0)
    pp = {n: per_photo(S[S.prior == n]) for n in ("models7", "models15")}
    res = {"by_policy": {}, "paired_15_minus_7": {}}
    for part in ("full", "clean"):
        keep = (lambda s: s) if part == "full" else (lambda s: s[s.index.get_level_values("image_id").isin(clean)])
        res["by_policy"][part] = {q: {str(L): {n: float(keep(pp[n]).loc[(q, L)].mean()) for n in pp} for L in LEVELS}
                                  for q in RULES + ["ppo"]}
        res["paired_15_minus_7"][part] = {q: {str(L): paired(keep(pp["models7"]).loc[(q, L)], keep(pp["models15"]).loc[(q, L)],
                                                           args.n_boot, rng) for L in LEVELS}
                                          for q in ("ppo", "greedy_posterior", "lawnmower")}
        g = {n: keep(pp[n]) for n in pp}
        res["paired_15_minus_7"][part]["ppo_minus_greedy_posterior"] = {
            str(L): {n: paired(g[n].loc[("greedy_posterior", L)], g[n].loc[("ppo", L)], args.n_boot, rng) for n in pp}
            for L in LEVELS}

    summary = {"what": "locked test result re-run with all 15 overview models (robustness check; main numbers unchanged)",
               "platt_overview": [float(a_ov), float(b_ov)], "seven_model_reproduction_max_abs_logit_diff": repro,
               "replay_vs_notebook07_max_abs_share_diff": float(replay_err),
               "prior_logit_15_vs_7": {"max_abs_diff": float(np.abs(prior15 - locked.prior_logit).max()),
                                       "corr": float(np.corrcoef(prior15.ravel(), locked.prior_logit.ravel())[0, 1])},
               "perception": perc, **res, "minutes": (time.time() - t0) / 60}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for part in ("full", "clean"):
        print(f"\n{part} test, share found (7 models -> 15 models)")
        for q in ("lawnmower", "greedy_posterior", "rollout", "ppo", "oracle"):
            print(f"  {q:17s}", "  ".join(f"B{L} {v['models7']:.3f}->{v['models15']:.3f}"
                                          for L, v in res["by_policy"][part][q].items()))
        p = res["paired_15_minus_7"][part]["ppo"]["32"]
        print(f"  PPO 15-7 at B32: {p['diff']:+.4f} CI {p['ci95'][0]:+.4f} {p['ci95'][1]:+.4f}")
    print(f"wrote {OUT.relative_to(REPO)} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()

"""Equivalence tests (TOST) for the "PPO ties greedy" claims in the static world.

A non-significant difference is not evidence that two strategies are the same:
it can also mean too little power. Two one-sided tests (TOST) check instead
whether the paired difference lies inside a margin +-delta set in advance.
Equivalence at level alpha holds when both one-sided tests reject, which is the
same as the (1 - 2*alpha) = 90 % confidence interval lying inside +-delta.

Margin: delta = 0.01 share of people found (one person in a hundred), five
times the largest seed spread of the agents (0.002). The script also reports,
for every comparison, the smallest margin at which equivalence would hold, so
a reader can apply their own.

Data (all already saved, no training):
    CV    results/rl_ov2/final_ppo/fold{1..4}_seed{0,1,2}/episodes.csv.gz
          results/rl_ov2/baselines_episodes.csv.gz        (folds 1-4, cnn detector)
    test  results/test/rl/final_ppo_all/fold5_seed{0,1,2}/episodes.csv.gz
          results/test/baselines_test.csv.gz              (cnn detector)
          data/processed/test_clean.json                  (26 clean photos)
The agent's score per photo is the mean over its 3 seeds, as in the report.

Writes results/equivalence/equivalence.csv and summary.json.
Usage: python scripts/equivalence.py [--delta 0.01] [--alpha 0.05]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
RULES = ["greedy_distance", "greedy_posterior", "rollout"]
LEVELS = [16, 24, 32]


def tost_paired(diff: np.ndarray, delta: float, alpha: float) -> dict:
    """Paired t-based TOST on per-photo differences (agent minus rule)."""
    n = len(diff)
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    df = n - 1
    if se == 0:  # identical on every photo
        return dict(n=n, mean_diff=mean, ci90_lo=mean, ci90_hi=mean, p_lower=0.0,
                    p_upper=0.0, p_tost=0.0, equivalent=abs(mean) < delta, min_margin=abs(mean))
    p_lower = 1 - stats.t.cdf((mean + delta) / se, df)  # H0: diff <= -delta
    p_upper = stats.t.cdf((mean - delta) / se, df)      # H0: diff >= +delta
    t_crit = stats.t.ppf(1 - alpha, df)
    lo, hi = mean - t_crit * se, mean + t_crit * se
    return dict(n=n, mean_diff=mean, ci90_lo=lo, ci90_hi=hi, p_lower=float(p_lower),
                p_upper=float(p_upper), p_tost=float(max(p_lower, p_upper)),
                equivalent=bool(max(p_lower, p_upper) < alpha), min_margin=float(max(abs(lo), abs(hi))))


def agent_scores(pattern_dirs: list[Path]) -> pd.DataFrame:
    """Per (image_id, level) share found, averaged over seeds."""
    frames = [pd.read_csv(d / "episodes.csv.gz") for d in pattern_dirs]
    if not frames:
        raise SystemExit(f"no agent episodes found: {pattern_dirs}")
    ep = pd.concat(frames)
    ep = ep[ep["flip"] == 0]
    return ep.groupby(["image_id", "level"], as_index=False)["share_found"].mean()


def rule_scores(path: Path, folds: list[int] | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[(df["detector"] == "cnn") & (df["flip"] == 0)]
    if "budget_mode" in df:
        df = df[df["budget_mode"] == "battery"]
    if folds is not None:
        df = df[df["fold"].isin(folds)]
    return df[["policy", "image_id", "level", "share_found"]]


def compare(agent: pd.DataFrame, rules: pd.DataFrame, split: str, delta: float, alpha: float,
            keep: set[str] | None = None) -> list[dict]:
    rows = []
    for rule in RULES:
        r = rules[rules["policy"] == rule]
        m = agent.merge(r, on=["image_id", "level"], suffixes=("_agent", "_rule"))
        if keep is not None:
            m = m[m["image_id"].isin(keep)]
        for lvl in LEVELS:
            x = m[m["level"] == lvl]
            if x.empty:
                continue
            d = (x["share_found_agent"] - x["share_found_rule"]).to_numpy()
            res = tost_paired(d, delta, alpha)
            rows.append(dict(split=split, agent="ppo", rule=rule, battery=lvl,
                             agent_mean=float(x["share_found_agent"].mean()),
                             rule_mean=float(x["share_found_rule"].mean()), **res))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "equivalence")
    args = ap.parse_args()

    cv_dirs = sorted((REPO / "results/rl_ov2/final_ppo").glob("fold[1-4]_seed[0-2]"))
    test_dirs = sorted((REPO / "results/test/rl/final_ppo_all").glob("fold5_seed[0-2]"))
    clean = set(json.loads((REPO / "data/processed/test_clean.json").read_text())["test_clean"])

    rows = compare(agent_scores(cv_dirs), rule_scores(REPO / "results/rl_ov2/baselines_episodes.csv.gz", [1, 2, 3, 4]),
                   "cv", args.delta, args.alpha)
    test_agent = agent_scores(test_dirs)
    test_rules = rule_scores(REPO / "results/test/baselines_test.csv.gz", None)
    rows += compare(test_agent, test_rules, "test_full", args.delta, args.alpha)
    rows += compare(test_agent, test_rules, "test_clean", args.delta, args.alpha, keep=clean)

    res = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out / "equivalence.csv", index=False, float_format="%.5f")
    summary = {
        "method": "paired t-based TOST on per-photo share found (agent = mean of 3 seeds); "
                  "equivalent iff the 90% CI of the mean difference lies inside +-delta",
        "delta": args.delta, "alpha": args.alpha,
        "agent_cv_runs": len(cv_dirs), "agent_test_runs": len(test_dirs),
        "by_split": {
            s: {"equivalent": int(g["equivalent"].sum()), "of": int(len(g)),
                "largest_min_margin": round(float(g["min_margin"].max()), 4)}
            for s, g in res.groupby("split")
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))

    pd.set_option("display.width", 160)
    show = res[["split", "rule", "battery", "agent_mean", "rule_mean", "mean_diff", "ci90_lo", "ci90_hi",
                "p_tost", "equivalent", "min_margin", "n"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps(summary["by_split"], indent=1))


if __name__ == "__main__":
    main()

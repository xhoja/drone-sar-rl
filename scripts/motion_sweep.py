"""Motion-rate sweep: how does the learning gain depend on how much people move?

The moving-people world (05b/05c) was run at one rate, 0.05 moves per battery
unit. This script repeats the comparison at several rates with everything else
fixed (found-aware belief for every strategy, the PPO settings of notebook 05,
folds 1-4 x seeds 0-2, 300k steps), so the learning gain becomes a curve:
rate 0 is the static world with the found-aware belief, larger rates make a
checked cell go stale faster.

Rate 0.05 is not re-run: its results come from notebook 05c
(results/planners/A3, results/rl_planners/b_ppo_fa).

    python scripts/motion_sweep.py run        # resumable; finished parts are skipped
    python scripts/motion_sweep.py summarize  # table + figure

Outputs
    results/planners/A3_r<rate>/            greedy-posterior and greedy-distance episodes
    results/rl_sweep/ppo_fa_r<rate>/        PPO-FA runs (one folder per fold and seed)
    results/motion_sweep/summary.csv        per rate and battery: PPO, best rule, gain, 95% CI, Wilcoxon p
    figures/motion_sweep/gain_vs_rate.png
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

EP = REPO / "data/processed/episodes_ov2.npz"
RATES_NEW = [0.0, 0.025, 0.1, 0.2]
RATE_EXISTING = 0.05
RULES = ["greedy_posterior", "greedy_distance"]
LEVELS, FOLDS, SEEDS, STEPS = [16, 24, 32], [1, 2, 3, 4], [0, 1, 2], 300_000


def rtag(rate: float) -> str:
    return f"r{rate:g}"


def planner_dir(rate: float) -> Path:
    return REPO / "results/planners" / ("A3" if rate == RATE_EXISTING else f"A3_{rtag(rate)}")


def ppo_dir(rate: float) -> tuple[Path, str]:
    if rate == RATE_EXISTING:
        return REPO / "results/rl_planners", "b_ppo_fa"
    return REPO / "results/rl_sweep", f"ppo_fa_{rtag(rate)}"


def sh(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def run(rates: list[float], jobs: int) -> None:
    flags = json.loads((REPO / "results/rl_ov2/choice.json").read_text())["ppo"]["flags"].split()
    for rate in rates:
        sh([sys.executable, "scripts/run_planners.py", "--world", "A3", "--move-rate", str(rate),
            "--planners", *RULES, "--tag", f"A3_{rtag(rate)}", "--jobs", str(jobs), "--episodes", str(EP)])
    for rate in rates:
        root, tag = ppo_dir(rate)
        sh([sys.executable, "scripts/train_rl.py", "--tag", tag, "--algo", "ppo", *flags,
            "--move-rate", str(rate), "--found-aware", "--eval-folds", *map(str, FOLDS),
            "--seeds", *map(str, SEEDS), "--steps", str(STEPS), "--jobs", str(jobs),
            "--episodes", str(EP), "--out", str(root)])


def per_photo(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["n_people"] > 0]
    if "flip" in df:
        df = df[df["flip"] == 0]
    return df.groupby(["image_id", "level"], as_index=False)["share_found"].mean()


def summarize(rates: list[float]) -> pd.DataFrame:
    from scipy.stats import wilcoxon

    from sar import rl_eval as E
    from sar.metrics import cluster_bootstrap_ci

    rows = []
    for rate in rates:
        root, tag = ppo_dir(rate)
        ppo = E.load_runs(root, tag)
        rules = {r: planner_dir(rate) / f"{r}.csv.gz" for r in RULES}
        if ppo.empty or not all(p.exists() for p in rules.values()):
            print(f"rate {rate:g}: not complete yet, skipped")
            continue
        n_runs = ppo.groupby(["eval_fold", "seed"]).ngroups
        ppo = per_photo(ppo)
        rule_pp = {r: per_photo(pd.read_csv(p)) for r, p in rules.items()}
        for lvl in LEVELS:
            means = {r: rp[rp.level == lvl].share_found.mean() for r, rp in rule_pp.items()}
            best = max(means, key=means.get)
            m = ppo[ppo.level == lvl].merge(rule_pp[best][rule_pp[best].level == lvl], on=["image_id", "level"],
                                            suffixes=("_ppo", "_rule"))
            d = (m.share_found_ppo - m.share_found_rule).to_numpy()
            mean, lo, hi = cluster_bootstrap_ci(d)
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            rows.append(dict(move_rate=rate, battery=lvl, ppo=m.share_found_ppo.mean(), best_rule=best,
                             rule=m.share_found_rule.mean(), gain=mean, ci_lo=lo, ci_hi=hi, wilcoxon_p=p,
                             n_photos=len(m), ppo_runs=n_runs))
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    from statsmodels.stats.multitest import multipletests
    res["holm_p"] = multipletests(res.wilcoxon_p, method="holm")[1]
    out = REPO / "results/motion_sweep"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "summary.csv", index=False, float_format="%.5f")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    plot(res)
    return res


def plot(res: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    colors = {16: "#4c7fe0", 24: "#d6336c", 32: "#1baf7a"}
    for lvl, g in res.groupby("battery"):
        g = g.sort_values("move_rate")
        x = g.move_rate.to_numpy()
        ax.fill_between(x, g.ci_lo, g.ci_hi, color=colors[lvl], alpha=0.15, linewidth=0)
        ax.plot(x, g.gain, "-o", color=colors[lvl], ms=4, label=f"battery {lvl}")
        for _, r in g[g.holm_p < 0.05].iterrows():
            ax.plot(r.move_rate, r.gain, "o", ms=8, mfc="none", mec=colors[lvl], mew=1.4)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axvline(RATE_EXISTING, color="0.7", lw=0.8, ls=":")
    ax.set_xlabel("people's move rate (moves per battery unit)")
    ax.set_ylabel("PPO-FA minus best greedy rule")
    ax.set_title("Learning gain vs. how much people move (CV, folds 1-4)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = REPO / "figures/motion_sweep"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "gain_vs_rate.png", dpi=200)
    print("figure:", out / "gain_vs_rate.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "summarize"])
    ap.add_argument("--rates", type=float, nargs="+", default=RATES_NEW)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.step == "run":
        run(args.rates, args.jobs)
    else:
        summarize(sorted(set(args.rates) | {RATE_EXISTING}))


if __name__ == "__main__":
    main()

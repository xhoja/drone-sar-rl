"""How greedy is the learned agent? Step-by-step agreement of PPO with greedy-posterior.

Answers the review question "the PPO agent acts greedy". For every decision the agent makes on a held-out
photo, ask greedy-posterior (highest belief per unit cost) what it would do in the SAME state, and record
whether the two agree. Done for the static world and for the moving-people world (found-aware belief),
where the report found learning pays off. Separately each policy flies its own full episode (same A3 random
start) so the score difference can be split into photos where the agent deviated and photos where it did not.

Agents: the held-out agents of the cross-validation (pool folds 1-4, seed 0; fold 0 was the tuning fold)
and the test agents (fold 5, seed 0), exactly the ones sar.demo uses, plus PPO-FA in the moving world.
Pure numpy env + small policy nets on CPU: a few minutes.

    python scripts/greedy_agreement.py            # -> results/agreement/{steps.csv.gz,episodes.csv.gz,summary.json}
                                                  #    figures/agreement/agreement.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sar import baselines as B  # noqa: E402
from sar.demo import LOCKBOX, Demo  # noqa: E402
from sar.rl import LEVELS, RLConfig, level_battery, load_policy, make_env  # noqa: E402

OUT = REPO / "results" / "agreement"
FIG = REPO / "figures" / "agreement"

# (world label, agent label, run dir for a pool fold, run dir for the test fold)
AGENTS = [
    ("static", "PPO", lambda f: REPO / "results" / "rl_ov2" / "final_ppo" / f"fold{f}_seed0",
     REPO / "results" / "test" / "rl" / "final_ppo_all" / f"fold{LOCKBOX}_seed0"),
    ("moving", "PPO-FA", lambda f: REPO / "results" / "rl_planners" / "b_ppo_fa" / f"fold{f}_seed0",
     REPO / "results" / "test" / "rl" / "a3_ppo_fa_all" / f"fold{LOCKBOX}_seed0"),
    ("moving", "distilled+PPO", lambda f: REPO / "results" / "rl_planners" / "b_ppo_ft" / f"fold{f}_seed0",
     REPO / "results" / "test" / "rl" / "a3_ppo_ft_all" / f"fold{LOCKBOX}_seed0"),
]


def seed_of(env, index: int, flip: int = 0):
    return 7919 * int(index) + int(flip) + 1 if getattr(env, "move_rate", 0) else None  # = baselines.run_episode


def shadow_episode(env, agent, greedy, index: int) -> tuple[list[dict], dict]:
    """The agent flies; at every state greedy says what it would pick. Returns per-step rows + summary."""
    env.reset(seed=seed_of(env, index), options={"index": index, "flip": 0})
    rows, done, k = [], not env.action_masks().any(), 0
    while not done:
        mask = env.action_masks()[: env.g.n]
        score = np.where(mask, env.belief / env.costs(), -np.inf)
        g = int(np.argmax(score))
        a = int(agent(env))
        rank = int((score > score[a]).sum()) + 1 if a < env.g.n else -1  # 1 = greedy's own choice
        rows.append({"step": k, "agree": a == g, "greedy_rank": rank, "revisit": bool(a < env.g.n and env.visited[a]),
                     "cost_ratio": float(env.costs()[a] / env.costs()[g]) if a < env.g.n else np.nan,
                     "battery_left": float(env.battery / env.battery0)})
        _, _, done, _, _ = env.step(a)
        done = done or not env.action_masks().any()
        k += 1
    return rows, env.summary()


def main() -> None:
    t0 = time.time()
    D = Demo(REPO)
    greedy = B.GreedyPosterior()
    folds = [f for f in D.pool_folds] + ([LOCKBOX] if D.has_test else [])
    steps, eps = [], []
    for world, name, pool_run, test_run in AGENTS:
        for fold in folds:
            run = test_run if fold == LOCKBOX else pool_run(fold)
            if not run.exists():
                print(f"  skip {name} fold {fold}: {run} missing")
                continue
            agent, cfg = load_policy(run)
            c = RLConfig(**{**cfg, "channels": tuple(cfg["channels"]), "levels": tuple(cfg["levels"])})
            idx = np.flatnonzero((D.data.fold == fold) & (D.data.n_people > 0))
            split = "test" if fold == LOCKBOX else "cv"
            for L in LEVELS:
                env = make_env(D.data, idx, c, D._belief(fold), battery=level_battery(D.data, L), augment=False)
                for i in idx:
                    rows, s_agent = shadow_episode(env, agent, greedy, int(i))
                    s_greedy = B.run_episode(env, greedy, int(i))
                    tag = {"world": world, "agent": name, "split": split, "fold": fold, "level": L, "image_id": s_agent["image_id"]}
                    steps += [{**tag, **r} for r in rows]
                    eps.append({**tag, "n_steps": len(rows), "agree_steps": sum(r["agree"] for r in rows),
                                "identical": all(r["agree"] for r in rows),
                                "first_diff": next((r["step"] for r in rows if not r["agree"]), -1),
                                "share_agent": s_agent["share_found"], "share_greedy": s_greedy["share_found"]})
            print(f"  {world:6s} {name:14s} fold {fold}: {len(idx)} photos x {len(LEVELS)} batteries  ({time.time() - t0:.0f}s)", flush=True)

    S, E = pd.DataFrame(steps), pd.DataFrame(eps)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "steps.csv.gz", index=False)
    E.to_csv(OUT / "episodes.csv.gz", index=False)

    summary = {}
    for (world, name, split), e in E.groupby(["world", "agent", "split"], sort=False):
        s = S[(S.world == world) & (S.agent == name) & (S.split == split)]
        dev = s[~s.agree]
        diff = e[~e.identical]
        summary[f"{world}|{name}|{split}"] = {
            "photos": int(e.image_id.nunique()), "episodes": len(e), "decisions": len(s),
            "step_agreement": round(float(s.agree.mean()), 4),
            "step_agreement_by_level": {int(L): round(float(g.agree.mean()), 4) for L, g in s.groupby("level")},
            "episodes_identical": round(float(e.identical.mean()), 4),
            "deviations": len(dev),
            "deviation_revisit_share": round(float(dev.revisit.mean()), 4) if len(dev) else None,
            "deviation_median_greedy_rank": float(dev.greedy_rank.median()) if len(dev) else None,
            "deviation_median_cost_ratio": round(float(dev.cost_ratio.median()), 3) if len(dev) else None,
            "deviation_median_battery_left": round(float(dev.battery_left.median()), 3) if len(dev) else None,
            "share_agent": round(float(e.share_agent.mean()), 4), "share_greedy": round(float(e.share_greedy.mean()), 4),
            "gain_all": round(float((e.share_agent - e.share_greedy).mean()), 4),
            "gain_when_deviating": round(float((diff.share_agent - diff.share_greedy).mean()), 4) if len(diff) else None,
            "deviating_episodes_better_worse_same": [int((diff.share_agent > diff.share_greedy).sum()),
                                                     int((diff.share_agent < diff.share_greedy).sum()),
                                                     int((diff.share_agent == diff.share_greedy).sum())],
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(f"{k:32s} agree {v['step_agreement']:.3f}  identical {v['episodes_identical']:.3f}  "
              f"revisit|dev {v['deviation_revisit_share']}  gain {v['gain_all']:+.4f}  "
              f"gain|dev {v['gain_when_deviating']}  b/w/s {v['deviating_episodes_better_worse_same']}")
    figure(S, E)
    print(f"done in {time.time() - t0:.0f}s")


def figure(S: pd.DataFrame, E: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    cols = {"PPO": "#d6336c", "PPO-FA": "#7b3fbf", "distilled+PPO": "#1c7ed6"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    groups = [(w, a) for w, a in S[["world", "agent"]].drop_duplicates().itertuples(index=False)]
    x = np.arange(len(groups))
    for j, split in enumerate(["cv", "test"]):
        v = [S[(S.world == w) & (S.agent == a) & (S.split == split)].agree.mean() for w, a in groups]
        ax[0].bar(x + (j - 0.5) * 0.38, [1 - y for y in v], 0.38, color=[cols[a] for _, a in groups],
                  alpha=1.0 if split == "cv" else 0.5, label="cross-validation" if split == "cv" else "test")
    ax[0].set_xticks(x, [f"{a}\n({w} world)" for w, a in groups], fontsize=8)
    ax[0].set_ylabel("decisions that differ from greedy")
    ax[0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("How often the agent overrides greedy", fontsize=10)
    for w, a in groups:
        s = S[(S.world == w) & (S.agent == a) & (S.split == "cv")]
        b = pd.cut(1 - s.battery_left, np.linspace(0, 1, 11), include_lowest=True)
        y = 1 - s.groupby(b, observed=False).agree.mean()
        ax[1].plot(np.linspace(0.05, 0.95, 10), y.values, "-o", ms=3, color=cols[a], label=f"{a} ({w})")
    ax[1].set_xlabel("battery used")
    ax[1].set_ylabel("decisions that differ from greedy")
    ax[1].xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax[1].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax[1].set_ylim(0, 0.8)
    ax[1].legend(frameon=False, fontsize=8, loc="upper right")
    ax[1].set_title("When in the flight it overrides (cross-validation)", fontsize=10)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "agreement.png", dpi=180)


if __name__ == "__main__":
    main()

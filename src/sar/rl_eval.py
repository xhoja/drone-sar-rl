"""Evaluation helpers for notebook 05: collect RL runs, paired comparisons with the baselines, behaviour.

Unit of analysis = a photo at a battery level. RL results are first averaged over seeds per photo,
so seeds measure training noise, not extra samples. Comparisons are paired on the same photos:
mean difference with a bootstrap interval over photos, Wilcoxon signed-rank test (zero differences
split, Pratt), Holm correction over every (baseline, level) comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sar.env import COLS, ROWS, lawnmower_battery

KEY = ["image_id", "level"]
COLS_EP = ["image_id", "fold", "level", "n_people", "found", "share_found", "visits", "battery_used", "false_alarms",
           "first_find_battery", "survival", "revisits", "moves",  # survival, revisits, moves: harder worlds (05b) only
           "scans", "scan_battery"]  # altitude action (05d) only


def load_runs(root: Path, tag: str) -> pd.DataFrame:
    """All episodes of results/rl/<tag>/fold*_seed*/episodes.csv.gz with tag, seed and eval_fold columns."""
    out = []
    for d in sorted((Path(root) / tag).glob("fold*_seed*")):
        f = d / "episodes.csv.gz"
        if not f.exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        df = pd.read_csv(f)
        out.append(df.assign(tag=tag, seed=s["seed"], eval_fold=s["eval_fold"]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def load_history(root: Path, tag: str) -> pd.DataFrame:
    rows = []
    for d in sorted((Path(root) / tag).glob("fold*_seed*")):
        if (d / "history.json").exists():
            s = json.loads((d / "summary.json").read_text())
            for h in json.loads((d / "history.json").read_text()):
                rows.append({**h, "tag": tag, "seed": s["seed"], "eval_fold": s["eval_fold"]})
    return pd.DataFrame(rows)


def per_photo(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds per (photo, level); photos with people only."""
    p = df[df.n_people > 0]
    num = [c for c in COLS_EP if c not in ("image_id", "fold", "level", "n_people") and c in p]
    g = p.groupby(KEY, as_index=False).agg({**{c: "mean" for c in num}, "fold": "first", "n_people": "first"})
    return g


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_vs_baselines(rl: pd.DataFrame, base: pd.DataFrame, policies, levels, n_boot=5000, seed=0,
                        metric: str = "share_found") -> pd.DataFrame:
    """rl: per_photo() of an agent; base: baseline episode records (one per photo/level/policy).
    ``metric``: the per-photo score compared (share_found; survival in the time-critical world).

    Returns one row per (policy, level): means, difference RL - baseline with a bootstrap CI over
    photos, wins/ties/losses, Wilcoxon p and Holm-adjusted p."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    rows = []
    for pol in policies:
        b = base[(base.policy == pol) & (base.n_people > 0)][KEY + [metric]].rename(columns={metric: "b"})
        for L in levels:
            m = rl[rl.level == L][KEY + [metric]].rename(columns={metric: "share_found"}).merge(b[b.level == L], on=KEY)
            d = (m.share_found - m.b).values
            if len(d) == 0:
                continue
            boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
            nz = np.abs(d) > 1e-12
            p = wilcoxon(d, zero_method="pratt").pvalue if nz.any() else 1.0
            rows.append({"baseline": pol, "level": L, "n_photos": len(d), "rl": m.share_found.mean(), "base": m.b.mean(),
                         "diff": d.mean(), "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                         "wins": int((d > 1e-12).sum()), "ties": int((~nz).sum()), "losses": int((d < -1e-12).sum()),
                         "p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out.p.values)
    return out


# ---------------------------------------------------------------------------
# Behaviour (RQ2): replay a policy and record every step
# ---------------------------------------------------------------------------


def trace(env, policy, indices, level: int) -> pd.DataFrame:
    """One row per visit: photo, step, cell, flight distance, whether the detector fired and a person was found."""
    rows = []
    cols, nbrs = env.g.cols, env.g.neighbours
    for i in indices:
        seed = 7919 * int(i) + 1 if getattr(env, "move_rate", 0) else None  # as in baselines.run_episode
        env.reset(seed=seed, options={"index": int(i), "flip": 0,
                                      "battery": lawnmower_battery(level, rows=env.g.rows, cols=cols)})
        step, prev = 0, None
        while env.action_masks().any():
            a = policy(env)
            found_before = int(env.found.sum())
            pos = env.pos
            env.step(a)
            r, c = divmod(a, cols)
            rows.append({"image_id": env.image_id, "level": level, "step": step, "cell": a, "row": r, "col": c,
                         "flight": float(np.hypot(r - pos[0], c - pos[1])), "fired": bool(env.fires[a]),
                         "new_found": int(env.found.sum()) - found_before,
                         "revisit": bool(env.visited[a]) and a in env.path[:-1],
                         "adjacent_to_prev": prev is not None and a in nbrs[prev]})
            prev, step = a, step + 1
    return pd.DataFrame(rows)


def behaviour_summary(t: pd.DataFrame) -> dict:
    """Search habits from a trace: reaction to a find, flight per step, visits per photo."""
    t = t.sort_values(["image_id", "step"]).copy()
    t["prev_found"] = t.groupby("image_id").new_found.shift(1).fillna(0) > 0
    t["prev_fired"] = t.groupby("image_id").fired.shift(1).fillna(False).astype(bool)
    nxt = t[t.step > 0]
    return {"visits_per_photo": t.groupby("image_id").size().mean(),
            "mean_flight_per_visit": t.flight.mean(),
            "p_adjacent_after_find": nxt[nxt.prev_found].adjacent_to_prev.mean() if nxt.prev_found.any() else np.nan,
            "p_adjacent_after_silent": nxt[~nxt.prev_fired].adjacent_to_prev.mean(),
            "first_cell_centre_dist": float(np.hypot(t[t.step == 0].row - (ROWS - 1) / 2, t[t.step == 0].col - (COLS - 1) / 2).mean())}


def first_visit_map(t: pd.DataFrame, k: int = 3) -> np.ndarray:
    """(rows, cols) share of photos in which the cell is among the first k visits."""
    n = t.image_id.nunique()
    m = np.zeros(ROWS * COLS)
    for c, cnt in t[t.step < k].cell.value_counts().items():
        m[int(c)] = cnt / max(n, 1)
    return m.reshape(ROWS, COLS)

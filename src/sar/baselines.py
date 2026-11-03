"""Hand-written search policies and the evaluation loop shared with the RL agents.

Every policy is a callable ``policy(env) -> action`` that only uses what a real drone would know
(prior, belief, visited cells, outcomes, costs), except the oracle, which is an upper reference.

| name              | chooses among affordable unvisited cells the one with the highest ...        |
|-------------------|-------------------------------------------------------------------------------|
| random            | (uniform)                                                                     |
| lawnmower         | next cell of the boustrophedon sweep from the launch corner (the practice)    |
| centre_first      | training-fold share of photos with a person in that cell (camera-operator bias)|
| greedy_overview   | overview probability                                                          |
| greedy_distance   | overview probability / battery cost (expected people per unit of battery)     |
| greedy_posterior  | belief-map probability / battery cost                                         |
| oracle            | undiscovered detectable people / cost (knows the answer; not reachable)       |
"""

from __future__ import annotations

import numpy as np

from sar.env import COLS, ROWS, BeliefModel, SearchEnv, lawnmower_battery, lawnmower_order


def _best(score: np.ndarray, mask: np.ndarray) -> int:
    s = np.where(mask, score, -np.inf)
    return int(np.argmax(s))


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env: SearchEnv) -> int:
        return int(self.rng.choice(np.flatnonzero(env.action_masks())))


class LawnmowerPolicy:
    """Follows the sweep; a cell it can no longer afford is skipped (it never re-plans the route)."""

    name = "lawnmower"
    order = lawnmower_order()

    def __call__(self, env: SearchEnv) -> int:
        m = env.action_masks()
        for a in self.order:
            if m[a]:
                return int(a)
        raise RuntimeError("no valid action")


class PriorPolicy:
    """Static per-cell score map shared by all photos (centre-first uses the training-fold cell rate)."""

    def __init__(self, score_map: np.ndarray, name: str = "centre_first"):
        self.score, self.name = np.asarray(score_map, np.float64).ravel(), name

    @classmethod
    def centre_first(cls, train_labels: np.ndarray) -> "PriorPolicy":
        return cls((train_labels > 0).mean(axis=0), "centre_first")

    def __call__(self, env: SearchEnv) -> int:
        # flipped episodes flip the map too, so the policy sees the same geometry as the photo
        s = self.score.reshape(ROWS, COLS)
        if env.flip in (1, 3):
            s = s[:, ::-1]
        if env.flip in (2, 3):
            s = s[::-1, :]
        return _best(s.ravel(), env.action_masks())


class GreedyOverview:
    name = "greedy_overview"

    def __call__(self, env):
        return _best(env.prior, env.action_masks())


class GreedyDistance:
    name = "greedy_distance"

    def __call__(self, env):
        return _best(env.prior / env.costs(), env.action_masks())


class GreedyPosterior:
    name = "greedy_posterior"

    def __call__(self, env):
        return _best(env.belief / env.costs(), env.action_masks())


class OraclePolicy:
    """Knows where the detector will find people; picks most new people per battery, else nearest cell."""

    name = "oracle"

    def __call__(self, env):
        m = env.action_masks()
        gain = np.zeros(ROWS * COLS)
        if env.n_people:
            gain = (env.person_cells[~env.found].sum(axis=0) * env.fires).astype(np.float64)
        if (gain[m] > 0).any():
            return _best(gain / env.costs(), m)
        return _best(-env.costs(), m)


def baseline_policies(train_labels: np.ndarray, seed: int = 0) -> list:
    return [RandomPolicy(seed), LawnmowerPolicy(), PriorPolicy.centre_first(train_labels), GreedyOverview(),
            GreedyDistance(), GreedyPosterior(), OraclePolicy()]


def run_episode(env: SearchEnv, policy, index: int, flip: int = 0) -> dict:
    env.reset(options={"index": index, "flip": flip})
    done = not env.action_masks().any()
    ret = 0.0
    while not done:
        _, r, done, _, _ = env.step(policy(env))
        ret += r
    return {**env.summary(), "return": ret}


def evaluate(env: SearchEnv, policy, indices, name: str | None = None, flips=(0,)) -> list[dict]:
    """One episode per (photo, flip); returns episode records tagged with the policy name."""
    name = name or getattr(policy, "name", type(policy).__name__)
    return [{"policy": name, **run_episode(env, policy, int(i), f)} for i in indices for f in flips]


def found_curve(records: list[dict], grid: np.ndarray) -> np.ndarray:
    """Mean per-photo share of people found by battery used <= g, for each g in grid (photos with people)."""
    rows = [r for r in records if r["n_people"] > 0]
    out = np.zeros((len(rows), len(grid)))
    for k, r in enumerate(rows):
        fb = np.asarray(r["find_battery"])
        out[k] = (fb[None, :] <= grid[:, None]).sum(axis=1) / r["n_people"]
    return out.mean(axis=0)


# ---------------------------------------------------------------------------
# Cross-fitted evaluation of all baselines (notebook 05, scripts/run_baselines.py)
# ---------------------------------------------------------------------------

LEVELS = (16, 24, 32)  # battery levels: the lawnmower covers 1/3, 1/2, 2/3 of the 48 cells


def evaluate_baselines(data, levels=LEVELS, detectors=("cnn", "oracle"), budget_mode="battery", seed=0,
                       include_empty=True, log=print):
    """All baselines on every photo, cross-fitted over folds.

    For photos of fold f, the belief model and the centre-first map are fitted on the other folds'
    cell labels, so no baseline sees the labels of the photos it is scored on (the overview and
    detector scores are already out-of-fold). Returns a pandas DataFrame of episode records with
    columns policy, level, detector, budget_mode, battery, plus SearchEnv.summary() fields.
    """
    import pandas as pd

    labels = data.cell_people
    rows = []
    for det in detectors:
        if det == "cnn" and not data.has_detector:
            log("  no detector scores in these episodes: skipping detector='cnn'")
            continue
        for level in levels:
            battery = lawnmower_battery(level) if budget_mode == "battery" else None
            for f in np.unique(data.fold):
                tr, te = data.fold != f, data.fold == f
                idx = np.flatnonzero(te & ((data.n_people > 0) | include_empty))
                env = SearchEnv(data, battery=battery, detector=det, belief=BeliefModel.fit(labels[tr]),
                                budget_mode=budget_mode, max_visits=level if budget_mode == "visits" else None)
                for pol in baseline_policies(labels[tr], seed + int(f)):
                    for r in evaluate(env, pol, idx):
                        rows.append({**r, "level": level, "detector": det, "budget_mode": budget_mode,
                                     "battery": env.battery0})
            log(f"  detector={det:6s} level={level}: done ({len(rows)} episodes so far)")
    return pd.DataFrame(rows)


def summarise(df, by=("detector", "level", "policy"), n_boot=2000):
    """Per group: mean share found over photos with people (+ cluster-bootstrap 95% CI and fold mean/std),
    people-weighted found share, median battery at first find, false alarms per photo, false alarms
    on empty photos."""
    import pandas as pd

    from sar.metrics import cluster_bootstrap_ci

    out = []
    for key, g in df.groupby(list(by), sort=False):
        p = g[g.n_people > 0]
        e = g[g.n_people == 0]
        m, lo, hi = cluster_bootstrap_ci(p.share_found.values, n_boot=n_boot)
        fold_means = p.groupby("fold").share_found.mean()
        out.append({**dict(zip(by, key)), "share_found": m, "ci_lo": lo, "ci_hi": hi,
                    "fold_mean": fold_means.mean(), "fold_std": fold_means.std(ddof=0),
                    "people_found": p.found.sum() / max(p.n_people.sum(), 1),
                    "any_found": (p.found > 0).mean(),
                    "first_find_battery_median": p.first_find_battery.median(),
                    "visits": p.visits.mean(), "battery_used": p.battery_used.mean(),
                    "false_alarms": p.false_alarms.mean(),
                    "false_alarms_empty": e.false_alarms.mean() if len(e) else float("nan"),
                    "n_photos": len(p), "n_empty": len(e)})
    return pd.DataFrame(out)

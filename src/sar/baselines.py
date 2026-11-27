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
| greedy_ucb(k)     | belief shifted by k ensemble spreads, sigmoid(logit b + k*sd) / cost (05e)     |
| oracle            | undiscovered detectable people / cost (knows the answer; not reachable)       |
| rollout           | belief + value of a greedy-posterior rollout after the visit (one-step lookahead)|
| scan_greedy(k)    | altitude world (05d): best low visit b/cost vs best scan k * block mass / scan cost |
| scan_first(k)     | altitude world (05d): k scans by block mass / scan cost, then greedy-posterior  |

``rollout`` is not part of the seven notebook-05 baselines; it is the strongest non-learned planner,
added in notebook 05 so that an RL win cannot be explained by "any lookahead would do".
"""

from __future__ import annotations

import numpy as np

from sar.env import BeliefModel, SearchEnv, lawnmower_battery


def _best(score: np.ndarray, mask: np.ndarray) -> int:
    mask = mask[: len(score)]  # altitude world (05d): cell scores only ever choose among the low visits
    s = np.where(mask, score, -np.inf)
    return int(np.argmax(s))


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env: SearchEnv) -> int:
        return int(self.rng.choice(np.flatnonzero(env.action_masks())))


class LawnmowerPolicy:
    """Follows the sweep; a cell it can no longer afford is skipped (it never re-plans the route).

    With moving people (revisits allowed) it still sweeps each cell once, then repeats the sweep."""

    name = "lawnmower"

    def __call__(self, env: SearchEnv) -> int:
        m = env.action_masks()
        fresh = m & ~env.visited
        for a in env.g.order:
            if fresh[a]:
                return int(a)
        for a in env.g.order:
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
        s = self.score.reshape(env.g.shape)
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


class GreedyUCB:
    """Greedy-posterior with the overview ensemble's spread (v3 extension E, notebook 05e).

    score = sigmoid(logit(belief) + kappa * prior_std) / cost. kappa > 0 is optimism under
    uncertainty (upper confidence bound: look where the ensemble disagrees), kappa < 0 is caution
    (trust only cells the ensemble agrees on), kappa = 0 is greedy-posterior. kappa is tuned on
    fold 0 only. Needs episodes with ``prior_std``.
    """

    def __init__(self, kappa: float):
        self.kappa = float(kappa)
        self.name = f"greedy_ucb_{kappa:+g}"

    def __call__(self, env):
        b = np.clip(env.belief, 1e-6, 1 - 1e-6)
        z = np.log(b / (1 - b)) + self.kappa * env.prior_std
        return _best(1 / (1 + np.exp(-z)) / env.costs(), env.action_masks())


class OraclePolicy:
    """Knows where the detector will find people; picks most new people per battery, else nearest cell."""

    name = "oracle"

    def __call__(self, env):
        m = env.action_masks()[: env.g.n]
        gain = np.zeros(env.g.n)
        if env.n_people:
            gain = (env.person_cells[~env.found].sum(axis=0) * env.fires).astype(np.float64)
        if (gain[m] > 0).any():
            return _best(gain / env.costs(), m)
        return _best(-env.costs(), m)


class RolloutPolicy:
    """One-step lookahead with a greedy-posterior base policy (Bertsekas' rollout algorithm).

    For each affordable cell a, the value is b_a plus the summed belief of the cells the
    greedy-posterior rule (b / cost) would visit afterwards with the battery that is left, keeping
    the belief fixed during the rollout (certainty equivalence). The drone visits the cell with the
    highest value. The rollout respects the same battery and return-home rule as the environment.
    For a deterministic problem rollout is never worse than its base policy; here the belief
    changes after each visit, so the guarantee is only approximate and is checked empirically.
    All candidates are rolled out at once (vectorised), so a decision costs about 1 ms on 6x8.
    In the time-critical world (env.tau set) every belief term is weighted by exp(-battery used / tau)
    at the moment of the visit, i.e. the rollout values what the environment rewards.
    """

    name = "rollout"

    def __call__(self, env):
        CENTRES, HOME_DIST, n = env.g.centres, env.g.home_dist, env.g.n

        m = env.action_masks()[:n]
        cand = np.flatnonzero(m)
        if len(cand) == 1:
            return int(cand[0])
        b = env.belief
        visits = env.budget_mode == "visits"
        home = 0.0 if (visits or not env.return_home) else HOME_DIST
        k = len(cand)
        V = np.repeat(env.visited[None], k, 0)
        V[np.arange(k), cand] = True
        if visits:
            B = np.full(k, float(env.max_visits - env.steps - 1))
        else:
            B = env.battery - env.costs()[cand]
        pos = CENTRES[cand].copy()
        tau = getattr(env, "tau", None)
        w = (lambda left: np.exp(-(env.battery0 - left) / tau)) if (tau and not visits) else (lambda left: 1.0)
        val = b[cand] * w(B)
        active = np.ones(k, bool)
        for _ in range(n):
            if visits:
                cost = np.ones((k, n))
            else:
                cost = 1 + np.hypot(CENTRES[None, :, 0] - pos[:, None, 0], CENTRES[None, :, 1] - pos[:, None, 1])
            ok = ~V & ((cost + home) <= B[:, None] + 1e-9) & active[:, None]
            active = ok.any(1)
            if not active.any():
                break
            score = np.where(ok, b[None] / cost, -np.inf)
            nxt = score.argmax(1)
            r = np.flatnonzero(active)
            B[r] -= cost[r, nxt[r]]
            val[r] += b[nxt[r]] * w(B[r])
            V[r, nxt[r]] = True
            pos[r] = CENTRES[nxt[r]]
        # ties (common late in an episode): prefer the cheaper cell
        return int(cand[np.lexsort((env.costs()[cand], -val))[0]])


# ---------------------------------------------------------------------------
# Altitude action (v3 extension C, notebook 05d): rules that may also scan 2x2 blocks
# ---------------------------------------------------------------------------


def block_mass(env) -> np.ndarray:
    """(n_blocks,) belief that a block still holds a person in a cell not yet visited: 1 - prod(1 - b_i)."""
    b = np.where(env.visited, 0.0, env.belief)[env.g.block_cells]
    return 1 - np.prod(1 - b, axis=1)


class ScanGreedy:
    """One rule for both altitudes: the best low visit by belief / cost against the best scan by
    kappa * block mass / scan cost. kappa = 0 never scans (= greedy-posterior); larger kappa scans more.

    kappa is the price of a scan's information in found people per unit of block mass: a scan finds
    nobody, it only sharpens the belief of four cells. kappa is tuned on fold 0 per scan cost. This is
    also the base rule of the residual PPO agent with scans (its block logits start at
    log(kappa * mass / scan cost)).
    """

    def __init__(self, kappa: float):
        self.kappa = float(kappa)
        self.name = f"scan_greedy_{kappa:g}"

    def __call__(self, env):
        m = env.action_masks()
        n = env.g.n
        sv = np.where(m[:n], env.belief / env.costs(), -np.inf)
        if not env.nb or self.kappa <= 0 or not m[n:].any():
            return int(np.argmax(sv))
        ss = np.where(m[n:], self.kappa * block_mass(env) / env.scan_costs(), -np.inf)
        return int(n + np.argmax(ss)) if ss.max() > sv.max() else int(np.argmax(sv))


class ScanFirst:
    """Climb first: scan up to k blocks, each time the one with the most block mass per battery, then
    greedy-posterior on the low visits (the practice of searching from altitude before descending)."""

    def __init__(self, k: int):
        self.k = int(k)
        self.name = f"scan_first_{k}"

    def __call__(self, env):
        m = env.action_masks()
        n = env.g.n
        if env.nb and env.scans < self.k and m[n:].any():
            return int(n + np.argmax(np.where(m[n:], block_mass(env) / env.scan_costs(), -np.inf)))
        return _best(env.belief / env.costs(), m)


def baseline_policies(train_labels: np.ndarray, seed: int = 0) -> list:
    return [RandomPolicy(seed), LawnmowerPolicy(), PriorPolicy.centre_first(train_labels), GreedyOverview(),
            GreedyDistance(), GreedyPosterior(), OraclePolicy()]


def run_episode(env: SearchEnv, policy, index: int, flip: int = 0) -> dict:
    # moving people: the same random start per (photo, flip) for every policy (common random numbers)
    seed = 7919 * int(index) + int(flip) + 1 if getattr(env, "move_rate", 0) else None
    env.reset(seed=seed, options={"index": index, "flip": flip})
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
# Cross-fitted evaluation of all baselines (notebook 04, scripts/run_baselines.py)
# ---------------------------------------------------------------------------

LEVELS = (16, 24, 32)  # battery levels: the lawnmower covers 1/3, 1/2, 2/3 of the 48 cells


def evaluate_baselines(data, levels=LEVELS, detectors=("cnn", "oracle"), budget_mode="battery", seed=0,
                       include_empty=True, log=print, policies=None, env_kwargs=None, indices=None):
    """All baselines on every photo, cross-fitted over folds.

    For photos of fold f, the belief model and the centre-first map are fitted on the other folds'
    cell labels, so no baseline sees the labels of the photos it is scored on (the overview and
    detector scores are already out-of-fold). ``policies(train_labels, seed) -> list`` replaces the
    default seven (notebook 05 adds the rollout planner). ``env_kwargs`` go to SearchEnv (harder worlds of
    notebook 05b: tau, move_rate); ``indices`` restricts the scored episodes. Levels are lawnmower cell
    counts on the episodes' own grid. Returns a pandas DataFrame of episode records with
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
            battery = lawnmower_battery(level, rows=labels.shape[1], cols=labels.shape[2]) if budget_mode == "battery" else None
            keep = np.ones(len(data), bool) if indices is None else np.isin(np.arange(len(data)), indices)
            for f in np.unique(data.fold):
                tr, te = data.fold != f, data.fold == f
                idx = np.flatnonzero(te & keep & ((data.n_people > 0) | include_empty))
                env = SearchEnv(data, battery=battery, detector=det, belief=BeliefModel.fit(labels[tr]),
                                budget_mode=budget_mode, max_visits=level if budget_mode == "visits" else None,
                                seed=seed + int(f), **(env_kwargs or {}))
                for pol in (policies or baseline_policies)(labels[tr], seed + int(f)):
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

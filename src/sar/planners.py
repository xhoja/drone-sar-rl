"""Planners for the search environment (v3 extension B, notebook 06c).

Notebook 06b showed that the one-step rollout of notebook 06 fails when people move: it plans as if
they stood still. The planners here use the same random-walk model as the environment (and as the
belief map), so they plan *with* the movement:

| name               | what it does                                                                      |
|--------------------|-----------------------------------------------------------------------------------|
| rollout_motion     | one-step lookahead; after each candidate visit, a greedy rollout on a belief that  |
|                    | is diffused with the walk kernel at every step (certainty equivalence)             |
| mcts_<N>           | open-loop Monte-Carlo tree search in belief space, N simulations per decision;    |
|                    | each simulation samples detector outcomes from the belief, updates and diffuses   |
|                    | the belief, and finishes with the greedy rule (no access to the true positions)   |

Both only use what a real drone knows: the belief map (``env.belief``), battery, position and, for
the detector model, the detection rates of the *training* folds. They work in the static world too
(no walk, no revisits). Both are policies ``policy(env) -> action`` and run through
:func:`sar.baselines.run_episode` like every other strategy.

MCTS details (Browne et al., 2012; open-loop MCTS: Perez Liebana et al., 2015). Battery and position
are deterministic given the actions, so a tree node = an action sequence. The simulation runs on the
belief (a belief-MDP, as in POMCP with the belief as state): visiting cell a earns the expected find
tpr * b_a; the outcome (find / false alarm / silent) is sampled from the belief with the
training-fold true- and false-positive rates and the belief is updated by Bayes, then diffused with
the walk for the battery spent. Descent uses UCB1 (untried actions first, best belief/cost first);
leaves finish with the greedy rule (b / cost) until the battery is spent. Sampling the outcomes
rather than the people's positions keeps the expectation and removes most of the noise (a first
version that sampled positions was far worse than greedy at 256 simulations: a photo holds 1-3
people, so most sampled returns were 0). Simulations are run in batches with virtual loss so the
rollouts of a batch are vectorised. The action is the most visited root child.
"""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-9


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_GEOM: dict = {}


def _geometry(g):
    """Distance table (row n = launch point) and the 8-neighbour table of the walk (off-grid = stay)."""
    key = g.shape
    if key not in _GEOM:
        n = g.n
        D = np.zeros((n + 1, n))
        for i in range(n):
            D[i] = g.distances_from(g.centres[i])
        D[n] = g.home_dist
        nb = np.zeros((n, 8), np.int64)
        for i in range(n):
            r, c = divmod(i, g.cols)
            for k, (dr, dc) in enumerate(g.moves):
                rr, cc = r + dr, c + dc
                nb[i, k] = rr * g.cols + cc if (0 <= rr < g.rows and 0 <= cc < g.cols) else i
        _GEOM[key] = (D, nb)
    return _GEOM[key]


_RATES: dict = {}


def detector_rates(data, eval_fold: int, detector: str = "cnn") -> tuple[float, float]:
    """(true-positive rate, false-positive rate) of the detector on the cells of the other folds."""
    if detector == "oracle":
        return 1.0 - 1e-4, 1e-4
    key = (id(data), int(eval_fold))
    if key not in _RATES:
        y = data.cell_people.reshape(len(data), -1) > 0
        fires = data.det_logit.reshape(len(data), -1) >= data.det_thr[:, None]
        tr = data.fold != eval_fold
        _RATES[key] = (float(fires[tr][y[tr]].mean()), float(fires[tr][~y[tr]].mean()))
    return _RATES[key]


def _env_rates(env):
    return detector_rates(env.data, int(env.data.fold[env.idx]), env.detector)


def _walk_p(rate: float, cost):
    return 1.0 - np.exp(-rate * np.asarray(cost, float)) if rate else np.zeros_like(np.asarray(cost, float))


# ---------------------------------------------------------------------------
# Movement-aware rollout (deterministic, vectorised over candidates)
# ---------------------------------------------------------------------------


class RolloutMotion:
    """One-step lookahead with a greedy base policy on a belief that moves like the people do.

    For each affordable candidate a: value = tpr * b_a, the expected mass left in a is b_a (1 - tpr),
    the belief is diffused with the walk for the battery the flight costs, and the greedy rule
    (b / cost, revisits allowed when people move) is rolled out the same way until the battery is
    spent. The drone visits the candidate with the highest value (ties: the cheaper cell).
    """

    name = "rollout_motion"

    def __call__(self, env):
        g = env.g
        D, _ = _geometry(g)
        n = g.n
        m = env.action_masks()
        cand = np.flatnonzero(m)
        if len(cand) == 1:
            return int(cand[0])
        tpr, _ = _env_rates(env)
        rate, moving = env.move_rate, env.move_rate > 0
        home = g.home_dist if env.return_home else np.zeros(n)
        k = len(cand)
        b = np.repeat(env.belief[None].astype(np.float64), k, 0)
        cost0 = env.costs()[cand]
        B = env.battery - cost0
        rows = np.arange(k)
        val = tpr * b[rows, cand]
        b[rows, cand] *= 1 - tpr
        if moving:
            p = _walk_p(rate, cost0)[:, None]
            b = (1 - p) * b + p * (b @ g.walk)
        V = None if moving else np.repeat(env.visited[None], k, 0)
        if V is not None:
            V[rows, cand] = True
        cur = cand.copy()
        active = np.ones(k, bool)
        for _ in range(4 * n):
            cost = 1 + D[cur]
            ok = (cost + home[None] <= B[:, None] + 1e-9) & active[:, None]
            ok[rows, cur] = False
            if V is not None:
                ok &= ~V
            active = ok.any(1)
            if not active.any():
                break
            nxt = np.where(ok, b / cost, -np.inf).argmax(1)
            r = np.flatnonzero(active)
            c = cost[r, nxt[r]]
            val[r] += tpr * b[r, nxt[r]]
            b[r, nxt[r]] *= 1 - tpr
            B[r] -= c
            cur[r] = nxt[r]
            if V is not None:
                V[r, nxt[r]] = True
            if moving:
                p = _walk_p(rate, c)[:, None]
                b[r] = (1 - p) * b[r] + p * (b[r] @ g.walk)
        return int(cand[np.lexsort((cost0, -val))[0]])


# ---------------------------------------------------------------------------
# Open-loop MCTS with sampled worlds
# ---------------------------------------------------------------------------


class _Node:
    __slots__ = ("cur", "battery", "visited", "valid", "N", "W", "n", "children")

    def __init__(self, cur, battery, visited, valid):
        self.cur, self.battery, self.visited, self.valid = cur, battery, visited, valid
        self.N = np.zeros(len(valid))
        self.W = np.zeros(len(valid))
        self.n = 0
        self.children = {}


class MCTSPlanner:
    """Open-loop UCT over action sequences, worlds sampled from the belief (see the module docstring).

    sims   : simulations per decision.
    c      : UCB exploration constant, in units of the largest simulated return seen at the root.
    batch  : simulations per vectorised rollout batch (virtual loss inside a batch).
    top_k  : each node considers only its top_k actions by belief / cost (None = all). With ~47
             actions and a few hundred simulations every child would get a handful of noisy visits.
    The action is the root child with the highest mean return.
    """

    def __init__(self, sims: int = 256, c: float = 0.5, batch: int = 32, top_k: int | None = 8, seed: int = 0,
                 name: str | None = None):
        self.sims, self.c, self.batch = int(sims), float(c), int(batch)
        self.top_k = top_k
        self.rng = np.random.default_rng(seed)
        self.name = name or f"mcts_{sims}"

    # -- simulated dynamics (single world) ----------------------------------

    def _valid(self, cur, battery, visited, moving, b):
        cost = 1 + self.D[cur if cur >= 0 else self.n]
        v = cost + self.home <= battery + 1e-9
        if cur >= 0:
            v[cur] = False
        if not moving:
            v &= ~visited
        return self._top(v, b / cost)

    def _top(self, v, score):
        if self.top_k is None or v.sum() <= self.top_k:
            return v
        keep = np.argsort(-np.where(v, score, -np.inf))[: self.top_k]
        out = np.zeros_like(v)
        out[keep] = True
        return out

    def _belief_update(self, b, a, fired, found):
        if found:
            b[a] = self.base
        elif fired:
            b[a] = b[a] * self.tpr / (b[a] * self.tpr + (1 - b[a]) * self.fpr + _EPS)
        else:
            b[a] = b[a] * (1 - self.tpr) / (b[a] * (1 - self.tpr) + (1 - b[a]) * (1 - self.fpr) + _EPS)

    # -- one decision --------------------------------------------------------

    def __call__(self, env):
        g = env.g
        self.n = n = g.n
        self.D, self.nb = _geometry(g)
        self.home = g.home_dist if env.return_home else np.zeros(n)
        self.tpr, self.fpr = _env_rates(env)
        self.base = env.belief_model.base_rate
        self.rate = rate = env.move_rate
        moving = rate > 0
        m = env.action_masks()
        cand = np.flatnonzero(m)
        if len(cand) == 1:
            return int(cand[0])
        b_root = env.belief.astype(np.float64).copy()
        root = _Node(env.cur, env.battery, env.visited.copy(), self._top(m.copy(), b_root / env.costs()))
        rmax = 1e-3
        done = 0
        while done < self.sims:
            M = min(self.batch, self.sims - done)
            leaves = []
            for _ in range(M):
                b = b_root.copy()
                node, path, ret = root, [], 0.0
                cur, battery, visited = env.cur, env.battery, env.visited.copy()
                while True:
                    valid = node.valid
                    if not valid.any():
                        break
                    untried = valid & (node.N == 0)
                    cost = 1 + self.D[cur if cur >= 0 else n]
                    if untried.any():
                        a = int(np.argmax(np.where(untried, b / cost, -np.inf)))
                        expand = True
                    else:
                        q = node.W / np.maximum(node.N, 1) / rmax
                        u = q + self.c * np.sqrt(math.log(node.n + 1) / np.maximum(node.N, 1))
                        a = int(np.argmax(np.where(valid, u, -np.inf)))
                        expand = False
                    node.N[a] += 1  # virtual loss: counted now, value added at backup
                    node.n += 1
                    path.append((node, a))
                    # simulate the visit
                    c_a = cost[a]
                    battery -= c_a
                    pa = b[a]
                    ret += self.tpr * pa
                    p_det = pa * self.tpr + (1 - pa) * self.fpr
                    det = self.rng.random() < p_det
                    found = bool(det and self.rng.random() < pa * self.tpr / (p_det + _EPS))
                    self._belief_update(b, a, det, found)
                    visited = visited.copy()
                    visited[a] = True
                    cur = a
                    if moving:
                        p = 1 - math.exp(-rate * c_a)
                        b = (1 - p) * b + p * (b @ g.walk)
                    if a not in node.children:
                        node.children[a] = _Node(cur, battery, visited, self._valid(cur, battery, visited, moving, b))
                    node = node.children[a]
                    if expand:
                        break
                leaves.append((path, ret, cur, battery, visited, b))
            G = self._rollouts(leaves, moving, g)
            for (path, ret, *_), gr in zip(leaves, G):
                tot = ret + gr
                rmax = max(rmax, tot)
                for node, a in path:
                    node.W[a] += tot
            done += M
        best = np.where(root.valid & (root.N > 0), root.W / np.maximum(root.N, 1), -np.inf)
        return int(np.argmax(best))

    def _rollouts(self, leaves, moving, g):
        """Greedy rule on the simulated belief from every leaf at once; returns expected finds per leaf."""
        k, n = len(leaves), self.n
        cur = np.array([lf[2] for lf in leaves])
        B = np.array([lf[3] for lf in leaves], float)
        V = np.stack([lf[4] for lf in leaves])
        b = np.stack([lf[5] for lf in leaves])
        G = np.zeros(k)
        rows = np.arange(k)
        active = np.ones(k, bool)
        for _ in range(4 * n):
            cost = 1 + self.D[np.where(cur >= 0, cur, n)]
            ok = (cost + self.home[None] <= B[:, None] + 1e-9) & active[:, None]
            ok[rows[cur >= 0], cur[cur >= 0]] = False
            if not moving:
                ok &= ~V
            active = ok.any(1)
            if not active.any():
                break
            r = np.flatnonzero(active)
            a = np.where(ok[r], b[r] / cost[r], -np.inf).argmax(1)
            c = cost[r, a]
            ba = b[r, a]
            G[r] += self.tpr * ba
            p_det = ba * self.tpr + (1 - ba) * self.fpr
            det = self.rng.random(len(r)) < p_det
            found = det & (self.rng.random(len(r)) < ba * self.tpr / (p_det + _EPS))
            fired_nf = det & ~found
            silent = ~det
            ba = np.where(found, self.base, ba)
            ba = np.where(fired_nf, ba * self.tpr / (ba * self.tpr + (1 - ba) * self.fpr + _EPS), ba)
            ba = np.where(silent, ba * (1 - self.tpr) / (ba * (1 - self.tpr) + (1 - ba) * (1 - self.fpr) + _EPS), ba)
            b[r, a] = ba
            B[r] -= c
            cur[r] = a
            V[r, a] = True
            if moving:
                p = (1 - np.exp(-self.rate * c))[:, None]
                b[r] = (1 - p) * b[r] + p * (b[r] @ g.walk)
        return G


class Timed:
    """Wraps a policy and accumulates its decision time (seconds) and number of decisions."""

    def __init__(self, policy):
        self.policy, self.name = policy, policy.name
        self.seconds, self.calls = 0.0, 0

    def __call__(self, env):
        import time

        t = time.perf_counter()
        a = self.policy(env)
        self.seconds += time.perf_counter() - t
        self.calls += 1
        return a


def make_planner(spec: str, seed: int = 0):
    """'lawnmower' | 'greedy_distance' | 'greedy_posterior' | 'oracle' | 'rollout' | 'rollout_motion' |
    'mcts:sims=256,c=0.3,top_k=6' (name mcts_256_c0.3_k6; omitted settings take the defaults)."""
    from sar import baselines as B

    if spec == "lawnmower":
        return B.LawnmowerPolicy()
    if spec == "oracle":
        return B.OraclePolicy()
    if spec == "greedy_posterior":
        return B.GreedyPosterior()
    if spec == "greedy_distance":
        return B.GreedyDistance()
    if spec == "rollout":
        return B.RolloutPolicy()
    if spec == "rollout_motion":
        return RolloutMotion()
    if spec.startswith("mcts"):
        kw = {}
        if ":" in spec:
            for part in spec.split(":", 1)[1].split(","):
                k, v = part.split("=")
                kw[k] = None if v == "None" else (float(v) if k == "c" else int(v))
        m = MCTSPlanner(seed=seed, **kw)
        m.name = f"mcts_{m.sims}_c{m.c:g}_k{m.top_k}"
        return m
    raise ValueError(f"unknown planner {spec!r}")

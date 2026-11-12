"""Search environment: a drone with a battery chooses which grid cell of a photo to inspect next.

One episode = one HERIDAL photo seen as a 6x8 grid of 500x500 px cells.

- Before the flight the drone has the **overview prior**: the overview model's calibrated,
  out-of-fold probability that a cell holds a person (notebook 02).
- **Visiting** a cell = flying there and looking at it up close. The cell detector (notebook 03)
  then fires or not (its out-of-fold score against its fold's 5%-FPR threshold). A person is
  *found* when the detector fires on a cell holding >= 25% of that person's box. Detector firing
  on a cell without a person is a *false alarm*. ``detector="oracle"`` replaces the CNN detector
  by the ground truth (E2: how much does the imperfect detector cost?).
- **Battery.** A visit costs 1 (hover and inspect) plus the Euclidean flight distance in cell
  units from the current position. The drone starts at the launch corner (-0.5, -0.5) (the
  photo's top-left corner) and, with ``return_home=True``, must always keep enough battery to fly
  back; cells it cannot afford are masked. ``budget_mode="visits"`` instead allows a fixed number
  of visits with free flight (E5 ablation).
- **Reward.** +1 per newly found person (``reward_mode="people"``) or +1/n_people (``"share"``, the
  evaluation metric), -step_penalty per visit, -fa_penalty per false alarm.
- **Several budgets.** ``battery_choices`` draws the battery of each episode from a list, so one
  agent can learn all levels; the ``budget`` channel tells it which one it has.
- **Uncertainty** (optional ``uncertainty`` channel, v3 extension E, notebook 06e): the spread of the
  overview ensemble's logits for the cell (``EpisodeData.prior_std``, calibrated-logit units), i.e.
  how much the three overview seeds disagree. Static over the episode, like the prior.
- **Belief map** (optional observation channel and the greedy-posterior baseline): starts at the
  overview prior; after a visit the cell's belief is combined with the detector's calibrated
  probability by Bayes' rule in odds form, and the 8 neighbours are moved by the empirical
  co-occurrence lift (people come in groups), see :class:`BeliefModel`.

Everything is numpy: an episode step costs microseconds, so RL trains on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

ROWS, COLS = 6, 8
HOME = (-0.5, -0.5)
CHANNELS = ("prior", "belief", "visited", "outcome", "position", "reachable", "cost", "battery")
ALL_CHANNELS = CHANNELS + ("budget", "uncertainty")  # budget: this episode's battery / largest battery (multi-budget agents)
UNC_SCALE = 1.5  # uncertainty plane = min(prior_std / UNC_SCALE, 1); ~97% of training-pool cells lie below 1.5
# "pixels" (optional, must be the last channel): the raw RGB overview, space-to-depth rearranged so each
# grid cell carries its own PIX x PIX patch as 3*PIX*PIX planes (inverse of torch.nn.PixelShuffle(PIX)).
PIX = 16  # overview pixels per cell side at 128x96
PIX_PLANES = 3 * PIX * PIX
_EPS = 1e-6


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _odds(p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return p / (1 - p)


def _prob(o):
    return o / (1 + o)


# ---------------------------------------------------------------------------
# Episode data
# ---------------------------------------------------------------------------


@dataclass
class EpisodeData:
    """Per-photo inputs of the search, all shaped (N, rows, cols) unless noted.

    prior_logit   calibrated overview logit (out-of-fold)
    det_logit     raw detector logit (out-of-fold); NaN when no detector is available
    det_cal_logit calibrated detector logit (out-of-fold)
    det_thr       (N,) raw-logit threshold of the fold model that scored the photo (5% FPR)
    person_cells  (N, P, rows, cols) bool: cells holding >= 25% of person p's box (padded with False)
    n_people      (N,) number of people
    """

    ids: np.ndarray
    fold: np.ndarray
    prior_logit: np.ndarray
    det_logit: np.ndarray
    det_cal_logit: np.ndarray
    det_thr: np.ndarray
    person_cells: np.ndarray
    n_people: np.ndarray
    meta: dict = field(default_factory=dict)
    pixels: np.ndarray | None = None  # (N, ROWS*PIX, COLS*PIX, 3) uint8 overview, see attach_pixels
    prior_std: np.ndarray | None = None  # (N, rows, cols) ensemble spread of the overview logit (calibrated units)

    def __len__(self):
        return len(self.ids)

    @property
    def has_detector(self) -> bool:
        return not np.isnan(self.det_logit).all()

    @property
    def cell_people(self) -> np.ndarray:
        """(N, rows, cols) people per cell under the >= 25% rule (a border person counts in each cell)."""
        return self.person_cells.sum(axis=1)

    def save(self, path) -> None:
        np.savez_compressed(path, ids=self.ids, fold=self.fold, prior_logit=self.prior_logit, det_logit=self.det_logit,
                            det_cal_logit=self.det_cal_logit, det_thr=self.det_thr,
                            person_cells=np.packbits(self.person_cells, axis=1), n_people=self.n_people,
                            n_slots=self.person_cells.shape[1], meta=np.array(repr(self.meta)),
                            **({} if self.prior_std is None else {"prior_std": self.prior_std.astype(np.float32)}))

    @classmethod
    def load(cls, path) -> "EpisodeData":
        d = np.load(path, allow_pickle=False)
        pc = np.unpackbits(d["person_cells"], axis=1, count=int(d["n_slots"])).astype(bool)
        import ast

        return cls(d["ids"], d["fold"], d["prior_logit"], d["det_logit"], d["det_cal_logit"], d["det_thr"], pc,
                   d["n_people"], ast.literal_eval(str(d["meta"])),
                   prior_std=d["prior_std"] if "prior_std" in d.files else None)

    def subset(self, idx) -> "EpisodeData":
        idx = np.asarray(idx)
        return EpisodeData(self.ids[idx], self.fold[idx], self.prior_logit[idx], self.det_logit[idx],
                           self.det_cal_logit[idx], self.det_thr[idx], self.person_cells[idx], self.n_people[idx],
                           dict(self.meta), None if self.pixels is None else self.pixels[idx],
                           None if self.prior_std is None else self.prior_std[idx])

    def attach_pixels(self, path) -> "EpisodeData":
        """Load raw overview images (scripts/build_overviews.py --size 128 96) aligned to self.ids."""
        d = np.load(path, allow_pickle=False)
        pos = {i: k for k, i in enumerate(d["ids"].astype(str))}
        missing = [i for i in self.ids if str(i) not in pos]
        if missing:
            raise ValueError(f"{len(missing)} episode photos missing from {path}, e.g. {missing[:3]}")
        im = d["images"][[pos[str(i)] for i in self.ids]]
        if im.shape[1:] != (ROWS * PIX, COLS * PIX, 3):
            raise ValueError(f"overview images must be {COLS * PIX}x{ROWS * PIX}, got {im.shape[1:]}")
        self.pixels = im
        return self


def person_cells_from_boxes(boxes: np.ndarray, width: int, height: int, n_slots: int,
                            rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    """(n_slots, rows, cols) bool: cells holding >= 25% of each box; a box with no such cell gets its largest one."""
    from sar.data import cell_coverage

    out = np.zeros((n_slots, rows, cols), dtype=bool)
    if len(boxes) == 0:
        return out
    cov = cell_coverage(boxes, width, height, cols, rows)
    m = cov >= 0.25
    for p in range(len(boxes)):
        if not m[p].any():
            m[p].flat[np.argmax(cov[p])] = True
    out[: len(boxes)] = m
    return out


def synthetic_episodes(n: int = 200, seed: int = 0, quality: float = 2.0, empty_frac: float = 0.3) -> EpisodeData:
    """Random photos with clustered people and noisy scores, for tests and smoke runs (no real data).

    quality scales how informative the prior and detector scores are.
    """
    rng = np.random.default_rng(seed)
    P = 12
    pc = np.zeros((n, P, ROWS, COLS), bool)
    npeople = np.zeros(n, int)
    for i in range(n):
        if rng.random() < empty_frac:
            continue
        k = int(rng.integers(1, 6))
        r0, c0 = rng.integers(0, ROWS), rng.integers(0, COLS)
        for p in range(k):
            r = int(np.clip(r0 + rng.integers(-1, 2), 0, ROWS - 1))
            c = int(np.clip(c0 + rng.integers(-1, 2), 0, COLS - 1))
            pc[i, p, r, c] = True
        npeople[i] = k
    has = pc.any(axis=1)
    prior = rng.normal(-3.0, 1.0, (n, ROWS, COLS)) + quality * has
    det = rng.normal(-3.0, 1.0, (n, ROWS, COLS)) + 2 * quality * has
    thr = float(np.quantile(det[~has], 0.95)) if (~has).any() else 0.0  # 5% FPR, as for the real detector

    def platt(z):  # calibrate like the real pipeline, so the belief map gets honest probabilities
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), has.ravel().astype(int))
        return (lr.coef_[0, 0] * z + lr.intercept_[0]).astype(np.float32)

    return EpisodeData(np.array([f"syn_{i:04d}" for i in range(n)]), rng.integers(0, 5, n), platt(prior),
                       det.astype(np.float32), platt(det), np.full(n, thr, np.float32), pc, npeople,
                       {"source": "synthetic", "seed": seed})


# ---------------------------------------------------------------------------
# Geometry and battery
# ---------------------------------------------------------------------------

CENTRES = np.stack(np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij"), -1).reshape(-1, 2).astype(np.float64)


def distances_from(pos) -> np.ndarray:
    """(rows*cols,) Euclidean distance from a point (row, col) to every cell centre."""
    return np.hypot(CENTRES[:, 0] - pos[0], CENTRES[:, 1] - pos[1])


HOME_DIST = distances_from(HOME)


def lawnmower_order(rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    """Boustrophedon sweep from the launch corner along the long side: row 0 left->right, row 1 right->left, ..."""
    order = []
    for r in range(rows):
        cs = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        order += [r * cols + c for c in cs]
    return np.array(order)


def path_cost(cells, return_home: bool = True) -> float:
    """Battery used by visiting `cells` (flat indices) in order from the launch point."""
    pos, total = HOME, 0.0
    for a in cells:
        total += 1 + float(np.hypot(CENTRES[a, 0] - pos[0], CENTRES[a, 1] - pos[1]))
        pos = CENTRES[a]
    if return_home and len(cells):
        total += float(np.hypot(pos[0] - HOME[0], pos[1] - HOME[1]))
    return total


def lawnmower_battery(n_cells: int, return_home: bool = True) -> float:
    """Battery that lets the lawnmower sweep exactly its first n_cells cells (and fly home)."""
    return path_cost(lawnmower_order()[:n_cells], return_home) + 1e-6


# ---------------------------------------------------------------------------
# Belief map
# ---------------------------------------------------------------------------


def _neighbour_pairs(rows=ROWS, cols=COLS):
    a, b = [], []
    for r in range(rows):
        for c in range(cols):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols:
                        a.append(r * cols + c)
                        b.append((r + dr) * cols + c + dc)
    return np.array(a), np.array(b)


NB_A, NB_B = _neighbour_pairs()
NEIGHBOURS = [NB_B[NB_A == i] for i in range(ROWS * COLS)]


@dataclass
class BeliefModel:
    """Approximate posterior P(cell holds a person | overview, detector outcomes so far).

    base_rate : share of positive cells in the training folds (the detector's calibration base rate).
    lift_pos  : P(neighbour positive | cell positive) / P(neighbour positive), 8-neighbourhood.
    lift_neg  : P(neighbour positive | cell negative) / P(neighbour positive).

    Visited cell c with calibrated detector probability q: odds_c <- odds_c * odds(q) / odds(base_rate)
    (the detector's evidence, its base rate removed, combined with the prior). Each unvisited
    neighbour n: odds_n <- odds_n * (b_c * lift_pos + (1 - b_c) * lift_neg) with b_c the new belief of c.
    This treats cells as conditionally independent given their neighbour's state: an approximation,
    stated as such; its usefulness is tested by the greedy-posterior baseline and E6.
    """

    base_rate: float = 0.03
    lift_pos: float = 1.0
    lift_neg: float = 1.0

    @classmethod
    def fit(cls, labels: np.ndarray) -> "BeliefModel":
        """labels: (N, rows, cols) cell labels (> 0 = positive) of the training folds only."""
        y = (labels.reshape(len(labels), -1) > 0)
        base = float(y.mean())
        ya, yb = y[:, NB_A], y[:, NB_B]
        p_n = yb.mean()
        lp = (yb & ya).sum() / max(ya.sum(), 1) / max(p_n, _EPS)
        ln = (yb & ~ya).sum() / max((~ya).sum(), 1) / max(p_n, _EPS)
        return cls(base, float(lp), float(ln))

    def update(self, belief: np.ndarray, visited: np.ndarray, a: int, q: float) -> None:
        """In-place update of a flat belief after visiting cell a with calibrated detector probability q."""
        bc = _prob(_odds(belief[a]) * _odds(q) / _odds(self.base_rate))
        belief[a] = bc
        nb = NEIGHBOURS[a][~visited[NEIGHBOURS[a]]]
        if len(nb):
            belief[nb] = _prob(_odds(belief[nb]) * (bc * self.lift_pos + (1 - bc) * self.lift_neg))


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class SearchEnv(gym.Env):
    """Gymnasium environment; MaskablePPO reads :meth:`action_masks`.

    Observation: float32 array (len(channels), rows, cols) with channels from CHANNELS:
      prior      overview probability                 belief     belief map (see BeliefModel)
      visited    1 where inspected                     outcome    +1 detector fired, -1 did not, 0 unvisited
      position   one-hot of the current cell (all 0 at launch)
      reachable  1 where a visit is allowed now        cost       cost of visiting the cell now / initial battery
      battery    remaining battery / initial battery (constant plane)
      budget     this episode's battery / largest battery     uncertainty  min(prior_std / UNC_SCALE, 1)
    """

    metadata = {"render_modes": []}

    def __init__(self, data: EpisodeData, battery: float | None = None, indices=None, detector: str = "cnn",
                 belief: BeliefModel | None = None, channels=CHANNELS, return_home: bool = True,
                 budget_mode: str = "battery", max_visits: int | None = None, step_penalty: float = 0.05,
                 fa_penalty: float = 0.0, augment: bool = False, sequential: bool = False, seed: int | None = None,
                 battery_choices=None, reward_mode: str = "people", budget_scale: float | None = None):
        super().__init__()
        if detector not in ("cnn", "oracle"):
            raise ValueError("detector must be 'cnn' or 'oracle'")
        if detector == "cnn" and not data.has_detector:
            raise ValueError("these episodes have no detector scores; use detector='oracle'")
        if budget_mode not in ("battery", "visits"):
            raise ValueError("budget_mode must be 'battery' or 'visits'")
        if battery_choices is not None:
            battery_choices = [float(b) for b in battery_choices]
            battery = battery_choices[0] if battery is None else battery
        if reward_mode not in ("people", "share"):
            raise ValueError("reward_mode must be 'people' or 'share'")
        if budget_mode == "battery" and battery is None:
            raise ValueError("battery is required with budget_mode='battery'")
        if budget_mode == "visits" and not max_visits:
            raise ValueError("max_visits is required with budget_mode='visits'")
        unknown = set(channels) - set(ALL_CHANNELS) - {"pixels"}
        if unknown:
            raise ValueError(f"unknown channels {unknown}")
        self.use_pixels = "pixels" in channels
        if self.use_pixels and (channels[-1] != "pixels" or data.pixels is None):
            raise ValueError("'pixels' must be the last channel and needs data.attach_pixels(...)")
        if "uncertainty" in channels and data.prior_std is None:
            raise ValueError("'uncertainty' channel needs episodes with prior_std (scripts/build_uncertainty.py)")
        self.data, self.detector, self.channels = data, detector, tuple(channels)
        self.belief_model = belief or BeliefModel()
        self.battery0 = float(battery) if budget_mode == "battery" else float(max_visits)
        self.battery_choices, self.reward_mode = battery_choices, reward_mode
        self.budget_scale = float(budget_scale or (max(battery_choices) if battery_choices else self.battery0))
        self.return_home, self.budget_mode, self.max_visits = return_home, budget_mode, max_visits
        self.step_penalty, self.fa_penalty, self.augment = step_penalty, fa_penalty, augment
        self.indices = np.arange(len(data)) if indices is None else np.asarray(indices)
        self.sequential, self._next = sequential, 0
        n = ROWS * COLS
        self.action_space = gym.spaces.Discrete(n)
        n_planes = len(self.channels) - 1 + PIX_PLANES if self.use_pixels else len(self.channels)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (n_planes, ROWS, COLS), np.float32)
        if seed is not None:
            super().reset(seed=seed)

    # -- episode setup -------------------------------------------------------

    def _load(self, i: int, flip: int) -> None:
        d = self.data
        ax = {0: None, 1: (-1,), 2: (-2,), 3: (-2, -1)}[flip]
        f = (lambda x: x) if ax is None else (lambda x: np.flip(x, ax))
        self.idx, self.flip = int(i), flip
        self.image_id = str(d.ids[i])
        self.prior = _sigmoid(f(d.prior_logit[i]).ravel().astype(np.float64))
        self.prior_std = (np.zeros(ROWS * COLS) if d.prior_std is None
                          else f(d.prior_std[i]).ravel().astype(np.float64))
        pcells = f(d.person_cells[i, : max(int(d.n_people[i]), 0)]).reshape(-1, ROWS * COLS)
        self.person_cells = pcells
        self.n_people = len(pcells)
        has = pcells.any(axis=0)
        self.has_person = has
        if self.detector == "oracle":
            self.fires = has.copy()
            self.q = np.where(has, 1 - 1e-4, 1e-4)
        else:
            self.fires = f(d.det_logit[i]).ravel() >= d.det_thr[i]
            self.q = _sigmoid(f(d.det_cal_logit[i]).ravel().astype(np.float64))
        if self.use_pixels:  # flip the image with the grid (grid axes -2/-1 = image rows/cols), then space-to-depth
            im = f(d.pixels[i].transpose(2, 0, 1)).astype(np.float32) / 255.0  # (3, H, W)
            self.pix = np.ascontiguousarray(
                im.reshape(3, ROWS, PIX, COLS, PIX).transpose(0, 2, 4, 1, 3).reshape(PIX_PLANES, ROWS, COLS))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "index" in options:
            i = int(options["index"])
        elif self.sequential:
            i = int(self.indices[self._next % len(self.indices)])
            self._next += 1
        else:
            i = int(self.np_random.choice(self.indices))
        flip = int(options.get("flip", self.np_random.integers(0, 4) if self.augment else 0))
        if "battery" in options:
            self.battery0 = float(options["battery"])
        elif self.battery_choices and self.budget_mode == "battery":
            self.battery0 = float(self.battery_choices[int(self.np_random.integers(0, len(self.battery_choices)))])
        self._load(i, flip)
        n = ROWS * COLS
        self.visited = np.zeros(n, bool)
        self.outcome = np.zeros(n, np.float32)
        self.belief = self.prior.copy()
        self.pos = HOME
        self.cur = -1
        self.battery = self.battery0
        self.found = np.zeros(self.n_people, bool)
        self.path, self.find_battery, self.false_alarms, self.steps = [], [], 0, 0
        self._dist = HOME_DIST.copy()
        return self._obs(), self._info()

    # -- dynamics ------------------------------------------------------------

    def costs(self) -> np.ndarray:
        """Battery cost of visiting each cell from the current position."""
        if self.budget_mode == "visits":
            return np.ones(ROWS * COLS)
        return 1 + self._dist

    def action_masks(self) -> np.ndarray:
        m = ~self.visited
        if self.budget_mode == "visits":
            return m & (self.steps < self.max_visits)
        need = self.costs() + (HOME_DIST if self.return_home else 0)
        return m & (need <= self.battery + 1e-9)

    def step(self, action):
        a = int(action)
        if not self.action_masks()[a]:
            raise ValueError(f"invalid action {a}: visited or unaffordable (use action_masks)")
        cost = float(self.costs()[a])
        self.battery -= cost
        self.visited[a] = True
        self.path.append(a)
        self.steps += 1
        self.cur, self.pos = a, tuple(CENTRES[a])
        self._dist = distances_from(self.pos)
        fired = bool(self.fires[a])
        self.outcome[a] = 1.0 if fired else -1.0
        self.belief_model.update(self.belief, self.visited, a, float(self.q[a]))
        new = 0
        if fired:
            hit = self.person_cells[:, a] & ~self.found if self.n_people else np.zeros(0, bool)
            new = int(hit.sum())
            if new:
                self.found |= hit
                self.find_battery += [self.battery0 - self.battery] * new
            elif not self.has_person[a]:
                self.false_alarms += 1
        gain = new / self.n_people if (self.reward_mode == "share" and self.n_people) else new
        reward = gain - self.step_penalty - (self.fa_penalty if fired and not self.has_person[a] else 0.0)
        terminated = not self.action_masks().any()
        return self._obs(), float(reward), terminated, False, self._info()

    # -- observation ---------------------------------------------------------

    def _obs(self) -> np.ndarray:
        mask = self.action_masks()
        planes = []
        for ch in self.channels:
            if ch == "pixels":
                continue
            if ch == "prior":
                v = self.prior
            elif ch == "belief":
                v = self.belief
            elif ch == "visited":
                v = self.visited
            elif ch == "outcome":
                v = self.outcome
            elif ch == "position":
                v = np.zeros(ROWS * COLS)
                if self.cur >= 0:
                    v[self.cur] = 1
            elif ch == "reachable":
                v = mask
            elif ch == "cost":
                v = np.minimum(self.costs() / self.battery0, 1.0)
            elif ch == "uncertainty":
                v = np.minimum(self.prior_std / UNC_SCALE, 1.0)
            elif ch == "budget":
                v = np.full(ROWS * COLS, min(self.battery0 / self.budget_scale, 1.0))
            else:  # battery
                v = np.full(ROWS * COLS, self.battery / self.battery0)
            planes.append(np.asarray(v, np.float32).reshape(ROWS, COLS))
        if self.use_pixels:
            return np.concatenate([np.stack(planes), self.pix])
        return np.stack(planes)

    def _info(self) -> dict:
        return {"image_id": self.image_id, "n_people": self.n_people, "found": int(self.found.sum()),
                "battery_left": self.battery, "false_alarms": self.false_alarms, "steps": self.steps}

    def summary(self) -> dict:
        """Episode record for evaluation tables."""
        n = self.n_people
        return {"image_id": self.image_id, "fold": int(self.data.fold[self.idx]), "flip": self.flip, "n_people": n,
                "found": int(self.found.sum()), "share_found": float(self.found.mean()) if n else float("nan"),
                "visits": self.steps, "battery_used": self.battery0 - self.battery, "false_alarms": self.false_alarms,
                "first_find_battery": self.find_battery[0] if self.find_battery else float("nan"),
                "first_find_visit": (next(k + 1 for k, a in enumerate(self.path) if self.fires[a] and self.has_person[a])
                                     if self.find_battery else float("nan")),
                "find_battery": list(self.find_battery), "path": list(self.path)}

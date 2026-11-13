"""Harder search worlds for notebook 06b (v3 extension A, RQ6: when does learning pay off?).

The base world of notebooks 05/06 (one photo, 6x8 cells, static people, reward = share found) is
easy for a greedy rule: oracle gap .03-.10, and residual PPO ends up identical to greedy-posterior.
Each world below changes one thing a real search has and the base world lacks:

| world | change | why greedy could fail |
|-------|--------|-----------------------|
| A1 mosaic | 2x2 photos of one fold side by side = a 12x16 grid, battery levels = lawnmower 64/96/128 cells (the same 1/3, 1/2, 2/3 of the area) | longer horizon, several separate groups of people, more travel: routing matters more |
| A2 time-critical | a find at battery used b is worth exp(-b/tau) (survival decays while the drone searches) | the order of finds matters, not only which cells are visited |
| A3 moving people | people not yet found take random-walk steps between visits; revisits allowed; belief diffused | the belief goes stale; when to come back is a decision the greedy rule does not plan |

A2 and A3 are options of :class:`sar.env.SearchEnv` (``tau``, ``move_rate``); A1 needs new episodes,
built here from the cross-fitted v2 episodes. Mosaics never mix folds, so the overview and
detector scores stay out-of-fold and one fold-model threshold applies to the whole mosaic.
"""

from __future__ import annotations

import numpy as np

from sar.env import EpisodeData

WORLDS = {
    "base": {"levels": (16, 24, 32), "env": {}},
    "A1_mosaic": {"levels": (64, 96, 128), "env": {}},
    "A2_time": {"levels": (16, 24, 32), "env": {"tau": 25.0}},
    "A3_moving": {"levels": (16, 24, 32), "env": {"move_rate": 0.05}},
}
"""Pre-registered settings (fixed before any run, 2026-11-13).

tau = 25 battery units: a person found after 17 units of search is worth half, after the whole
middle battery (55.6) about 0.11. move_rate = 0.05 per battery unit: on the middle battery a person
moves about 2-3 times (each step one cell), enough to make a cell checked early go stale."""


def make_mosaics(data: EpisodeData, n_groupings: int = 6, seed: int = 0, eval_groupings=(0, 1)) -> EpisodeData:
    """2x2 photo mosaics (12x16 cells) within each fold.

    Grouping g shuffles each fold's photos (all of them, empty ones included, as a real search
    area would) with seed (seed, g) and tiles consecutive quadruples: photo 1 top-left, 2 top-right,
    3 bottom-left, 4 bottom-right; leftover photos are dropped. Mosaics whose four photos are all
    empty are kept (they are skipped by the share-found metric, like empty photos). Different
    groupings give different mosaics from the same photos (training variety); ``eval_groupings`` are
    the fixed groupings scored on a held-out fold (sar.rl.run reads ``meta["eval_groupings"]``).
    Ids are "g{grouping}:{mosaic}"; ``meta["sources"]`` lists each mosaic's four photo ids.
    """
    rows, cols = data.prior_logit.shape[1:]
    P = data.person_cells.shape[1]
    out = {k: [] for k in ("ids", "fold", "prior", "det", "detc", "thr", "pc", "n", "src")}
    for g in range(n_groupings):
        rng = np.random.default_rng([seed, g])
        for f in np.unique(data.fold):
            idx = rng.permutation(np.flatnonzero(data.fold == f))
            for q in range(len(idx) // 4):
                four = idx[4 * q: 4 * q + 4]
                thr = np.unique(data.det_thr[four])
                if len(thr) != 1:
                    raise ValueError(f"fold {f}: photos scored by different fold models ({thr})")

                def tile(x):
                    return np.block([[x[four[0]], x[four[1]]], [x[four[2]], x[four[3]]]])

                pc = np.zeros((4 * P, 2 * rows, 2 * cols), bool)
                n_tot = 0
                for k, i in enumerate(four):
                    r0, c0 = (k // 2) * rows, (k % 2) * cols
                    n_i = int(data.n_people[i])
                    pc[n_tot: n_tot + n_i, r0: r0 + rows, c0: c0 + cols] = data.person_cells[i, :n_i]
                    n_tot += n_i
                out["ids"].append(f"g{g}:{f}-{q:03d}")
                out["fold"].append(int(f))
                out["prior"].append(tile(data.prior_logit))
                out["det"].append(tile(data.det_logit))
                out["detc"].append(tile(data.det_cal_logit))
                out["thr"].append(float(thr[0]))
                out["pc"].append(pc)
                out["n"].append(n_tot)
                out["src"].append([str(data.ids[i]) for i in four])
    width = max(out["n"]) if out["n"] else 1
    pc = np.stack([p[:width] for p in out["pc"]])
    meta = {**{k: v for k, v in data.meta.items() if k in ("overview_tag", "detector_tag", "people_rule")},
            "world": "A1_mosaic", "mosaic": "2x2 photos of one fold", "n_groupings": n_groupings, "seed": seed,
            "eval_groupings": list(eval_groupings), "sources": out["src"]}
    return EpisodeData(np.array(out["ids"]), np.array(out["fold"]), np.stack(out["prior"]).astype(np.float32),
                       np.stack(out["det"]).astype(np.float32), np.stack(out["detc"]).astype(np.float32),
                       np.array(out["thr"], np.float32), pc, np.array(out["n"]), meta)


def survival(find_battery, n_people: int, tau: float) -> float:
    """Survival-weighted share found: sum over finds of exp(-b/tau), divided by the number of people."""
    fb = np.asarray(find_battery, float)
    return float(np.exp(-fb / tau).sum() / n_people) if n_people else float("nan")

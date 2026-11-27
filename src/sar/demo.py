"""Shared loader for the demo (notebook 09, demo/app.py) and the talk GIFs: photo + world + battery -> env and agents.

Every photo is searched only by models that never saw it:

* a pool photo of fold f: the PPO agent trained with fold f held out (notebooks 05, 05c, 05d), and a
  belief map fitted on the other folds;
* a test photo (fold 5, the lockbox of notebook 06): the final agent trained on all five pool folds, and
  a belief map fitted on the whole pool.

Worlds: ``base`` (static, notebook 05), ``a3`` (people move, found-aware belief, notebook 05c; the learned
agent is PPO warm-started from the distilled MCTS planner) and ``alt`` (altitude action with block scans,
notebook 05d, one agent per scan hover cost).
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sar import baselines as B
from sar.env import BeliefModel, EpisodeData
from sar.rl import LEVELS, RLConfig, level_battery, load_policy, make_env

LOCKBOX = 5
SCAN_COSTS = (0.5, 1.0, 2.0)
WORLD_NAMES = {"base": "static world", "a3": "people move (A3)", "alt": "altitude action (block scans)"}


@dataclass
class Setup:
    env: object
    agent: object
    agent_label: str
    rules: list
    index: int
    fold: int
    battery0: float


def _concat(a: EpisodeData, b: EpisodeData) -> EpisodeData:
    """Pool + test episodes in one EpisodeData (person slots padded), as notebook 06 §3."""
    slots = max(a.person_cells.shape[1], b.person_cells.shape[1])
    pad = lambda pc: np.concatenate([pc, np.zeros((len(pc), slots - pc.shape[1]) + pc.shape[2:], bool)], 1)  # noqa: E731
    return EpisodeData(np.concatenate([a.ids, b.ids]), np.concatenate([a.fold, b.fold]),
                       *(np.concatenate([getattr(a, f), getattr(b, f)]) for f in ("prior_logit", "det_logit", "det_cal_logit", "det_thr")),
                       np.concatenate([pad(a.person_cells), pad(b.person_cells)]), np.concatenate([a.n_people, b.n_people]),
                       {"pool": a.meta, "test": b.meta})


class Demo:
    """Loads episodes, block scores and overviews once; builds envs and agents on demand (cached)."""

    def __init__(self, repo: Path | str):
        self.repo = Path(repo)
        res, proc = self.repo / "results", self.repo / "data" / "processed"
        pool = EpisodeData.load(proc / "episodes_ov2.npz")
        pool_blk = res / "block_detector" / "blk_r18" / "oof.npz"
        test_ep, test_blk = proc / "test_episodes_ov2.npz", proc / "test_blocks.npz"  # notebook 06
        self.has_test = test_ep.exists() and test_blk.exists() and self.run_dir("base", LOCKBOX)[0].exists()
        if self.has_test:  # pool folds 0-4 + test fold 5, exactly as notebook 06 §3 builds them
            test = EpisodeData.load(test_ep)
            self.data = _concat(pool, test)
            self.clean = set(test.meta.get("clean_ids", []))
            bp, bt = np.load(pool_blk), np.load(test_blk)
            both = Path(tempfile.mkdtemp(prefix="sar_demo_")) / "blocks_pool_and_test.npz"
            np.savez_compressed(both, ids=np.concatenate([bp["ids"].astype(str), bt["ids"].astype(str)]),
                                fold=np.concatenate([bp["fold"], bt["fold"]]),
                                logits=np.concatenate([bp["logits"], bt["logits"]]),
                                logits_calibrated=np.concatenate([bp["logits_calibrated"], bt["logits_calibrated"]]))
            self.data.attach_blocks(both)
        else:
            self.data, self.clean = pool, set()
            self.data.attach_blocks(pool_blk)
        self.pos = {str(i): k for k, i in enumerate(self.data.ids)}
        # pool folds with a held-out agent (fold 0 was the tuning fold in 05/05c/05d: no agent held it out)
        self.pool_folds = sorted(f for f in set(int(x) for x in self.data.fold) - {LOCKBOX}
                                 if self.run_dir("base", f)[0].exists())
        self.overview_path = proc / "overviews_128x96.npz"
        self._ov = None
        alt = json.loads((res / "altitude" / "summary.json").read_text())["chosen_fold0"]
        self.kappa = {float(s): v["kappa"] for s, v in alt.items()}
        self._policies, self._beliefs = {}, {}

    # ---- photos ---------------------------------------------------------------------------------
    def photos(self, split: str) -> list[str]:
        """Photo ids with at least one person; split = "test" (lockbox, needs notebook 06) or "pool" (folds with an agent)."""
        f = self.data.fold
        keep = (f == LOCKBOX) if split == "test" else np.isin(f, self.pool_folds)
        return [str(i) for i in self.data.ids[keep & (self.data.n_people > 0)]]

    def n_people(self, image_id: str) -> int:
        return int(self.data.n_people[self.pos[image_id]])

    def image(self, image_id: str, photos_root: Path | None = None) -> np.ndarray:
        """The 128x96 overview the drone plans from, or the full photo (HERIDAL raw, Colab) if photos_root is given."""
        if photos_root is not None:
            from PIL import Image

            from sar.data import image_path
            return np.asarray(Image.open(image_path(photos_root, image_id)).convert("RGB").resize((800, 600)))
        if self._ov is None:
            if not self.overview_path.exists():
                raise FileNotFoundError(f"{self.overview_path} missing: copy it from Drive, or pass photos_root (HERIDAL raw)")
            ov = np.load(self.overview_path)
            self._ov = ({str(i): k for k, i in enumerate(ov["ids"])}, ov["images"])
        pos, images = self._ov
        return images[pos[image_id]]

    # ---- agents ---------------------------------------------------------------------------------
    def run_dir(self, world: str, fold: int, scan_cost: float | None = None) -> tuple[Path, str]:
        test = fold == LOCKBOX
        r = self.repo / "results"
        if world == "base":
            d, label = (r / "test" / "rl" / "final_ppo_all") if test else (r / "rl_ov2" / "final_ppo"), "PPO"
        elif world == "a3":
            d, label = (r / "test" / "rl" / "a3_ppo_ft_all") if test else (r / "rl_planners" / "b_ppo_ft"), "distilled+PPO"
        elif world == "alt":
            s = f"{float(scan_cost):g}"
            d, label = (r / "test" / "rl" / f"c_ppo_s{s}_all") if test else (r / "rl_altitude" / f"c_ppo_s{s}"), "PPO-scan"
        else:
            raise ValueError(world)
        return d / f"fold{fold}_seed0", label

    def _policy(self, run: Path):
        if run not in self._policies:
            self._policies[run] = load_policy(run)
        return self._policies[run]

    def _belief(self, fold: int) -> BeliefModel:
        if fold not in self._beliefs:  # fitted on every other fold (for the test photos: the whole pool)
            self._beliefs[fold] = BeliefModel.fit(self.data.cell_people[self.data.fold != fold])
        return self._beliefs[fold]

    def rules(self, world: str, scan_cost: float | None = None) -> list:
        if world == "alt":
            return [B.GreedyPosterior(), B.ScanGreedy(self.kappa[float(scan_cost)])]
        return [B.LawnmowerPolicy(), B.GreedyPosterior()]

    def setup(self, image_id: str, world: str, level: int = 24, scan_cost: float | None = None) -> Setup:
        """Env on this one photo exactly as the agent was evaluated (same channels, belief, battery, A3 seed)."""
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        if world == "alt" and scan_cost is None:
            raise ValueError("world 'alt' needs a scan cost")
        i = self.pos[image_id]
        fold = int(self.data.fold[i])
        run, label = self.run_dir(world, fold, scan_cost)
        agent, cfg = self._policy(run)
        c = RLConfig(**{**cfg, "channels": tuple(cfg["channels"]), "levels": tuple(cfg["levels"])})
        battery = level_battery(self.data, level)
        env = make_env(self.data, [i], c, self._belief(fold), battery=battery, augment=False)
        return Setup(env, agent, label, self.rules(world, scan_cost), i, fold, float(env.battery0))

#!/usr/bin/env python3
"""Animated searches for the talk (notebook 09): several strategies on the same held-out photo, side by side.

Scenes (battery 24, the middle level; every photo is scored by models that never saw it: the PPO
agent of the photo's own held-out fold, belief map fitted on the other folds):

    base   lawnmower | greedy-posterior | PPO (notebook 06)                  static world
    a3     lawnmower | greedy-posterior (found-aware) | PPO-FA (notebook 06c) people move
    alt    greedy-posterior | scan-greedy | PPO-scan (notebook 06d)            altitude action, --scan-cost s

Photos: --ids, or the --n photos (2-6 people) where the learned agent gains most over the lawnmower
and is not worse than greedy-posterior. Background: the 128x96 overview the drone plans from
(data/processed/overviews_128x96.npz), or the full photo with --photos-root (Colab, HERIDAL raw).

    python scripts/make_gifs.py --scene base --n 3
    python scripts/make_gifs.py --scene a3 --ids train_ZRI_0042
    python scripts/make_gifs.py --scene alt --scan-cost 0.5
Output: figures/gifs/<scene>_<image_id>.gif (+ .png of the last frame).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sar import baselines as B  # noqa: E402
from sar.env import BeliefModel, EpisodeData  # noqa: E402
from sar.rl import RLConfig, level_battery, load_policy, make_env  # noqa: E402
from sar.viz import COL, make_gif, record  # noqa: E402

LEVEL = 24
FOLDS = (1, 2, 3, 4)


def scene_spec(scene: str, scan_cost: float | None):
    """(run tag dir, learned-agent label, rule episodes loader for photo choice, rule panels)."""
    if scene == "base":
        return (REPO / "results" / "rl_ov2" / "final_ppo", "PPO", [B.LawnmowerPolicy(), B.GreedyPosterior()])
    if scene == "a3":
        return (REPO / "results" / "rl_planners" / "b_ppo_fa", "PPO-FA", [B.LawnmowerPolicy(), B.GreedyPosterior()])
    if scene == "alt":
        summ = json.loads((REPO / "results" / "altitude" / "summary.json").read_text())
        kappa = {float(k): v for k, v in summ["chosen_fold0"].items()}[float(scan_cost)]["kappa"]
        return (REPO / "results" / "rl_altitude" / f"c_ppo_s{scan_cost:g}", "PPO-scan",
                [B.GreedyPosterior(), B.ScanGreedy(kappa)])
    raise ValueError(scene)


def learned_episodes(run_root: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(d / "episodes.csv.gz").assign(run=d.name) for d in sorted(run_root.glob("fold*_seed0"))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("base", "a3", "alt"), required=True)
    ap.add_argument("--ids", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--pick", choices=("best", "typical"), default="best",
                    help="best: largest gain over the reference rule; typical: random photos (seed 0), no selection on outcome")
    ap.add_argument("--scan-cost", type=float, default=None)
    ap.add_argument("--episodes", type=Path, default=REPO / "data" / "processed" / "episodes_ov2.npz")
    ap.add_argument("--blocks", type=Path, default=REPO / "results" / "block_detector" / "blk_r18" / "oof.npz")
    ap.add_argument("--overviews", type=Path, default=REPO / "data" / "processed" / "overviews_128x96.npz")
    ap.add_argument("--photos-root", type=Path, default=None, help="HERIDAL raw root: draw on the full photo instead")
    ap.add_argument("--no-belief", action="store_true", help="hide the belief glow")
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=REPO / "figures" / "gifs")
    args = ap.parse_args()
    if args.scene == "alt" and args.scan_cost is None:
        ap.error("--scene alt needs --scan-cost")

    data = EpisodeData.load(args.episodes)
    if args.scene == "alt":
        data.attach_blocks(args.blocks)
    run_root, label, rules = scene_spec(args.scene, args.scan_cost)
    ep = learned_episodes(run_root)
    ep = ep[(ep.level == LEVEL) & (ep.n_people > 0)]
    pos = {str(i): k for k, i in enumerate(data.ids)}

    if args.ids:
        picks = args.ids
    elif args.pick == "typical":
        cand = ep[(ep.n_people >= 2) & (ep.n_people <= 6)].image_id.unique()
        picks = list(np.random.default_rng(0).choice(sorted(cand), size=min(args.n, len(cand)), replace=False))
        print("typical (random) photos:", picks)
    else:  # learned agent's best photos against the lawnmower, among those where it is not worse than greedy
        cand = ep[(ep.n_people >= 2) & (ep.n_people <= 6)]
        rows = []
        for r in cand.itertuples():
            i = pos[r.image_id]
            rows.append((r.image_id, int(data.fold[i])))
        scores = []
        cache = {}
        for image_id, f in rows:
            if f not in cache:
                cfg = json.loads((run_root / f"fold{f}_seed0" / "config.json").read_text())
                c = RLConfig(**{**cfg, "channels": tuple(cfg["channels"]), "levels": tuple(cfg["levels"])})
                belief = BeliefModel.fit(data.cell_people[data.fold != f])
                cache[f] = make_env(data, np.flatnonzero(data.fold == f), c, belief, battery=level_battery(data, LEVEL), augment=False)
            env = cache[f]
            res = [B.run_episode(env, pol, pos[image_id])["share_found"] for pol in rules]
            learned = float(cand[cand.image_id == image_id].share_found.iloc[0])
            ref = res[0]  # lawnmower (base, a3) or greedy (alt)
            if learned >= max(res) - 1e-9:
                scores.append((learned - ref, learned - max(res), image_id))
        scores.sort(reverse=True)
        picks = [s[2] for s in scores[: args.n]]
        print("picked:", [(i, round(a, 2), round(b, 2)) for a, b, i in scores[: args.n]])

    ov = np.load(args.overviews)
    ov_pos = {str(i): k for k, i in enumerate(ov["ids"])}
    args.out.mkdir(parents=True, exist_ok=True)
    world = {"base": "static world", "a3": "people move (A3), found-aware belief",
             "alt": f"altitude action, scan hover cost {args.scan_cost or 0:g}"}[args.scene]
    for image_id in picks:
        i = pos[image_id]
        f = int(data.fold[i])
        policy, cfg = load_policy(run_root / f"fold{f}_seed0")
        c = RLConfig(**{**cfg, "channels": tuple(cfg["channels"]), "levels": tuple(cfg["levels"])})
        belief = BeliefModel.fit(data.cell_people[data.fold != f])
        env = make_env(data, [i], c, belief, battery=level_battery(data, LEVEL), augment=False)
        panels = []
        for pol in rules:
            frames, s = record(env, pol, i)
            name = pol.name.split("_0")[0] if pol.name.startswith("scan_greedy") else pol.name
            panels.append((name.replace("_", "-"), COL.get(name, "#2a78d6"), frames))
        frames, s = record(env, policy, i)
        panels.append((label, COL["ppo"], frames))
        if args.photos_root:
            from PIL import Image

            from sar.data import image_path
            img = np.asarray(Image.open(image_path(args.photos_root, image_id)).convert("RGB").resize((800, 600)))
        else:
            img = ov["images"][ov_pos[image_id]]
        out = args.out / f"{args.scene}_{args.pick if not args.ids else 'id'}_{image_id}.gif"
        n = make_gif(panels, img, env.g, env.battery0, out, fps=args.fps, show_belief=not args.no_belief,
                     suptitle=f"{image_id}  ·  {world}  ·  battery {LEVEL} (held-out fold {f})",
                     footer="yellow glow = belief · dashed = person (unknown to the drone) · green = found · red = false alarm"
                            + (" · cyan = block scan (probability)" if args.scene == "alt" else ""),
                     png_out=out.with_suffix(".png"))
        print(f"  {out.relative_to(REPO)}: {n} frames; found " +
              ", ".join(f"{t} {int(fr[-1].found.sum())}/{len(fr[-1].found)}" for t, _, fr in panels))


if __name__ == "__main__":
    main()

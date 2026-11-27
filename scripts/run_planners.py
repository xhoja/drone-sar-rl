#!/usr/bin/env python3
"""Score planners in a world, cross-fitted over folds, with decision times; notebook 05c.

For photos of fold f the belief model and the detector rates come from the other folds. One episode
per (photo with people, battery level). Each planner's episodes go to
results/planners/<world>/<name>.csv.gz with a ms_per_decision column; finished planners are skipped.

    python scripts/run_planners.py --world A3 --planners greedy_posterior rollout_motion \
        'mcts:sims=256,c=0.3,top_k=6' --folds 1 2 3 4
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

WORLDS = {"base": {}, "A3": {"move_rate": 0.05, "found_aware": True}}
LEVELS = (16, 24, 32)


def _job(spec):
    sys.path.insert(0, str(REPO / "src"))
    import numpy as np
    import pandas as pd

    from sar import baselines as B
    from sar.env import BeliefModel, EpisodeData, SearchEnv, lawnmower_battery
    from sar.planners import Timed, make_planner

    data = EpisodeData.load(spec["episodes"])
    f = spec["fold"]
    env = SearchEnv(data, battery=1.0, belief=BeliefModel.fit(data.cell_people[data.fold != f]), seed=f,
                    **spec.get("env", WORLDS[spec["world"]]))
    pol = Timed(make_planner(spec["planner"], seed=f))
    idx = np.flatnonzero((data.fold == f) & (data.n_people > 0))
    if spec.get("limit"):
        idx = idx[: spec["limit"]]
    rows = []
    for L in spec["levels"]:
        env.battery0 = lawnmower_battery(L)
        for i in idx:
            s0, c0 = pol.seconds, pol.calls
            r = B.run_episode(env, pol, int(i))
            rows.append({**r, "policy": pol.name, "level": L,
                         "ms_per_decision": 1000 * (pol.seconds - s0) / max(pol.calls - c0, 1)})
    df = pd.DataFrame(rows)
    df["path"] = df.path.map(lambda p: " ".join(map(str, p)))
    df["find_battery"] = df.find_battery.map(lambda p: " ".join(f"{x:.3f}" for x in p))
    return spec, df


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=tuple(WORLDS), default="A3")
    ap.add_argument("--planners", nargs="+", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="harness only: photos per fold")
    ap.add_argument("--tag", default=None, help="output sub-folder (default: the world)")
    ap.add_argument("--move-rate", type=float, default=None,
                    help="override the world's move rate (motion-rate sweep); keeps its other settings")
    ap.add_argument("--episodes", type=Path, default=REPO / "data" / "processed" / "episodes_ov2.npz")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "planners")
    args = ap.parse_args()
    out = args.out / (args.tag or args.world)
    out.mkdir(parents=True, exist_ok=True)
    from sar.planners import make_planner

    env_kw = dict(WORLDS[args.world])
    if args.move_rate is not None:
        env_kw["move_rate"] = args.move_rate

    specs, todo = [], {}
    for p in args.planners:
        name = make_planner(p).name
        f = out / f"{name}.csv.gz"
        if f.exists():
            print(f"  {f.relative_to(args.out)}: done, skipped")
            continue
        todo[name] = f
        specs += [{"world": args.world, "planner": p, "fold": k, "levels": args.levels, "episodes": str(args.episodes),
                   "name": name, "limit": args.limit, "env": env_kw} for k in args.folds]
    print(f"[{out.name}] {len(todo)} planners x {len(args.folds)} folds, {args.jobs} at a time", flush=True)
    t0, parts = time.time(), {n: [] for n in todo}
    if specs:
        with mp.get_context("spawn").Pool(min(args.jobs, len(specs))) as pool:
            for spec, df in pool.imap_unordered(_job, specs):
                parts[spec["name"]].append(df)
                print(f"  {spec['name']:>16s} fold {spec['fold']}: share {df.share_found.mean():.3f}, "
                      f"{df.ms_per_decision.mean():.1f} ms/decision ({(time.time() - t0) / 60:.1f} min)", flush=True)
                if len(parts[spec["name"]]) == len(args.folds):
                    pd.concat(parts[spec["name"]], ignore_index=True).to_csv(todo[spec["name"]], index=False)
    print(f"[{out.name}] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Distil a planner into the RL network (BC + DAgger), one run per (held-out fold, seed); notebook 05c.

Results go to results/planners/distill/fold<k>_seed<s>/ (model.pt is gitignored). Finished runs are
skipped. The student's environment matches the PPO runs (same channels, levels, world flags).

    python scripts/distill.py --teacher 'mcts:sims=256,c=0.3,top_k=6' --move-rate 0.05 --found-aware \
        --episodes data/processed/episodes_ov2.npz --eval-folds 1 2 3 4 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _job(spec):
    sys.path.insert(0, str(REPO / "src"))
    from sar import distill
    from sar.env import EpisodeData
    from sar.planners import make_planner
    from sar.rl import RLConfig

    cfg = RLConfig(**spec["cfg"])
    cfg.channels, cfg.levels = tuple(cfg.channels), tuple(cfg.levels)
    data = EpisodeData.load(spec["episodes"])
    lines = []
    s = distill.run(data, cfg, make_planner(spec["teacher"], seed=cfg.seed), spec["fold"], Path(spec["out"]),
                    rounds=spec["rounds"], episodes=spec["n_episodes"], log=lines.append)
    return spec["out"], s, lines


def main() -> None:
    from sar.rl import RLConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="planner spec, see sar.planners.make_planner")
    ap.add_argument("--tag", default="distill")
    ap.add_argument("--eval-folds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-episodes", type=int, default=300, help="teacher-labelled episodes per round")
    ap.add_argument("--beta0", type=float, default=5.0)
    ap.add_argument("--move-rate", type=float, default=0.0)
    ap.add_argument("--found-aware", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--episodes", type=Path, default=REPO / "data" / "processed" / "episodes_ov2.npz")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "planners")
    args = ap.parse_args()
    cfg = RLConfig(algo="distill", beta0=args.beta0, move_rate=args.move_rate, found_aware=args.found_aware)
    specs = []
    for f in args.eval_folds:
        for s in args.seeds:
            out = args.out / args.tag / f"fold{f}_seed{s}"
            if (out / "summary.json").exists():
                print(f"  {out.relative_to(args.out)}: done, skipped")
                continue
            c = asdict(cfg); c["seed"] = s
            specs.append({"cfg": c, "fold": f, "out": str(out), "episodes": str(args.episodes), "teacher": args.teacher,
                          "rounds": args.rounds, "n_episodes": args.n_episodes})
    print(f"[{args.tag}] teacher {args.teacher}: {len(specs)} runs to do, {args.jobs} at a time", flush=True)
    t0 = time.time()
    if specs:
        with mp.get_context("spawn").Pool(min(args.jobs, len(specs))) as pool:
            for out, s, lines in pool.imap_unordered(_job, specs):
                print("\n".join(lines), flush=True)
    (args.out / args.tag).mkdir(parents=True, exist_ok=True)
    summ = [json.loads(p.read_text()) for p in sorted((args.out / args.tag).glob("fold*_seed*/summary.json"))]
    (args.out / args.tag / "runs.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(f"[{args.tag}] {len(summ)} runs finished; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

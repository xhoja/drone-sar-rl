#!/usr/bin/env python3
"""Train RL search agents (MaskablePPO or REINFORCE) for several held-out folds and seeds, in parallel.

One run = (configuration, held-out fold k, seed): the agent trains on the photos of the other four
folds and is scored on fold k. Results go to results/rl/<tag>/fold<k>_seed<s>/ (summary.json,
history.json, episodes.csv.gz, config.json; the model file is gitignored). Finished runs are
skipped, so an interrupted grid resumes. CPU only; one core per run.

    # tuning on fold 0
    python scripts/train_rl.py --tag ppo_lr3e-4 --algo ppo --lr 3e-4 --eval-folds 0 --seeds 0
    # final cross-fitted runs: folds 1-4 x 3 seeds, 8 in parallel
    python scripts/train_rl.py --tag ppo_final --algo ppo --lr 3e-4 --eval-folds 1 2 3 4 --seeds 0 1 2 --jobs 8
    # E6: no belief-map channel
    python scripts/train_rl.py --tag ppo_nobelief --algo ppo --no-belief --eval-folds 1 2 3 4 --seeds 0 1 2
    # E12: overview-ensemble spread as an extra plane (needs episodes from scripts/build_uncertainty.py)
    python scripts/train_rl.py --tag e12_ppo_unc --algo ppo --uncertainty --episodes data/processed/episodes_ov2u.npz
    # raw overview pixels as extra input (needs data/processed/overviews_128x96.npz from build_overviews.py)
    python scripts/train_rl.py --tag ppo_pixels --algo ppo --pixels --eval-folds 1 2 3 4 --seeds 0 1 2
    # harder worlds (notebook 06b): mosaic episodes + levels, time-critical reward, moving people
    python scripts/train_rl.py --tag a1_ppo --algo ppo --episodes data/processed/episodes_mosaic.npz --levels 64 96 128
    python scripts/train_rl.py --tag a2_ppo --algo ppo --tau 25
    python scripts/train_rl.py --tag a3_ppo --algo ppo --move-rate 0.05
    # planners (notebook 06c): found-aware belief; PPO fine-tuning of a distilled policy
    python scripts/train_rl.py --tag b_ppo_fa --algo ppo --move-rate 0.05 --found-aware
    python scripts/train_rl.py --tag b_ppo_ft --algo ppo --move-rate 0.05 --found-aware \
        --init-from 'results/planners/distill/fold{fold}_seed{seed}/model.pt'
    # altitude action (notebook 06d): block scans at hover cost 2, block logits start as ScanGreedy(kappa0)
    python scripts/train_rl.py --tag c_ppo_s2 --algo ppo --scan-cost 2 --kappa0 1 --episodes data/processed/episodes_ov2.npz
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
    from sar.env import EpisodeData
    from sar.rl import RLConfig, run

    cfg = RLConfig(**spec["cfg"])
    cfg.channels = tuple(cfg.channels)
    cfg.levels = tuple(cfg.levels)
    data = EpisodeData.load(spec["episodes"])
    if spec.get("pixels"):
        data.attach_pixels(spec["pixels"])
    if spec.get("blocks"):
        data.attach_blocks(spec["blocks"])
    lines = []
    s = run(data, cfg, spec["fold"], Path(spec["out"]), log=lambda m: lines.append(m))
    return spec["out"], s, lines


def main() -> None:
    from sar.rl import NO_BELIEF, RL_CHANNELS, WITH_PIXELS, WITH_SCANS, WITH_UNC, RLConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--algo", choices=("ppo", "reinforce"), required=True)
    ap.add_argument("--eval-folds", type=int, nargs="+", default=[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ent", type=float, default=None)
    ap.add_argument("--n-steps", type=int, default=None, help="PPO rollout length per env")
    ap.add_argument("--episodes-per-update", type=int, default=None, help="REINFORCE batch")
    ap.add_argument("--detector", choices=("cnn", "oracle"), default="cnn")
    ap.add_argument("--no-belief", action="store_true", help="E6: drop the belief-map channel")
    ap.add_argument("--pixels", nargs="?", const=REPO / "data" / "processed" / "overviews_128x96.npz", type=Path,
                    default=None, help="add the raw 128x96 overview as input (path to build_overviews.py output)")
    ap.add_argument("--uncertainty", action="store_true", help="E12: add the overview-ensemble spread plane")
    ap.add_argument("--no-residual", action="store_true", help="pure policy: no log(belief/cost) term in the logits")
    ap.add_argument("--beta0", type=float, default=None, help="initial weight of the log(belief/cost) term")
    ap.add_argument("--include-empty", action="store_true")
    ap.add_argument("--levels", type=int, nargs="+", default=None, help="battery levels (lawnmower cells on the episodes' grid)")
    ap.add_argument("--tau", type=float, default=None, help="A2: time-critical reward exp(-battery used / tau)")
    ap.add_argument("--move-rate", type=float, default=None, help="A3: people move, rate per battery unit")
    ap.add_argument("--found-aware", action="store_true", help="06c: a cell where the detector fired returns to the base rate")
    ap.add_argument("--init-from", default=None,
                    help="06c: GridNet state dict to initialise the PPO encoder; {fold} and {seed} are filled in")
    ap.add_argument("--scan-cost", type=float, default=None, help="06d: altitude action, hover cost of a 2x2 block scan")
    ap.add_argument("--kappa0", type=float, default=None, help="06d: start weight of the scan rule in the block logits")
    ap.add_argument("--blocks", type=Path, default=REPO / "results" / "block_detector" / "blk_r18" / "oof.npz",
                    help="06d: block-detector out-of-fold scores (notebook 03c)")
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    ap.add_argument("--episodes", type=Path, default=REPO / "data" / "processed" / "episodes.npz")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "rl")
    args = ap.parse_args()
    if args.pixels and args.no_belief:
        ap.error("--pixels and --no-belief are separate ablations")
    if args.uncertainty and (args.pixels or args.no_belief):
        ap.error("--uncertainty is a separate ablation from --pixels / --no-belief")
    if args.scan_cost is not None and (args.pixels or args.no_belief or args.uncertainty or args.move_rate or args.tau):
        ap.error("--scan-cost runs in the static base world with the standard channels")
    if args.scan_cost is not None and not args.blocks.exists():
        ap.error(f"{args.blocks} not found (notebook 03c)")
    if args.pixels and not args.pixels.exists():
        ap.error(f"{args.pixels} not found: run scripts/build_overviews.py --size 128 96 on Colab first")

    cfg = RLConfig(algo=args.algo, detector=args.detector, include_empty=args.include_empty,
                   channels=(NO_BELIEF if args.no_belief else WITH_PIXELS if args.pixels else WITH_UNC if args.uncertainty
                             else WITH_SCANS if args.scan_cost is not None else RL_CHANNELS), residual=not args.no_residual,
                   found_aware=args.found_aware)
    for k, v in {"steps": args.steps, "lr": args.lr, "ent_coef": args.ent, "n_steps": args.n_steps,
                 "episodes_per_update": args.episodes_per_update, "eval_every": args.eval_every,
                 "beta0": args.beta0, "tau": args.tau, "move_rate": args.move_rate,
                 "scan_cost": args.scan_cost, "kappa0": args.kappa0,
                 "levels": tuple(args.levels) if args.levels else None}.items():
        if v is not None:
            setattr(cfg, k, v)
    specs = []
    for f in args.eval_folds:
        for s in args.seeds:
            out = args.out / args.tag / f"fold{f}_seed{s}"
            if (out / "summary.json").exists():
                print(f"  {out.relative_to(args.out)}: done, skipped")
                continue
            c = asdict(cfg)
            c["seed"] = s
            if args.init_from:
                c["init_from"] = str(args.init_from).format(fold=f, seed=s)
                if not Path(c["init_from"]).exists():
                    ap.error(f"{c['init_from']} not found (run scripts/distill.py first)")
            specs.append({"cfg": c, "fold": f, "out": str(out), "episodes": str(args.episodes),
                          "pixels": str(args.pixels) if args.pixels else None,
                          "blocks": str(args.blocks) if args.scan_cost is not None else None})
    print(f"[{args.tag}] {len(specs)} runs to do, {args.jobs} in parallel | {asdict(cfg)}")
    t0 = time.time()
    if specs:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(args.jobs, len(specs))) as pool:
            for out, s, lines in pool.imap_unordered(_job, specs):
                print("\n".join(lines), flush=True)
    (args.out / args.tag).mkdir(parents=True, exist_ok=True)
    summ = [json.loads(p.read_text()) for p in sorted((args.out / args.tag).glob("fold*_seed*/summary.json"))]
    (args.out / args.tag / "runs.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(f"[{args.tag}] {len(summ)} runs finished; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

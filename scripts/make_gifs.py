#!/usr/bin/env python3
"""Animated searches for the talk (notebook 09): several strategies on the same photo, side by side.

Scenes (one decision per frame; every photo is searched only by models that never saw it, see sar.demo):

    base   lawnmower | greedy-posterior | PPO (notebook 05; test photos: notebook 06)      static world
    a3     lawnmower | greedy-posterior (found-aware) | distilled+PPO (05c; 06 §9)         people move
    alt    greedy-posterior | scan-greedy | PPO-scan (05d; 06 §10)                         altitude, --scan-cost s

--split pool: photos of the 5-fold pool, each searched by the agent of its own held-out fold.
--split test: the 101 lockbox photos, searched by the final agents of notebook 06 (needs 07 run).
Photos: --ids, or --pick best (the --n photos with 2-6 people where the learned agent gains most over the
reference rule and is not worse than any rule; labelled "best") or --pick typical (random, seed 0, no
selection on outcome). Background: the 128x96 overview the drone plans from, or the full photo with
--photos-root (HERIDAL raw; Colab). --strip also writes a still strip (steps 0/6/12/last) for the report.

    python scripts/make_gifs.py --scene base --split test --n 2
    python scripts/make_gifs.py --scene a3 --split pool --pick typical --n 1 --strip
    python scripts/make_gifs.py --scene alt --scan-cost 0.5 --split test
Output: figures/gifs/<scene>_<split>_<pick>_<image_id>.gif (+ .png of the last frame, + _strip.png).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sar import baselines as B  # noqa: E402
from sar.demo import WORLD_NAMES, Demo  # noqa: E402
from sar.viz import COL, make_gif, make_strip, record  # noqa: E402

LEVEL = 24
FOOTER = "yellow glow = belief · dashed = person (unknown to the drone) · green = found · red = false alarm"


def learned_share(demo: Demo, scene: str, ids: list[str], scan_cost) -> dict[str, float]:
    """Learned agent's share found at LEVEL per photo, read from the evaluation episodes of its run (seed 0)."""
    folds = sorted({int(demo.data.fold[demo.pos[i]]) for i in ids})
    ep = pd.concat([pd.read_csv(demo.run_dir(scene, f, scan_cost)[0] / "episodes.csv.gz") for f in folds])
    ep = ep[ep.level == LEVEL]
    return dict(zip(ep.image_id.astype(str), ep.share_found))


def pick_photos(demo: Demo, args) -> list[str]:
    cand = [i for i in demo.photos(args.split) if 2 <= demo.n_people(i) <= 6]
    if args.ids:
        return args.ids
    if args.pick == "typical":
        picks = [str(i) for i in np.random.default_rng(0).choice(sorted(cand), size=min(args.n, len(cand)), replace=False)]
        print("typical (random) photos:", picks)
        return picks
    learned = learned_share(demo, args.scene, cand, args.scan_cost)
    scores = []
    for i in cand:
        su = demo.setup(i, args.scene, LEVEL, args.scan_cost)
        res = [B.run_episode(su.env, pol, su.index)["share_found"] for pol in su.rules]
        if learned[i] >= max(res) - 1e-9:  # reference = first rule: lawnmower (base, a3) or greedy (alt)
            scores.append((learned[i] - res[0], learned[i] - max(res), i))
    scores.sort(reverse=True)
    print("picked (gain vs reference, vs best rule):", [(i, round(a, 2), round(b, 2)) for a, b, i in scores[: args.n]])
    return [s[2] for s in scores[: args.n]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("base", "a3", "alt"), required=True)
    ap.add_argument("--split", choices=("pool", "test"), default="pool")
    ap.add_argument("--ids", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--pick", choices=("best", "typical"), default="best",
                    help="best: largest gain over the reference rule; typical: random photos (seed 0), no selection on outcome")
    ap.add_argument("--scan-cost", type=float, default=None)
    ap.add_argument("--photos-root", type=Path, default=None, help="HERIDAL raw root: draw on the full photo instead")
    ap.add_argument("--no-belief", action="store_true", help="hide the belief glow")
    ap.add_argument("--strip", action="store_true", help="also write a still strip (steps 0/6/12/last) for the report")
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=REPO / "figures" / "gifs")
    args = ap.parse_args()
    if args.scene == "alt" and args.scan_cost is None:
        ap.error("--scene alt needs --scan-cost")

    demo = Demo(REPO)
    if args.split == "test" and not demo.has_test:
        ap.error("--split test needs notebook 06 (results/test/episodes_pool_and_test.npz and the final agents)")
    picks = pick_photos(demo, args)
    args.out.mkdir(parents=True, exist_ok=True)
    world = WORLD_NAMES[args.scene] + (f", scan hover cost {args.scan_cost:g}" if args.scene == "alt" else "")
    footer = FOOTER + (" · cyan = block scan (probability)" if args.scene == "alt" else "")
    for image_id in picks:
        su = demo.setup(image_id, args.scene, LEVEL, args.scan_cost)
        panels = []
        for pol in su.rules:
            frames, _ = record(su.env, pol, su.index)
            name = pol.name.split("_0")[0] if pol.name.startswith("scan_greedy") else pol.name
            panels.append((name.replace("_", "-"), COL.get(name, "#2a78d6"), frames))
        frames, _ = record(su.env, su.agent, su.index)
        panels.append((su.agent_label, COL["ppo"], frames))
        img = demo.image(image_id, args.photos_root)
        where = "locked test photo, final agent" if args.split == "test" else f"held-out fold {su.fold}"
        tag = "id" if args.ids else args.pick
        out = args.out / f"{args.scene}_{args.split}_{tag}_{image_id}.gif"
        title = f"{image_id}  ·  {world}  ·  battery {LEVEL} ({where})"
        n = make_gif(panels, img, su.env.g, su.battery0, out, fps=args.fps, show_belief=not args.no_belief,
                     suptitle=title, footer=footer, png_out=out.with_suffix(".png"))
        if args.strip:
            make_strip(panels, img, su.env.g, su.battery0, out.with_name(out.stem + "_strip.png"),
                       show_belief=not args.no_belief, suptitle=title, footer=footer)
        print(f"  {out.name}: {n} frames; found " +
              ", ".join(f"{t} {int(fr[-1].found.sum())}/{len(fr[-1].found)}" for t, _, fr in panels))


if __name__ == "__main__":
    main()

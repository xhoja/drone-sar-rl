#!/usr/bin/env python3
"""Build the web app as a static site (free Hugging Face static Space) and optionally upload it.

Hugging Face hosts Docker/Gradio Spaces on free hardware only with a PRO subscription; static Spaces stay free.
The static build keeps two of the three modes without a Python server:
  test missions : every search the app can ask for (101 test photos x world x battery [x scan cost]) is run
                  by the real agents through the same route as the server (webapp.main.search) and saved
                  as data/search/<photo>_<world>_<level>[_<scan cost>].json
  play          : static world only, run in the browser by js/static-play.js (a port of sar.env.SearchEnv,
                  checked against it by tests/test_static_play.py) from data/play/<photo>.json
  your photo    : needs the 12 model weights (about 1 GB): local app only (python -m uvicorn webapp.main:app)
js/static-api.js answers the pages' /api/* calls from these files, so the pages are the same as the local app's.

    python scripts/build_static.py --out /tmp/sar_static                         # build only
    python scripts/build_static.py --out /tmp/sar_static --repo USER/drone-sar     # build + upload (`hf auth login`)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

PAGES = ("index.html", "app.html", "about.html")
SPACE_README = """---
title: Drone SAR Mission Control
emoji: 🚁
colorFrom: indigo
colorTo: pink
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Can a drone learn where to look? CNN perception + RL search
---

# Drone SAR Mission Control

A drone with a limited battery searches aerial photos (HERIDAL) for missing people: a ConvNeXt-Tiny
overview model ranks the 48 cells of the photo, a ResNet-18 detector checks each visited cell, and a
PPO agent decides where to fly next. Replay the recorded missions on the 101 locked test photos in 3D
(lawnmower, greedy rule and the learned agents, in three worlds), or search a photo yourself and
compare. Analysing your own photo runs in the local app (it needs the model weights).

Dataset: HERIDAL (Božić-Štulić et al., IJCV 2019, CC BY 3.0).
"""


def rewrite(text: str) -> str:
    """Server paths -> relative static paths; inject the fetch shim before the first script."""
    text = text.replace('"/static/', '"static/')
    text = re.sub(r'href="/app(#\w+)?"', lambda m: f'href="app.html{m.group(1) or ""}"', text)
    text = text.replace('href="/about"', 'href="about.html"').replace('href="/"', 'href="index.html"')
    text = re.sub(r"/api/photo/\$\{([^}]+)\}/image", r"thumbs/${\1}.jpg", text)
    shim = '<script src="static/js/static-play.js"></script>\n  <script src="static/js/static-api.js"></script>\n  '
    return text.replace("<script src=", shim + "<script src=", 1) if "<script src=" in text else text


def dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))


def play_data(main, pid: str) -> dict:
    """Everything SarPlay needs for one photo: the base-world env exactly as /api/play/start builds it."""
    from sar.rl import LEVELS, level_battery

    su = main.D.setup(pid, "base", 24)
    env = su.env
    env.reset(options={"index": su.index, "flip": 0})
    bm = env.belief_model
    return {"photo": pid, "grid": main.grid_json(env), "prior": np.round(env.prior, 6).tolist(),
            "q": np.round(env.q, 6).tolist(), "fires": np.flatnonzero(env.fires).tolist(),
            "people": [np.flatnonzero(p).tolist() for p in np.asarray(env.person_cells, bool)],
            "belief_model": {"base_rate": bm.base_rate, "lift_pos": bm.lift_pos, "lift_neg": bm.lift_neg},
            "battery": {str(lv): float(level_battery(main.D.data, lv)) for lv in LEVELS}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", default=None, help="Hugging Face Space id, e.g. user/drone-sar-mission-control")
    args = ap.parse_args()
    out = args.out
    if out.exists():
        shutil.rmtree(out)

    from webapp import main as M
    from sar.demo import SCAN_COSTS
    from sar.rl import LEVELS

    static = REPO / "webapp" / "static"
    shutil.copytree(static, out / "static", ignore=shutil.ignore_patterns("*.html", ".DS_Store"))
    for page in PAGES:
        (out / page).write_text(rewrite((static / page).read_text()))
    app_js = out / "static" / "js" / "app.js"
    app_js.write_text(rewrite(app_js.read_text()))  # photo URLs only (app.js has no <script> tags)

    meta = M.meta()
    meta.update(upload=False, static=True)
    dump(meta, out / "data" / "meta.json")
    photos = [p["id"] for p in meta["photos"]]
    combos = [("base", None), ("a3", None)] + [("alt", s) for s in SCAN_COSTS]
    t0, n = time.time(), 0
    for k, pid in enumerate(photos):
        for world, sc in combos:
            for lv in LEVELS:
                r = M.search(M.SearchReq(photo=pid, world=world, level=lv, scan_cost=sc))
                tag = f"{pid}_{world}_{lv}" + (f"_{sc:g}" if world == "alt" else "")
                dump(r, out / "data" / "search" / f"{tag}.json")
                n += 1
        dump(play_data(M, pid), out / "data" / "play" / f"{pid}.json")
        if k % 20 == 0:
            print(f"  {k + 1}/{len(photos)} photos, {n} searches, {time.time() - t0:.0f}s", flush=True)

    thumbs = out / "thumbs"
    thumbs.mkdir()
    for pid in photos:
        src = REPO / "webapp" / "thumbs" / f"{pid}.jpg"
        if src.exists():
            shutil.copy2(src, thumbs / src.name)
        else:  # no exported full-resolution thumbnail: upscale the 128x96 overview
            from PIL import Image

            Image.fromarray(M.D.image(pid)).resize((512, 384), Image.BICUBIC).save(thumbs / f"{pid}.jpg", quality=90)
    (out / "README.md").write_text(SPACE_README)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"static site {out}: {size:.0f} MB, {n} searches, {len(photos)} play files, {time.time() - t0:.0f}s")

    if args.repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.repo, repo_type="space", commit_message="Deploy Drone SAR Mission Control (static)")
        print(f"uploaded: https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()

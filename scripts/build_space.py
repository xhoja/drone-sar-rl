#!/usr/bin/env python3
"""Bundle the web app for a Hugging Face Space (Docker SDK) and optionally upload it.

The bundle holds only what the running app reads: the code (src/sar, webapp/), the five final agents of
notebook 06 (seed 0), the pool and test episodes, block scores, two result summaries, JPEG thumbnails of
the 101 test photos (instead of the 61 MB overview file) and, if present, the upload-mode weights in
webapp/models/. Uploading uses huggingface_hub (large files are handled without git-lfs).

    python scripts/build_space.py --out /tmp/sar_space                       # build only
    python scripts/build_space.py --out /tmp/sar_space --repo USER/drone-sar  # build + upload (needs `hf auth login`)
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

FILES = [
    "data/processed/episodes_ov2.npz", "data/processed/test_episodes_ov2.npz", "data/processed/test_blocks.npz",
    "results/block_detector/blk_r18/oof.npz", "results/altitude/summary.json", "results/detector/r18_centre/metrics.json",
    "webapp/metrics.json",
]
AGENTS = ["final_ppo_all", "a3_ppo_ft_all", "c_ppo_s0.5_all", "c_ppo_s1_all", "c_ppo_s2_all"]
SPACE_README = """---
title: Drone SAR Mission Control
emoji: 🚁
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Can a drone learn where to look? CNN perception + RL search
---

# Drone SAR Mission Control

A drone with a limited battery searches aerial photos (HERIDAL) for missing people: a ConvNeXt-Tiny
overview model ranks the 48 cells of the photo, a ResNet-18 detector checks each visited cell, and a
PPO agent decides where to fly next. Three modes: replay recorded missions on the 101 locked test
photos in 3D, analyse your own aerial photo, or search a photo yourself.

Code, notebooks and full results: the project repository. Dataset: HERIDAL (Božić-Štulić et al., IJCV 2019, CC BY 3.0).
"""


def copy(rel: str, out: Path):
    src, dst = REPO / rel, out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", default=None, help="Hugging Face Space id, e.g. user/drone-sar-mission-control")
    args = ap.parse_args()
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(REPO / "src" / "sar", out / "src" / "sar", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "webapp", out / "webapp", ignore=shutil.ignore_patterns("__pycache__", "thumbs"))
    for rel in FILES:
        copy(rel, out)
    for tag in AGENTS:
        for f in ("config.json", "model.zip"):
            copy(f"results/test/rl/{tag}/fold5_seed0/{f}", out)
    shutil.copy2(REPO / "webapp" / "Dockerfile", out / "Dockerfile")
    (out / "README.md").write_text(SPACE_README)

    # thumbnails of the test photos: full-resolution ones if exported (webapp/thumbs), else from the 128x96 overviews
    thumbs = out / "webapp" / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in (REPO / "webapp" / "thumbs").glob("*.jpg")} if (REPO / "webapp" / "thumbs").exists() else set()
    for s in have:
        shutil.copy2(REPO / "webapp" / "thumbs" / f"{s}.jpg", thumbs / f"{s}.jpg")
    from PIL import Image

    from sar.env import EpisodeData

    test_ids = [str(i) for i in EpisodeData.load(REPO / "data/processed/test_episodes_ov2.npz").ids]
    ov = np.load(REPO / "data/processed/overviews_128x96.npz")
    pos = {str(i): k for k, i in enumerate(ov["ids"])}
    for i in test_ids:
        if i not in have:
            Image.fromarray(ov["images"][pos[i]]).resize((512, 384), Image.BICUBIC).save(thumbs / f"{i}.jpg", quality=90)
    n_w = len(list((out / "webapp" / "models").rglob("*.pt"))) if (out / "webapp" / "models").exists() else 0
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"bundle {out}: {size:.0f} MB, {len(test_ids)} thumbnails ({len(have)} full-resolution), {n_w} upload-mode weight files")

    if args.repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.repo, repo_type="space", commit_message="Deploy Drone SAR Mission Control")
        print(f"uploaded: https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()

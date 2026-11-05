"""Recover results of earlier notebooks after a Colab session was lost.

Colab's local disk disappears with the session; only Google Drive persists. Notebooks therefore keep
copies of everything later notebooks need on Drive, and call these helpers before they start:

- restore_detector(): the cell detector's results (notebook 03), from the Drive copies that
  train_detector.py writes (checkpoints/detector/<tag>/final/ and checkpoints/detector/choice.json),
  else from the newest results_03_*.zip export.
- restore_dir() / save_dir(): cache a results folder of the current notebook on Drive and bring it
  back in the next session, so finished steps are skipped.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path


def _complete(res: Path) -> bool:
    """choice.json exists and the chosen tag's oof.npz is present."""
    choice = res / "choice.json"
    if not choice.exists():
        return False
    return (res / json.loads(choice.read_text())["tag"] / "oof.npz").exists()


def restore_detector(repo: Path, drive_dir: Path | None, log=print) -> str | None:
    """Make results/detector/<tag>/ and results/detector/choice.json available; return the chosen tag.

    Restores from Drive whenever the chosen tag's oof.npz is missing locally, even if choice.json is
    already there (it is committed to git, the .npz files are not always).
    """
    res = Path(repo) / "results" / "detector"
    choice = res / "choice.json"
    if not _complete(res) and drive_dir is not None:
        ck = Path(drive_dir) / "checkpoints" / "detector"
        if (ck / "choice.json").exists():
            res.mkdir(parents=True, exist_ok=True)
            if not choice.exists():
                shutil.copy(ck / "choice.json", choice)
            for final in ck.glob("*/final"):
                dst = res / final.parent.name
                dst.mkdir(parents=True, exist_ok=True)
                for f in final.iterdir():
                    if not (dst / f.name).exists():
                        shutil.copy(f, dst / f.name)
            log(f"restored detector results from {ck}")
    if not _complete(res) and drive_dir is not None:
        zips = sorted((Path(drive_dir) / "results_sync").glob("results_03_*.zip"))
        if zips:
            with zipfile.ZipFile(zips[-1]) as zf:
                members = [m for m in zf.namelist() if m.startswith("results/detector/")
                           and not (Path(repo) / m).exists()]
                zf.extractall(repo, members=members)
            log(f"restored detector results from {zips[-1].name}")
    if not choice.exists():
        return None
    tag = json.loads(choice.read_text())["tag"]
    if not (res / tag / "oof.npz").exists():
        log(f"WARNING: choice.json names {tag} but results/detector/{tag}/oof.npz is missing")
        return None
    return tag


def restore_dir(local: Path, cache: Path | None, log=print) -> bool:
    """Copy a cached folder from Drive back to the local path (files missing locally only). True if anything came back."""
    if cache is None or not Path(cache).is_dir():
        return False
    n = 0
    for f in Path(cache).rglob("*"):
        if f.is_file():
            dst = Path(local) / f.relative_to(cache)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dst)
                n += 1
    if n:
        log(f"restored {n} files from {cache}")
    return n > 0


def save_dir(local: Path, cache: Path | None, log=print) -> None:
    """Mirror a local results folder (or single file) to Drive."""
    if cache is None:
        return
    local, cache = Path(local), Path(cache)
    if local.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, cache)
    elif local.is_dir():
        shutil.copytree(local, cache, dirs_exist_ok=True)
    log(f"saved {local.name} to Drive: {cache}")

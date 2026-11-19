#!/usr/bin/env python3
"""Drone search demo (notebook 09): watch the strategies search a photo, or search it yourself.

    python demo/app.py            # local, http://127.0.0.1:7860
    python demo/app.py --share    # public link for 72 h (Colab)

Watch: pick a photo, a world and a battery; the lawnmower, the best hand-written rule and the learned
agent search it side by side (animated). Play: you pick the cells on the blurry overview the drone
plans from; the people stay hidden until you find them; at the end you see how the rule and the agent
did on the same photo. Every photo is searched only by models that never saw it (see sar.demo).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import gradio as gr  # noqa: E402

from sar.demo import SCAN_COSTS, WORLD_NAMES, Demo  # noqa: E402
from sar.rl import LEVELS  # noqa: E402
from sar.viz import COL, advance, board_cell, make_gif, record, render_board, render_panel, start  # noqa: E402

FOOTER = "yellow glow = belief · dashed = person (unknown to the drone) · green = found · red = false alarm"
PLAY_WORLDS = {"static world": "base", "people move (A3)": "a3"}
OUT = Path(tempfile.mkdtemp(prefix="sar_demo_"))

D: Demo | None = None
PHOTOS_ROOT: Path | None = None


def demo() -> Demo:
    global D
    if D is None:
        D = Demo(REPO)
    return D


def photo_choices(split: str) -> list[tuple[str, str]]:
    d = demo()
    return [(f"{i}  ·  {d.n_people(i)} people" + ("  ·  clean" if i in d.clean else ""), i) for i in d.photos(split)]


def splits() -> list[str]:
    return ["test", "pool"] if demo().has_test else ["pool"]


def rule_name(pol) -> str:
    return pol.name.split("_0")[0] if pol.name.startswith("scan_greedy") else pol.name


def run_all(image_id: str, world: str, level: int, scan_cost: float | None):
    """All panels (rules + learned agent) on one photo: list of (title, color, frames), setup."""
    d = demo()
    su = d.setup(image_id, world, level, scan_cost)
    panels = []
    for pol in su.rules:
        frames, _ = record(su.env, pol, su.index)
        name = rule_name(pol)
        panels.append((name.replace("_", "-"), COL.get(name, "#2a78d6"), frames))
    frames, _ = record(su.env, su.agent, su.index)
    panels.append((su.agent_label, COL["ppo"], frames))
    return panels, su


# ---- Watch ---------------------------------------------------------------------------------------
def watch(image_id, world_label, level, scan_cost, show_belief):
    if not image_id:
        raise gr.Error("Pick a photo first.")
    world = {v: k for k, v in WORLD_NAMES.items()}[world_label]
    level, sc = int(level), (float(scan_cost) if world == "alt" else None)
    panels, su = run_all(image_id, world, level, sc)
    d = demo()
    where = "test photo, lockbox agent" if su.fold == 5 else f"pool photo, agent of held-out fold {su.fold}"
    out = OUT / f"watch_{image_id}_{world}_{level}_{sc}.gif"
    make_gif(panels, d.image(image_id, PHOTOS_ROOT), su.env.g, su.battery0, out, show_belief=show_belief,
             suptitle=f"{image_id}  ·  {world_label}  ·  battery {level}  ({where})",
             footer=FOOTER + (" · cyan = block scan" if world == "alt" else ""))
    n = d.n_people(image_id)
    rows = "\n".join(f"| {t} | {int(f[-1].found.sum())} / {n} | {len(f) - 1} |" for t, _, f in panels)
    return str(out), f"| strategy | people found | decisions |\n|---|---|---|\n{rows}"


# ---- Play ----------------------------------------------------------------------------------------
def _status(st) -> str:
    fr, n = st["frame"], st["n"]
    msg = f"**found {int(fr.found.sum())} / {n}** · battery {fr.battery:.1f} / {st['battery0']:.1f} · step {fr.step}"
    return msg + (f"  \n{st['note']}" if st.get("note") else "")


def play_start(image_id, world_label, level, show_belief):
    if not image_id:
        raise gr.Error("Pick a photo first.")
    world, level = PLAY_WORLDS[world_label], int(level)
    su = demo().setup(image_id, world, level)
    fr, hit = start(su.env, su.index)
    st = {"su": su, "frame": fr, "hit": hit, "done": False, "image_id": image_id, "world": world, "level": level,
          "n": demo().n_people(image_id), "battery0": su.battery0, "belief": show_belief,
          "note": "Click a cell to fly there and look. Flying costs battery; you must be able to get home."}
    img = render_board(demo().image(image_id, PHOTOS_ROOT), fr, su.env.g, su.battery0, show_belief=show_belief)
    st["shape"] = img.shape
    return st, img, _status(st), None, ""


def play_click(st, evt: gr.SelectData):
    if not st or st["done"]:
        raise gr.Error("Press 'New search' first.")
    su, env = st["su"], st["su"].env
    img0 = demo().image(st["image_id"], PHOTOS_ROOT)
    a = board_cell(evt.index[0], evt.index[1], st["shape"], env.g)
    if env.visited[a]:
        st["note"] = "Already visited: pick another cell."
    elif not env.action_masks()[a]:
        st["note"] = "Out of reach: not enough battery to fly there and back home."
    else:
        before = int(st["frame"].found.sum())
        st["frame"], st["done"] = advance(env, a, st["hit"])
        gain = int(st["frame"].found.sum()) - before
        fired = env.outcome[a] > 0
        st["note"] = (f"Found {gain} person{'s' if gain > 1 else ''}!" if gain else
                      "The detector fired, but nobody is there (false alarm)." if fired else "Nothing seen here.")
    board = render_board(img0, st["frame"], env.g, su.battery0, show_belief=st["belief"], show_people=st["done"])
    if st["done"]:
        return (st, board, _status(st) + "  \n**Battery spent: the search is over.**", *finish(st))
    return st, board, _status(st), None, ""


def play_land(st):
    if not st or st["done"]:
        raise gr.Error("Press 'New search' first.")
    st["done"], st["note"] = True, "You landed early."
    su = st["su"]
    board = render_board(demo().image(st["image_id"], PHOTOS_ROOT), st["frame"], su.env.g, su.battery0,
                         show_belief=st["belief"], show_people=True)
    return (st, board, _status(st), *finish(st))


def finish(st):
    """Final frames of the player, the best rule and the learned agent on the same photo, side by side."""
    panels, su = run_all(st["image_id"], st["world"], st["level"], None)
    img = demo().image(st["image_id"], PHOTOS_ROOT)
    you = ("you", "#111111", [st["frame"]])
    keep = [p for p in panels if p[0] != "lawnmower"]
    tiles = [render_panel(img, f[-1], su.env.g, t, c, su.battery0) for t, c, f in [you, *keep]]
    h = min(t.shape[0] for t in tiles)
    n = st["n"]
    scores = " · ".join(f"{t}: {int(f[-1].found.sum())}/{n}" for t, _, f in [you, *panels])
    return np.hstack([t[:h] for t in tiles]), f"**Same photo, same battery:** {scores}"


# ---- UI ------------------------------------------------------------------------------------------
def build() -> gr.Blocks:
    sp = splits()
    first = photo_choices(sp[0])
    with gr.Blocks(title="Drone search demo") as app:
        gr.Markdown("# Where would you fly?\nAerial search for missing people on HERIDAL photos: "
                    "a blurry overview, a cell detector, a battery, and a choice of where to look next.")
        with gr.Tab("Watch"):
            with gr.Row():
                w_split = gr.Radio(sp, value=sp[0], label="photos")
                w_photo = gr.Dropdown(first, value=first[0][1] if first else None, label="photo")
            with gr.Row():
                w_world = gr.Radio(list(WORLD_NAMES.values()), value=WORLD_NAMES["base"], label="world")
                w_level = gr.Radio([str(L) for L in LEVELS], value="24", label="battery (cells a lawnmower covers)")
                w_scan = gr.Radio([f"{s:g}" for s in SCAN_COSTS], value="0.5", label="scan hover cost (altitude world)")
                w_belief = gr.Checkbox(True, label="show belief")
            w_go = gr.Button("Search", variant="primary")
            w_gif = gr.Image(label="search", type="filepath", format="gif")
            w_tab = gr.Markdown()
            w_split.change(lambda s: gr.Dropdown(choices=photo_choices(s), value=photo_choices(s)[0][1]), w_split, w_photo)
            w_go.click(watch, [w_photo, w_world, w_level, w_scan, w_belief], [w_gif, w_tab])
        with gr.Tab("Play"):
            st = gr.State(None)
            with gr.Row():
                p_split = gr.Radio(sp, value=sp[0], label="photos")
                p_photo = gr.Dropdown(first, value=first[0][1] if first else None, label="photo")
            with gr.Row():
                p_world = gr.Radio(list(PLAY_WORLDS), value="static world", label="world")
                p_level = gr.Radio([str(L) for L in LEVELS], value="24", label="battery")
                p_belief = gr.Checkbox(True, label="show belief (the agent sees it too)")
            with gr.Row():
                p_go = gr.Button("New search", variant="primary")
                p_land = gr.Button("Land now")
            p_status = gr.Markdown()
            p_board = gr.Image(label="click a cell", type="numpy", interactive=False)
            p_cmp_txt = gr.Markdown()
            p_cmp = gr.Image(label="you vs. the rule vs. the agent", type="numpy", interactive=False)
            p_split.change(lambda s: gr.Dropdown(choices=photo_choices(s), value=photo_choices(s)[0][1]), p_split, p_photo)
            p_go.click(play_start, [p_photo, p_world, p_level, p_belief], [st, p_board, p_status, p_cmp, p_cmp_txt])
            p_board.select(play_click, [st], [st, p_board, p_status, p_cmp, p_cmp_txt])
            p_land.click(play_land, [st], [st, p_board, p_status, p_cmp, p_cmp_txt])
    return app


def main() -> None:
    global PHOTOS_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public gradio.live link (72 h)")
    ap.add_argument("--photos-root", type=Path, default=None, help="HERIDAL raw root: full photos instead of overviews")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    PHOTOS_ROOT = args.photos_root
    build().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

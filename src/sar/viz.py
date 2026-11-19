"""Animated searches for the talk and the demo (notebook 09): record an episode step by step, draw it, write a GIF.

A frame shows the photo the drone plans from (the overview), the grid, the belief map as a yellow
glow on cells not yet visited, the route so far, and every visited cell: green = person found,
red = false alarm, white = silent. People are drawn as dashed outlines so the audience can see the
answer the drone does not have; in the moving-people world (A3) the outlines move. A block scan
(altitude action) is a cyan 2x2 frame labelled with the block detector's probability.
Several strategies on the same photo are drawn side by side and advance one decision per frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HOME = (-0.5, -0.5)
COL = {"lawnmower": "#eb6834", "greedy_distance": "#2a78d6", "greedy_posterior": "#1baf7a", "rollout": "#7b5ea7",
       "ppo": "#d6336c", "scan_greedy": "#0fa3b1", "oracle": "#52514e"}


@dataclass
class Frame:
    step: int
    pos: tuple
    path: list
    visited: np.ndarray
    outcome: np.ndarray
    belief: np.ndarray
    people: np.ndarray  # (P, n) person cells now (they move in A3)
    found: np.ndarray  # (P,)
    has_person: np.ndarray
    battery: float
    scanned: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    scan_q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hit: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # fired on a person at visit time


def _snap(env, hit: np.ndarray) -> Frame:
    nb = getattr(env, "nb", 0)
    return Frame(env.steps, tuple(env.pos), list(env.path), env.visited.copy(), env.outcome.copy(), env.belief.copy(),
                 np.array(env.person_cells, bool).copy(), env.found.copy(), env.has_person.copy(), float(env.battery),
                 env.scanned.copy() if nb else np.zeros(0, bool), env.bq.copy() if nb else np.zeros(0), hit.copy())


def start(env, index: int, flip: int = 0) -> tuple[Frame, np.ndarray]:
    """Reset exactly as sar.baselines.run_episode does (same A3 movement seed); returns (first frame, hit map)."""
    seed = 7919 * int(index) + int(flip) + 1 if getattr(env, "move_rate", 0) else None
    env.reset(seed=seed, options={"index": index, "flip": flip})
    hit = np.zeros(env.g.n, bool)
    return _snap(env, hit), hit


def advance(env, a: int, hit: np.ndarray) -> tuple[Frame, bool]:
    """One decision; updates hit in place. The detector looks before people move (A3 moves them at the end
    of the step), so a firing cell's colour is fixed from where people stood when the drone arrived."""
    before = env.has_person.copy()
    _, _, done, _, _ = env.step(int(a))
    if a < env.g.n:
        hit[a] = bool(before[a]) and env.outcome[a] > 0
    return _snap(env, hit), bool(done or not env.action_masks().any())


def record(env, policy, index: int, flip: int = 0) -> tuple[list[Frame], dict]:
    """Play one episode exactly as sar.baselines.run_episode does (same random start), keeping every state."""
    fr, hit = start(env, index, flip)
    frames = [fr]
    done = not env.action_masks().any()
    while not done:
        fr, done = advance(env, int(policy(env)), hit)
        frames.append(fr)
    return frames, env.summary()


def draw(ax, img, fr: Frame, g, title: str, color: str, battery0: float, show_belief: bool = True,
         show_people: bool = True):
    """One panel: photo, belief glow, people, visited cells, scans, route, drone, status line."""
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    R, C = g.shape
    ax.clear()
    ax.imshow(img, extent=(-0.5, C - 0.5, R - 0.5, -0.5), interpolation="bilinear")
    ax.set_xlim(-0.75, C - 0.5); ax.set_ylim(R - 0.5, -0.75)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for r in range(R + 1):
        ax.axhline(r - 0.5, color="white", lw=0.4, alpha=0.35)
    for c in range(C + 1):
        ax.axvline(c - 0.5, color="white", lw=0.4, alpha=0.35)
    if show_belief:  # where the drone thinks people are (unvisited cells only)
        glow = np.zeros((R, C, 4))
        glow[..., :3] = (1.0, 0.86, 0.2)
        glow[..., 3] = np.where(fr.visited, 0, 0.6 * np.clip(fr.belief / 0.5, 0, 1)).reshape(R, C)
        ax.imshow(glow, extent=(-0.5, C - 0.5, R - 0.5, -0.5), interpolation="nearest")
    stroke = [pe.withStroke(linewidth=3, foreground="black")]
    for p in range(len(fr.found)):  # the answer: dashed outline per person, solid green once found
        if not (show_people or fr.found[p]):  # play mode hides the answer until the person is found
            continue
        for a in np.flatnonzero(fr.people[p]):
            r, c = divmod(int(a), C)
            ax.add_patch(plt.Rectangle((c - 0.42, r - 0.42), 0.84, 0.84, fill=False, lw=1.6,
                                       ec="#3ddc84" if fr.found[p] else "white", ls="-" if fr.found[p] else (0, (3, 2)),
                                       path_effects=stroke))
    for j in np.flatnonzero(fr.scanned):  # block scans
        br, bc = divmod(int(j), C // 2)
        ax.add_patch(plt.Rectangle((2 * bc - 0.5, 2 * br - 0.5), 2, 2, fill=False, ec="#22d3ee", lw=2.2, path_effects=stroke))
        ax.text(2 * bc + 0.5, 2 * br + 0.5, f"{fr.scan_q[j]:.2f}", color="#22d3ee", ha="center", va="center", fontsize=8,
                fontweight="bold", path_effects=stroke)
    for a in np.flatnonzero(fr.visited):
        r, c = divmod(int(a), C)
        fired = fr.outcome[a] > 0
        true_hit = fr.hit[a] if len(fr.hit) else fr.has_person[a]
        fc = ("#3ddc84" if true_hit else "#ff4d4d") if fired else "white"
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fc=fc, ec="none", alpha=0.35 if fired else 0.22))
    centres = g.centres
    pts = [HOME]
    for a in fr.path:
        pts.append(tuple(centres[a]) if a < g.n else tuple(g.block_centres[a - g.n]))
    pts = np.array(pts)
    ax.plot(pts[:, 1], pts[:, 0], color=color, lw=2, path_effects=[pe.withStroke(linewidth=4, foreground="white")])
    ax.scatter([HOME[1]], [HOME[0]], marker="s", s=40, color="white", ec="black", zorder=5)
    ax.scatter([fr.pos[1]], [fr.pos[0]], marker="^", s=110, color=color, ec="white", lw=1.2, zorder=6)
    n = len(fr.found)
    ax.set_title(f"{title}\nfound {int(fr.found.sum())}/{n}  ·  battery {fr.battery:.0f}/{battery0:.0f}  ·  step {fr.step}",
                 fontsize=10, color=color, loc="left", fontweight="bold")


def make_gif(panels, img, g, battery0, out, suptitle: str = "", fps: float = 3.0, hold_s: float = 2.5,
             panel_w: float = 4.2, dpi: int = 90, show_belief: bool = True, footer: str = "", png_out=None) -> int:
    """panels: list of (title, color, frames). Writes an animated GIF; returns the number of frames."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    T = max(len(f) for _, _, f in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(panel_w * len(panels), panel_w * 0.88 + 0.5), dpi=dpi, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, x=0.01, ha="left")
    if footer:
        fig.text(0.01, 0.01, footer, fontsize=8, color="#52514e")
    images = []
    for t in range(T):
        for ax, (title, color, frames) in zip(axes[0], panels):
            draw(ax, img, frames[min(t, len(frames) - 1)], g, title, color, battery0, show_belief)
        fig.tight_layout(rect=(0, 0.04 if footer else 0, 1, 0.93 if suptitle else 1))
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    dur = [int(1000 / fps)] * len(images)
    dur[-1] = int(hold_s * 1000)
    if png_out is not None:
        images[-1].save(png_out)
    pal = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for im in images]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=dur, loop=0, optimize=True, disposal=2)
    return len(images)


def _fig_to_array(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def render_panel(img, fr: Frame, g, title: str, color: str, battery0: float, show_belief: bool = True,
                 panel_w: float = 4.6, dpi: int = 100) -> np.ndarray:
    """One frame as an RGB array (the demo app's replay panels)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(panel_w, panel_w * 0.88), dpi=dpi)
    fig.patch.set_facecolor("#fcfcfb")
    draw(ax, img, fr, g, title, color, battery0, show_belief)
    fig.tight_layout()
    out = _fig_to_array(fig)
    plt.close(fig)
    return out


def render_board(img, fr: Frame, g, battery0: float, color: str = "#2a78d6", show_belief: bool = True,
                 show_people: bool = False, width_px: int = 640) -> np.ndarray:
    """The play board: the axes fill the whole image and show exactly the grid, so a click at pixel (x, y)
    is cell (int(y / H * rows), int(x / W * cols)). No title (the app prints the status line)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R, C = g.shape
    w = width_px / 100
    fig = plt.figure(figsize=(w, w * R / C), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    draw(ax, img, fr, g, "", color, battery0, show_belief, show_people)
    ax.set_title("")
    ax.set_xlim(-0.5, C - 0.5); ax.set_ylim(R - 0.5, -0.5)
    out = _fig_to_array(fig)
    plt.close(fig)
    return out


def board_cell(x: float, y: float, shape_px: tuple, g) -> int:
    """Cell index under a click on a render_board image of shape (H, W, 3)."""
    R, C = g.shape
    H, W = shape_px[:2]
    r, c = min(int(y / H * R), R - 1), min(int(x / W * C), C - 1)
    return r * C + c


def make_strip(panels, img, g, battery0, out, steps=(0, 6, 12, None), panel_w: float = 3.3, dpi: int = 150,
               show_belief: bool = True, suptitle: str = "", footer: str = "") -> None:
    """Still version of a GIF for the report: one row per strategy, one column per decision step
    (None = the last step). panels: list of (title, color, frames) as for make_gif."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(panels), len(steps), figsize=(panel_w * len(steps), panel_w * 0.95 * len(panels) + 0.5),
                             dpi=dpi, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for row, (title, color, frames) in zip(axes, panels):
        for ax, t in zip(row, steps):
            fr = frames[-1] if t is None else frames[min(t, len(frames) - 1)]
            draw(ax, img, fr, g, title, color, battery0, show_belief)
            ax.title.set_fontsize(7)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, x=0.01, ha="left")
    if footer:
        fig.text(0.01, 0.005, footer, fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0.02 if footer else 0, 1, 0.96 if suptitle else 1))
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)

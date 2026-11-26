"""Animated cover graphic for the talk (drone route on a search grid).

Writes Presentation/cover_animation.mp4 and .gif (same look as the static
cover image, 1120x840) so the animation can be dropped into Canva.

    python scripts/cover_animation.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H, CELL = 1120, 840, 140
SS = 2                       # supersampling for smooth lines
FPS, SECONDS = 30, 7
N = FPS * SECONDS

BG = (29, 44, 79)
GRID = (47, 66, 112)
HEAT = (214, 190, 90)        # warm prior colour (alpha blended)
ROUTE = (214, 51, 108)       # agent colour from the web app palette
DRONE = (247, 246, 242)
FOUND = (27, 175, 122)       # greedy/green from the palette

# (col, row) -> prior strength
PRIOR = {(4, 1): 0.62, (5, 1): 0.38, (2, 3): 0.5, (6, 4): 0.34, (1, 4): 0.16, (3, 0): 0.14}
PERSON = (4, 1)
ROUTE_PTS = [(70, 70), (630, 210), (770, 210), (350, 490), (910, 630)]

ROUTE_T0, ROUTE_T1 = 0.9, 5.4   # seconds the drone flies
FADE_OUT = 6.5                  # seconds, start fade for a clean loop


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def seg_lengths(pts):
    return [math.dist(a, b) for a, b in zip(pts, pts[1:])]


LENS = seg_lengths(ROUTE_PTS)
TOTAL = sum(LENS)


def route_until(frac: float):
    """Polyline of the route up to fraction `frac` of its length."""
    d = frac * TOTAL
    out = [ROUTE_PTS[0]]
    for (a, b), L in zip(zip(ROUTE_PTS, ROUTE_PTS[1:]), LENS):
        if d >= L:
            out.append(b)
            d -= L
        else:
            t = d / L
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            break
    return out


def arrival_frac(pt) -> float:
    d = 0.0
    for p, L in zip(ROUTE_PTS[1:], LENS):
        d += L
        if p == pt:
            return d / TOTAL
    return 1.0


PERSON_FRAC = arrival_frac((630, 210))


def s(v):
    return int(round(v * SS))


def frame(i: int) -> Image.Image:
    t = i / FPS
    img = Image.new("RGB", (W * SS, H * SS), BG)
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)

    # prior heat cells fade in one by one
    for k, ((c, r), p) in enumerate(sorted(PRIOR.items(), key=lambda kv: -kv[1])):
        a = ease((t - 0.1 - 0.12 * k) / 0.5)
        if a > 0:
            d.rectangle([s(c * CELL), s(r * CELL), s((c + 1) * CELL), s((r + 1) * CELL)],
                        fill=HEAT + (int(255 * p * 0.85 * a),))

    # grid
    for x in range(CELL, W, CELL):
        d.line([(s(x), 0), (s(x), s(H))], fill=GRID + (255,), width=s(3))
    for y in range(CELL, H, CELL):
        d.line([(0, s(y)), (s(W), s(y))], fill=GRID + (255,), width=s(3))

    frac = ease((t - ROUTE_T0) / (ROUTE_T1 - ROUTE_T0))
    pts = route_until(frac)
    head = pts[-1]

    # camera footprint: soft highlight of the cell under the drone
    if frac > 0:
        c, r = int(head[0] // CELL), int(head[1] // CELL)
        d.rectangle([s(c * CELL), s(r * CELL), s((c + 1) * CELL), s((r + 1) * CELL)],
                    fill=DRONE + (28,))

    # route trail
    if len(pts) > 1:
        d.line([(s(x), s(y)) for x, y in pts], fill=ROUTE + (255,), width=s(10), joint="curve")
        for x, y in pts[1:-1]:
            d.ellipse([s(x - 5), s(y - 5), s(x + 5), s(y + 5)], fill=ROUTE + (255,))

    # person found: green box + expanding pulse rings
    if frac >= PERSON_FRAC:
        tf = (frac - PERSON_FRAC) * (ROUTE_T1 - ROUTE_T0) if frac < 1 else t - ROUTE_T0 - PERSON_FRAC * (ROUTE_T1 - ROUTE_T0)
        c, r = PERSON
        pop = ease(tf / 0.25)
        pad = 6 + 10 * (1 - pop)
        d.rectangle([s(c * CELL - pad + 4), s(r * CELL - pad + 4), s((c + 1) * CELL + pad - 4), s((r + 1) * CELL + pad - 4)],
                    outline=FOUND + (int(255 * pop),), width=s(5))
        for k in range(2):
            ph = (tf - 0.35 * k) % 1.4
            if tf - 0.35 * k > 0 and ph < 1.0:
                rad = 70 + 90 * ph
                cx, cy = (c + 0.5) * CELL, (r + 0.5) * CELL
                d.ellipse([s(cx - rad), s(cy - rad), s(cx + rad), s(cy + rad)],
                          outline=FOUND + (int(200 * (1 - ph)),), width=s(4))

    # start marker
    d.rectangle([s(44), s(44), s(96), s(96)], fill=DRONE + (255,))

    # drone (white square with a rotor ring) or arrow head at the end
    if 0 < frac < 1:
        x, y = head
        d.ellipse([s(x - 30), s(y - 30), s(x + 30), s(y + 30)], outline=DRONE + (110,), width=s(3))
        d.rectangle([s(x - 16), s(y - 16), s(x + 16), s(y + 16)], fill=DRONE + (255,))
    elif frac >= 1:
        (x0, y0), (x1, y1) = ROUTE_PTS[-2], ROUTE_PTS[-1]
        ang = math.atan2(y1 - y0, x1 - x0)
        sz = 34 * ease((t - ROUTE_T1) / 0.2)
        tip = (x1 + math.cos(ang) * sz * 0.6, y1 + math.sin(ang) * sz * 0.6)
        l = (x1 + math.cos(ang + 2.5) * sz, y1 + math.sin(ang + 2.5) * sz)
        rr = (x1 + math.cos(ang - 2.5) * sz, y1 + math.sin(ang - 2.5) * sz)
        d.polygon([(s(a), s(b)) for a, b in (tip, l, rr)], fill=ROUTE + (255,))

    img.paste(over, (0, 0), over)

    # rounded corners like the slide image
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, img.size[0] - 1, img.size[1] - 1], radius=s(28), fill=255)
    bg = Image.new("RGB", img.size, BG)
    out = Image.composite(img, bg, mask).resize((W, H), Image.LANCZOS)

    # fade back to the empty grid for a seamless loop
    fo = ease((t - FADE_OUT) / (SECONDS - FADE_OUT))
    if fo > 0:
        base = Image.new("RGB", (W, H), BG)
        out = Image.blend(out, base, fo * 0.85)
    return out


def main() -> None:
    import cv2

    outdir = Path(__file__).resolve().parents[1] / "Presentation"
    frames = [frame(i) for i in range(N)]

    mp4 = outdir / "cover_animation.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    if not vw.isOpened():
        vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames:
        vw.write(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR))
    vw.release()

    gif = outdir / "cover_animation.gif"
    small = [f.resize((W // 2, H // 2), Image.LANCZOS) for f in frames[::2]]
    small[0].save(gif, save_all=True, append_images=small[1:], duration=int(2000 / FPS), loop=0, optimize=True)
    frames[int(ROUTE_T1 * FPS) + 10].save(outdir / "cover_animation_still.png")
    print(mp4, gif, sep="\n")


if __name__ == "__main__":
    main()

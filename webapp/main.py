"""Drone SAR Mission Control: FastAPI backend.

Serves the static pages (index / app / about) and a JSON API that runs the project's real search
environment and agents (sar.env, sar.demo), so every route shown in the browser is the route the
notebooks evaluated. Run from the repository root:

    uvicorn webapp.main:app --reload --port 8001        # http://localhost:8001

Endpoints
    GET  /api/meta                 worlds, batteries, test photos, headline metrics
    GET  /api/photo/{id}/image     the photo (full-resolution thumbnail if available, else the 128x96 overview)
    GET  /api/photo/{id}/maps      prior, detector and people per cell + how the models did on the photo
    GET  /api/samples              sample photos (2000x1500 test photos) for the upload demo
    POST /api/search               {photo, world, level, scan_cost} -> frames of lawnmower / rule / agent + cell maps
    POST /api/play/start           {photo, world, level} -> play session + first frame
    POST /api/play/step            {sid, cell} -> next frame; at the end the rule's and agent's results
    POST /api/analyze              upload an aerial photo -> overview prior, detector, planned searches
"""

from __future__ import annotations

import io
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from sar.demo import LOCKBOX, SCAN_COSTS, WORLD_NAMES, Demo  # noqa: E402
from sar.rl import LEVELS  # noqa: E402
from sar.viz import COL, Frame, advance, record, start  # noqa: E402

STATIC = HERE / "static"
THUMBS = HERE / "thumbs"  # optional full-resolution thumbnails <id>.jpg (exported on Colab)
SAMPLES = HERE / "samples"  # optional 2000x1500 test photos for the live upload demo (Colab notebook webapp_photos)
D = Demo(REPO)
app = FastAPI(title="Drone SAR Mission Control")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
SAMPLES.mkdir(exist_ok=True)
app.mount("/samples", StaticFiles(directory=str(SAMPLES)), name="samples")

SESSIONS: dict[str, dict] = {}  # play sessions and uploaded photos, kept in memory
SESSION_TTL = 3600


@app.on_event("startup")
def _warm_up_models():
    """Load the CNN weights and the agent in the background while the first page renders."""
    import threading

    def run():
        try:
            from webapp import inference
        except ImportError:
            import inference  # type: ignore
        try:
            print(f"models warm in {inference.warm_up(D):.1f}s", flush=True)
        except Exception as e:  # never block the app on a missing or broken checkpoint
            print(f"model warm-up skipped: {e}", flush=True)

    threading.Thread(target=run, daemon=True, name="warm-up").start()


# ---- helpers ---------------------------------------------------------------------------------------
def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))


def frame_json(fr: Frame, show_people: bool = True) -> dict:
    """One decision step as JSON (cells are row-major indices on the rows x cols grid)."""
    people = [np.flatnonzero(p).tolist() for p in fr.people] if show_people else []
    return {"step": int(fr.step), "pos": [float(fr.pos[0]), float(fr.pos[1])], "path": [int(a) for a in fr.path],
            "visited": np.flatnonzero(fr.visited).tolist(),
            "fired": np.flatnonzero(fr.visited & (fr.outcome > 0)).tolist(),
            "hit": np.flatnonzero(fr.hit).tolist() if len(fr.hit) else [],
            "belief": np.round(fr.belief.astype(float), 4).tolist(),
            "people": people, "found": fr.found.astype(bool).tolist() if show_people else [],
            "n_found": int(fr.found.sum()), "battery": round(float(fr.battery), 2),
            "scanned": np.flatnonzero(fr.scanned).tolist() if len(fr.scanned) else [],
            "scan_q": np.round(fr.scan_q.astype(float), 3).tolist() if len(fr.scan_q) else []}


def rule_name(pol) -> str:
    return pol.name.split("_0")[0] if pol.name.startswith("scan_greedy") else pol.name


def panels_json(su) -> list[dict]:
    out = []
    for pol in su.rules:
        frames, _ = record(su.env, pol, su.index)
        name = rule_name(pol)
        out.append({"name": name.replace("_", "-"), "color": COL.get(name, "#2a78d6"), "frames": [frame_json(f) for f in frames]})
    frames, _ = record(su.env, su.agent, su.index)
    out.append({"name": su.agent_label, "color": COL["ppo"], "frames": [frame_json(f) for f in frames]})
    return out


def grid_json(env) -> dict:
    g = env.g
    R, C = g.shape
    return {"rows": R, "cols": C, "home": [-0.5, -0.5], "centres": np.asarray(g.centres).tolist(),
            "block_centres": np.asarray(g.block_centres).tolist() if getattr(g, "nb", 0) else [],
            "block_shape": [R // 2, C // 2]}


def _photo(pid: str) -> int:
    if pid not in D.pos:
        raise HTTPException(404, f"unknown photo {pid}")
    return D.pos[pid]


def _gc():
    now = time.time()
    for k in [k for k, v in SESSIONS.items() if now - v["t"] > SESSION_TTL]:
        SESSIONS.pop(k, None)


# ---- pages -----------------------------------------------------------------------------------------
@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/app")
def app_page():
    return FileResponse(STATIC / "app.html")


@app.get("/about")
def about_page():
    return FileResponse(STATIC / "about.html")


# ---- data ------------------------------------------------------------------------------------------
@app.get("/api/meta")
def meta():
    photos = []
    for pid in D.photos("test"):
        photos.append({"id": pid, "people": D.n_people(pid), "clean": pid in D.clean, "site": pid.split("_")[1]})
    metrics_file, curves_file = HERE / "metrics.json", HERE / "curves.json"
    return {"worlds": WORLD_NAMES, "levels": list(LEVELS), "scan_costs": list(SCAN_COSTS), "photos": photos,
            "pool_folds": D.pool_folds, "has_test": D.has_test,
            "metrics": json.loads(metrics_file.read_text()) if metrics_file.exists() else {},
            "curves": json.loads(curves_file.read_text()) if curves_file.exists() else {},
            "upload": _inference_ready(), "device": _inference_device(),
            "sard_detector": _sard_ready()}


@app.get("/api/samples")
def samples():
    """Sample photos for the upload demo: locked test photos at 2000x1500 (never trained or tuned on)."""
    from PIL import Image

    out = []
    for f in sorted(SAMPLES.glob("test_*.jpg")):
        if f.stem not in D.pos:
            continue
        with Image.open(f) as im:
            w, h = im.size
        out.append({"id": f.stem, "people": D.n_people(f.stem), "width": w, "height": h,
                    "url": f"/samples/{f.name}", "thumb": f"/api/photo/{f.stem}/image"})
    return out


@app.get("/api/samples/{sid}/analysis")
def sample_analysis(sid: str, level: int = 24, full: bool = False):
    """Precomputed analysis of a sample photo (written by scripts/build_static.py with the same pipeline as
    /api/analyze). Prefers the requested ensemble but serves the full one for a quick request: same photo,
    better numbers, no wait. 404 when nothing is cached, and the page then runs the live analysis."""
    f = SAMPLES / f"{sid}.jpg"
    if not sid.startswith("test_") or not f.exists() or level not in LEVELS:
        raise HTTPException(404, "no such sample")
    size = f.stat().st_size
    for mode in (["full"] if full else ["quick", "full"]):
        c = SAMPLES / "cache" / f"{sid}_{level}_{mode}_{size}.json"
        if c.exists():
            return {**json.loads(c.read_text()), "photo": sid, "url": f"/samples/{f.name}", "precomputed": True}
    raise HTTPException(404, "not precomputed")


@app.get("/api/photo/{pid}/image")
def photo_image(pid: str):
    if pid.startswith("upload_"):
        s = SESSIONS.get(pid)
        if not s:
            raise HTTPException(404, "upload expired")
        return Response(s["jpeg"], media_type="image/jpeg")
    _photo(pid)
    thumb = THUMBS / f"{pid}.jpg"
    if thumb.exists():
        return FileResponse(thumb, media_type="image/jpeg")
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(D.image(pid)).resize((512, 384), Image.BICUBIC).save(buf, "JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg")


def _auc(score: np.ndarray, pos: np.ndarray) -> float | None:
    """Rank AUC (ties count half): how well `score` puts positive cells above negative ones."""
    p, n = score[pos], score[~pos]
    if not len(p) or not len(n):
        return None
    gt = (p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()
    return round(float(gt), 3)


def cell_maps(pid: str) -> dict:
    """Per-cell model outputs for one test photo, plus how the two deep models did on it.

    prior     calibrated overview probability per cell (what the drone knows before take-off)
    detector  calibrated cell-detector probability per cell (what a low look would report)
    fires     cells where the detector fires (logit >= the frozen threshold of notebook 07)
    stats     overview within-photo ROC-AUC, people cells in the 8 highest-prior cells, and the
              detector's confusion counts if every cell were looked at once (48 cells)
    """
    i = _photo(pid)
    d = D.data
    prior = _sig(d.prior_logit[i]).ravel()
    det = _sig(d.det_cal_logit[i]).ravel()
    fires = (d.det_logit[i] >= d.det_thr[i]).ravel()
    pos = (d.cell_people[i] > 0).ravel()
    top8 = np.argsort(-prior)[:8]
    stats = {"overview_auc": _auc(prior, pos), "people_cells": int(pos.sum()),
             "people_cells_in_top8": int(pos[top8].sum()),
             "det_tp": int((fires & pos).sum()), "det_fp": int((fires & ~pos).sum()),
             "det_fn": int((~fires & pos).sum()), "det_tn": int((~fires & ~pos).sum()),
             "detector_auc": _auc(det, pos)}
    return {"prior": np.round(prior, 4).tolist(), "detector": np.round(det, 4).tolist(),
            "fires": np.flatnonzero(fires).tolist(), "people_cells": np.flatnonzero(pos).tolist(),
            "n_people": int(d.n_people[i]), "clean": pid in D.clean, "stats": stats}


@app.get("/api/photo/{pid}/maps")
def photo_maps(pid: str):
    return cell_maps(pid)


class SearchReq(BaseModel):
    photo: str
    world: str = "base"
    level: int = 24
    scan_cost: float | None = 0.5


@app.post("/api/search")
def search(req: SearchReq):
    _photo(req.photo)
    if req.world not in WORLD_NAMES or req.level not in LEVELS:
        raise HTTPException(400, "bad world or level")
    sc = req.scan_cost if req.world == "alt" else None
    su = D.setup(req.photo, req.world, req.level, sc)
    return {"photo": req.photo, "world": req.world, "level": req.level, "scan_cost": sc, "battery0": su.battery0,
            "grid": grid_json(su.env), "n_people": D.n_people(req.photo), "fold": su.fold,
            "panels": panels_json(su), "cells": cell_maps(req.photo)}


# ---- play ------------------------------------------------------------------------------------------
class PlayStart(BaseModel):
    photo: str
    world: str = "base"
    level: int = 24


class PlayStep(BaseModel):
    sid: str
    cell: int


@app.post("/api/play/start")
def play_start(req: PlayStart):
    _photo(req.photo)
    if req.world not in ("base", "a3") or req.level not in LEVELS:
        raise HTTPException(400, "play supports the static and moving-people worlds")
    _gc()
    su = D.setup(req.photo, req.world, req.level)
    fr, hit = start(su.env, su.index)
    sid = uuid.uuid4().hex
    SESSIONS[sid] = {"t": time.time(), "su": su, "hit": hit, "frame": fr, "done": False, "req": req.model_dump()}
    return {"sid": sid, "battery0": su.battery0, "grid": grid_json(su.env), "n_people": D.n_people(req.photo),
            "frame": frame_json(fr, show_people=False), "mask": np.flatnonzero(su.env.action_masks()).tolist()}


@app.post("/api/play/step")
def play_step(req: PlayStep):
    s = SESSIONS.get(req.sid)
    if not s or s["done"]:
        raise HTTPException(404, "no running play session")
    s["t"] = time.time()
    env = s["su"].env
    if not 0 <= req.cell < env.g.n:
        raise HTTPException(400, "bad cell")
    if env.visited[req.cell]:
        return {"ok": False, "note": "Already visited: pick another cell."}
    if not env.action_masks()[req.cell]:
        return {"ok": False, "note": "Out of reach: not enough battery to fly there and back home."}
    before = int(s["frame"].found.sum())
    s["frame"], s["done"] = advance(env, req.cell, s["hit"])
    gain = int(s["frame"].found.sum()) - before
    fired = bool(env.outcome[req.cell] > 0)
    note = (f"Found {gain} person{'s' if gain > 1 else ''}!" if gain else
            "The detector fired, but nobody is there (false alarm)." if fired else "Nothing seen here.")
    out = {"ok": True, "note": note, "gain": gain, "fired": fired, "done": s["done"],
           "frame": frame_json(s["frame"], show_people=s["done"]),
           "mask": np.flatnonzero(env.action_masks()).tolist()}
    if s["done"]:
        r = s["req"]
        out["compare"] = panels_json(D.setup(r["photo"], r["world"], r["level"]))
    return out


@app.post("/api/play/land/{sid}")
def play_land(sid: str):
    s = SESSIONS.get(sid)
    if not s or s["done"]:
        raise HTTPException(404, "no running play session")
    s["done"] = True
    r = s["req"]
    return {"frame": frame_json(s["frame"], show_people=True), "compare": panels_json(D.setup(r["photo"], r["world"], r["level"]))}


# ---- upload ----------------------------------------------------------------------------------------
def _inference_ready() -> bool:
    try:
        from webapp import inference
    except ImportError:
        import inference  # type: ignore
    return inference.ready()


def _inference_device() -> str:
    try:
        from webapp import inference
    except ImportError:
        import inference  # type: ignore
    return inference.device().type


def _sard_ready() -> bool:
    try:
        from webapp import inference
    except ImportError:
        import inference  # type: ignore
    return inference.ready_sard()


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), level: int = 24, full: bool = False, detector: str = "heridal"):
    try:
        from webapp import inference
    except ImportError:
        import inference  # type: ignore
    if not inference.ready():
        raise HTTPException(503, "model weights not installed (webapp/models); see webapp/README.md")
    if level not in LEVELS:
        raise HTTPException(400, "bad level")
    if detector not in ("heridal", "sard") or (detector == "sard" and not inference.ready_sard()):
        raise HTTPException(400, "detector must be 'heridal' or, with webapp/models/detector_sard installed, 'sard'")
    raw = await file.read()
    if len(raw) > 40 * 1024 * 1024:
        raise HTTPException(413, "photo larger than 40 MB")
    _gc()
    try:
        res = inference.analyze(raw, D, level, full, detector)
    except ValueError as e:
        raise HTTPException(400, str(e))
    pid = "upload_" + uuid.uuid4().hex[:12]
    SESSIONS[pid] = {"t": time.time(), "jpeg": res.pop("jpeg")}
    return {"photo": pid, **res}

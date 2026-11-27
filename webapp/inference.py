"""Upload pipeline for the web app: an aerial photo -> overview prior, cell detector, planned searches.

Exactly the pipeline that scored the test photos (scripts/score_test.py, notebook 06):
  overview  : 128x96 overview (sar.data.make_overview) -> mean logit of the overview fold models, 4-flip TTA
              -> Platt scaling fitted on the training pool (test episode meta "platt_overview")
  detector  : 48 cells cropped from the full photo at 256 px, saved as JPEG 92 -> mean logit of the 5 fold
              models with TTA; fires when logit >= the frozen threshold; Platt -> calibrated probability
  search    : lawnmower, greedy-posterior and the final PPO agent of notebook 06 plan a flight over it
              (static world). Nobody knows where the people are on a new photo, so the app reports the
              cells where the detector fires along each route, not "people found".

Device: the Apple-silicon GPU (MPS) when available, else CPU; SAR_DEVICE=cpu|mps|cuda overrides. MPS gives
the same logits as CPU to ~1e-5 and makes the full ensemble about 5x faster on a Mac.

Weights (not in git; see webapp/README.md):
  webapp/models/overview/<tag>/fold<k>.pt   ConvNeXt-T overview models (ov25_cnx, _s1, _s2: 15)
  webapp/models/detector/fold<k>.pt         ResNet-18 cell detector r18_centre
  webapp/models/detector_sard/fold<k>.pt    optional: the same 5 folds fine-tuned on 31 SARD video blocks
                                            (notebook 08b); threshold + Platt from results/sard/adapt/summary.json

Detector choice: "heridal" (default, the frozen test pipeline) or "sard" (SARD-adapted, for photos from other
cameras and altitudes). The overview prior is the HERIDAL ensemble either way: it transferred to SARD unchanged.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
from pathlib import Path

import os

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
_CACHE: dict = {}
_LOCK = threading.Lock()  # the startup warm-up thread and a first request may both ask for the weights


def device():
    """Inference device, chosen once: SAR_DEVICE if set, else MPS (Apple GPU), CUDA, then CPU."""
    import torch

    if "dev" not in _CACHE:
        name = os.environ.get("SAR_DEVICE") or ("mps" if torch.backends.mps.is_available()
                                               else "cuda" if torch.cuda.is_available() else "cpu")
        _CACHE["dev"] = torch.device(name)
    return _CACHE["dev"]


def _files():
    return sorted((MODELS / "overview").glob("*/fold*.pt")), sorted((MODELS / "detector").glob("fold*.pt"))


def _sard_files():
    return sorted((MODELS / "detector_sard").glob("fold*.pt"))


def ready_sard() -> bool:
    return len(_sard_files()) == 5


def ready() -> bool:
    ov, det = _files()
    return bool(ov) and bool(det)


def _load():
    with _LOCK:
        return _CACHE if "ov" in _CACHE else _load_locked()


def warm_up(D) -> float:
    """Load all weights (~1 GB) and the static-world agent once, so the first upload does not pay for it."""
    t = time.time()
    if ready():
        _load()
        _test_meta(D)
    D._policy(D.run_dir("base", 5)[0])
    return time.time() - t


def _load_locked():
    import torch

    from sar.detector import DetectorConfig, make_model
    from sar.env import ROWS, COLS
    from sar.overview import OverviewFCN

    ov_files, det_files = _files()
    dev = device()
    ov = []
    for f in ov_files:
        ck = torch.load(f, map_location="cpu")
        cfg = ck["config"]
        m = OverviewFCN((ROWS, COLS), pretrained=False, dropout=cfg["dropout"], arch=cfg.get("arch", "resnet18"))
        m.load_state_dict(ck["state_dict"]); m.eval().to(dev)
        ov.append((m, tuple(cfg["input_size"])))
    def detectors(files):
        out = []
        for f in files:
            ck = torch.load(f, map_location="cpu")
            cfg = DetectorConfig(**{k: v for k, v in ck.get("config", {}).items() if k in DetectorConfig.__dataclass_fields__})
            m = make_model(cfg, pretrained=False); m.load_state_dict(ck["state_dict"]); m.eval().to(dev)
            out.append((m, cfg.input_size))
        return out

    _CACHE.update(ov=ov, det=detectors(det_files), det_sard=detectors(_sard_files()) if ready_sard() else [])
    return _CACHE


def _test_meta(D) -> dict:
    """Platt parameters and the frozen detector threshold, as fixed in notebook 06."""
    from sar.env import EpisodeData

    t = EpisodeData.load(D.repo / "data" / "processed" / "test_episodes_ov2.npz")
    return {"platt_ov": t.meta["platt_overview"], "platt_det": t.meta["platt_detector"], "thr": float(t.meta["detector_threshold"]),
            "tta_det": json.loads((D.repo / "results" / "detector" / "r18_centre" / "metrics.json").read_text()).get("tta", True)}


def _sard_meta(D) -> dict:
    """Threshold (5 % false alarms) and Platt of the fine-tuned detector, fitted on the 11 SARD calibration blocks."""
    p = next(p for p in json.loads((D.repo / "results" / "sard" / "adapt" / "summary.json").read_text())["perception"]
             if p["variant"] == "finetune")
    return {"platt_det": [p["platt_a"], p["platt_b"]], "thr": float(p["threshold"]), "tta_det": True}


def score_photo(jpg_path: Path, D, full: bool = True, detector: str = "heridal") -> dict:
    """Raw and calibrated logits for one full photo.

    full=True : the test pipeline (all overview + detector fold models, TTA): the numbers score_test.py writes.
    full=False: quick mode, the 5 seed-0 overview models and the 5 detector folds without flip averaging
                (about 4x faster; on 40 test photos its prior correlates 0.98 with the full one, within-image
                AUC 0.975 vs. 0.980).
    """
    import torch
    from PIL import Image

    from sar.data import crop_cells, make_overview
    from sar.detector import predict_logits as det_predict
    from sar.env import ROWS, COLS
    from sar.overview import predict_logits as ov_predict

    M, meta = _load(), _test_meta(D)
    if detector == "sard":
        if not M.get("det_sard"):
            raise ValueError("SARD-adapted detector not installed (webapp/models/detector_sard/fold0-4.pt)")
        meta = {**meta, **_sard_meta(D)}
    dets = M["det_sard"] if detector == "sard" else M["det"]
    ovm, detm = (M["ov"], dets) if full else ([m for f, m in zip(_files()[0], M["ov"]) if f.parent.name == "ov25_cnx"], dets)
    tta_ov, tta_det = (True, meta["tta_det"]) if full else (False, False)
    t0 = time.time()
    ov_img = make_overview(jpg_path, (COLS * 16, ROWS * 16))[None]  # 128 x 96, as overviews_128x96.npz
    z_ov = np.mean([ov_predict(m, ov_img, device(), size, tta=tta_ov) for m, size in ovm], axis=0)[0]
    t1 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="sar_upload_"))
    paths = []
    for k, cell in enumerate(crop_cells(jpg_path, 256)):
        p = tmp / f"cell{k:02d}.jpg"
        Image.fromarray(cell).save(p, quality=92)
        paths.append(str(p))
    z_det = np.mean([det_predict(m, paths, device(), size, workers=0, tta=tta_det) for m, size in detm], axis=0)
    t2 = time.time()
    a, b = meta["platt_ov"]
    ad, bd = meta["platt_det"]
    return {"prior_logit": (a * z_ov + b).astype(np.float32), "det_logit": z_det.reshape(ROWS, COLS).astype(np.float32),
            "det_cal_logit": (ad * z_det + bd).reshape(ROWS, COLS).astype(np.float32), "thr": meta["thr"],
            "overview_rgb": ov_img[0], "seconds": {"overview": round(t1 - t0, 2), "detector": round(t2 - t1, 2)},
            "n_models": {"overview": len(ovm), "detector": len(detm)}, "tta": bool(tta_ov), "full": full,
            "device": device().type, "detector": detector}


def analyze(raw: bytes, D, level: int, full: bool = False, detector: str = "heridal") -> dict:
    from PIL import Image, ImageOps

    from sar.env import EpisodeData
    from sar.rl import RLConfig, level_battery, make_env
    from sar.viz import COL, record

    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception as e:
        raise ValueError(f"not an image: {e}")
    w, h = im.size
    if min(w, h) < 480:
        raise ValueError("photo too small (need at least 640 x 480; the models were trained on 4000 x 3000 drone photos)")
    if h > w:
        im = im.rotate(90, expand=True); w, h = im.size
    tw = min(w, round(h * 4 / 3)); th = round(tw * 3 / 4)  # centre crop to 4:3, like the HERIDAL photos
    left, top = (w - tw) // 2, (h - th) // 2
    im = im.crop((left, top, left + tw, top + th))
    tmp = Path(tempfile.mkdtemp(prefix="sar_upload_")) / "photo.jpg"
    im.save(tmp, quality=95)

    s = score_photo(tmp, D, full, detector)
    R, C = s["prior_logit"].shape
    data = EpisodeData(np.array(["upload"]), np.array([5]), s["prior_logit"][None], s["det_logit"][None], s["det_cal_logit"][None],
                       np.array([s["thr"]], np.float32), np.zeros((1, 1, R, C), bool), np.array([0]), {"source": "upload"})
    run, label = D.run_dir("base", 5)
    agent, cfg = D._policy(run)
    c = RLConfig(**{**cfg, "channels": tuple(cfg["channels"]), "levels": tuple(cfg["levels"])})
    env = make_env(data, [0], c, D._belief(5), battery=level_battery(data, level), augment=False)
    from webapp.main import frame_json, grid_json, rule_name  # noqa: E402  (shared serialisers)

    fires = (s["det_logit"] >= s["thr"]).ravel()
    panels = []
    for pol, name, color in [(r, rule_name(r).replace("_", "-"), COL.get(rule_name(r), "#2a78d6")) for r in D.rules("base")] + \
                            [(agent, label, COL["ppo"])]:
        frames, _ = record(env, pol, 0)
        fj = [frame_json(f, show_people=False) for f in frames]
        hits = sorted({a for a in frames[-1].path if a < R * C and fires[a]})
        panels.append({"name": name, "color": color, "frames": fj, "detections": hits})
    buf = io.BytesIO()
    im.resize((2048, 1536), Image.LANCZOS).save(buf, "JPEG", quality=86)  # sharp enough for the drone-camera crops
    sig = lambda z: 1 / (1 + np.exp(-z.astype(np.float64)))  # noqa: E731
    return {"jpeg": buf.getvalue(), "grid": grid_json(env), "battery0": float(env.battery0), "level": level,
            "prior": np.round(sig(s["prior_logit"]).ravel(), 4).tolist(), "detector": np.round(sig(s["det_cal_logit"]).ravel(), 4).tolist(),
            "fires": np.flatnonzero(fires).tolist(), "panels": panels, "seconds": s["seconds"], "n_models": s["n_models"],
            "tta": s["tta"], "full": s["full"], "detector_name": detector}

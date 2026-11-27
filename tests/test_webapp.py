"""Web app API (webapp/main.py): the routes it returns must be the routes the notebooks evaluated."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
REPO = Path(__file__).resolve().parents[1]
if not (REPO / "data" / "processed" / "episodes_ov2.npz").exists():
    pytest.skip("episode data not available", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from webapp.main import D, app  # noqa: E402
from sar.viz import record  # noqa: E402

client = TestClient(app)


def test_meta_and_pages():
    m = client.get("/api/meta").json()
    assert m["levels"] == [16, 24, 32] and set(m["worlds"]) == {"base", "a3", "alt"}
    assert len(m["photos"]) == (101 if D.has_test else 0)
    for page in ("/", "/app", "/about"):
        assert client.get(page).status_code == 200


@pytest.mark.parametrize("world", ["base", "a3", "alt"])
def test_search_equals_record(world):
    pid = D.photos("test")[3] if D.has_test else D.photos("pool")[3]
    r = client.post("/api/search", json={"photo": pid, "world": world, "level": 24, "scan_cost": 0.5}).json()
    su = D.setup(pid, world, 24, 0.5 if world == "alt" else None)
    pols = su.rules + [su.agent]
    assert len(r["panels"]) == 3
    for panel, pol in zip(r["panels"], pols):
        frames, _ = record(su.env, pol, su.index)
        assert panel["frames"][-1]["path"] == [int(a) for a in frames[-1].path]
        assert panel["frames"][-1]["n_found"] == int(frames[-1].found.sum())
        assert len(panel["frames"][-1]["belief"]) == su.env.g.n


def test_play_session_matches_env():
    pid = D.photos("test")[0] if D.has_test else D.photos("pool")[0]
    s = client.post("/api/play/start", json={"photo": pid, "world": "base", "level": 16}).json()
    assert s["frame"]["people"] == []  # hidden while playing
    order = np.argsort(-np.array(s["frame"]["belief"]))
    done, steps = False, 0
    for a in order:
        if done:
            break
        if int(a) not in s["mask"]:
            continue
        r = client.post("/api/play/step", json={"sid": s["sid"], "cell": int(a)}).json()
        assert r["ok"]
        s["mask"], done, steps = r["mask"], r["done"], steps + 1
    assert done and len(r["compare"]) == 3 and r["frame"]["people"]  # revealed at the end
    again = client.post("/api/play/step", json={"sid": s["sid"], "cell": 0})
    assert again.status_code == 404


def test_bad_requests():
    assert client.post("/api/search", json={"photo": "nope"}).status_code == 404
    assert client.post("/api/play/start", json={"photo": D.photos("pool")[0], "world": "alt"}).status_code == 400


def test_upload_detector_option():
    m = client.get("/api/meta").json()
    assert m["device"] in ("cpu", "mps", "cuda") and isinstance(m["sard_detector"], bool)
    files = {"file": ("x.jpg", b"not an image", "image/jpeg")}
    r = client.post("/api/analyze?detector=nope", files=files)
    assert r.status_code == (400 if m["upload"] else 503)
    if m["upload"] and not m["sard_detector"]:
        assert client.post("/api/analyze?detector=sard", files=files).status_code == 400


def test_cell_maps_stats_consistent():
    """Per-photo model stats shown in the app: confusion counts add up to 48 and match the episode data."""
    pid = D.photos("test")[0] if D.has_test else D.photos("pool")[0]
    c = client.get(f"/api/photo/{pid}/maps").json()
    st, n = c["stats"], len(c["prior"])
    assert n == 48 and st["det_tp"] + st["det_fp"] + st["det_fn"] + st["det_tn"] == n
    assert st["det_tp"] + st["det_fp"] == len(c["fires"]) and st["people_cells"] == len(c["people_cells"])
    i = D.pos[pid]
    assert set(c["people_cells"]) == set(np.flatnonzero(D.data.cell_people[i].ravel() > 0).tolist())
    assert st["overview_auc"] is None or 0 <= st["overview_auc"] <= 1
    r = client.post("/api/search", json={"photo": pid, "world": "base", "level": 24}).json()
    assert r["cells"]["fires"] == c["fires"]


def test_samples_listing():
    for s in client.get("/api/samples").json():
        assert s["id"] in D.pos and s["id"].startswith("test_")  # samples must be locked-test photos
        assert client.get(s["url"]).status_code == 200


def test_curves_match_reported_test_table():
    import json

    f = REPO / "webapp" / "curves.json"
    if not f.exists() or not D.has_test:
        pytest.skip("curves.json not built")
    cv = json.loads(f.read_text())
    ref = json.loads((REPO / "webapp" / "metrics.json").read_text())["search"]["test_full"]
    for name, key in [("lawnmower", "lawnmower"), ("greedy-posterior", "greedy_posterior"), ("PPO", "ppo")]:
        got = [cv["worlds"]["base"][str(lv)][name]["share"] for lv in (16, 24, 32)]
        # reported values are rounded to 3 decimals; PPO may differ by one person on one photo (float noise on a near-tie)
        assert np.allclose(got, ref[key], atol=1.5e-3), (name, got, ref[key])
        assert abs(cv["worlds"]["base"]["24"][name]["y"][-1] - got[1]) < 1e-3  # curve ends at the final share


def test_analyze_returns_cell_probabilities():
    """/api/analyze: 'detector' is the 48 cell probabilities (the detector choice is 'detector_name')."""
    m = client.get("/api/meta").json()
    samples = sorted((REPO / "webapp" / "samples").glob("test_*.jpg"))
    if not m["upload"] or not samples:
        pytest.skip("model weights or sample photos not installed")
    with open(samples[0], "rb") as fh:
        r = client.post("/api/analyze?level=16&full=false", files={"file": (samples[0].name, fh.read(), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert len(d["detector"]) == 48 and all(0 <= p <= 1 for p in d["detector"])
    assert d["detector_name"] == "heridal" and set(d["fires"]) <= set(range(48))

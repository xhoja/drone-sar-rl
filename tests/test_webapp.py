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

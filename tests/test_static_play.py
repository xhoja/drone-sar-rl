"""Static build: the browser port of the play environment (webapp/static/js/static-play.js) must give the same
frames as the server's /api/play routes (sar.env.SearchEnv) for the same clicks."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
REPO = Path(__file__).resolve().parents[1]
if not (REPO / "data" / "processed" / "test_episodes_ov2.npz").exists():
    pytest.skip("test episode data not available", allow_module_level=True)
NODE = shutil.which("node")
if NODE is None:
    pytest.skip("node not installed", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
from build_static import play_data  # noqa: E402
from webapp import main as M  # noqa: E402

client = TestClient(M.app)
JS = REPO / "webapp" / "static" / "js" / "static-play.js"
RUNNER = """
const {Play} = require(process.argv[1]);
const inp = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const p = new Play(inp.data, inp.level), out = [{frame: p.frame(false), mask: p.mask()}];
for (const a of inp.actions) { p.step(a); const done = p.mask().length === 0; out.push({frame: p.frame(done), mask: p.mask()}); }
process.stdout.write(JSON.stringify(out));
"""


def server_episode(pid, level, rng):
    r = client.post("/api/play/start", json={"photo": pid, "world": "base", "level": level}).json()
    frames, actions, mask = [{"frame": r["frame"], "mask": r["mask"]}], [], r["mask"]
    while mask:
        a = int(rng.choice(mask)) if rng.random() < 0.6 else int(mask[0])  # mix of random and nearby-first clicks
        s = client.post("/api/play/step", json={"sid": r["sid"], "cell": a}).json()
        assert s["ok"]
        actions.append(a)
        frames.append({"frame": s["frame"], "mask": s["mask"]})
        mask = s["mask"] if not s["done"] else []
    return frames, actions


@pytest.mark.parametrize("pid,level", [("test_MOB_0002", 32), ("test_MOB_0002", 16), (None, 24), (None, 32)])
def test_js_play_matches_server(pid, level):
    rng = np.random.default_rng(level)
    photos = M.D.photos("test")
    pid = pid or str(photos[int(rng.integers(len(photos)))])
    want, actions = server_episode(pid, level, rng)
    inp = json.dumps({"data": play_data(M, pid), "level": level, "actions": actions})
    got = json.loads(subprocess.run([NODE, "-e", RUNNER, str(JS)], input=inp, capture_output=True, text=True, check=True).stdout)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g["mask"] == w["mask"]
        gf, wf = g["frame"], w["frame"]
        for k in ("step", "path", "visited", "fired", "hit", "people", "found", "n_found"):
            assert gf[k] == wf[k], k
        assert abs(gf["battery"] - wf["battery"]) <= 0.011
        np.testing.assert_allclose(gf["pos"], wf["pos"])
        np.testing.assert_allclose(gf["belief"], wf["belief"], atol=2e-4)

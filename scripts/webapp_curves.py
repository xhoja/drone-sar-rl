"""Test-set reference curves for the web app: mean share of people found vs. battery used.

For every world (static, moving people, altitude at each scan cost) and battery level, every strategy the
app shows is flown on all 101 locked test photos through the app's own /api/search route (the real env
and the final agents of notebook 07). Per photo, share found = found / people (photos without people are
skipped, as in the notebooks); the curve is its mean on a 41-point grid of battery used / battery.
The final values reproduce the test-set table (webapp/metrics.json), which the script checks.

    python scripts/webapp_curves.py            # writes webapp/curves.json (~20 s)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

GRID = np.linspace(0, 1, 41)


def curve(frames: list[dict], battery0: float, n_people: int) -> tuple[np.ndarray, dict]:
    used = np.array([(battery0 - f["battery"]) / battery0 for f in frames])
    found = np.array([f["n_found"] for f in frames]) / n_people
    idx = np.searchsorted(used, GRID, side="right") - 1  # last frame reached with this much battery used
    y = found[np.clip(idx, 0, None)]
    last = frames[-1]
    first = next((k for k, f in enumerate(frames) if f["n_found"] > 0), None)
    fa = len([a for a in last["fired"] if a not in last["hit"]])
    return y, {"share": found[-1], "false_alarms": fa, "first_find": first, "looks": len(last["visited"])}


def main() -> None:
    from sar.demo import SCAN_COSTS
    from sar.rl import LEVELS
    from webapp import main as M

    photos = [p["id"] for p in M.meta()["photos"] if p["people"] > 0]
    combos = [("base", None), ("a3", None)] + [("alt", s) for s in SCAN_COSTS]
    out = {"grid": GRID.round(3).tolist(), "n_photos": len(photos), "worlds": {}}
    t0 = time.time()
    for world, sc in combos:
        key = world if sc is None else f"alt_{sc:g}"
        out["worlds"][key] = {}
        for lv in LEVELS:
            acc: dict[str, dict] = {}
            for pid in photos:
                r = M.search(M.SearchReq(photo=pid, world=world, level=lv, scan_cost=sc))
                for p in r["panels"]:
                    y, s = curve(p["frames"], r["battery0"], r["n_people"])
                    a = acc.setdefault(p["name"], {"y": [], "share": [], "fa": [], "first": [], "looks": []})
                    a["y"].append(y); a["share"].append(s["share"]); a["fa"].append(s["false_alarms"])
                    a["looks"].append(s["looks"])
                    if s["first_find"] is not None:
                        a["first"].append(s["first_find"])
            out["worlds"][key][str(lv)] = {
                name: {"y": np.mean(a["y"], 0).round(4).tolist(), "share": round(float(np.mean(a["share"])), 4),
                       "false_alarms": round(float(np.mean(a["fa"])), 2), "looks": round(float(np.mean(a["looks"])), 1),
                       "first_find": round(float(np.mean(a["first"])), 2) if a["first"] else None,
                       "share_photos_with_a_find": round(len(a["first"]) / len(photos), 3)}
                for name, a in acc.items()}
        print(f"{key:8s} done ({time.time() - t0:.0f}s)")

    # check against the reported test table
    ref = json.loads((REPO / "webapp" / "metrics.json").read_text())
    for name, mk in [("lawnmower", "lawnmower"), ("greedy-posterior", "greedy_posterior"), ("PPO", "ppo")]:
        got = [out["worlds"]["base"][str(lv)][name]["share"] for lv in LEVELS]
        print(f"base {name:17s} app {got}  reported {ref['search']['test_full'][mk]}")
    (REPO / "webapp" / "curves.json").write_text(json.dumps(out, separators=(",", ":")))
    print("wrote webapp/curves.json")


if __name__ == "__main__":
    main()

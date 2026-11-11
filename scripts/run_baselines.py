#!/usr/bin/env python3
"""Evaluate the seven search baselines on every training-pool photo (cross-fitted over folds).

Writes results/env/baselines.json (summary per detector x battery level x policy, plus the E5
visit-budget variant) and one row per run to results/runs.csv. CPU only, about 2-4 minutes.

    python scripts/run_baselines.py
    python scripts/run_baselines.py --episodes data/processed/episodes.npz --detectors oracle
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sar.baselines import LEVELS, evaluate_baselines, summarise  # noqa: E402
from sar.env import EpisodeData, lawnmower_battery  # noqa: E402
from sar.registry import log_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, default=REPO / "data" / "processed" / "episodes.npz")
    ap.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
    ap.add_argument("--detectors", nargs="+", default=["cnn", "oracle"])
    ap.add_argument("--no-visits", action="store_true", help="skip the E5 visit-budget variant")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "env")
    ap.add_argument("--no-log", action="store_true", help="do not append to results/runs.csv (smoke runs)")
    args = ap.parse_args()

    t0 = time.time()
    data = EpisodeData.load(args.episodes)
    print(f"{len(data)} photos, {int((data.n_people > 0).sum())} with people; {data.meta}")
    df = evaluate_baselines(data, args.levels, args.detectors)
    parts = [summarise(df).assign(budget_mode="battery")]
    if not args.no_visits:
        dv = evaluate_baselines(data, args.levels, [d for d in args.detectors if d != "oracle"] or args.detectors,
                                budget_mode="visits", include_empty=False)
        parts.append(summarise(dv).assign(budget_mode="visits"))
    import pandas as pd

    s = pd.concat(parts, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    res = {"episodes": data.meta, "battery_levels": {str(k): lawnmower_battery(k) for k in args.levels},
           "minutes": (time.time() - t0) / 60, "summary": s.to_dict(orient="records")}
    (args.out / "baselines.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for r in ([] if args.no_log else s.itertuples()):
        log_run({"stage": "baseline", "tag": r.policy, "overview": data.meta.get("overview_tag", "reg_128"), "detector": r.detector, "level": int(r.level),
                 "budget_mode": r.budget_mode, "share_found": float(r.share_found), "ci_lo": float(r.ci_lo),
                 "ci_hi": float(r.ci_hi), "false_alarms": float(r.false_alarms)})
    cols = ["budget_mode", "detector", "level", "policy", "share_found", "ci_lo", "ci_hi", "fold_std", "people_found",
            "first_find_battery_median", "false_alarms", "false_alarms_empty"]
    print(s[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {args.out / 'baselines.json'} in {res['minutes']:.1f} min")


if __name__ == "__main__":
    main()

"""Append-only run log: every training run adds one row to results/runs.csv.

Columns are the union of all keys ever logged (the file is rewritten when a new key appears),
so the table in each notebook's "what we tried / what we changed" section comes straight from here.
"""

from __future__ import annotations

import csv
import datetime as dt
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "results" / "runs.csv"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def log_run(row: dict, path: Path = RUNS) -> None:
    row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "commit": git_commit(), **row}
    row = {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, fields = [], list(row)
    if path.exists():
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            rows = list(r)
            fields = list(r.fieldnames or []) + [k for k in row if k not in (r.fieldnames or [])]
    rows.append(row)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

#!/usr/bin/env python3
"""Check the search results of the report on a CPU, without Google Drive, a GPU or the dataset.

Stages (each prints PASS / FAIL lines and writes results/reproduce/<stage>.json):

  tables    Rebuild the search table of the report (Table 2) from the committed episode logs and
            compare every number with report/report.tex.                                   ~10 s
  rules     Re-simulate the hand-written strategies of Table 2 (lawnmower, greedy, rollout, oracle;
            static and moving world, CV and test) from the committed episode files.        ~5 min
  agents    Load every saved agent of Table 2 (PPO, REINFORCE, PPO-FA, distilled + PPO; CV and
            test, all seeds), replay its evaluation episodes and compare them, episode by episode,
            with the logged ones.                                                          ~15 min
  analyses  Re-run the statistics scripts (equivalence tests, greedy agreement, motion sweep,
            threshold study, test intervals, report figures) and compare their tables with the
            committed ones.                                                                ~5 min
  weights   Download all model weights from the Hugging Face model repo into their repo paths
            and verify them against weights/MANIFEST.sha256.                                ~1 GB

    python scripts/reproduce.py                     # tables + rules + agents + analyses
    python scripts/reproduce.py tables              # one stage
    python scripts/reproduce.py weights agents      # fresh clone: fetch the agents first
    python scripts/reproduce.py agents --quick      # one seed per agent

Maintainer only:
    python scripts/reproduce.py manifest            # write weights/MANIFEST.sha256
    python scripts/reproduce.py publish             # upload the weights in the manifest to HF

What is NOT re-run: training (GPU hours for perception, CPU hours for RL) and perception scoring,
which needs the HERIDAL photos. The episode files hold the out-of-fold perception scores, so every
search number follows from them. Weights: the 5 detector folds and 7 of the 15 overview models
(ov25_cnx folds 0-4, ov25_cnx_s1 folds 0-1); the other 8 overview checkpoints (ov25_cnx_s1 folds
2-4, ov25_cnx_s2 folds 0-4) were not saved. Their out-of-fold predictions are in the episode files,
so CV is unaffected; only the test prior averages the 7 saved models (README, report section 6).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

R = REPO / "results"
PROC = REPO / "data" / "processed"
OUT = R / "reproduce"
HF_REPO = "xhoja/drone-sar-weights"
MANIFEST = REPO / "weights" / "MANIFEST.sha256"
LEVELS = (16, 24, 32)
LOCKBOX = 5
CV_FOLDS = (1, 2, 3, 4)
A3 = {"move_rate": 0.05, "found_aware": True}
TOL = 0.0011  # report numbers have 3 decimals; allow a last-digit rounding difference
POOL_EP = PROC / "episodes_ov2.npz"
ALL_EP = R / "test" / "episodes_pool_and_test.npz"  # pool + test photos (fold 5), written by notebook 07


def clean_ids() -> set:
    return set(json.loads((PROC / "test_clean.json").read_text())["test_clean"])


# ---------------------------------------------------------------------------
# Table 2 of the report
# ---------------------------------------------------------------------------

def report_table() -> dict:
    """{(world, strategy): {part: [v16, v24, v32] or [(lo, hi)]*3}} parsed from report.tex."""
    tex = (REPO / "report" / "report.tex").read_text()
    body = tex[tex.index("Strategy & CV (unseen sites)"):]
    body = body[: body.index(r"\end{tabular}")]
    world, out = "static", {}
    for line in body.splitlines()[1:]:
        if "People move" in line:
            world = "moving"
            continue
        if "&" not in line:
            continue
        line = re.sub(r"\\B\{([^}]*)\}", r"\1", line).replace(r"\\", "")
        cells = [c.strip() for c in line.split("&")]
        name = cells[0]
        vals = {}
        for part, c in zip(("cv", "test_clean", "test_full"), cells[1:]):
            if c in ("--", ""):
                continue
            nums = []
            for v in c.split("/"):
                v = v.strip()
                nums.append(tuple(float(x) for x in v.split("--")) if "--" in v else float(v))
            vals[part] = nums
        out[(world, name)] = vals
    return out


def _share(df: pd.DataFrame) -> list:
    """Mean share found per level: photos with people, seeds averaged per photo first."""
    df = df[df.n_people > 0]
    per = df.groupby(["image_id", "level"]).share_found.mean().reset_index()
    return [float(per[per.level == L].share_found.mean()) for L in LEVELS]


def _runs(tag_dir: Path) -> pd.DataFrame:
    from sar import rl_eval as E
    return E.load_runs(tag_dir.parent, tag_dir.name)


def table_from_logs() -> dict:
    """Same layout as report_table(), recomputed from the committed episode logs."""
    clean = clean_ids()
    base = pd.read_csv(R / "rl_ov2" / "baselines_episodes.csv.gz")
    base = base[(base.detector == "cnn") & base.fold.isin(CV_FOLDS)]
    test = pd.read_csv(R / "test" / "baselines_test.csv.gz")
    test = test[test.detector == "cnn"]
    a3_test = pd.read_csv(R / "test" / "a3_rules_test.csv.gz")

    def parts(cv, te=None):
        out = {"cv": _share(cv)}
        if te is not None:
            out["test_clean"] = _share(te[te.image_id.isin(clean)])
            out["test_full"] = _share(te)
        return out

    T = {}
    for name, pol in (("Lawnmower", "lawnmower"), ("Greedy-distance", "greedy_distance"),
                      ("Greedy-posterior", "greedy_posterior"), ("Rollout planner", "rollout"), ("Oracle", "oracle")):
        T[("static", name)] = parts(base[base.policy == pol], test[test.policy == pol])
    T[("static", "REINFORCE")] = parts(_runs(R / "rl_ov2" / "final_reinforce"))
    T[("static", "PPO (residual)")] = parts(_runs(R / "rl_ov2" / "final_ppo"), _runs(R / "test" / "rl" / "final_ppo_all"))
    T[("static", "PPO, no greedy term")] = parts(_runs(R / "rl_ov2" / "abl_ppo_pure"))
    T[("moving", "Greedy-posterior")] = parts(pd.read_csv(R / "planners" / "A3" / "greedy_posterior.csv.gz"),
                                              a3_test[a3_test.policy == "greedy_posterior"])
    mcts = [_share(pd.read_csv(R / "planners" / "A3" / f"mcts_{n}_c1_k4.csv.gz")) for n in (64, 256, 1024)]
    T[("moving", "MCTS (64--1,024 simulations)")] = {"cv": [(min(m[k] for m in mcts), max(m[k] for m in mcts))
                                                            for k in range(3)]}
    T[("moving", "PPO-FA")] = parts(_runs(R / "rl_planners" / "b_ppo_fa"), _runs(R / "test" / "rl" / "a3_ppo_fa_all"))
    T[("moving", "Distilled + PPO")] = parts(_runs(R / "rl_planners" / "b_ppo_ft"), _runs(R / "test" / "rl" / "a3_ppo_ft_all"))
    return T


def compare_table(computed: dict, label: str) -> tuple[list, int]:
    """Compare computed cells with the report; returns (rows, failures). Cells absent from computed are skipped."""
    rep = report_table()
    rows, fails = [], 0
    for key, parts in computed.items():
        if key not in rep:
            rows.append({"world": key[0], "strategy": key[1], "status": "NOT IN REPORT"})
            fails += 1
            continue
        for part, vals in parts.items():
            want = rep[key].get(part)
            for L, got, w in zip(LEVELS, vals, want or [None] * 3):
                if isinstance(got, tuple):
                    ok = w is not None and all(abs(round(g, 3) - x) <= TOL for g, x in zip(got, w))
                    g_s, w_s = f"{got[0]:.4f}-{got[1]:.4f}", str(w)
                else:
                    ok = w is not None and abs(got - w) <= TOL
                    g_s, w_s = f"{got:.4f}", str(w)
                fails += not ok
                rows.append({"world": key[0], "strategy": key[1], "part": part, "level": L,
                             "computed": g_s, "report": w_s, "status": "PASS" if ok else "FAIL"})
    n = sum(r.get("status") == "PASS" for r in rows)
    print(f"[{label}] {n}/{len(rows)} Table 2 numbers reproduced" + ("" if not fails else f", {fails} FAIL"))
    for r in rows:
        if r["status"] != "PASS":
            print("   ", r)
    return rows, fails


def stage_tables(args) -> int:
    rows, fails = compare_table(table_from_logs(), "tables")
    pd.DataFrame(rows).to_csv(OUT / "table2_from_logs.csv", index=False)
    return fails


# ---------------------------------------------------------------------------
# Rules re-simulated from the episode files
# ---------------------------------------------------------------------------

def stage_rules(args) -> int:
    from sar import baselines as B
    from sar.env import EpisodeData

    t0 = time.time()
    clean = clean_ids()
    pool, both = EpisodeData.load(POOL_EP), EpisodeData.load(ALL_EP)
    cv_idx = np.flatnonzero(np.isin(pool.fold, CV_FOLDS) & (pool.n_people > 0))
    te_idx = np.flatnonzero((both.fold == LOCKBOX) & (both.n_people > 0))
    static = lambda tl, s: [B.LawnmowerPolicy(), B.GreedyDistance(), B.GreedyPosterior(), B.RolloutPolicy(), B.OraclePolicy()]
    moving = lambda tl, s: [B.GreedyPosterior()]
    run = lambda data, idx, pols, kw: B.evaluate_baselines(data, detectors=("cnn",), include_empty=False, log=lambda m: None,
                                                          indices=idx, policies=pols, env_kwargs=kw)
    S_cv, S_te = run(pool, cv_idx, static, {}), run(both, te_idx, static, {})
    print(f"  static rules simulated ({(time.time() - t0) / 60:.1f} min)", flush=True)
    M_cv, M_te = run(pool, cv_idx, moving, A3), run(both, te_idx, moving, A3)
    print(f"  moving rules simulated ({(time.time() - t0) / 60:.1f} min)", flush=True)

    def parts(cv, te):
        return {"cv": _share(cv), "test_clean": _share(te[te.image_id.isin(clean)]), "test_full": _share(te)}

    T = {("static", n): parts(S_cv[S_cv.policy == p], S_te[S_te.policy == p])
         for n, p in (("Lawnmower", "lawnmower"), ("Greedy-distance", "greedy_distance"),
                      ("Greedy-posterior", "greedy_posterior"), ("Rollout planner", "rollout"), ("Oracle", "oracle"))}
    T[("moving", "Greedy-posterior")] = parts(M_cv, M_te)
    rows, fails = compare_table(T, "rules")
    pd.DataFrame(rows).to_csv(OUT / "table2_rules_resimulated.csv", index=False)
    return fails


# ---------------------------------------------------------------------------
# Saved agents replayed
# ---------------------------------------------------------------------------

AGENT_TAGS = [  # (run folder, episode file) for every learned row of Table 2
    (R / "rl_ov2" / "final_ppo", POOL_EP), (R / "rl_ov2" / "final_reinforce", POOL_EP),
    (R / "rl_ov2" / "abl_ppo_pure", POOL_EP),
    (R / "rl_planners" / "b_ppo_fa", POOL_EP), (R / "rl_planners" / "b_ppo_ft", POOL_EP),
    (R / "test" / "rl" / "final_ppo_all", ALL_EP), (R / "test" / "rl" / "a3_ppo_fa_all", ALL_EP),
    (R / "test" / "rl" / "a3_ppo_ft_all", ALL_EP),
]


def _replay(run_dir: Path, ep_file: Path) -> dict:
    import torch

    from sar.env import BeliefModel, EpisodeData
    from sar.rl import RLConfig, episode_indices, evaluate_policy, load_policy

    torch.set_num_threads(1)
    s = json.loads((run_dir / "summary.json").read_text())
    c = json.loads((run_dir / "config.json").read_text())
    cfg = RLConfig(**{k: v for k, v in c.items() if k in RLConfig.__dataclass_fields__})
    cfg.channels, cfg.levels = tuple(cfg.channels), tuple(cfg.levels)
    data = EpisodeData.load(ep_file)
    ev = episode_indices(data, [s["eval_fold"]], include_empty=False)
    belief = BeliefModel.fit(data.cell_people[np.isin(data.fold, s["train_folds"])])
    policy, _ = load_policy(run_dir)
    new = pd.DataFrame(evaluate_policy(policy, data, ev, cfg, belief))
    new["path"] = new.path.map(lambda p: " ".join(map(str, p)))
    old = pd.read_csv(run_dir / "episodes.csv.gz")
    m = old.merge(new, on=["image_id", "level"], suffixes=("_log", "_new"))
    same_path = (m.path_log.fillna("").astype(str) == m.path_new.fillna("").astype(str)).mean()
    diff = float((m.share_found_new - m.share_found_log).abs().max())
    return {"run": str(run_dir.relative_to(REPO)), "episodes": len(m), "logged": len(old),
            "same_route": float(same_path), "max_share_diff": diff,
            "status": "PASS" if len(m) == len(old) and diff < 1e-9 else "FAIL"}


def stage_agents(args) -> int:
    import multiprocessing as mp

    jobs = []
    for tag, ep in AGENT_TAGS:
        dirs = sorted(d for d in tag.glob("fold*_seed*") if (d / "summary.json").exists())
        if args.quick:
            dirs = [d for d in dirs if d.name.endswith("seed0")]
        missing = [d for d in dirs if not ((d / "model.zip").exists() or (d / "model.pt").exists())]
        if missing:
            print(f"  {len(missing)} agents missing under {tag.relative_to(REPO)}: run `reproduce.py weights` first")
            return len(missing)
        jobs += [(d, ep) for d in dirs]
    t0, rows = time.time(), []
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for r in pool.starmap(_replay, jobs, chunksize=1):
            rows.append(r)
    fails = sum(r["status"] != "PASS" for r in rows)
    pd.DataFrame(rows).to_csv(OUT / "agents_replayed.csv", index=False)
    for r in rows:
        if r["status"] != "PASS":
            print("   ", r)
    print(f"[agents] {len(rows) - fails}/{len(rows)} saved agents reproduce their logged episodes exactly "
          f"(mean same-route share {np.mean([r['same_route'] for r in rows]):.3f}; {(time.time() - t0) / 60:.1f} min)")
    return fails


# ---------------------------------------------------------------------------
# Statistics scripts re-run
# ---------------------------------------------------------------------------

ANALYSES = [  # (command, committed outputs compared after the re-run)
    ("scripts/equivalence.py", ["results/equivalence/equivalence.csv", "results/equivalence/summary.json"]),
    ("scripts/greedy_agreement.py", ["results/agreement/summary.json"]),
    ("scripts/motion_sweep.py summarize", ["results/motion_sweep/summary.csv"]),
    ("scripts/threshold_study.py", ["results/threshold/paired.csv", "results/threshold/perception.csv",
                                    "results/threshold/summary.json"]),
    ("scripts/test_ci.py", ["results/test/test_ci.json"]),
    ("report/make_figures.py", []),
]
REBUILT = ["report/figures/training.pdf", "report/figures/learning_gain.pdf", "report/figures/agreement.pdf",
           "figures/agreement/agreement.png", "figures/motion_sweep/gain_vs_rate.png"]  # redrawn, then restored
_VOLATILE = re.compile(r"minute|second|time|elapsed|date", re.I)


def _same(a, b, path="") -> list:
    """Differences between two JSON values (numbers to 1e-6), ignoring run-time fields."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            if _VOLATILE.search(str(k)):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing")
            else:
                out += _same(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for x, y, i in zip(a, b, range(len(a))) for d in _same(x, y, f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 * max(1, abs(a)) else [f"{path}: {a} vs {b}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def _compare_file(f: Path, before: bytes) -> list:
    if f.suffix == ".json":
        return _same(json.loads(before), json.loads(f.read_text()))
    import io
    a, b = pd.read_csv(io.BytesIO(before)), pd.read_csv(f)
    a, b = a[[c for c in a if not _VOLATILE.search(c)]], b[[c for c in b if not _VOLATILE.search(c)]]
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return [f"shape/columns {a.shape} vs {b.shape}"]
    out = []
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]):
            if not np.allclose(a[c].values, b[c].values, atol=1e-6, equal_nan=True):
                out.append(f"column {c}: max diff {np.nanmax(np.abs(a[c].values - b[c].values)):.2e}")
        elif not (a[c].astype(str) == b[c].astype(str)).all():
            out.append(f"column {c}: text differs")
    return out


def stage_analyses(args) -> int:
    fails, rows = 0, []
    for cmd, outputs in ANALYSES:
        before = {o: (REPO / o).read_bytes() for o in outputs if (REPO / o).exists()}
        keep = {o: (REPO / o).read_bytes() for o in REBUILT if (REPO / o).exists()}
        t0 = time.time()
        p = subprocess.run(f"{sys.executable} {cmd}", shell=True, cwd=REPO, capture_output=True, text=True)
        if p.returncode:
            print(f"  FAIL {cmd}: exit {p.returncode}\n{p.stderr[-1500:]}")
            fails += 1
            rows.append({"command": cmd, "status": "ERROR"})
            continue
        diffs = {o: _compare_file(REPO / o, before[o]) for o in before}
        bad = {o: d for o, d in diffs.items() if d}
        fails += len(bad)
        status = "PASS" if not bad else "FAIL"
        print(f"  {status} {cmd} ({time.time() - t0:.0f} s): {len(before)} tables identical" if not bad
              else f"  FAIL {cmd}: " + "; ".join(f"{o}: {d[:3]}" for o, d in bad.items()))
        # leave the repo as committed (run-time fields and figure timestamps change on every run)
        for o, b in {**before, **keep}.items():
            (REPO / o).write_bytes(b)
        rows.append({"command": cmd, "status": status, "differences": bad})
    (OUT / "analyses.json").write_text(json.dumps(rows, indent=1))
    print(f"[analyses] {sum(r['status'] == 'PASS' for r in rows)}/{len(rows)} scripts reproduce the committed tables")
    return fails


# ---------------------------------------------------------------------------
# Weights: manifest, publish, download
# ---------------------------------------------------------------------------

def weight_files() -> list[Path]:
    files = sorted((REPO / "webapp" / "models").rglob("*.pt"))
    files += sorted(p for pat in ("model.zip", "model.pt") for p in R.rglob(pat))
    return files


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_manifest(args) -> int:
    files = weight_files()
    MANIFEST.parent.mkdir(exist_ok=True)
    lines = [f"{_sha(p)}  {p.stat().st_size}  {p.relative_to(REPO)}" for p in files]
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"wrote {MANIFEST.relative_to(REPO)}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB")
    return 0


def _manifest() -> list[tuple[str, int, str]]:
    return [(s, int(n), p) for s, n, p in (l.split("  ") for l in MANIFEST.read_text().splitlines() if l.strip())]


def stage_publish(args) -> int:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(HF_REPO, repo_type="model", private=args.private, exist_ok=True)
    readme = REPO / "weights" / "README.md"
    api.upload_file(path_or_fileobj=str(readme), path_in_repo="README.md", repo_id=HF_REPO, repo_type="model")
    api.upload_file(path_or_fileobj=str(MANIFEST), path_in_repo="MANIFEST.sha256", repo_id=HF_REPO, repo_type="model")
    paths = [p for _, _, p in _manifest()]
    api.upload_folder(folder_path=str(REPO), repo_id=HF_REPO, repo_type="model", allow_patterns=paths,
                      commit_message=f"weights: {len(paths)} files (see MANIFEST.sha256)")
    print(f"uploaded {len(paths)} files to https://huggingface.co/{HF_REPO}")
    return 0


def stage_weights(args) -> int:
    from huggingface_hub import snapshot_download

    entries = _manifest()
    todo = [p for s, n, p in entries if not (REPO / p).exists() or (REPO / p).stat().st_size != n]
    if todo:
        print(f"  downloading {len(todo)} files from {HF_REPO}", flush=True)
        snapshot_download(HF_REPO, repo_type="model", local_dir=str(REPO), allow_patterns=todo)
    bad = [p for s, n, p in entries if not (REPO / p).exists() or _sha(REPO / p) != s]
    for p in bad:
        print("    checksum FAIL", p)
    print(f"[weights] {len(entries) - len(bad)}/{len(entries)} files match weights/MANIFEST.sha256")
    return len(bad)


# ---------------------------------------------------------------------------

STAGES = {"tables": stage_tables, "rules": stage_rules, "agents": stage_agents, "analyses": stage_analyses,
          "weights": stage_weights, "manifest": stage_manifest, "publish": stage_publish}
DEFAULT = ["tables", "rules", "agents", "analyses"]


def main() -> None:
    import os

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stages", nargs="*", choices=list(STAGES), default=DEFAULT)
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--quick", action="store_true", help="agents: seed 0 only")
    ap.add_argument("--private", action="store_true", help="publish: create the HF repo as private")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0, summary = time.time(), {}
    for s in args.stages or DEFAULT:
        print(f"== {s}", flush=True)
        summary[s] = STAGES[s](args)
    print("\n" + "  ".join(f"{s}: {'PASS' if f == 0 else f'{f} FAIL'}" for s, f in summary.items())
          + f"   ({(time.time() - t0) / 60:.1f} min)")
    sys.exit(1 if any(summary.values()) else 0)


if __name__ == "__main__":
    main()

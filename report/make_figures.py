#!/usr/bin/env python3
"""Figures for the report (report/figures/*.pdf), recomputed from committed results only.

    python report/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
OUT = REPO / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "pdf.fonttype": 42, "font.family": "serif"})
C = {"ppo": "#d6336c", "rf": "#0d9488", "pure": "#52514e", "fa": "#7b5ea7", "blue": "#2a78d6", "orange": "#eb6834"}


def histories(run_dir: Path):
    """{steps: [(train, eval)]} over every fold/seed of a run tag, aligned to the nearest 50k step."""
    rows = []
    for h in sorted(run_dir.glob("fold*_seed*/history.json")):
        hist = json.loads(h.read_text())
        rows.append({int(round(e["steps"] / 50000) * 50000): (e["train_share"], e["eval_share"]) for e in hist})
    steps = sorted(set.intersection(*[set(r) for r in rows])) if rows else []
    tr = np.array([[r[s][0] for s in steps] for r in rows])
    ev = np.array([[r[s][1] for s in steps] for r in rows])
    return np.array(steps), tr, ev, len(rows)


def fig_training():
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5))
    # (a) overview ConvNeXt-T: training loss and early-stopping within-image AUC per epoch, 5 outer folds
    m = json.loads((R / "overview_v2" / "ov25_cnx" / "metrics.json").read_text())
    a2 = ax[0].twinx()
    for f in m["folds"]:
        h = f["history"]
        ep = [e["epoch"] for e in h]
        ax[0].plot(ep, [e["train_loss"] for e in h], color="#888", lw=0.9)
        a2.plot(ep, [e["inner_within_auc"] for e in h], color=C["blue"], lw=1.1)
        if f.get("best_epoch"):
            b = f["best_epoch"]
            a2.plot(b, h[b - 1]["inner_within_auc"], "o", color=C["blue"], ms=3)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training loss (grey)")
    a2.set_ylabel("early-stop AUC (blue)"); a2.spines["top"].set_visible(False)
    ax[0].set_title("(a) overview model (5 folds)")
    # (b) detector: AP on training cells, early-stopping fold, unseen sites (same class mix), per outer fold
    o = json.loads((R / "detector" / "overfit.json").read_text())["tags"]["r18_centre"]["folds"]
    x = np.arange(len(o)); w = 0.26
    for k, (key, lab, col) in enumerate([("train_ap", "training cells", "#888"), ("inner_ap", "early-stop fold", C["blue"]),
                                         ("outer_ap", "unseen sites", C["orange"])]):
        ax[1].bar(x + (k - 1) * w, [f[key] for f in o], w, label=lab, color=col)
    ax[1].set_ylim(0.7, 1.0); ax[1].set_xticks(x, [str(f["outer"]) for f in o]); ax[1].set_xlabel("outer fold"); ax[1].set_ylabel("AP (equal class mix)")
    ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.3); ax[1].set_title("(b) cell detector")
    # (c) RL: held-out share found vs. environment steps, mean over folds x seeds
    for tag, lab, col in [(R / "rl_ov2" / "final_ppo", "residual PPO", C["ppo"]), (R / "rl_ov2" / "final_reinforce", "residual REINFORCE", C["rf"]),
                          (R / "rl_ov2" / "abl_ppo_pure", "PPO, no greedy term", C["pure"]),
                          (R / "rl_planners" / "b_ppo_fa", "PPO-FA (people move)", C["fa"])]:
        s, tr, ev, n = histories(tag)
        if not n:
            continue
        ax[2].plot(s / 1e3, ev.mean(0), color=col, lw=1.3, label=f"{lab}")
        ax[2].plot(s / 1e3, tr.mean(0), color=col, lw=0.9, ls="--")
    ax[2].set_xlabel("environment steps (thousands)"); ax[2].set_ylabel("share found")
    ax[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.3); ax[2].set_title("(c) search agents")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "training.pdf", bbox_inches="tight"); plt.close(fig)


def fig_learning_gain():
    """Learned agent minus best hand-written rule, battery 24, cross-validated (folds 1-4) and test (101 photos).
    Values: README tables of 05, 05b, 05c, 05d and 06 (results/rl_ov2, rl_worlds, rl_planners, rl_altitude, test)."""
    rows = [  # label, CV diff, significant in CV, test diff (None = not run on test)
        ("static world (PPO)", 0.900 - 0.903, False, 0.938 - 0.956),
        ("4x area, 12x16 grid", 0.880 - 0.885, False, None),
        ("time-critical reward", 0.602 - 0.608, True, None),
        ("people move, flawed rule", 0.740 - 0.659, True, None),
        ("people move, fixed rule (PPO-FA)", 0.781 - 0.769, True, 0.867 - 0.844),
        ("people move, distilled + PPO", 0.800 - 0.769, True, 0.837 - 0.844),
        ("altitude scans, s = 0.5", 0.879 - 0.901, True, 0.945 - 0.937),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, d, sig, t) in zip(y, rows):
        ax.barh(yi + 0.18, d, 0.36, color=C["ppo"] if d > 0 else "#9aa", edgecolor="k" if sig else "none", lw=0.6)
        if t is not None:
            ax.barh(yi - 0.18, t, 0.36, color=C["ppo"] if t > 0 else "#9aa", alpha=0.45)
    ax.set_yticks(y, [r[0] for r in rows]); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("agent $-$ best rule\n(share found)")
    fig.tight_layout(); fig.savefig(OUT / "learning_gain.pdf", bbox_inches="tight"); plt.close(fig)


def fig_agreement():
    """Share of the agent's decisions that differ from greedy-posterior in the same state (results/agreement,
    scripts/greedy_agreement.py): held-out seed-0 agents, folds 1-4 (CV) and the test fold, batteries 16/24/32."""
    S = json.loads((R / "agreement" / "summary.json").read_text())
    rows = [("PPO\n(static)", "static|PPO", C["ppo"]), ("PPO-FA\n(people move)", "moving|PPO-FA", C["fa"]),
            ("distilled+PPO\n(people move)", "moving|distilled+PPO", C["blue"])]
    fig, ax = plt.subplots(figsize=(3.1, 2.3))
    x = np.arange(len(rows))
    for j, split in enumerate(["cv", "test"]):
        v = [1 - S[f"{k}|{split}"]["step_agreement"] for _, k, _ in rows]
        bars = ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=[c for *_, c in rows], alpha=1.0 if split == "cv" else 0.45,
                      label="cross-validation" if split == "cv" else "test")
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.0%}", ha="center", fontsize=6.5)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=7)
    ax.set_ylabel("decisions that differ\nfrom greedy")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 0.6)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "agreement.pdf", bbox_inches="tight"); plt.close(fig)


def fig_motion_sweep():
    """PPO minus best rule vs. how fast people move, per battery, with 95 % bootstrap bands (results/motion_sweep)."""
    import csv
    rows = list(csv.DictReader((R / "motion_sweep" / "summary.csv").open()))
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for lvl, col in [("16", "#9aa"), ("24", C["fa"]), ("32", C["ppo"])]:
        r = sorted((float(x["move_rate"]), float(x["gain"]), float(x["ci_lo"]), float(x["ci_hi"]), float(x["holm_p"]))
                   for x in rows if x["battery"] == lvl)
        m, g, lo, hi, p = map(np.array, zip(*r))
        ax.fill_between(m, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(m, g, "-", color=col, lw=1.4, label=f"battery {lvl}")
        sig = p < 0.05
        ax.plot(m[sig], g[sig], "o", color=col, ms=4.5, mec="k", mew=0.6)
        ax.plot(m[~sig], g[~sig], "o", color=col, ms=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvspan(0.02, 0.06, color="#f3e6a6", alpha=0.45, lw=0, zorder=0)
    ax.text(0.04, 0.036, "learning\npays", ha="center", va="top", fontsize=6.5, color="#7a6200")
    ax.set_xlabel("move rate (random steps per unit of flight)")
    ax.set_ylabel("PPO $-$ best rule\n(share found)")
    ax.set_ylim(-0.03, 0.04)
    ax.legend(frameon=False, fontsize=6.3, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "motion_sweep.pdf", bbox_inches="tight"); plt.close(fig)


def fig_sard():
    """SARD (second dataset): share found at battery 32, zero-shot -> recalibrated -> fine-tuned detector
    (results/sard/adapt/search_table.csv, perception.csv)."""
    import csv
    tab = [x for x in csv.DictReader((R / "sard" / "adapt" / "search_table.csv").open())
           if x["detector"] == "cnn" and x["level"] == "32"]
    per = {x["variant"]: float(x["recall"]) for x in csv.DictReader((R / "sard" / "adapt" / "perception.csv").open())}
    variants = [("zero_shot", "zero-shot"), ("recal", "re-calibrated\n(11 blocks)"), ("finetune", "fine-tuned\n(730 frames)")]
    pol = [("lawnmower", "lawnmower", C["orange"]), ("greedy_distance", "greedy-distance", C["blue"]), ("ppo", "PPO", C["ppo"])]
    get = {(x["variant"], x["policy"]): (float(x["share"]), float(x["ci_lo"]), float(x["ci_hi"])) for x in tab}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = np.arange(len(variants)); w = 0.26
    for k, (p, lab, col) in enumerate(pol):
        v = np.array([get[(vv, p)] for vv, _ in variants])
        ax.bar(x + (k - 1) * w, v[:, 0], w, color=col, label=lab,
               yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw={"lw": 0.6, "capsize": 1.5})
    orc = [get[(vv, "oracle")][0] for vv, _ in variants]
    for xi, o in zip(x, orc):
        ax.plot([xi - 1.6 * w, xi + 1.6 * w], [o, o], "k--", lw=0.8)
    ax.plot([], [], "k--", lw=0.8, label="oracle")
    for xi, (vv, _) in zip(x, variants):
        ax.text(xi, 1.06, f"recall {per[vv]:.2f}", ha="center", fontsize=6.3, color="#444")
    ax.set_xticks(x, [v[1] for v in variants], fontsize=6.8)
    ax.set_ylabel("share found (battery 32)"); ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, fontsize=6.0, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(); fig.savefig(OUT / "sard.pdf", bbox_inches="tight"); plt.close(fig)


def fig_example_strip():
    """Crop the moving-people test episode strip (figures/gifs, made in notebook 06): drop the old title and legend lines."""
    from PIL import Image
    im = Image.open(REPO / "figures" / "gifs" / "a3_test_best_test_MOB_0002_strip.png")
    w, h = im.size
    crop = np.asarray(im.convert("RGB").crop((0, int(0.075 * h), w, int(0.95 * h))))
    fig = plt.figure(figsize=(crop.shape[1] / 200, crop.shape[0] / 200))
    fig.add_axes([0, 0, 1, 1]).imshow(crop, interpolation="none"); fig.axes[0].axis("off")
    fig.savefig(OUT / "example_strip.pdf", dpi=200); plt.close(fig)


if __name__ == "__main__":
    fig_training()
    fig_learning_gain()
    fig_agreement()
    fig_motion_sweep()
    fig_sard()
    fig_example_strip()
    print("written:", sorted(p.name for p in OUT.glob("*.pdf")))

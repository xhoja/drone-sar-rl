"""Learning to plan (v3 extension B, notebook 05c): distil a planner into the RL network.

The student is the same GridNet as the RL agents of notebook 05 (residual: it starts as the
greedy-posterior rule). Training = behaviour cloning on the teacher's choices, then DAgger
(Ross et al., 2011): the student flies, the teacher labels every state the student reaches, and the
student is retrained on all labels so far. This fixes the distribution shift of plain cloning (the
student never sees the states its own mistakes lead to). The distilled network can then be
fine-tuned with PPO (``scripts/train_rl.py --init-from``).

Teacher and student see the same environment (training folds only, battery drawn from the three
levels, flips as augmentation); the teacher uses the environment's state like any policy.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sar.env import BeliefModel, EpisodeData
from sar.rl import GridNet, RLConfig, TorchPolicy, episode_indices, evaluate_policy, make_env, mean_share


def collect(env, teacher, student, n_episodes: int, rng: np.random.Generator):
    """Run n_episodes; every state is labelled with the teacher's action. The student flies if given."""
    obs, masks, acts = [], [], []
    for _ in range(n_episodes):
        env.reset(seed=int(rng.integers(1 << 31)))
        while env.action_masks().any():
            o, m = env._obs(), env.action_masks()
            a_t = teacher(env)
            obs.append(o); masks.append(m); acts.append(a_t)
            env.step(a_t if student is None else student(env))
    return obs, masks, acts


def fit(net: GridNet, obs, masks, acts, epochs: int, lr: float, batch: int, rng: np.random.Generator) -> float:
    x = torch.as_tensor(np.stack(obs))
    m = torch.as_tensor(np.stack(masks))
    a = torch.as_tensor(np.array(acts))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    n = len(a)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for k in range(0, n, batch):
            j = torch.as_tensor(perm[k:k + batch])
            logits, _ = net(x[j], m[j])
            loss = nn.functional.cross_entropy(logits, a[j])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        acc = float((net(x, m)[0].argmax(1) == a).float().mean())
    return acc


def run(data: EpisodeData, cfg: RLConfig, teacher, eval_fold: int, out: Path, rounds: int = 3, episodes: int = 300,
        epochs: int = 8, lr: float = 1e-3, batch: int = 256, log=print) -> dict:
    """BC (round 0, teacher flies) + DAgger rounds 1..rounds-1 (student flies). Writes model.pt (GridNet
    state dict), config.json, history.json, episodes.csv.gz, summary.json like an RL run."""
    import pandas as pd

    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(cfg.seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    folds = sorted(set(np.unique(data.fold).tolist()))
    train_folds = [f for f in folds if f != eval_fold]
    tr = episode_indices(data, train_folds)
    ev = episode_indices(data, [eval_fold])
    belief = BeliefModel.fit(data.cell_people[np.isin(data.fold, train_folds)])
    env = make_env(data, tr, cfg, belief, seed=cfg.seed)
    net = GridNet(len(cfg.channels), cfg.channels, cfg.residual, cfg.beta0, data.prior_logit.shape[1:])
    cfg.extra["grid_shape"] = list(data.prior_logit.shape[1:])
    ev_s = np.random.default_rng(1234).choice(ev, size=min(cfg.eval_photos, len(ev)), replace=False)
    t0 = time.time()
    D = ([], [], [])
    hist = []
    for r in range(rounds):
        student = None if r == 0 else TorchPolicy(net, "student")
        o, m, a = collect(env, teacher, student, episodes, rng)
        for buf, new in zip(D, (o, m, a)):
            buf.extend(new)
        acc = fit(net, *D, epochs=epochs, lr=lr, batch=batch, rng=rng)
        share = mean_share(evaluate_policy(TorchPolicy(net), data, ev_s, cfg, belief))
        hist.append({"round": r, "labels": len(D[2]), "train_agreement": acc, "eval_share": share,
                     "minutes": (time.time() - t0) / 60})
        log(f"    [distill] round {r}: {len(D[2])} labels, agreement {acc:.3f}, held-out share {share:.3f}")
    torch.save(net.state_dict(), out / "model.pt")
    rows = evaluate_policy(TorchPolicy(net, "distilled"), data, ev, cfg, belief)
    df = pd.DataFrame(rows)
    df["path"] = df.path.map(lambda p: " ".join(map(str, p)))
    df["find_battery"] = df.find_battery.map(lambda p: " ".join(f"{x:.3f}" for x in p))
    df.to_csv(out / "episodes.csv.gz", index=False)
    summ = {"eval_fold": eval_fold, "train_folds": train_folds, "seed": cfg.seed, "algo": "distill",
            "teacher": getattr(teacher, "name", str(teacher)), "minutes": (time.time() - t0) / 60,
            "share_by_level": {int(L): float(g.share_found.mean()) for L, g in df[df.n_people > 0].groupby("level")},
            "final_agreement": hist[-1]["train_agreement"]}
    c = asdict(cfg); c["algo"] = "distill"
    (out / "config.json").write_text(json.dumps(c, indent=1, default=list) + "\n")
    (out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    log(f"  -> {out.name}: share found " + "  ".join(f"L{k} {v:.3f}" for k, v in summ["share_by_level"].items())
        + f"  ({summ['minutes']:.1f} min)")
    return summ

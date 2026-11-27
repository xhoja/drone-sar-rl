"""Reinforcement-learning agents for the search environment (notebook 05).

Two learners share one network so that differences come from the learning algorithm, not the model:

- **MaskablePPO** (sb3-contrib): clipped-surrogate actor-critic with invalid-action masking.
- **REINFORCE with a learned baseline**, written here from scratch (Williams, 1992), as in the
  Visual Active Search paper (Sarkar et al., 2024): Monte-Carlo returns, advantage = return minus the
  value head's estimate, entropy bonus, masked softmax.

Network (:class:`GridEncoder`): fully convolutional. Three 3x3 convolutions give every cell a
feature vector over its 7x7 neighbourhood; a photo-level context (mean + max over cells) is
broadcast back to every cell; one small 1x1 MLP, shared by all cells, turns [cell planes, cell
features, context] into that cell's logit. The value head reads the context. About 25k parameters.
A first version with a linear head over all flattened cell features (position-specific weights)
memorised training photos (train share .58 vs held-out .40 at 300k steps); weight sharing over
cells is the fix (notebook 05, section 2).

One agent covers all three battery levels: the battery of each training episode is drawn from the
three levels and the ``budget`` observation plane tells the agent which one it has.

Reward = share of the photo's people found (``reward_mode="share"``) with no step penalty, so the
return of an episode equals the evaluation metric; discount gamma < 1 favours early finds.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sar.env import (ALL_CHANNELS, COLS, PIX, PIX_PLANES, ROWS, SCAN_CHANNELS, BeliefModel, EpisodeData, SearchEnv,
                     lawnmower_battery)

LEVELS = (16, 24, 32)
RL_CHANNELS = ("prior", "belief", "visited", "outcome", "position", "reachable", "cost", "battery", "budget")
NO_BELIEF = tuple(c for c in RL_CHANNELS if c != "belief")  # E6 ablation
WITH_PIXELS = RL_CHANNELS + ("pixels",)  # raw-overview ablation: does the policy find cues the prior missed?
WITH_UNC = RL_CHANNELS + ("uncertainty",)  # E12: overview-ensemble spread as an extra plane (notebook 05e)
WITH_SCANS = RL_CHANNELS + SCAN_CHANNELS  # altitude action (notebook 05d): 48 cell logits + 12 block logits


class PixelEncoder(nn.Module):
    """Raw overview (3 x 96 x 128, rebuilt from the space-to-depth planes) -> `out` features per grid cell.

    Four stride-2 3x3 convolutions (16 px per cell -> 1); receptive field ~ 1.9 cells.
    """

    def __init__(self, out: int = 16):
        super().__init__()
        self.unshuffle = nn.PixelShuffle(PIX)
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, out, 3, 2, 1), nn.ReLU())

    def forward(self, pix):
        return self.net(self.unshuffle(pix))


@dataclass
class RLConfig:
    algo: str = "ppo"  # ppo | reinforce
    steps: int = 400_000  # environment steps
    lr: float = 3e-4
    ent_coef: float = 0.01
    gamma: float = 0.99
    n_envs: int = 16
    # PPO
    n_steps: int = 256  # per env per update
    batch_size: int = 512
    n_epochs: int = 4
    clip_range: float = 0.2
    gae_lambda: float = 0.95
    # REINFORCE
    episodes_per_update: int = 64
    vf_coef: float = 0.5
    # environment
    detector: str = "cnn"
    channels: tuple = RL_CHANNELS
    levels: tuple = LEVELS
    include_empty: bool = False
    augment: bool = True
    # network
    residual: bool = True  # logits = beta * log(belief / cost) + learned correction (starts as greedy-posterior)
    beta0: float = 5.0
    # harder worlds (notebook 05b): time-critical reward exp(-battery used / tau); moving people
    tau: float | None = None
    move_rate: float = 0.0
    # notebook 05c: found-aware belief (a cell where the detector fired returns to the base rate); warm start
    found_aware: bool = False
    init_from: str | None = None  # GridNet state dict (e.g. a distilled policy); its encoder initialises PPO
    # notebook 05d: altitude action (scan 2x2 blocks); kappa0 = start weight of the scan rule in the block logits
    scan_cost: float | None = None
    kappa0: float = 1.0
    # bookkeeping
    seed: int = 0
    eval_every: int = 50_000
    eval_photos: int = 150
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------


class GridEncoder(nn.Module):
    """Fully convolutional scorer: one logit per cell from shared weights, plus a value feature vector.

    h = three 3x3 convolutions (32 channels) -> every cell sees its 7x7 neighbourhood.
    g = [mean, max] of h over the grid -> photo-level context (battery left, how much is found).
    logit_a = MLP_1x1([h_a, W g])  (the same small MLP scores every cell: translation-equivariant,
    so the agent cannot memorise "photo 412, cell 17"; position enters only through the position,
    cost and reachable planes).
    Output = [48 cell logits | 64 context features]; the value head reads the context part.

    residual=True adds a heuristic term: logit_a = beta * log(b_a / c_a) + MLP(...)_a, where b is the
    belief plane (the prior plane when the belief channel is ablated) and c the cost plane; beta is
    learned (start beta0) and the MLP's last layer starts at zero. The untrained agent therefore
    acts as a softened greedy-posterior rule, and RL learns only the corrections (residual policy
    learning; Silver et al., 2018; Johannink et al., 2019).

    Altitude action (channels include the scan planes, notebook 05d): a second 1x1 MLP scores every
    cell for scanning and the four scores of a 2x2 block are averaged into the block's logit, so the
    output has rows*cols + (rows/2)*(cols/2) action logits. With residual=True the block logit adds
    beta * log(kappa * m_j / s_j), m_j = 1 - prod(1 - b_i) over the block's unvisited cells and s_j the
    scan-cost plane, kappa learned (start kappa0): the untrained agent is a softened ScanGreedy(kappa0).
    """

    def __init__(self, in_ch: int, width: int = 32, channels=None, residual: bool = False, beta0: float = 5.0,
                 pix_feats: int = 16, grid_shape=(ROWS, COLS), kappa0: float = 1.0):
        super().__init__()
        self.grid_shape = tuple(int(v) for v in grid_shape)
        self.residual = residual
        self.blocks = channels is not None and "scan_cost" in channels
        if self.blocks:
            ch = list(channels)
            self.i_v, self.i_s = ch.index("visited"), ch.index("scan_cost")
        self.pixels = channels is not None and "pixels" in channels
        if self.pixels:  # in_ch counts the planes only; the pixel encoder adds pix_feats per cell
            self.n_planes = len(channels) - 1
            self.pix_enc = PixelEncoder(pix_feats)
            in_ch = self.n_planes + pix_feats
        if residual:
            channels = list(channels)
            self.i_b = channels.index("belief") if "belief" in channels else channels.index("prior")
            self.i_c = channels.index("cost")
            self.log_beta = nn.Parameter(torch.tensor(float(np.log(beta0))))
            if self.blocks:
                self.log_kappa = nn.Parameter(torch.tensor(float(np.log(max(kappa0, 1e-3)))))
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
        )
        self.ctx = nn.Linear(2 * width, width)
        self.score = nn.Sequential(nn.Conv2d(in_ch + 2 * width, width, 1), nn.ReLU(), nn.Conv2d(width, 1, 1))
        self.n_cells = self.grid_shape[0] * self.grid_shape[1]
        self.n_actions = self.n_cells
        if self.blocks:
            self.bscore = nn.Sequential(nn.Conv2d(in_ch + 2 * width, width, 1), nn.ReLU(), nn.Conv2d(width, 1, 1))
            self.n_actions += (self.grid_shape[0] // 2) * (self.grid_shape[1] // 2)
        self.out_dim = self.n_actions + 2 * width
        if residual:
            nn.init.zeros_(self.score[-1].weight)
            nn.init.zeros_(self.score[-1].bias)
            if self.blocks:
                nn.init.zeros_(self.bscore[-1].weight)
                nn.init.zeros_(self.bscore[-1].bias)

    def forward(self, x):
        if self.pixels:
            x = torch.cat([x[:, : self.n_planes], self.pix_enc(x[:, self.n_planes:])], 1)
        h = self.conv(x)
        g = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        c = torch.relu(self.ctx(g))[:, :, None, None].expand(-1, -1, h.shape[2], h.shape[3])
        z = torch.cat([x, h, c], 1)
        logits = self.score(z).flatten(1)
        if self.residual:
            heur = torch.log(x[:, self.i_b] + 1e-4) - torch.log(x[:, self.i_c] + 1e-4)
            logits = logits + self.log_beta.exp() * heur.flatten(1)
        if self.blocks:
            bl = nn.functional.avg_pool2d(self.bscore(z), 2).flatten(1)
            if self.residual:
                b = x[:, self.i_b] * (1 - x[:, self.i_v])  # belief of unvisited cells
                log_free = nn.functional.avg_pool2d(torch.log1p(-b.clamp(max=1 - 1e-6))[:, None], 2) * 4
                mass = 1 - log_free.exp()
                s = nn.functional.avg_pool2d(x[:, self.i_s][:, None], 2)
                bh = self.log_kappa + torch.log(mass + 1e-4) - torch.log(s + 1e-4)
                bl = bl + self.log_beta.exp() * bh.flatten(1)
            logits = torch.cat([logits, bl], 1)
        return torch.cat([logits, g], 1)


class _Slice(nn.Module):
    def __init__(self, a, b=None):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, f):
        return f[:, self.a:self.b]


class GridNet(nn.Module):
    """Encoder -> cell logits (policy) and a value head on the context; used by REINFORCE."""

    def __init__(self, in_ch: int, channels=None, residual: bool = False, beta0: float = 5.0, grid_shape=(ROWS, COLS),
                 kappa0: float = 1.0):
        super().__init__()
        self.enc = GridEncoder(in_ch, channels=channels, residual=residual, beta0=beta0, grid_shape=grid_shape,
                               kappa0=kappa0)
        n = self.enc.n_actions
        self.v = nn.Sequential(_Slice(n), nn.Linear(self.enc.out_dim - n, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, mask=None):
        f = self.enc(x)
        logits = f[:, : self.enc.n_actions]
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits, self.v(f).squeeze(1)


def sb3_policy_kwargs(cfg: "RLConfig") -> dict:
    """MaskablePPO policy with the same encoder: logits = the encoder's cell scores, value = same head as GridNet."""
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    class GridExtractor(BaseFeaturesExtractor):
        def __init__(self, observation_space, channels=None, residual=False, beta0=5.0, kappa0=1.0):
            enc = GridEncoder(observation_space.shape[0], channels=channels, residual=residual, beta0=beta0,
                              grid_shape=observation_space.shape[1:], kappa0=kappa0)
            super().__init__(observation_space, enc.out_dim)
            self.enc = enc

        def forward(self, obs):
            return self.enc(obs)

    # ortho_init off: PyTorch default init as in GridNet (and it would overwrite the zero-init of the residual head)
    return {"features_extractor_class": GridExtractor, "net_arch": [], "share_features_extractor": True, "ortho_init": False,
            "features_extractor_kwargs": {"channels": tuple(cfg.channels), "residual": cfg.residual, "beta0": cfg.beta0,
                                          "kappa0": getattr(cfg, "kappa0", 1.0)}}


def sb3_policy_class():
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

    class GridPolicy(MaskableActorCriticPolicy):
        def _build(self, lr_schedule):
            super()._build(lr_schedule)
            n = self.features_extractor.enc.n_actions
            fd = self.features_extractor.features_dim
            self.action_net = _Slice(0, n)
            self.value_net = nn.Sequential(_Slice(n), nn.Linear(fd - n, 64), nn.ReLU(), nn.Linear(64, 1))
            self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    return GridPolicy


# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------


def level_battery(data: EpisodeData, level: int) -> float:
    """Battery of a level (lawnmower cell count) on the episodes' own grid."""
    return lawnmower_battery(level, rows=data.prior_logit.shape[1], cols=data.prior_logit.shape[2])


def make_env(data: EpisodeData, idx, cfg: RLConfig, belief: BeliefModel, battery=None, seed=None, augment=None):
    """Training env (battery drawn from the levels) or, with battery=..., an evaluation env at one level."""
    batteries = [level_battery(data, L) for L in cfg.levels]
    return SearchEnv(data, battery=battery, indices=idx, detector=cfg.detector, belief=belief,
                     channels=cfg.channels, step_penalty=0.0, reward_mode="share",
                     augment=cfg.augment if augment is None else augment,
                     battery_choices=None if battery is not None else batteries, budget_scale=max(batteries),
                     seed=seed, tau=getattr(cfg, "tau", None), move_rate=getattr(cfg, "move_rate", 0.0),
                     found_aware=getattr(cfg, "found_aware", False), scan_cost=getattr(cfg, "scan_cost", None))


def episode_indices(data: EpisodeData, folds, include_empty=False) -> np.ndarray:
    m = np.isin(data.fold, list(folds))
    if not include_empty:
        m &= data.n_people > 0
    return np.flatnonzero(m)


# ---------------------------------------------------------------------------
# Policies usable by sar.baselines.evaluate (same evaluation path as the baselines)
# ---------------------------------------------------------------------------


class TorchPolicy:
    """Greedy (argmax) action of a GridNet; deterministic evaluation."""

    def __init__(self, net: GridNet, name="reinforce"):
        self.net, self.name = net.eval(), name

    @torch.no_grad()
    def __call__(self, env):
        x = torch.as_tensor(env._obs()[None])
        m = torch.as_tensor(env.action_masks()[None])
        return int(self.net(x, m)[0].argmax(1).item())


class SB3Policy:
    def __init__(self, model, name="ppo"):
        self.model, self.name = model, name

    def __call__(self, env):
        a, _ = self.model.predict(env._obs(), action_masks=env.action_masks(), deterministic=True)
        return int(a)


def evaluate_policy(policy, data, idx, cfg: RLConfig, belief, levels=None, flips=(0,)):
    from sar.baselines import evaluate

    rows = []
    for L in levels or cfg.levels:
        env = make_env(data, idx, cfg, belief, battery=level_battery(data, L), augment=False)
        rows += [{**r, "level": L} for r in evaluate(env, policy, idx, flips=flips)]
    return rows


def mean_share(rows) -> float:
    """Mean of the world's score over photos with people: share found, or the survival-weighted share (tau set)."""
    key = "survival" if rows and "survival" in rows[0] else "share_found"
    v = [r[key] for r in rows if r["n_people"] > 0]
    return float(np.mean(v)) if v else float("nan")


# ---------------------------------------------------------------------------
# REINFORCE (hand-written)
# ---------------------------------------------------------------------------


def train_reinforce(data, train_idx, cfg: RLConfig, belief, on_eval=None, log=print):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    envs = [make_env(data, train_idx, cfg, belief, seed=cfg.seed * 1000 + k) for k in range(cfg.n_envs)]
    net = GridNet(len(cfg.channels), cfg.channels, cfg.residual, cfg.beta0, data.prior_logit.shape[1:], cfg.kappa0)
    cfg.extra["grid_shape"] = list(data.prior_logit.shape[1:])
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    steps, next_eval, history = 0, cfg.eval_every, []
    while steps < cfg.steps:
        # collect episodes_per_update episodes, running n_envs in lockstep
        buf_obs, buf_mask, buf_act, buf_ret, buf_ep = [], [], [], [], []
        n_done = 0
        while n_done < cfg.episodes_per_update:
            obs = [e.reset(seed=int(rng.integers(1 << 31)))[0] for e in envs]
            alive = np.ones(len(envs), bool)
            traj = [[] for _ in envs]  # (obs, mask, action, reward)
            while alive.any():
                ii = np.flatnonzero(alive)
                masks = np.stack([envs[i].action_masks() for i in ii])
                with torch.no_grad():
                    logits, _ = net(torch.as_tensor(np.stack([obs[i] for i in ii])), torch.as_tensor(masks))
                    acts = torch.distributions.Categorical(logits=logits).sample().numpy()
                for k, i in enumerate(ii):
                    o2, r, term, _, _ = envs[i].step(int(acts[k]))
                    traj[i].append((obs[i], masks[k], int(acts[k]), r))
                    obs[i] = o2
                    if term:
                        alive[i] = False
            for t in traj:
                g, rets = 0.0, []
                for (_, _, _, r) in reversed(t):
                    g = r + cfg.gamma * g
                    rets.append(g)
                rets.reverse()
                for (o, m, a, _), G in zip(t, rets):
                    buf_obs.append(o); buf_mask.append(m); buf_act.append(a); buf_ret.append(G); buf_ep.append(n_done)
                steps += len(t)
                n_done += 1
        x = torch.as_tensor(np.stack(buf_obs))
        m = torch.as_tensor(np.stack(buf_mask))
        a = torch.as_tensor(np.array(buf_act))
        G = torch.as_tensor(np.array(buf_ret, np.float32))
        logits, v = net(x, m)
        dist = torch.distributions.Categorical(logits=logits)
        adv = (G - v.detach())
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        loss = -(dist.log_prob(a) * adv).mean() - cfg.ent_coef * dist.entropy().mean() + cfg.vf_coef * ((v - G) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        if steps >= next_eval or steps >= cfg.steps:
            next_eval += cfg.eval_every
            if on_eval is not None:
                history.append({"steps": steps, **on_eval(TorchPolicy(net))})
                log(f"    [reinforce] {steps:>8d} steps  " + "  ".join(f"{k} {v:.3f}" for k, v in history[-1].items() if k != "steps"))
    return net, history


# ---------------------------------------------------------------------------
# PPO (sb3-contrib)
# ---------------------------------------------------------------------------


def train_ppo(data, train_idx, cfg: RLConfig, belief, on_eval=None, log=print):
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    venv = DummyVecEnv([(lambda k=k: make_env(data, train_idx, cfg, belief, seed=cfg.seed * 1000 + k))
                        for k in range(cfg.n_envs)])
    model = MaskablePPO(sb3_policy_class(), venv, learning_rate=cfg.lr, n_steps=cfg.n_steps, batch_size=cfg.batch_size,
                        n_epochs=cfg.n_epochs, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, clip_range=cfg.clip_range,
                        ent_coef=cfg.ent_coef, seed=cfg.seed, verbose=0, device="cpu",
                        policy_kwargs=sb3_policy_kwargs(cfg))
    if cfg.init_from:  # warm start: the policy encoder (cell logits) from a GridNet, e.g. distilled from a planner
        sd = torch.load(cfg.init_from, map_location="cpu")
        enc = {k[len("enc."):]: v for k, v in sd.items() if k.startswith("enc.")}
        model.policy.features_extractor.enc.load_state_dict(enc)
        log(f"    [ppo] encoder initialised from {cfg.init_from}")
    history = []

    class Eval(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next = cfg.eval_every

        def _on_step(self):
            if on_eval is not None and self.num_timesteps >= self.next:
                self.next += cfg.eval_every
                history.append({"steps": int(self.num_timesteps), **on_eval(SB3Policy(self.model))})
                log(f"    [ppo] {self.num_timesteps:>8d} steps  " + "  ".join(f"{k} {v:.3f}" for k, v in history[-1].items() if k != "steps"))
            return True

    model.learn(total_timesteps=cfg.steps, callback=Eval())
    if on_eval is not None and (not history or history[-1]["steps"] < model.num_timesteps):
        history.append({"steps": int(model.num_timesteps), **on_eval(SB3Policy(model))})
    return model, history


# ---------------------------------------------------------------------------
# One run = one (config, held-out fold, seed)
# ---------------------------------------------------------------------------


def run(data: EpisodeData, cfg: RLConfig, eval_fold: int, out: Path, train_folds=None, log=print) -> dict:
    """Train on train_folds (default: all folds except eval_fold), evaluate on eval_fold.

    The belief model is fitted on the training folds' labels only. Learning curves track the
    share found on a fixed sample of training photos and of eval_fold photos (both at all levels);
    the final policy is the last one (no checkpoint selection on eval_fold).
    Writes out/{config.json, history.json, episodes.csv.gz, model}; returns the summary.
    """
    import pandas as pd

    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folds = sorted(set(np.unique(data.fold).tolist()))
    train_folds = [f for f in folds if f != eval_fold] if train_folds is None else list(train_folds)
    tr = episode_indices(data, train_folds, cfg.include_empty)
    ev = episode_indices(data, [eval_fold], include_empty=False)
    if "eval_groupings" in data.meta:  # photo mosaics (05b): score only the fixed evaluation groupings
        ev = ev[np.isin(np.char.partition(data.ids[ev].astype(str), ":")[:, 0],
                        [f"g{g}" for g in data.meta["eval_groupings"]])]
    belief = BeliefModel.fit(data.cell_people[np.isin(data.fold, train_folds)])
    rng = np.random.default_rng(1234)
    tr_s = rng.choice(episode_indices(data, train_folds), size=min(cfg.eval_photos, len(tr)), replace=False)
    ev_s = rng.choice(ev, size=min(cfg.eval_photos, len(ev)), replace=False)

    def on_eval(policy):
        return {"train_share": mean_share(evaluate_policy(policy, data, tr_s, cfg, belief)),
                "eval_share": mean_share(evaluate_policy(policy, data, ev_s, cfg, belief))}

    t0 = time.time()
    log(f"  [{cfg.algo}] eval fold {eval_fold} seed {cfg.seed}: train {len(tr)} photos (folds {train_folds}), "
        f"eval {len(ev)} photos, {cfg.steps} steps")
    if cfg.algo == "ppo":
        model, hist = train_ppo(data, tr, cfg, belief, on_eval, log)
        policy = SB3Policy(model)
        model.save(out / "model.zip")
    elif cfg.algo == "reinforce":
        net, hist = train_reinforce(data, tr, cfg, belief, on_eval, log)
        policy = TorchPolicy(net)
        torch.save(net.state_dict(), out / "model.pt")
    else:
        raise ValueError(cfg.algo)
    rows = evaluate_policy(policy, data, ev, cfg, belief)
    df = pd.DataFrame(rows)
    df["path"] = df.path.map(lambda p: " ".join(map(str, p)))
    df["find_battery"] = df.find_battery.map(lambda p: " ".join(f"{x:.3f}" for x in p))
    df.to_csv(out / "episodes.csv.gz", index=False)
    summ = {"eval_fold": eval_fold, "train_folds": train_folds, "seed": cfg.seed, "algo": cfg.algo,
            "minutes": (time.time() - t0) / 60,
            "share_by_level": {int(L): float(g.share_found.mean()) for L, g in df[df.n_people > 0].groupby("level")},
            **({"survival_by_level": {int(L): float(g.survival.mean()) for L, g in df[df.n_people > 0].groupby("level")}}
               if "survival" in df else {}),
            "final_train_share": hist[-1]["train_share"] if hist else None,
            "final_eval_share": hist[-1]["eval_share"] if hist else None}
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1, default=list) + "\n")
    (out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    log(f"  -> {out.name}: share found " + "  ".join(f"L{k} {v:.3f}" for k, v in summ["share_by_level"].items())
        + f"  ({summ['minutes']:.1f} min)")
    return summ


def load_policy(run_dir: Path, data_channels=None):
    """Rebuild the trained policy of a run directory (for figures and the demo)."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    if cfg["algo"] == "ppo":
        from sb3_contrib import MaskablePPO

        return SB3Policy(MaskablePPO.load(run_dir / "model.zip", device="cpu")), cfg
    net = GridNet(len(cfg["channels"]), cfg["channels"], cfg.get("residual", False), cfg.get("beta0", 5.0),
                  cfg.get("extra", {}).get("grid_shape", (ROWS, COLS)), cfg.get("kappa0", 1.0))
    net.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return TorchPolicy(net), cfg


assert set(RL_CHANNELS) <= set(ALL_CHANNELS)

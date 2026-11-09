import numpy as np
import pytest

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from sar.baselines import GreedyPosterior, RolloutPolicy, evaluate  # noqa: E402
from sar.env import BeliefModel, SearchEnv, lawnmower_battery, synthetic_episodes  # noqa: E402
from sar.rl import (RL_CHANNELS, GridNet, RLConfig, TorchPolicy, episode_indices, evaluate_policy, make_env,  # noqa: E402
                    mean_share, run)


@pytest.fixture(scope="module")
def data():
    return synthetic_episodes(120, seed=3)


def test_multi_budget_env_and_share_reward(data):
    cfg = RLConfig(detector="cnn")
    idx = episode_indices(data, range(5))
    env = make_env(data, idx, cfg, BeliefModel.fit(data.cell_people), seed=0)
    seen = set()
    for _ in range(30):
        obs, _ = env.reset()
        seen.add(round(env.battery0, 3))
        b = obs[RL_CHANNELS.index("budget")]
        assert np.allclose(b, env.battery0 / lawnmower_battery(32))
    assert len(seen) == 3  # all three levels drawn
    # share reward: the return of an oracle-detector episode = share found
    cfg = RLConfig(detector="oracle")
    env = make_env(data, idx, cfg, BeliefModel(), battery=lawnmower_battery(32), augment=False)
    for i in idx[:10]:
        env.reset(options={"index": int(i)})
        ret, done = 0.0, False
        while not done:
            a = int(np.flatnonzero(env.action_masks())[0])
            _, r, done, _, _ = env.step(a)
            ret += r
        assert ret == pytest.approx(env.found.mean())


def test_eval_env_budget_plane_matches_training(data):
    cfg = RLConfig()
    idx = episode_indices(data, range(5))
    tr = make_env(data, idx, cfg, BeliefModel(), seed=0)
    ev = make_env(data, idx, cfg, BeliefModel(), battery=lawnmower_battery(16), augment=False)
    tr.reset(options={"index": int(idx[0]), "battery": lawnmower_battery(16), "flip": 0})
    ev.reset(options={"index": int(idx[0])})
    assert np.allclose(tr._obs(), ev._obs())


def test_gridnet_masks():
    net = GridNet(len(RL_CHANNELS))
    x = torch.randn(2, len(RL_CHANNELS), 6, 8)
    m = torch.ones(2, 48, dtype=torch.bool)
    m[0, :47] = False
    logits, v = net(x, m)
    assert logits.shape == (2, 48) and v.shape == (2,)
    assert logits[0].argmax().item() == 47


def test_rollout_respects_mask_and_is_not_worse_than_base(data):
    idx = np.flatnonzero(data.n_people > 0)
    env = SearchEnv(data, battery=lawnmower_battery(16), detector="cnn", belief=BeliefModel.fit(data.cell_people))
    base = np.mean([r["share_found"] for r in evaluate(env, GreedyPosterior(), idx)])
    roll = np.mean([r["share_found"] for r in evaluate(env, RolloutPolicy(), idx)])
    assert roll >= base - 0.02
    vis = SearchEnv(data, budget_mode="visits", max_visits=8, detector="cnn", belief=BeliefModel.fit(data.cell_people))
    assert all(r["visits"] == 8 for r in evaluate(vis, RolloutPolicy(), idx[:20]))


@pytest.mark.parametrize("algo", ["reinforce", "ppo"])
def test_training_smoke(data, tmp_path, algo):
    pytest.importorskip("sb3_contrib")
    cfg = RLConfig(algo=algo, steps=1200, n_envs=2, n_steps=128, batch_size=64, episodes_per_update=8,
                   eval_every=600, eval_photos=10)
    s = run(data, cfg, eval_fold=0, out=tmp_path / algo, log=lambda *a: None)
    assert set(s["share_by_level"]) == {16, 24, 32}
    assert (tmp_path / algo / "episodes.csv.gz").exists() and (tmp_path / algo / "history.json").exists()
    from sar.rl import load_policy

    pol, _ = load_policy(tmp_path / algo)
    ev = episode_indices(data, [0])
    rows = evaluate_policy(pol, data, ev, cfg, BeliefModel.fit(data.cell_people[data.fold != 0]), levels=(16,))
    assert 0 <= mean_share(rows) <= 1


def test_torch_policy_valid_actions(data):
    cfg = RLConfig()
    idx = episode_indices(data, range(5))
    env = make_env(data, idx, cfg, BeliefModel(), battery=lawnmower_battery(24), augment=False)
    pol = TorchPolicy(GridNet(len(cfg.channels)))
    for r in evaluate(env, pol, idx[:15]):
        assert len(set(r["path"])) == len(r["path"])


def test_holm_and_paired():
    import pandas as pd

    from sar.rl_eval import holm, paired_vs_baselines

    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    rl = pd.DataFrame({"image_id": list("abcd"), "level": 16, "share_found": [1.0, 0.5, 0.5, 1.0]})
    base = pd.DataFrame({"image_id": list("abcd"), "level": 16, "share_found": [0.5, 0.5, 0.0, 1.0],
                         "policy": "g", "n_people": 2})
    t = paired_vs_baselines(rl, base, ["g"], [16], n_boot=200)
    assert t.iloc[0]["diff"] == pytest.approx(0.25) and t.iloc[0].wins == 2 and t.iloc[0].ties == 2


def _with_pixels(data, seed=0):
    from sar.env import COLS, PIX, ROWS

    d = data.subset(np.arange(len(data)))
    d.pixels = np.random.default_rng(seed).integers(0, 256, (len(d), ROWS * PIX, COLS * PIX, 3), dtype=np.uint8)
    return d


def test_pixel_planes_layout_and_flip(data):
    from sar.env import PIX_PLANES
    from sar.rl import WITH_PIXELS

    d = _with_pixels(data)
    env = SearchEnv(d, battery=lawnmower_battery(24), channels=WITH_PIXELS, belief=BeliefModel())
    obs, _ = env.reset(options={"index": 3, "flip": 0})
    assert obs.shape == (len(WITH_PIXELS) - 1 + PIX_PLANES, 6, 8)
    img = torch.nn.PixelShuffle(16)(torch.from_numpy(obs[None, len(WITH_PIXELS) - 1:]))[0].numpy()
    assert np.allclose(img, d.pixels[3].transpose(2, 0, 1) / 255.0, atol=1e-6)  # inverse of PixelShuffle
    for flip, ax in ((1, (-1,)), (2, (-2,)), (3, (-2, -1))):  # image flips with the grid
        o, _ = env.reset(options={"index": 3, "flip": flip})
        im = torch.nn.PixelShuffle(16)(torch.from_numpy(o[None, len(WITH_PIXELS) - 1:]))[0].numpy()
        assert np.allclose(im, np.flip(img, ax))
        assert np.allclose(o[0], np.flip(obs[0], ax))  # prior plane flips the same way


def test_pixel_residual_net_starts_as_greedy(data):
    from sar.rl import WITH_PIXELS

    d = _with_pixels(data)
    env = SearchEnv(d, battery=lawnmower_battery(24), channels=WITH_PIXELS, belief=BeliefModel())
    obs, _ = env.reset(options={"index": 5})
    net_px = GridNet(len(WITH_PIXELS), WITH_PIXELS, residual=True)
    net = GridNet(len(RL_CHANNELS), RL_CHANNELS, residual=True)
    x = torch.from_numpy(obs[None])
    lp, _ = net_px(x)
    l0, _ = net(x[:, : len(RL_CHANNELS)])
    assert torch.allclose(lp, l0, atol=1e-5)  # zero-init correction: identical greedy start, pixels or not


def test_pixel_training_smoke(data, tmp_path):
    pytest.importorskip("sb3_contrib")
    from sar.rl import WITH_PIXELS, load_policy

    d = _with_pixels(data)
    cfg = RLConfig(algo="ppo", steps=600, n_envs=2, n_steps=128, batch_size=64, eval_every=300, eval_photos=8,
                   channels=WITH_PIXELS)
    s = run(d, cfg, eval_fold=0, out=tmp_path / "px", log=lambda *a: None)
    assert set(s["share_by_level"]) == {16, 24, 32}
    pol, _ = load_policy(tmp_path / "px")
    rows = evaluate_policy(pol, d, episode_indices(d, [0])[:5], cfg, BeliefModel(), levels=(16,))
    assert 0 <= mean_share(rows) <= 1

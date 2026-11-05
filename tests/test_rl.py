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

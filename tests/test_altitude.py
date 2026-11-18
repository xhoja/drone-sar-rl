"""Altitude action (v3 extension C, notebook 06d): block scans in the search environment and the agents."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from sar.baselines import GreedyPosterior, OraclePolicy, RolloutPolicy, ScanFirst, ScanGreedy, block_mass, evaluate  # noqa: E402
from sar.env import BeliefModel, SearchEnv, grid, lawnmower_battery, synthetic_episodes  # noqa: E402
from sar.rl import WITH_SCANS, GridNet, RLConfig, TorchPolicy, episode_indices, make_env, run  # noqa: E402


def _with_blocks(data, seed=0):
    """Synthetic block-detector logits: informative about whether the 2x2 block holds a person."""
    rng = np.random.default_rng(seed)
    has = data.cell_people > 0
    blk = has.reshape(len(data), 3, 2, 4, 2).any(axis=(2, 4))
    data.block_cal_logit = (rng.normal(-2.5, 1.0, blk.shape) + 4.0 * blk).astype(np.float32)
    return data


@pytest.fixture(scope="module")
def data():
    return _with_blocks(synthetic_episodes(120, seed=5))


def _env(data, scan_cost=2.0, **kw):
    return SearchEnv(data, battery=lawnmower_battery(24), belief=BeliefModel.fit(data.cell_people), scan_cost=scan_cost,
                     seed=0, **kw)


def test_block_geometry():
    g = grid(6, 8)
    assert g.nb == 12 and g.block_cells.shape == (12, 4)
    assert sorted(g.block_cells.ravel().tolist()) == list(range(48))
    assert np.allclose(g.block_centres[0], (0.5, 0.5)) and np.allclose(g.block_centres[11], (4.5, 6.5))
    assert g.block_of[9] == 0 and g.block_of[47] == 11  # cell (1, 1) in block 0, cell (5, 7) in block 11
    assert grid(5, 8).nb == 0


def test_block_base_rate_fit(data):
    bm = BeliefModel.fit(data.cell_people)
    blk = (data.cell_people > 0).reshape(len(data), 3, 2, 4, 2).any(axis=(2, 4))
    assert np.isclose(bm.block_base_rate, blk.mean())


def test_block_update_is_bayes():
    bm = BeliefModel(block_base_rate=0.2)
    b = np.array([0.1, 0.3, 0.05, 0.2])
    for q in (0.05, 0.2, 0.9):
        post = b.copy()
        bm.update_block(post, np.arange(4), q)
        # brute force over the 16 joint states, cells independent, evidence depends on "block occupied" only
        lr = (q / (1 - q)) / (0.2 / 0.8)
        states = np.array(np.meshgrid(*[[0, 1]] * 4, indexing="ij")).reshape(4, -1).T
        pr = np.prod(np.where(states, b, 1 - b), axis=1) * np.where(states.any(1), lr, 1.0)
        assert np.allclose(post, (pr[:, None] * states).sum(0) / pr.sum())
    neutral = b.copy()
    bm.update_block(neutral, np.arange(4), 0.2)  # q = base rate: no evidence
    assert np.allclose(neutral, b)


def test_scan_step_cost_position_and_no_finds(data):
    env = _env(data, scan_cost=2.0)
    assert env.action_space.n == 60
    i = int(np.flatnonzero(data.n_people > 0)[0])
    env.reset(options={"index": i})
    m = env.action_masks()
    assert m.shape == (60,) and m[48:].any()
    b0, cost = env.belief.copy(), env.scan_costs()[0]
    assert np.isclose(cost, 2.0 + np.hypot(1.0, 1.0))  # hover + flight from (-0.5, -0.5) to (0.5, 0.5)
    obs, r, done, _, info = env.step(48)
    assert np.isclose(env.battery, env.battery0 - cost) and env.pos == (0.5, 0.5)
    assert info["found"] == 0 and r == pytest.approx(-env.step_penalty)
    assert not env.action_masks()[48]  # each block once
    assert not np.allclose(env.belief[grid().block_cells[0]], b0[grid().block_cells[0]])
    others = np.setdiff1d(np.arange(48), grid().block_cells[0])
    assert np.allclose(env.belief[others], b0[others])
    # observation planes
    ch = list(WITH_SCANS)
    env2 = _env(data, channels=WITH_SCANS)
    env2.reset(options={"index": i})
    o, *_ = env2.step(48)
    assert o.shape == (len(ch), 6, 8)
    assert o[ch.index("scanned")][:2, :2].all() and o[ch.index("scanned")].sum() == 4
    assert np.allclose(o[ch.index("position")][:2, :2], 0.25)
    assert np.isclose(o[ch.index("scan_q")][0, 0], env2.bq[0])
    s = env2.summary()
    assert s["scans"] == 1 and s["visits"] == 0 and np.isclose(s["scan_battery"], cost)


def test_scans_masked_when_no_visit_left_and_episode_ends(data):
    env = _env(data, scan_cost=1.0)
    env.reset(options={"index": 0})
    rng = np.random.default_rng(0)
    done, steps = False, 0
    while not done:
        m = env.action_masks()
        assert m[:48].any()  # the episode ends as soon as no low visit is affordable
        _, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(m))))
        steps += 1
    assert not env.visit_mask().any() and not env.action_masks().any()
    assert env.battery >= -1e-9


def test_flip_moves_blocks_with_cells(data):
    env = _env(data)
    for flip in range(4):
        env.reset(options={"index": 3, "flip": flip})
        bq = env.bq.reshape(3, 4)
        z = 1 / (1 + np.exp(-data.block_cal_logit[3].astype(np.float64)))
        ref = {0: z, 1: z[:, ::-1], 2: z[::-1], 3: z[::-1, ::-1]}[flip]
        assert np.allclose(bq, ref)


def test_rules_valid_and_kappa0_is_greedy(data):
    idx = np.flatnonzero(data.n_people > 0)[:25]
    env = _env(data)
    g = evaluate(env, GreedyPosterior(), idx)
    k0 = evaluate(env, ScanGreedy(0.0), idx)
    assert [r["path"] for r in g] == [r["path"] for r in k0]
    for pol in (ScanGreedy(1.0), ScanFirst(3), OraclePolicy(), RolloutPolicy()):
        rows = evaluate(env, pol, idx)
        assert all(0 <= r["share_found"] <= 1 for r in rows)
    assert np.mean([r["scans"] for r in evaluate(env, ScanFirst(3), idx)]) > 0
    env.reset(options={"index": int(idx[0])})
    assert block_mass(env).shape == (12,) and (block_mass(env) >= 0).all()


def test_old_world_unchanged(data):
    env = SearchEnv(data, battery=lawnmower_battery(24), belief=BeliefModel.fit(data.cell_people))
    env.reset(options={"index": 0})
    assert env.action_space.n == 48 and env.action_masks().shape == (48,)
    with pytest.raises(ValueError):
        SearchEnv(data, battery=30, channels=WITH_SCANS)
    with pytest.raises(ValueError):
        SearchEnv(data, battery=30, scan_cost=2.0, move_rate=0.05)


def test_untrained_residual_net_scores_like_scan_greedy(data):
    cfg = RLConfig(channels=WITH_SCANS, scan_cost=1.0, kappa0=1.0)
    net = GridNet(len(WITH_SCANS), WITH_SCANS, residual=True, beta0=5.0, kappa0=1.0)
    pol = TorchPolicy(net)
    idx = np.flatnonzero(data.n_people > 0)[:20]
    env = make_env(data, idx, cfg, BeliefModel.fit(data.cell_people), battery=lawnmower_battery(24), augment=False)
    agree = n = 0
    rule = ScanGreedy(1.0)
    for i in idx:
        env.reset(options={"index": int(i)})
        done = False
        while not done:
            a, b = pol(env), rule(env)
            agree += a == b
            n += 1
            _, _, done, _, _ = env.step(a)
    assert agree / n > 0.9  # same scores up to the epsilons and the clipped cost planes


@pytest.mark.parametrize("algo", ["ppo", "reinforce"])
def test_training_smoke_with_scans(data, tmp_path, algo):
    cfg = RLConfig(algo=algo, channels=WITH_SCANS, scan_cost=2.0, kappa0=0.5, steps=1024, n_envs=2, n_steps=128,
                   batch_size=64, episodes_per_update=8, eval_every=512, eval_photos=5)
    s = run(data, cfg, 0, tmp_path / algo, log=lambda m: None)
    assert set(s["share_by_level"]) == {16, 24, 32}
    import pandas as pd

    ep = pd.read_csv(tmp_path / algo / "episodes.csv.gz")
    assert "scans" in ep
    assert episode_indices(data, [0]).size

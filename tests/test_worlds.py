"""Harder worlds of notebook 05b: photo mosaics (A1), time-critical reward (A2), moving people (A3)."""
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from sar.baselines import GreedyPosterior, LawnmowerPolicy, OraclePolicy, RolloutPolicy, run_episode  # noqa: E402
from sar.env import BeliefModel, SearchEnv, grid, lawnmower_battery, synthetic_episodes  # noqa: E402
from sar.worlds import make_mosaics, survival  # noqa: E402


def test_mosaic_tiles_photos_of_one_fold():
    d = synthetic_episodes(80, seed=1)
    d.det_thr[:] = np.array([d.det_thr[0]])  # one fold model, as the real folds
    m = make_mosaics(d, n_groupings=2, seed=0, eval_groupings=(0,))
    assert m.prior_logit.shape[1:] == (12, 16)
    pos = {str(i): k for k, i in enumerate(d.ids)}
    for j in range(len(m)):
        four = [pos[s] for s in m.meta["sources"][j]]
        assert len(set(d.fold[four])) == 1 and m.fold[j] == d.fold[four[0]]
        assert m.n_people[j] == d.n_people[four].sum()
        np.testing.assert_array_equal(m.cell_people[j][6:, 8:], d.cell_people[four[3]])
        np.testing.assert_array_equal(m.det_logit[j][:6, 8:], d.det_logit[four[1]])


def test_mosaic_env_and_policies_run():
    d = synthetic_episodes(60, seed=2)
    m = make_mosaics(d, n_groupings=1)
    env = SearchEnv(m, battery=lawnmower_battery(64, rows=12, cols=16), belief=BeliefModel.fit(m.cell_people))
    assert env.observation_space.shape[1:] == (12, 16) and env.action_space.n == 192
    i = int(np.flatnonzero(m.n_people > 0)[0])
    for pol in (LawnmowerPolicy(), GreedyPosterior(), RolloutPolicy(), OraclePolicy()):
        r = run_episode(env, pol, i)
        assert r["battery_used"] <= env.battery0 + 1e-9 and 0 <= r["share_found"] <= 1
    assert lawnmower_battery(16) == pytest.approx(lawnmower_battery(16, rows=6, cols=8))


def test_time_critical_reward_matches_survival():
    d = synthetic_episodes(30, seed=3)
    env = SearchEnv(d, battery=lawnmower_battery(32), detector="oracle", reward_mode="share", step_penalty=0.0, tau=25.0)
    i = int(np.flatnonzero(d.n_people > 0)[0])
    r = run_episode(env, OraclePolicy(), i)
    assert r["return"] == pytest.approx(r["survival"])
    assert r["survival"] == pytest.approx(survival(r["find_battery"], r["n_people"], 25.0))
    assert r["survival"] < r["share_found"]


def test_moving_people_keep_data_and_are_repeatable():
    d = synthetic_episodes(40, seed=4)
    before = d.person_cells.copy()
    env = SearchEnv(d, battery=lawnmower_battery(32), belief=BeliefModel.fit(d.cell_people), move_rate=0.3)
    i = int(np.flatnonzero(d.n_people > 0)[0])
    a, b = run_episode(env, GreedyPosterior(), i), run_episode(env, GreedyPosterior(), i)
    assert a["path"] == b["path"] and a["moves"] == b["moves"]
    np.testing.assert_array_equal(d.person_cells, before)
    assert a["moves"] > 0
    # revisits are allowed, only the current cell is masked
    env.reset(seed=0, options={"index": i})
    env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert not env.action_masks()[env.cur]


def test_walk_kernel_is_stochastic():
    W = grid(6, 8).walk
    np.testing.assert_allclose(W.sum(1), 1.0)


def test_found_aware_belief_resets_found_cells_only():
    d = synthetic_episodes(80, seed=4)
    bm = BeliefModel.fit(d.cell_people)
    i = int(np.flatnonzero(d.n_people > 0)[0])
    a = int(np.flatnonzero(d.person_cells[i, 0].ravel())[0])
    for fa in (False, True):
        env = SearchEnv(d, battery=60.0, belief=bm, detector="oracle", move_rate=0.05, found_aware=fa)
        env.reset(seed=0, options={"index": i})
        if not env.action_masks()[a]:
            continue
        env.step(a)
        if fa:
            assert env.belief[a] <= bm.base_rate + 1e-9  # explained: back to the base rate (then diffused)
        else:
            assert env.belief[a] > 0.5  # the found person keeps the cell's belief high
    # off by default and without moving people: identical episodes
    env0 = SearchEnv(d, battery=30.0, belief=bm)
    env1 = SearchEnv(d, battery=30.0, belief=bm, found_aware=True)
    for k in range(10):
        assert run_episode(env0, GreedyPosterior(), k)["path"] == run_episode(env1, GreedyPosterior(), k)["path"]

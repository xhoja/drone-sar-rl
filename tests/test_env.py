import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from sar.baselines import (GreedyDistance, GreedyOverview, GreedyPosterior, LawnmowerPolicy, OraclePolicy,  # noqa: E402
                           PriorPolicy, RandomPolicy, evaluate, found_curve, run_episode)
from sar.env import (CHANNELS, COLS, HOME, ROWS, BeliefModel, EpisodeData, SearchEnv, lawnmower_battery,  # noqa: E402
                     lawnmower_order, path_cost, person_cells_from_boxes, synthetic_episodes)


def one_photo(people_cells, det_fires=None, prior=None):
    """EpisodeData with one photo; people_cells: list of lists of (r, c) per person."""
    P = max(len(people_cells), 1)
    pc = np.zeros((1, P, ROWS, COLS), bool)
    for p, cells in enumerate(people_cells):
        for r, c in cells:
            pc[0, p, r, c] = True
    has = pc[0].any(0)
    fires = has if det_fires is None else det_fires
    det = np.where(fires, 3.0, -3.0)[None].astype(np.float32)
    pr = np.full((1, ROWS, COLS), -4.0, np.float32) if prior is None else prior[None].astype(np.float32)
    return EpisodeData(np.array(["x"]), np.array([0]), pr, det, det, np.array([0.0], np.float32), pc,
                       np.array([len(people_cells)]))


def test_lawnmower_geometry_and_battery_levels():
    o = lawnmower_order()
    assert len(set(o)) == ROWS * COLS and list(o[:9]) == [0, 1, 2, 3, 4, 5, 6, 7, 15]
    # 16 cells: launch -> (0,0) costs 1 + sqrt(0.5); 15 adjacent moves cost 2; return from (1,0)
    expect = 1 + np.hypot(0.5, 0.5) + 15 * 2 + np.hypot(1.5, 0.5)
    assert path_cost(o[:16]) == pytest.approx(expect)
    d = one_photo([[(5, 7)]])
    for n in (16, 24, 32):
        env = SearchEnv(d, battery=lawnmower_battery(n), detector="oracle")
        rec = run_episode(env, LawnmowerPolicy(), 0)
        assert rec["visits"] == n  # the battery level is defined by exactly this
    assert path_cost([]) == 0


def test_battery_mask_keeps_return_flight():
    d = one_photo([[(5, 7)]])
    env = SearchEnv(d, battery=6.0, detector="oracle")
    env.reset(options={"index": 0})
    m = env.action_masks()
    far = 5 * COLS + 7  # (5,7): 1 + dist + dist home > 6
    assert not m[far] and m[0]
    while env.action_masks().any():
        a = int(np.flatnonzero(env.action_masks())[-1])
        env.step(a)
        assert env.battery >= np.hypot(env.pos[0] - HOME[0], env.pos[1] - HOME[1]) - 1e-9
    with pytest.raises(ValueError):
        env.step(far)


def test_rewards_found_border_person_and_false_alarms():
    # person 0 spans (2,3)+(2,4); person 1 in (0,0); detector false alarm at (4,4), misses (0,0)
    fires = np.zeros((ROWS, COLS), bool)
    fires[2, 3] = fires[4, 4] = True
    d = one_photo([[(2, 3), (2, 4)], [(0, 0)]], det_fires=fires)
    env = SearchEnv(d, battery=100.0, step_penalty=0.0, fa_penalty=0.5)
    env.reset(options={"index": 0})
    _, r, *_ = env.step(0 * COLS + 0)  # person there but detector misses -> not found
    assert r == 0 and env.found.sum() == 0
    _, r, *_ = env.step(2 * COLS + 3)
    assert r == 1
    _, r, *_ = env.step(2 * COLS + 4)  # same person again: no double count; fires=False there anyway
    assert r == 0
    _, r, *_ = env.step(4 * COLS + 4)
    assert r == -0.5 and env.false_alarms == 1
    s = env.summary()
    assert s["found"] == 1 and s["share_found"] == 0.5 and s["first_find_visit"] == 2


def test_oracle_detector_and_visit_budget():
    d = one_photo([[(5, 7)], [(5, 6)]], det_fires=np.zeros((ROWS, COLS), bool))
    env = SearchEnv(d, detector="oracle", budget_mode="visits", max_visits=2)
    rec = run_episode(env, OraclePolicy(), 0)
    assert rec["found"] == 2 and rec["visits"] == 2
    env_cnn = SearchEnv(d, battery=100.0)
    assert run_episode(env_cnn, OraclePolicy(), 0)["found"] == 0  # CNN never fires: oracle cannot find


def test_flip_augmentation_is_consistent():
    prior = np.full((ROWS, COLS), -4.0)
    prior[0, 1] = 2.0
    d = one_photo([[(0, 1)]], prior=prior)
    env = SearchEnv(d, battery=200.0, augment=True, step_penalty=0)
    for flip, cell in ((0, (0, 1)), (1, (0, COLS - 2)), (2, (ROWS - 1, 1)), (3, (ROWS - 1, COLS - 2))):
        env.reset(options={"index": 0, "flip": flip})
        a = GreedyOverview()(env)
        assert divmod(a, COLS) == cell
        _, r, *_ = env.step(a)
        assert r == 1


def test_observation_space_and_gym_checker():
    from gymnasium.utils.env_checker import check_env

    d = synthetic_episodes(30, seed=1)
    env = SearchEnv(d, battery=lawnmower_battery(16), seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (len(CHANNELS), ROWS, COLS) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    check_env(env, skip_render_check=True)
    env2 = SearchEnv(d, battery=30.0, channels=("prior", "visited", "outcome"))
    assert env2.reset()[0].shape == (3, ROWS, COLS)
    with pytest.raises(ValueError):
        SearchEnv(d, battery=30.0, channels=("nope",))


def test_belief_model_fit_and_update():
    labels = np.zeros((50, ROWS, COLS))
    labels[:, 2, 2] = labels[:, 2, 3] = 1  # always pairs: strong positive lift
    bm = BeliefModel.fit(labels)
    assert bm.base_rate == pytest.approx(2 / 48) and bm.lift_pos > 1 > bm.lift_neg
    b = np.full(ROWS * COLS, 0.1)
    v = np.zeros(ROWS * COLS, bool)
    a = 2 * COLS + 2
    v[a] = True
    bm.update(b, v, a, q=0.99)
    assert b[a] > 0.9 and b[2 * COLS + 3] > 0.1 and b[0] == 0.1  # neighbour up, far cell unchanged
    b2 = np.full(ROWS * COLS, 0.1)
    bm.update(b2, v, a, q=0.001)
    assert b2[a] < 0.1 and b2[2 * COLS + 3] < 0.1


def test_baselines_ranking_on_synthetic_and_found_curve():
    d = synthetic_episodes(300, seed=0, quality=3.0)
    idx = np.flatnonzero(d.n_people > 0)
    env = SearchEnv(d, battery=lawnmower_battery(16), belief=BeliefModel.fit(d.cell_people))
    share = {}
    for pol in (RandomPolicy(0), LawnmowerPolicy(), PriorPolicy.centre_first(d.cell_people), GreedyOverview(),
                GreedyDistance(), GreedyPosterior(), OraclePolicy()):
        recs = evaluate(env, pol, idx)
        share[pol.name] = np.nanmean([r["share_found"] for r in recs])
        assert all(r["battery_used"] <= env.battery0 + 1e-9 for r in recs)
    assert share["oracle"] >= max(v for k, v in share.items() if k != "oracle") - 1e-9
    assert share["greedy_distance"] > share["random"] and share["greedy_posterior"] > share["lawnmower"]
    recs = evaluate(env, OraclePolicy(), idx[:20])
    curve = found_curve(recs, np.linspace(0, env.battery0, 11))
    assert np.all(np.diff(curve) >= -1e-12) and curve[0] == 0


def test_episode_data_roundtrip_and_person_cells(tmp_path):
    d = synthetic_episodes(20, seed=2)
    d.save(tmp_path / "e.npz")
    e = EpisodeData.load(tmp_path / "e.npz")
    assert (e.person_cells == d.person_cells).all() and (e.ids == d.ids).all() and e.meta == d.meta
    assert len(d.subset([1, 3])) == 2
    boxes = np.array([[470, 100, 520, 150], [10, 10, 30, 30]])
    pc = person_cells_from_boxes(boxes, 4000, 3000, n_slots=4)
    assert pc.shape == (4, ROWS, COLS) and pc[0, 0, 0] and pc[0, 0, 1] and pc[1, 0, 0] and not pc[2:].any()


def test_maskable_ppo_smoke():
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO

    d = synthetic_episodes(40, seed=3)
    env = SearchEnv(d, battery=lawnmower_battery(16), augment=True, seed=0)
    model = MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=1, seed=0, verbose=0)
    model.learn(128)
    obs, _ = env.reset(seed=1)
    a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    assert env.action_masks()[int(a)]

"""Planners and distillation of notebook 06c."""
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from sar.baselines import GreedyPosterior, run_episode  # noqa: E402
from sar.env import BeliefModel, SearchEnv, synthetic_episodes  # noqa: E402
from sar.planners import MCTSPlanner, RolloutMotion, Timed, detector_rates, make_planner  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return synthetic_episodes(60, seed=3)


@pytest.mark.parametrize("move", [0.0, 0.05])
def test_planners_take_valid_actions(data, move):
    bm = BeliefModel.fit(data.cell_people[data.fold != 0])
    env = SearchEnv(data, battery=40.0, belief=bm, move_rate=move, found_aware=bool(move))
    for pol in (RolloutMotion(), MCTSPlanner(sims=32, batch=8, top_k=6)):
        for i in range(4):
            r = run_episode(env, pol, i)  # SearchEnv.step raises on an invalid action
            assert r["visits"] >= 1 and r["battery_used"] <= 40.0 + 1e-6
            if not move:
                assert len(set(r["path"])) == len(r["path"])  # static world: no revisits


def test_mcts_with_one_candidate_and_timing(data):
    env = SearchEnv(data, battery=3.0, belief=BeliefModel(), move_rate=0.05, found_aware=True)
    t = Timed(MCTSPlanner(sims=16, batch=4))
    run_episode(env, t, 0)
    assert t.calls >= 1 and t.seconds >= 0


def test_detector_rates_use_other_folds(data):
    tpr, fpr = detector_rates(data, 0)
    assert 0 <= fpr < tpr <= 1
    assert detector_rates(data, 0, "oracle")[0] > 0.99


def test_make_planner_specs():
    assert make_planner("rollout_motion").name == "rollout_motion"
    m = make_planner("mcts:sims=64,c=0.3,top_k=None")
    assert m.name == "mcts_64_c0.3_kNone" and m.top_k is None and m.c == 0.3
    assert isinstance(make_planner("greedy_posterior"), GreedyPosterior)


def test_distill_runs_and_warm_starts_ppo(tmp_path, data):
    pytest.importorskip("sb3_contrib")
    from sar import distill
    from sar.rl import RLConfig, train_ppo

    cfg = RLConfig(algo="distill", move_rate=0.05, found_aware=True, eval_photos=10)
    s = distill.run(data, cfg, RolloutMotion(), eval_fold=0, out=tmp_path / "d", rounds=2, episodes=10, epochs=1,
                    log=lambda m: None)
    assert (tmp_path / "d" / "model.pt").exists() and set(s["share_by_level"]) == {16, 24, 32}
    ppo = RLConfig(algo="ppo", steps=256, n_envs=1, n_steps=128, batch_size=64, move_rate=0.05, found_aware=True,
                   init_from=str(tmp_path / "d" / "model.pt"))
    idx = np.flatnonzero(data.n_people > 0)
    model, _ = train_ppo(data, idx, ppo, BeliefModel.fit(data.cell_people), log=lambda m: None)
    sd = torch.load(tmp_path / "d" / "model.pt")
    np.testing.assert_allclose(model.policy.features_extractor.enc.log_beta.detach().numpy(), sd["enc.log_beta"].numpy(),
                               atol=0.05)  # warm-started (a few PPO steps move it only slightly)

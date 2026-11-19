"""Demo and GIF helpers (sar.viz): replays must equal the evaluated episodes, colours must be fixed at visit time."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("matplotlib")

from sar.baselines import GreedyPosterior, LawnmowerPolicy, run_episode  # noqa: E402
from sar.env import BeliefModel, SearchEnv, lawnmower_battery, synthetic_episodes  # noqa: E402
from sar.viz import advance, board_cell, record, render_board, start  # noqa: E402


def envs(move_rate=0.0, found_aware=False):
    d = synthetic_episodes(40, seed=3, quality=1.0, empty_frac=0.0)
    return d, SearchEnv(d, battery=lawnmower_battery(24), belief=BeliefModel.fit(d.cell_people),
                        move_rate=move_rate, found_aware=found_aware)


@pytest.mark.parametrize("move_rate", [0.0, 0.3])
def test_record_replays_the_evaluated_episode(move_rate):
    d, env = envs(move_rate, found_aware=move_rate > 0)
    for i in range(10):
        for pol in (LawnmowerPolicy(), GreedyPosterior()):
            frames, s = record(env, pol, i)
            ref = run_episode(env, pol, i)
            assert s["share_found"] == pytest.approx(ref["share_found"])
            assert frames[-1].found.sum() == round(ref["share_found"] * d.n_people[i])
            assert len(frames) - 1 == ref["visits"]


def test_colours_fixed_at_visit_time_when_people_move():
    d, env = envs(move_rate=0.5, found_aware=True)  # fast movers: people often step into old false-alarm cells
    for i in range(20):
        frames, _ = record(env, GreedyPosterior(), i)
        seen = {}
        for fr in frames:
            for a in np.flatnonzero(fr.visited & (fr.outcome > 0)):
                assert seen.setdefault(int(a), bool(fr.hit[a])) == bool(fr.hit[a])  # never changes colour
        last = frames[-1]
        assert not (last.hit & ~(last.visited & (last.outcome > 0))).any()  # green only where the detector fired


def test_play_steps_and_click_mapping():
    d, env = envs()
    fr, hit = start(env, 0)
    img = np.zeros((96, 128, 3), np.uint8)
    board = render_board(img, fr, env.g, env.battery0)
    H, W = board.shape[:2]
    R, C = env.g.shape
    for a in (0, C - 1, R * C - 1, 2 * C + 3):
        r, c = divmod(a, C)
        assert board_cell((c + 0.5) / C * W, (r + 0.5) / R * H, board.shape, env.g) == a
    a = int(np.flatnonzero(env.action_masks())[0])
    fr2, done = advance(env, a, hit)
    assert fr2.visited[a] and fr2.step == 1 and not done

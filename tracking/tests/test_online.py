import numpy as np

from balltrack.track.online import (CONFIRM, PINGPONG_FACTOR, OnlineTracker, track_range)


def c(u, v, value):
    return {"cam0": [u, v], "cam1": [u + 5.0, v], "X": [u / 100, v / 100, 1.0], "value": value}


def ball(k):
    return c(100.0 + 10 * k, 300.0, 0.6)


def near(out, cand, tol=1.0):
    return out is not None and abs(out["cam0"][0] - cand["cam0"][0]) < tol and abs(out["cam0"][1] - cand["cam0"][1]) < tol


def test_shoe_ping_pong_never_wins_and_is_penalised():
    shoe = c(600.0, 500.0, 0.9)                       # stationary, scores higher than the ball
    frames = {k: [ball(k)] + ([shoe] if k % 2 else []) for k in range(40)}
    tr = OnlineTracker()
    outs = {k: tr.step(k, frames[k]) for k in range(40)}
    assert all(outs[k] is None for k in range(CONFIRM - 1))      # trust has to be earned
    assert all(near(outs[k], ball(k)) for k in range(CONFIRM - 1, 40))
    shoe_track = min(tr.tracks, key=lambda t: np.linalg.norm(t.uv["cam0"] - np.array([600.0, 500.0])))
    assert shoe_track.penalty == PINGPONG_FACTOR


def test_single_far_blip_never_output():
    frames = {k: [ball(k)] for k in range(20)}
    frames[10] = [ball(10), c(700.0, 100.0, 0.99)]
    outs = track_range(frames, 0, 20)
    assert all(near(outs[k], ball(k)) for k in range(CONFIRM - 1, 20))


def test_reacquires_after_gap():
    new = lambda k: c(800.0 - 12 * k, 200.0, 0.7)
    frames = {k: [ball(k)] if k < 15 else [] if k < 25 else [new(k)] for k in range(40)}
    outs = track_range(frames, 0, 40)
    assert all(outs[k] is None for k in range(15, 25 + CONFIRM - 1))
    assert all(near(outs[k], new(k)) for k in range(25 + CONFIRM - 1, 40))


def test_real_ball_takes_over_from_weak_junk():
    junk = lambda k: c(500.0 + 0.5 * k, 450.0, 0.2)
    frames = {k: [junk(k)] + ([ball(k)] if k >= 10 else []) for k in range(40)}
    outs = track_range(frames, 0, 40)
    assert near(outs[5], junk(5))
    assert all(near(outs[k], ball(k)) for k in range(10 + CONFIRM - 1, 40))


def test_is_causal():
    rng = np.random.default_rng(0)
    frames = {k: [c(float(rng.uniform(0, 900)), float(rng.uniform(0, 600)), float(rng.uniform(0, 1)))
                  for _ in range(int(rng.integers(0, 4)))] + [ball(k)] for k in range(60)}
    full = track_range(frames, 0, 60)
    prefix = track_range({k: v for k, v in frames.items() if k < 30}, 0, 30)
    assert all(prefix[k] == full[k] for k in range(30))


def test_holds_through_a_missed_frame_instead_of_jumping():
    """The ball is missed for one frame; a confirmed stationary look-alike must not get it."""
    shoe = c(600.0, 500.0, 0.5)
    frames = {k: ([ball(k)] if k != 20 else []) + [shoe] for k in range(40)}
    outs = track_range(frames, 0, 40)
    assert outs[20] is None
    assert all(near(outs[k], ball(k)) for k in range(21, 40))


def test_pingpong_penalty_is_not_stuck_on_a_slow_ball():
    """Early on the ball sits still (e.g. before a serve) while junk ping-pongs with it, so the
    ball briefly looks less ball-like. Once it flies, the penalty must move to the junk."""
    def ball2(k):
        return c(300.0, 300.0, 0.3) if k < 8 else c(300.0 + 10 * (k - 8), 300.0, 0.3)
    junk = c(600.0, 500.0, 0.9)
    frames = {k: [ball2(k)] + ([junk] if k % 2 else []) for k in range(40)}
    outs = track_range(frames, 0, 40)
    assert all(near(outs[k], ball2(k)) for k in range(14, 40))


def _twin(k):
    """A second peak on the same close-up ball, 5 px off (a big ball can give two heatmap peaks)."""
    b = ball(k)
    return dict(b, cam0=[b["cam0"][0] + 5, b["cam0"][1]], cam1=[b["cam1"][0] + 5, b["cam1"][1]])


def test_twin_peaks_on_one_ball_do_not_blank_the_output():
    from balltrack.track.online import NET, Settings
    # both peaks for a while, then only one of them per frame, alternating
    frames = {k: [ball(k), _twin(k)] if k < 8 else [ball(k) if k % 2 else _twin(k)] for k in range(30)}
    merged = track_range(frames, 0, 30, settings=NET)
    assert all(merged[k] is not None for k in range(CONFIRM, 30))
    unmerged = track_range(frames, 0, 30, settings=Settings(**{**vars(NET), "merge_px": 0.0}))
    assert any(unmerged[k] is None for k in range(8, 30))       # the bug the merge fixes


def test_network_settings_track_its_weaker_scores():
    from balltrack.track.online import NET, RULES
    frames = {k: [c(100.0 + 10 * k, 300.0, 0.05)] for k in range(20)}   # a real ball at network scale
    assert all(v is None for v in track_range(frames, 0, 20, settings=RULES).values())
    out = track_range(frames, 0, 20, settings=NET)
    assert all(out[k] is not None for k in range(CONFIRM, 20))

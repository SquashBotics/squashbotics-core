import numpy as np

from courtloc.drops import LANDMARKS, find_drops, match_spots    # (puts the ball tracker on the path)


def _drop(spot, h=1.5, e=0.6, fps=114, noise=0.004, seed=0, offset=(0.02, -0.01)):
    rng = np.random.default_rng(seed)
    x, y = np.array(LANDMARKS[spot][:2]) + offset
    t_fall = np.sqrt(2 * (h - 0.02) / 9.81)
    v_up = e * 9.81 * t_fall
    ts = np.arange(-0.3, t_fall + 2 * v_up / 9.81, 1 / fps)
    z = np.where(ts < 0, h, np.where(ts < t_fall, h - 0.5 * 9.81 * np.clip(ts, 0, None) ** 2,
                                     0.02 + v_up * (ts - t_fall) - 0.5 * 9.81 * (ts - t_fall) ** 2))
    X = np.c_[np.full_like(ts, x), np.full_like(ts, y), z] + noise * rng.standard_normal((len(ts), 3))
    return ts, X


def test_finds_a_drop_its_spot_gravity_and_bounce():
    ts, X = _drop("T")
    d = match_spots(find_drops(ts, X))
    assert len(d) == 1
    assert d[0]["spot"] == "T" and abs(d[0]["error_cm"] - np.hypot(2, 1)) < 1.0
    assert abs(d[0]["g"] - 9.81) < 0.3 and abs(d[0]["height_m"] - 1.5) < 0.05
    assert abs(d[0]["restitution"] - 0.6) < 0.08


def test_a_shot_is_not_a_drop():
    ts, X = _drop("box_L_back_inner")
    X[:, 0] += 3.0 * (ts - ts[0])                           # moving sideways at 3 m/s
    assert find_drops(ts, X) == []


def test_given_order_names_the_spots():
    ts, X = _drop("short_L")
    d = match_spots(find_drops(ts, X), order=["short_R"])
    assert d[0]["spot"] == "short_R" and d[0]["error_cm"] > 600       # the user's word, not the nearest

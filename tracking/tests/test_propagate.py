import numpy as np
import pytest

from balltrack.physics.flight import simulate
from balltrack.predict.params import DEFAULTS
from balltrack.predict.propagate import propagate

P = {**DEFAULTS, "g": 9.81, "k": 0.0, "floor": {"e": 0.5, "grip": 0.6}, "side": {"e": 0.4, "grip": 0.7},
     "back": {"e": 0.3, "grip": 0.8}}


def test_without_bounces_it_is_the_flight_model():
    p, v = np.array([[3.0, 5.0, 1.5]]), np.array([[1.0, -4.0, 3.0]])
    out = propagate(p, v, 10.0, P, horizon=0.4)
    ref = simulate(p[0], v[0], out["t"] - 10.0, 9.81, 0.0)[0]
    assert np.abs(out["X"][0] - ref).max() < 1e-6 and out["events"] == [[]]


def test_floor_bounce_reverses_vz_by_restitution_and_scales_the_rest_by_grip():
    out = propagate(np.array([[3.0, 5.0, 1.0]]), np.array([[2.0, -1.0, 0.0]]), 0.0, P, horizon=0.6)
    (ev,) = out["events"][0]
    t_hit = np.sqrt(2 * 0.98 / 9.81)
    assert ev["surface"] == "floor" and ev["t"] == pytest.approx(t_hit, abs=1e-3)
    assert ev["X"][2] == pytest.approx(0.02, abs=1e-6)
    assert ev["v_out"][2] == pytest.approx(-0.5 * ev["v_in"][2], rel=1e-6)
    assert ev["v_out"][0] == pytest.approx(0.6 * 2.0, rel=1e-3) and ev["v_out"][1] == pytest.approx(-0.6, rel=1e-3)


def test_side_wall():
    out = propagate(np.array([[6.0, 5.0, 2.0]]), np.array([[5.0, -2.0, 0.0]]), 0.0, P, horizon=0.12)
    (ev,) = out["events"][0]
    assert ev["surface"] == "right" and ev["t"] == pytest.approx((6.38 - 6.0) / 5.0, abs=2e-3)   # centre 1 radius off
    assert ev["v_out"][0] == pytest.approx(-0.4 * ev["v_in"][0], rel=1e-6)


def test_stops_after_the_second_floor_bounce():
    out = propagate(np.array([[3.0, 5.0, 1.0]]), np.array([[0.5, -1.0, 0.0]]), 0.0, P, horizon=3.0)
    ev = out["events"][0]
    assert [e["surface"] for e in ev] == ["floor", "floor"]
    after, before = out["t"] > ev[1]["t"] + 0.01, out["t"] <= ev[1]["t"]
    assert np.isnan(out["X"][0][after]).all() and not np.isnan(out["X"][0][before]).any()


def test_batch_rows_are_independent():
    p = np.array([[3.0, 5.0, 1.0], [6.0, 5.0, 2.0]])
    v = np.array([[2.0, -1.0, 0.0], [5.0, -2.0, 0.0]])
    both = propagate(p, v, 0.0, P, horizon=0.5)
    for i in range(2):
        one = propagate(p[i:i + 1], v[i:i + 1], 0.0, P, horizon=0.5)
        assert np.allclose(both["X"][i], one["X"][0], equal_nan=True)
        assert [e["surface"] for e in both["events"][i]] == [e["surface"] for e in one["events"][0]]


def test_degenerate_rows_do_not_raise():
    """Draws can be NaN, start beyond a surface or not move: numpy semantics (NaN/inf), no
    exception, in the compiled path too (it would end the live predictor process)."""
    p = np.array([[3.0, 5.0, 1.0], [np.nan, 5.0, 1.0], [3.0, 5.0, 0.0], [-0.5, 5.0, 1.0], [-0.5, 5.0, 1.0]])
    v = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1e-300, 0.0, 0.0]])
    # (the last: beyond the left wall, moving out, but not along x within a step: 0 / 0)
    out = propagate(p, v, 0.0, P, horizon=0.3)
    assert np.isfinite(out["X"][0]).all()
    assert len(out["X"]) == len(p)

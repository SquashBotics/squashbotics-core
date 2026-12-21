import numpy as np

from balltrack.predict.engine import Prediction
from balltrack.predict.intercept import Robot, plan, travel_time


def _pred(t, X, events=()):
    return Prediction(0, 0.0, 5, {"t": 0.0, "X": [0, 0, 0]}, {"t": np.asarray(t, float), "X": np.asarray(X, float)},
                      list(events), None)


def test_travel_time_accelerates_then_cruises():
    r = Robot(v_max=2.0, a_max=4.0, reaction=0.1)
    assert travel_time(0.0, r) == 0.1
    assert np.isclose(travel_time(0.5, r), 0.1 + 2 * np.sqrt(0.5 / 4.0))    # still accelerating (d_acc = 1 m)
    assert np.isclose(travel_time(3.0, r), 0.1 + 3.0 / 2.0 + 2.0 / 4.0)     # cruising


def test_plan_picks_the_earliest_reachable_hittable_point():
    r = Robot(v_max=2.0, a_max=4.0, reaction=0.0, reach=0.0, z_lo=0.2, z_hi=1.0)
    t = np.linspace(0, 2, 201)
    X = np.column_stack([np.full_like(t, 3.0), np.full_like(t, 2.0), np.full_like(t, 0.5)])   # ball waits at (3, 2)
    X[t < 0.3, 2] = 2.0                                                                       # too high at first
    p = plan(_pred(t, X), 0.0, (0.0, 2.0), r)                                                 # robot 3 m away
    assert p["reachable"] and np.isclose(p["t"], travel_time(3.0, r), atol=0.011)
    assert np.allclose(p["go"], [3.0, 2.0])


def test_plan_stops_within_reach_and_ignores_after_the_second_floor_bounce():
    r = Robot(v_max=1.0, a_max=10.0, reaction=0.0, reach=0.5, z_lo=0.15, z_hi=1.2)
    t = np.linspace(0, 1, 101)
    X = np.column_stack([np.full_like(t, 4.0), np.full_like(t, 2.0), np.full_like(t, 0.5)])
    ev = [{"surface": "floor", "t": 0.2}, {"surface": "floor", "t": 0.4}]
    p = plan(_pred(t, X, ev), 0.0, (1.0, 2.0), r)
    assert p["t"] < 0.4 and not p["reachable"] and p["slack"] < 0                 # too far to get there in time
    assert np.allclose(p["go"], [3.5, 2.0])                                       # heads there, stopping 0.5 m short


def test_plan_none_when_nothing_is_hittable():
    t = np.linspace(0, 1, 11)
    X = np.column_stack([t, t, np.full_like(t, 3.0)])
    assert plan(_pred(t, X), 0.0, (0, 0), Robot()) is None

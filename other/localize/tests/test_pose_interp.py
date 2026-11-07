"""Poses between localizer fits interpolated between the fits (live._interpolated)."""
import numpy as np

from courtloc import live
from courtloc.camera import rodrigues


def _pose(i):
    R = rodrigues([0.0, 0.01 * i, 0.002 * i])          # steady turn
    return R, np.array([0.003 * i, 0.0, -0.002 * i])     # ...and drive


def test_between_fits_matches_steady_motion():
    t = lambda pair: pair / 114.0
    items = []
    for i in range(13):
        fit = i % live.POSE_EVERY == 0
        pose = _pose(i) if fit else (np.eye(3), np.zeros(3))    # (a deliberately bad prediction)
        items.append((i, i, None, None, pose))
    out = list(live._interpolated(iter(items), t))
    assert [o[0] for o in out] == list(range(13))               # every pair, in order
    for i, _, _, _, (R, tv) in out:
        Rt, tt = _pose(i)
        if i % live.POSE_EVERY == 0:
            assert np.array_equal(R, Rt) and np.array_equal(tv, tt), i    # fits pass through
        else:                                       # (first order: within a hair of the truth)
            assert np.abs(R - Rt).max() < 5e-5 and np.abs(tv - tt).max() < 1e-3, i


def test_a_failed_fit_leaves_the_predictions():
    t = lambda pair: pair / 114.0
    items = [(i, i, None, None, None if i == live.POSE_EVERY else _pose(i) if i % live.POSE_EVERY == 0 else "pred")
             for i in range(2 * live.POSE_EVERY + 1)]
    out = list(live._interpolated(iter(items), t))
    assert [o[0] for o in out] == list(range(len(items)))
    assert all(o[4] == "pred" for o in out if 0 < o[0] < 2 * live.POSE_EVERY and o[0] != live.POSE_EVERY)

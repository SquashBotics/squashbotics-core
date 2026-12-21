import numpy as np
import pytest

from balltrack.predict.engine import Frame, Predictor
from balltrack.predict.params import DEFAULTS
from rally import FPS, GRIP, REST, make_rally, real_cams

PARAMS = {**DEFAULTS, "g": 9.81, "k": 0.016, "floor": {"e": REST, "grip": GRIP}, "side": {"e": REST, "grip": GRIP},
          "back": {"e": REST, "grip": GRIP}}
WALL_K = 46.3                       # the rally's front-wall hit (pair); floor bounce at 140.5


@pytest.fixture(scope="module")
def rally():
    cams = real_cams()
    return cams, make_rally(cams)


def _frames(r, keep=lambda k: True):
    for i, k in enumerate(r["k"]):
        yield int(k), (Frame(int(k), float(r["t"][i]), {c: float(r["cam_t"][c][i]) for c in ("cam0", "cam1")},
                             {c: r["uv"][c][i] for c in ("cam0", "cam1")}, r["X"][i]) if keep(int(k)) else None)


@pytest.fixture(scope="module")
def run(rally):
    cams, r = rally
    pr = Predictor(cams, PARAMS, early=False)
    return {k: pr.update(k, f) for k, f in _frames(r)}


def _truth_floor(r):
    t, X, _ = next(i for i in r["impacts"] if i[2] == "floor")
    return t, np.asarray(X)


def test_nothing_before_the_wall_and_a_prediction_within_3_frames(run):
    assert all(run[k] is None for k in run if k < WALL_K)
    assert any(run[k] is not None for k in (47, 48, 49))


def test_landing_time_is_accurate_early_and_its_stated_spread_is_honest(run, rally):
    """Before the side-wall bounce is seen, the landing point's depth (toward the cameras) can't
    be pinned to 0.15 m, but its time can, and the stated spread must cover the actual error."""
    _, r = rally
    t_floor, X_floor = _truth_floor(r)
    ps = [p for k, p in run.items() if p is not None and p.landing and p.landing["sd_m"] and p.n_post >= 10 and k < 69]
    assert len(ps) >= 8
    dt = np.array([abs(p.landing["t"] - t_floor) for p in ps])
    assert dt.max() < 0.035                                    # ~3 frames
    err = np.array([np.linalg.norm(np.array(p.landing["X"][:2]) - X_floor[:2]) for p in ps])
    assert np.mean(err <= 2.5 * np.array([p.landing["sd_m"] for p in ps])) >= 0.9
    assert np.mean(dt <= 2.5 * np.array([p.landing["sd_t"] for p in ps])) >= 0.9


def test_landing_error_shrinks_as_the_rally_goes_on(run, rally):
    _, r = rally
    _, X_floor = _truth_floor(r)
    err = lambda ks: np.median([np.linalg.norm(np.array(run[k].landing["X"][:2]) - X_floor[:2]) for k in ks
                                if run[k] is not None and run[k].landing])
    assert err(range(49, 57)) > err(range(80, 130)) and err(range(80, 130)) < 0.2


def test_the_racket_hit_ends_it(run):
    assert all(run[k] is None for k in run if k >= 186)


def test_a_ball_that_never_reaches_the_wall_triggers_nothing(rally):
    cams, r = rally
    pr = Predictor(cams, PARAMS, early=False)
    assert all(pr.update(k, f) is None for k, f in _frames(r, keep=lambda k: k >= 177))


def test_short_gaps_are_bridged_and_long_ones_end_it(rally):
    cams, r = rally
    pr = Predictor(cams, PARAMS)
    out = {k: pr.update(k, f) for k, f in _frames(r, keep=lambda k: not 52 <= k <= 55)}
    assert out[57] is not None
    pr = Predictor(cams, PARAMS)
    out = {k: pr.update(k, f) for k, f in _frames(r, keep=lambda k: not 52 <= k <= 64)}
    assert out[62] is None and out[64] is None


def test_incoming_arc_ignores_junk_frames(rally):
    from balltrack.predict.engine import robust_arc
    cams, r = rally
    m = (r["k"] >= 12) & (r["k"] <= 45)                        # includes junk frames 40 and 41
    p0, v0, keep = robust_arc(r["t"][m], r["X"][m], cams, 9.81)
    assert v0[1] > 10                                          # toward the front wall (truth ~16)
    assert not keep[np.isin(r["k"][m], [40, 41])].any() and keep.sum() >= m.sum() - 4


def test_the_first_prediction_has_a_physical_rebound(run, rally):
    """Right after the wall the rebound moves mostly along the cameras' line of sight, which the
    pixels can't measure yet: the front-wall prior has to keep it physical."""
    _, r = rally
    first = next(p for k, p in sorted(run.items()) if p is not None)
    truth = np.linalg.norm(r["flights"][1][2])
    assert abs(np.linalg.norm(first.wall["v"]) - truth) < 0.4 * truth


def test_keeps_refining_through_the_side_wall_and_lands_close(run, rally):
    _, r = rally
    t_floor, X_floor = _truth_floor(r)
    p = run[130]                                    # after the right-wall hit (69), before the floor (140)
    assert p is not None and not p.held and p.n_post > 60
    assert [e["surface"] for e in p.events][:2] == ["right", "floor"]
    right = p.events[0]
    assert abs(right["t"] * FPS - 69.1) < 1.5       # the side-wall hit was fitted, not guessed
    assert np.linalg.norm(np.array(p.landing["X"][:2]) - X_floor[:2]) < 0.15
    assert abs(p.landing["t"] - t_floor) < 0.015


def test_prediction_json_round_trip(run):
    from balltrack.predict.engine import Prediction
    p = next(p for p in run.values() if p is not None and p.n_post > 20)
    q = Prediction.from_json(p.to_json())
    for t in np.linspace(p.path["t"][0], p.path["t"][0] + 0.8, 9):
        assert np.allclose(q.at(t), p.at(t), atol=5e-3, equal_nan=True)
    assert q.landing == p.landing and q.wall == p.wall and q.n_post == p.n_post


def test_a_detection_that_never_yields_a_prediction_times_out(rally, monkeypatch):
    import balltrack.predict.engine as E
    from balltrack.physics.lsq import Result
    cams, r = rally
    monkeypatch.setattr(E, "solve", lambda fun, x0, **kw: Result(x0, np.inf, np.eye(len(x0)), False, 0, np.zeros(1)))
    pr = Predictor(cams, PARAMS, early=False)
    for k, f in _frames(r):
        assert pr.update(k, f) is None
        if k == 46 + 2 + E.MAX_WAIT + 3:
            assert not pr.active                   # gave up, watching for the next hit again
            break


def test_predictions_never_depend_on_later_frames(run, rally):
    """Cut the stream at frame K: every prediction up to K is exactly what the full run made."""
    cams, r = rally
    for K in (50, 75, 140):
        pr = Predictor(cams, PARAMS, early=False)
        cut = {k: pr.update(k, f) for k, f in _frames(r) if k <= K}
        for k in cut:
            a, b = cut[k], run[k]
            assert (a is None) == (b is None), k
            if a is not None:
                assert a.to_json() == b.to_json(), k


def test_early_paths_come_before_the_wall_are_display_only_and_reused(rally):
    """Early (incoming-shot) predictions: before the wall, n_post 0, hit the front wall, and are
    refitted only every EARLY_REFIT frames while the ball stays on them."""
    import balltrack.predict.engine as E
    cams, r = rally
    pr = Predictor(cams, PARAMS, early=True)
    out = {k: pr.update(k, f) for k, f in _frames(r)}
    early = {k: p for k, p in out.items() if p is not None and p.n_post == 0}
    assert any(k < WALL_K for k in early)
    assert not any(WALL_K < k < 170 for k in early)    # none while the rebound is predicted (the racket hit ~176 starts a new shot)
    assert all(abs(p.wall["X"][1] - E.WALL_Y) < 0.01 for p in early.values())
    fresh = [k for k, p in early.items() if p.k == k]
    assert len(fresh) < len(early)                     # reused between refits

import numpy as np
import pytest

from balltrack.physics.segment import evaluate, pass1, runs
from balltrack.stereo import triangulate
from rally import FPS, make_rally, real_cams


@pytest.fixture(scope="module")
def cams():
    return real_cams()


@pytest.fixture(scope="module")
def fitted(cams):
    r = make_rally(cams)
    return r, pass1(r["k"], r["t"], r["X"], cams)


def test_runs_bridge_short_gaps_only():
    assert runs([1, 2, 3, 12, 13, 23, 24]) == [[1, 2, 3, 12, 13], [23, 24]]   # 8 missing: bridged; 9: not
    assert runs([]) == []


def test_every_impact_found_in_time(fitted):
    """Pass 1 places impacts; its labels come from noisy short-flight velocities, so labels are
    checked after pass 2, which re-labels from refined ones."""
    r, res = fitted
    found = [i["t"] * FPS for i in res["impacts"]]
    for t, _, surface in r["impacts"]:
        assert any(abs(ft - t * FPS) <= 2 for ft in found), (surface, t * FPS, found)
    assert len(found) == len(r["impacts"])


def test_junk_frames_are_outliers(fitted):
    r, res = fitted
    used = {k for f in res["flights"] for k in f["pairs"]}
    assert not (r["junk"] & used)


def test_fitted_positions_beat_raw_triangulation(fitted):
    r, res = fitted
    ok = np.array([k not in r["junk"] for k in r["k"]])
    fit = evaluate(res["flights"], r["t"][ok])
    e_fit = np.linalg.norm(fit - r["X_true"][ok], axis=1)
    e_raw = np.linalg.norm(r["X"][ok] - r["X_true"][ok], axis=1)
    assert np.nanmedian(e_fit) < 0.5 * np.median(e_raw)


def test_a_stationary_object_is_not_a_flight(cams):
    rng = np.random.default_rng(1)
    shoe = np.array([2.2, 4.0, 0.06])
    uv = {c: cams[c].project(shoe[None])[0] + rng.normal(0, 1.0, (60, 2)) for c in cams}
    X = np.array([triangulate(cams["cam0"], cams["cam1"], uv["cam0"][i], uv["cam1"][i])[0] for i in range(60)])
    res = pass1(np.arange(60), np.arange(60) / FPS, X, cams)
    assert res["flights"] == [] and res["impacts"] == []

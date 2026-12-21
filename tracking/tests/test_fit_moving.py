"""The fit with cameras that move (a robot's): every observation projected with its own pair's
cameras. The synthetic rally of rally.py, seen by the segment-B rig driving and turning."""
import cv2
import numpy as np

from balltrack.camera import Camera, MovingCameras
from balltrack.physics.fit import fit_tracked
from balltrack.stereo import triangulate
from rally import DURATION, FPS, _flights, real_cams, truth_at


def _moving(base, n, speed=0.4, turn_dps=6.0):
    """Both cameras of the rig translated along x at `speed` m/s and turned about the vertical
    through their midpoint at `turn_dps`, per pair k."""
    mid = (base["cam0"].center() + base["cam1"].center()) / 2
    rv, tv = {c: [] for c in base}, {c: [] for c in base}
    for k in range(n):
        s = k / FPS
        Rz = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(turn_dps * s)]))[0]
        shift = np.array([speed * s, 0.0, 0.0])
        for c, cam in base.items():
            R = cam.R @ Rz.T                                  # world -> camera, rig turned by Rz
            C = mid + Rz @ (cam.center() - mid) + shift
            rv[c].append(cv2.Rodrigues(R)[0].ravel())
            tv[c].append(-R @ C)
    lenses = {c: (cam.K, cam.dist) for c, cam in base.items()}
    return MovingCameras(lenses, {c: np.array(v) for c, v in rv.items()}, {c: np.array(v) for c, v in tv.items()})


def _observe(cams, seed=0, noise_px=1.0):
    rng = np.random.default_rng(seed)
    flights, _ = _flights()
    n = int(DURATION * FPS)
    mid = np.arange(n) / FPS
    off = rng.uniform(-0.002, 0.002, n)
    times = {"cam0": mid + off / 2, "cam1": mid - off / 2, "mid": mid}
    tracked = {}
    for k in range(n):
        cs = cams.at(k)
        uv = {c: cs[c].project(truth_at(flights, [times[c][k]]))[0] + rng.normal(0, noise_px, 2) for c in cs}
        if all(cs[c].visible(truth_at(flights, [times[c][k]]))[0] for c in cs):
            X, _ = triangulate(cs["cam0"], cs["cam1"], uv["cam0"], uv["cam1"])
            tracked[k] = {"cam0": list(uv["cam0"]), "cam1": list(uv["cam1"]), "X": list(X)}
    return tracked, times, truth_at(flights, mid)


def _error(res, truth):
    e = [np.linalg.norm(np.array(f["X"]) - truth[int(k)]) for k, f in res["frames"].items()]
    return np.median(e), len(e)


def test_moving_cameras_fit_the_rally():
    cams = _moving(real_cams(), int(DURATION * FPS))
    tracked, times, truth = _observe(cams)
    res = fit_tracked(tracked, {}, times, cams, progress=lambda m: None)
    err, n = _error(res, truth)
    assert n >= 0.9 * len(tracked)
    assert err < 0.03                                          # m
    assert abs(res["params"]["g"] - 9.81) < 0.5


def test_fixed_cameras_would_misplace_it():
    """The same pixels fitted as if the robot hadn't moved: much worse."""
    cams = _moving(real_cams(), int(DURATION * FPS))
    tracked, times, truth = _observe(cams)
    moving_err, _ = _error(fit_tracked(tracked, {}, times, cams, progress=lambda m: None), truth)
    fixed = cams.at(0)
    stale = {k: dict(v, X=list(triangulate(fixed["cam0"], fixed["cam1"], v["cam0"], v["cam1"])[0]))
             for k, v in tracked.items()}
    fixed_err, _ = _error(fit_tracked(stale, {}, times, fixed, progress=lambda m: None), truth)
    assert fixed_err > 5 * moving_err

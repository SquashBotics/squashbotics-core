"""A synthetic rally for the physics tests: flights under the same model the fit uses, bounces
off the court (restitution 0.4 into the surface, 0.7 of the speed along it kept) and one racket
hit, seen by the test cameras at 114 fps with each camera's own +-2 ms timing, 1 px pixel noise,
tracker-like triangulated points and a few junk frames on a "shoe"."""
from pathlib import Path

import numpy as np

from balltrack.physics.flight import simulate
from balltrack.physics.impacts import PLANES
from balltrack.stereo import triangulate

FPS = 114.0
CAMERAS = Path(__file__).parent / "data" / "cameras_B.json"   # the real segment-B calibration
REST, GRIP = 0.4, 0.7
START = (np.array([4.6, 3.2, 1.1]), np.array([3.5, 17.0, 5.5]))   # front wall, right wall, floor
RACKET = (1.55, np.array([2.0, 14.0, 6.0]))    # at t = 1.55 s the ball is hit with this velocity
DURATION = 1.85
SHOE = np.array([2.2, 4.0, 0.06])


def _flights(duration=DURATION, step=0.0005):
    """Ground-truth flights [(t0, p0, v0)] and impacts [(t, X, surface)]."""
    t0, (p, v) = 0.0, START
    flights, impacts = [(t0, p.copy(), v.copy())], []
    t = 0.0
    while t < duration:
        t += step
        if RACKET[0] - step < t <= RACKET[0] and t - t0 > step:
            X, _ = simulate(p, v, [t - t0])
            X = X[0]
            impacts.append((t, X, "racket"))
            t0, p, v = t, X, RACKET[1].copy()
            flights.append((t0, p.copy(), v.copy()))
            continue
        X, V = simulate(p, v, [t - t0])
        X, V = X[0], V[0]
        for surface, (axis, value) in PLANES.items():
            out = X[axis] < value if value < 1 else X[axis] > value
            moving_out = V[axis] < 0 if value < 1 else V[axis] > 0
            if out and moving_out:
                n = np.zeros(3)
                n[axis] = 1.0
                vn = V @ n
                V = (V - vn * n) * GRIP - REST * vn * n
                impacts.append((t, X.copy(), surface))
                t0, p, v = t, X.copy(), V
                flights.append((t0, p.copy(), v.copy()))
                break
    return flights, impacts


def truth_at(flights, ts):
    ts = np.asarray(ts, float)
    out = np.empty((len(ts), 3))
    starts = np.array([f[0] for f in flights])
    idx = np.searchsorted(starts, ts, side="right") - 1
    for i in np.unique(idx):
        t0, p, v = flights[max(i, 0)]
        m = idx == i
        out[m] = simulate(p, v, ts[m] - t0)[0]
    return out


def make_rally(cams, seed=0, junk=(40, 41, 150), noise_px=1.0):
    rng = np.random.default_rng(seed)
    flights, impacts = _flights()
    n = int(DURATION * FPS)
    k = np.arange(n)
    mid = k / FPS
    off = rng.uniform(-0.002, 0.002, n)
    cam_t = {"cam0": mid + off / 2, "cam1": mid - off / 2}
    X_true = truth_at(flights, mid)
    uv = {c: cams[c].project(truth_at(flights, cam_t[c])) + rng.normal(0, noise_px, (n, 2)) for c in cams}
    for j in junk:
        for c in cams:
            uv[c][j] = cams[c].project(SHOE[None])[0] + rng.normal(0, noise_px, 2)
    vis = np.ones(n, bool)
    for c in cams:
        vis &= cams[c].visible(truth_at(flights, cam_t[c]))
    X = np.array([triangulate(cams["cam0"], cams["cam1"], uv["cam0"][i], uv["cam1"][i])[0] for i in range(n)])
    keep = vis
    return {"k": k[keep], "t": mid[keep], "cam_t": {c: cam_t[c][keep] for c in cams},
            "uv": {c: uv[c][keep] for c in cams}, "X": X[keep], "X_true": X_true[keep],
            "impacts": impacts, "junk": set(junk), "flights": flights}


def real_cams():
    from balltrack.camera import load_cameras
    return load_cameras(CAMERAS)

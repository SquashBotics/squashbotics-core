"""Camera pose in court coordinates from clicked landmarks, plus accuracy estimates."""
import cv2
import numpy as np

from ..camera import Camera
from ..court import LANDMARKS

MIN_POINTS = 6


def solve_pose(names, uv, K, dist):
    """SQPnP + LM refinement. Returns (camera, per-point reprojection residuals in px)."""
    if len(names) < MIN_POINTS:
        raise ValueError(f"need at least {MIN_POINTS} landmarks, got {len(names)}")
    unknown = [n for n in names if n not in LANDMARKS]
    if unknown:
        raise ValueError(f"unknown landmarks: {unknown}")
    X = np.array([LANDMARKS[n] for n in names], float)
    uv = np.asarray(uv, float).reshape(-1, 2)
    ok, rvec, tvec = cv2.solvePnP(X, uv, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(X, uv, K, dist, rvec, tvec)
    cam = Camera(K, dist, rvec, tvec)
    return cam, np.linalg.norm(cam.project(X) - uv, axis=1)


def rms(residuals):
    return float(np.sqrt(np.mean(np.square(residuals))))


def baseline(a, b):
    return float(np.linalg.norm(a.center() - b.center()))


def depth_error(range_m, f_px, baseline_m, sigma_px=1.0):
    """Stereo depth std-dev along the viewing direction: Z² σ / (f b)."""
    return range_m**2 * sigma_px / (f_px * baseline_m)

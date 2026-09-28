"""Two-view geometry in court coordinates: triangulation, candidate matching, epipolar curves.

Everything goes through each camera's full lens model, so wide-angle distortion is handled:
pixels are undistorted to normalised coordinates before any linear algebra, and epipolar
"lines" are sampled along the 3D ray and re-projected, which makes them curves in the image.
"""
import cv2
import numpy as np

from .court import LENGTH, WIDTH

_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)


def undistort(cam, uv):
    """Normalised image coordinates (x/z, y/z) for pixels uv (N,2)."""
    uv = np.asarray(uv, float).reshape(-1, 1, 2)
    return cv2.undistortPoints(uv, cam.K, cam.dist, criteria=_CRIT).reshape(-1, 2)


def triangulate(cam0, cam1, uv0, uv1):
    """3D point from one pixel per camera, plus its reprojection error (px) in each camera."""
    n0, n1 = undistort(cam0, uv0), undistort(cam1, uv1)
    P0 = np.hstack([cam0.R, cam0.tvec[:, None]])
    P1 = np.hstack([cam1.R, cam1.tvec[:, None]])
    Xh = cv2.triangulatePoints(P0, P1, n0.T, n1.T).ravel()
    X = Xh[:3] / Xh[3]
    e0 = float(np.linalg.norm(cam0.project(X[None])[0] - np.asarray(uv0, float)))
    e1 = float(np.linalg.norm(cam1.project(X[None])[0] - np.asarray(uv1, float)))
    return X, (e0, e1)


def in_court(X, margin=0.3):
    x, y, z = X
    return (-margin <= x <= WIDTH + margin and -margin <= y <= LENGTH + margin
            and -margin <= z <= 6.0)


def match_candidates(c0, c1, cam0, cam1, max_err=3.0, margin=0.3):
    """Candidate pairs (i from cam0, j from cam1) that are one consistent 3D point in the court.

    c0, c1: sequences whose items start with (u, v). Returns dicts {i, j, X, err}, best first,
    where err is the worse of the two reprojection errors.
    """
    out = []
    for i, a in enumerate(c0):
        for j, b in enumerate(c1):
            X, (e0, e1) = triangulate(cam0, cam1, a[:2], b[:2])
            err = max(e0, e1)
            if (err <= max_err and in_court(X, margin)
                    and cam0.visible(X[None])[0] and cam1.visible(X[None])[0]):
                out.append({"i": i, "j": j, "X": X.tolist(), "err": err})
    return sorted(out, key=lambda m: m["err"])


def epipolar_polyline(src, dst, uv, near=0.3, far=15.0, n=400):
    """Pixels in `dst` where the point seen at `uv` in `src` can appear (a distorted curve)."""
    x, y = undistort(src, uv)[0]
    ray = src.R.T @ np.array([x, y, 1.0])            # scaled so that depth == camera z
    pts = src.center() + np.geomspace(near, far, n)[:, None] * ray
    vis = dst.visible(pts)
    return dst.project(pts[vis]) if vis.any() else np.zeros((0, 2))

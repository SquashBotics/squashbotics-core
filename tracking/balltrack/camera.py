"""Pinhole + rational-distortion camera in court coordinates (OpenCV conventions)."""
import configparser
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SVGA = (960, 600)          # (width, height) of the 2x2-binned recording mode
MAX_ANGLE_DEG = 60.0       # half the lens's 120° diagonal FOV; the model isn't trusted beyond


def load_factory_conf(path):
    """K and dist (k1,k2,p1,p2,k3,k4,k5,k6) for 960x600 from a Stereolabs SN<serial>.conf."""
    cp = configparser.ConfigParser()
    if not cp.read(path):
        raise FileNotFoundError(path)
    s, d = cp["CAM_SVGA"], cp["DISTO"]
    K = np.array([[float(s["fx"]), 0, float(s["cx"])],
                  [0, float(s["fy"]), float(s["cy"])],
                  [0, 0, 1]])
    dist = np.array([float(d[k]) for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])
    return K, dist


def look_at(center, target):
    """rvec, tvec for a camera at `center` looking at `target`, world +Z up, no roll."""
    center, target = np.asarray(center, float), np.asarray(target, float)
    fwd = target - center
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    rvec = cv2.Rodrigues(R)[0].ravel()
    return rvec, -R @ center


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    size: tuple = SVGA

    def __post_init__(self):
        self.K = np.asarray(self.K, float)
        self.dist = np.asarray(self.dist, float)
        self.rvec = np.asarray(self.rvec, float).ravel()
        self.tvec = np.asarray(self.tvec, float).ravel()
        self.size = tuple(self.size)

    @property
    def R(self):
        return cv2.Rodrigues(self.rvec)[0]

    def center(self):
        return -self.R.T @ self.tvec

    def project(self, X):
        X = np.asarray(X, float).reshape(-1, 1, 3)
        uv, _ = cv2.projectPoints(X, self.rvec, self.tvec, self.K, self.dist)
        return uv.reshape(-1, 2)

    def visible(self, X):
        """True where a point is in front of the camera, within the lens FOV, and in-image."""
        X = np.asarray(X, float).reshape(-1, 3)
        Xc = X @ self.R.T + self.tvec
        angle = np.degrees(np.arctan2(np.linalg.norm(Xc[:, :2], axis=1), Xc[:, 2]))
        ok = (Xc[:, 2] > 0) & (angle < MAX_ANGLE_DEG)
        uv = self.project(X)
        w, h = self.size
        inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
        return ok & inside

    def to_dict(self):
        return {"K": self.K.tolist(), "dist": self.dist.tolist(), "rvec": self.rvec.tolist(),
                "tvec": self.tvec.tolist(), "size": list(self.size),
                "center_m": self.center().tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["K"], d["dist"], d["rvec"], d["tvec"], tuple(d["size"]))


def save_cameras(path, cams, extra=None):
    doc = {"cameras": {name: cam.to_dict() for name, cam in cams.items()}, **(extra or {})}
    Path(path).write_text(json.dumps(doc, indent=2))


def load_cameras(path):
    doc = json.loads(Path(path).read_text())
    return {name: Camera.from_dict(d) for name, d in doc["cameras"].items()}


def project_rational(X, R, t, K, dist):
    """cv2.projectPoints for many points each with its own pose: X (N, 3), R (N, 3, 3),
    t (N, 3); dist (k1, k2, p1, p2, k3, k4, k5, k6). Vectorised, for fits that project
    thousands of points per step."""
    Xc = np.einsum("nij,nj->ni", R, X) + t
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    k1, k2, p1, p2, k3, k4, k5, k6 = (list(dist) + [0.0] * 8)[:8]
    r2 = x * x + y * y
    radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[0, 0] * xd + K[0, 1] * yd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)


try:                                    # optional: compiled projection for the fits (same model)
    import numba as _nb
except ImportError:
    _nb = None

if _nb is not None:
    @_nb.njit(cache=True, error_model="numpy")
    def _project_each(pos, R, t, K, d):
        """project_rational of pos (B, n, 3), point j with pose (R[j], t[j]) -> (B, n, 2)."""
        B, n = pos.shape[0], pos.shape[1]
        out = np.empty((B, n, 2))
        k1, k2, p1, p2, k3, k4, k5, k6 = d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
        for b in range(B):
            for j in range(n):
                X0, X1, X2 = pos[b, j, 0], pos[b, j, 1], pos[b, j, 2]
                c0 = R[j, 0, 0] * X0 + R[j, 0, 1] * X1 + R[j, 0, 2] * X2 + t[j, 0]
                c1 = R[j, 1, 0] * X0 + R[j, 1, 1] * X1 + R[j, 1, 2] * X2 + t[j, 1]
                c2 = R[j, 2, 0] * X0 + R[j, 2, 1] * X1 + R[j, 2, 2] * X2 + t[j, 2]
                x, y = c0 / c2, c1 / c2
                r2 = x * x + y * y
                radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
                xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
                out[b, j, 0] = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
                out[b, j, 1] = K[1, 1] * yd + K[1, 2]
        return out


class MovingCameras:
    """Both cameras of a rig that moves: fixed lenses, a pose per frame pair k (cameras that
    see nothing in a pair have NaN poses there). at(k) gives that pair's {cam: Camera};
    project_obs projects points seen in different pairs, each with its own pose."""

    def __init__(self, lenses, rvecs, tvecs, size=SVGA):
        """lenses: {cam: (K, dist)}; rvecs, tvecs: {cam: (N, 3)} indexed by pair."""
        self.lenses, self.size = {c: (np.asarray(K, float), np.asarray(d, float)) for c, (K, d) in lenses.items()}, size
        self.rvecs = {c: np.asarray(v, float) for c, v in rvecs.items()}
        self.tvecs = {c: np.asarray(v, float) for c, v in tvecs.items()}
        self.R = {c: np.array([cv2.Rodrigues(r)[0] if np.isfinite(r).all() else np.full((3, 3), np.nan)
                               for r in self.rvecs[c]]) for c in self.rvecs}

    def at(self, k):
        return {c: Camera(*self.lenses[c], self.rvecs[c][k], self.tvecs[c][k], self.size) for c in self.lenses}

    def project_obs(self, cam, pos, ks):
        """pos (B, n, 3) seen by `cam` in pairs ks (n,) -> (B, n, 2) px."""
        B, n = pos.shape[:2]
        K, dist = self.lenses[cam]
        if _nb is not None:
            d = np.zeros(8)
            d[:min(8, len(dist))] = dist[:8]
            return _project_each(np.ascontiguousarray(pos, float), np.ascontiguousarray(self.R[cam][ks]),
                                 np.ascontiguousarray(self.tvecs[cam][ks]), K, d)
        R = np.broadcast_to(self.R[cam][ks][None], (B, n, 3, 3)).reshape(-1, 3, 3)
        t = np.broadcast_to(self.tvecs[cam][ks][None], (B, n, 3)).reshape(-1, 3)
        return project_rational(pos.reshape(-1, 3), R, t, K, dist).reshape(B, n, 2)


class LiveCameras(MovingCameras):
    """MovingCameras filled in as the poses arrive (live), kept for the last `cap` pairs only
    (indexed by pair k mod cap; the predictor looks back a few seconds at most)."""

    def __init__(self, lenses, size=SVGA, cap=4096):
        nan = {c: np.full((cap, 3), np.nan) for c in lenses}
        super().__init__(lenses, nan, {c: v.copy() for c, v in nan.items()}, size)
        self.cap = cap

    def set(self, k, cam, rvec, tvec):
        i = k % self.cap
        r = np.asarray(rvec, float) if rvec is not None else np.full(3, np.nan)
        self.rvecs[cam][i] = r
        self.tvecs[cam][i] = np.asarray(tvec, float) if tvec is not None else np.nan
        self.R[cam][i] = cv2.Rodrigues(r)[0] if np.isfinite(r).all() else np.nan

    def at(self, k):
        return super().at(k % self.cap)

    def project_obs(self, cam, pos, ks):
        return super().project_obs(cam, pos, np.asarray(ks) % self.cap)

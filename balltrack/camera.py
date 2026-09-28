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

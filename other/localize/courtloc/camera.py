"""Pinhole + OpenCV rational distortion, vectorised in numpy (no per-call OpenCV overhead).

Extrinsics are world -> camera: Xc = R @ Xw + t (OpenCV: x right, y down, z forward).
"""
import configparser

import numpy as np

SVGA = (960, 600)          # (width, height) of the 2x2-binned recording mode
MAX_ANGLE_DEG = 60.0       # off-axis limit: the distortion model isn't trusted beyond it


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


class Lens:
    """Intrinsics of one camera: K, rational distortion, image size."""

    def __init__(self, K, dist, size=SVGA):
        self.K = np.asarray(K, float)
        self.dist = np.zeros(8)
        d = np.asarray(dist, float).ravel()
        self.dist[:len(d)] = d
        self.size = tuple(size)
        self._cos_max = np.cos(np.radians(MAX_ANGLE_DEG))

    def project_cam(self, Xc):
        """Pixels (N,2) for camera-frame points (N,3), plus a mask of points in front of the
        camera, within the trusted field of view and inside the image."""
        x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        ok = z > 0.05
        zs = np.where(ok, z, 1.0)
        a, b = x / zs, y / zs
        k1, k2, p1, p2, k3, k4, k5, k6 = self.dist
        r2 = a * a + b * b
        r4, r6 = r2 * r2, r2 * r2 * r2
        rad = (1 + k1 * r2 + k2 * r4 + k3 * r6) / (1 + k4 * r2 + k5 * r4 + k6 * r6)
        xd = a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
        yd = b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
        K = self.K
        uv = np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], 1)
        w, h = self.size
        ok &= z > self._cos_max * np.sqrt(x * x + y * y + z * z)
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
        return uv, ok

    def project_grad(self, Xc, n):
        """For camera-frame points Xc (N,3) and image directions n (N,2): their pixels (N,2) and
        the gradient (N,3) of n . pixel with respect to Xc (the lens model's exact derivative)."""
        x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        zs = np.where(z > 0.05, z, 1.0)
        a, b = x / zs, y / zs
        k1, k2, p1, p2, k3, k4, k5, k6 = self.dist
        r2 = a * a + b * b
        r4 = r2 * r2
        num = 1 + k1 * r2 + k2 * r4 + k3 * r4 * r2
        den = 1 + k4 * r2 + k5 * r4 + k6 * r4 * r2
        rad = num / den
        drad = ((k1 + 2 * k2 * r2 + 3 * k3 * r4) * den - num * (k4 + 2 * k5 * r2 + 3 * k6 * r4)) / (den * den)
        xd = a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
        yd = b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
        K = self.K
        uv = np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], 1)
        nu, nv = n[:, 0] * K[0, 0], n[:, 1] * K[1, 1]
        # d(n . pixel) / d(a, b), then through a = x/z, b = y/z.
        ga = (nu * (rad + 2 * a * a * drad + 2 * p1 * b + 6 * p2 * a)
              + nv * (2 * a * b * drad + 2 * p1 * a + 2 * p2 * b))
        gb = (nu * (2 * a * b * drad + 2 * p1 * a + 2 * p2 * b)
              + nv * (rad + 2 * b * b * drad + 6 * p1 * b + 2 * p2 * a))
        return uv, np.stack([ga / zs, gb / zs, -(ga * a + gb * b) / zs], 1)


def rodrigues(w):
    """Rotation matrix for an axis-angle vector."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def rotvec(R):
    """Axis-angle vector of a rotation matrix (inverse of rodrigues)."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-6:
        # Near 180 degrees: axis from the largest diagonal entry of (R + I) / 2.
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        k = B[:, i] / np.sqrt(B[i, i])
        return k * th
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])

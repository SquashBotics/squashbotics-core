"""Poses: world -> camera transforms, the stereo rig, and robot-friendly readouts.

A pose is (R, t) with Xc = R @ Xw + t for camera 0. The rig maps camera-0 coordinates to each
camera: Xi = Ri @ X0 + ti (camera 0 is the identity). Readouts are in the world frame of
court.py: yaw 0 faces the front wall (-Z) and grows turning right (toward +X); pitch is up.
"""
from dataclasses import dataclass, field

import numpy as np

from . import court
from .camera import rodrigues, rotvec


def center(R, t):
    return -R.T @ t


def from_center_ypr(C, yaw_deg, pitch_deg=0.0, roll_deg=0.0):
    """(R, t) for a camera at C with the given yaw/pitch/roll (degrees)."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    f = np.array([np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)])
    right = np.cross(f, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    R = rodrigues(np.array([0, 0, r])) @ R          # roll about the optical axis (+: x axis tips up)
    return R, -R @ np.asarray(C, float)


def ypr(R):
    """(yaw, pitch, roll) degrees of a world -> camera rotation (inverse of from_center_ypr)."""
    right, down, f = R
    yaw = np.degrees(np.arctan2(f[0], -f[2]))
    pitch = np.degrees(np.arcsin(np.clip(f[1], -1, 1)))
    # r0 = f x up, d0 = f x r0: the roll-free camera axes (written out; np.cross is slow here).
    n = np.hypot(f[0], f[2])
    if n < 1e-9:
        return yaw, pitch, 0.0
    r0 = np.array([-f[2], 0.0, f[0]]) / n
    d0 = np.array([f[1] * r0[2], f[2] * r0[0] - f[0] * r0[2], -f[1] * r0[0]])
    roll = np.degrees(np.arctan2(-np.dot(right, d0), np.dot(right, r0)))
    return yaw, pitch, roll


def perturb(R, t, d):
    """Left-perturb a pose by d = (rotation vector, translation) in camera-0 coordinates."""
    dR = rodrigues(d[:3])
    return dR @ R, dR @ t + d[3:]


def mirror(R, t):
    """The pose that sees the court's mirror image (reflected across X = W/2).

    Reflecting the world flips handedness; flipping the camera's x axis too keeps a proper
    rotation. A camera there sees the court as this one does, left-right swapped, which is the
    image a symmetric court would give if we had it the wrong way round.
    """
    M = np.diag([-1.0, 1.0, 1.0])
    C = court.mirror_x(center(R, t))
    Rm = M @ R @ M
    return Rm, -Rm @ C


@dataclass
class Rig:
    """Camera 0 -> camera i extrinsics, i = 0..n-1 (entry 0 is the identity)."""
    R: list = field(default_factory=lambda: [np.eye(3)])
    t: list = field(default_factory=lambda: [np.zeros(3)])

    def cam(self, i, R0, t0):
        return self.R[i] @ R0, self.R[i] @ t0 + self.t[i]

    @property
    def baseline(self):
        return float(np.linalg.norm(-self.R[1].T @ self.t[1])) if len(self.R) > 1 else 0.0

    def midpoint(self, R0, t0):
        """Midpoint of the camera centres: the robot's reported position."""
        return np.mean([center(*self.cam(i, R0, t0)) for i in range(len(self.R))], 0)

    def to_dict(self):
        return {"R": [np.asarray(r).tolist() for r in self.R],
                "t": [np.asarray(v).tolist() for v in self.t],
                "baseline_m": self.baseline}

    @classmethod
    def from_dict(cls, d):
        return cls([np.array(r, float) for r in d["R"]], [np.array(v, float) for v in d["t"]])


def relative(Ra, ta, Rb, tb):
    """Transform from camera a's frame to camera b's, given both world -> camera poses."""
    R = Rb @ Ra.T
    return R, tb - R @ ta


def average_rotation(Rs):
    """Chordal L2 mean of rotation matrices."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def angle_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(rotvec(Ra @ Rb.T))))

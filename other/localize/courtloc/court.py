"""Regulation singles squash court, painted lines only, in the robot's world frame (metres).

World frame: origin at the floor corner where the front wall meets the left wall (left when
facing the front wall). +X left to right across the court, +Y up, +Z from the front wall toward
the back wall. Right-handed.

Lines are 50 mm wide. Regulation distances go to a line's upper edge (walls) or its edge farthest
from the front wall (floor); the model holds line *centres*. Wall/floor junctions are not painted
and aren't in the model: they're brightness steps, not lines, and look different on every court.
"""
import numpy as np

WIDTH = 6.40
LENGTH = 9.75
LINE_W = 0.05
_H = LINE_W / 2

FRONT_OUT_Y = 4.57 - _H
SERVICE_Y = 1.78 - _H
TIN_Y = 0.48 - _H
BACK_OUT_Y = 2.13 - _H
SHORT_Z = 5.44 - _H
HALF_X = WIDTH / 2
BOX = 1.60
BOX_INNER_X_L = BOX - _H
BOX_INNER_X_R = WIDTH - BOX + _H
BOX_BACK_Z = 5.44 + BOX - _H

W, L = WIDTH, LENGTH


def _p(x, y, z):
    return np.array([x, y, z], dtype=float)


# name -> (start, end). Names are what the per-line diagnostics report.
LINES = {
    "front_out": (_p(0, FRONT_OUT_Y, 0), _p(W, FRONT_OUT_Y, 0)),
    "service": (_p(0, SERVICE_Y, 0), _p(W, SERVICE_Y, 0)),
    "tin": (_p(0, TIN_Y, 0), _p(W, TIN_Y, 0)),
    "side_out_left": (_p(0, FRONT_OUT_Y, 0), _p(0, BACK_OUT_Y, L)),
    "side_out_right": (_p(W, FRONT_OUT_Y, 0), _p(W, BACK_OUT_Y, L)),
    "back_out": (_p(0, BACK_OUT_Y, L), _p(W, BACK_OUT_Y, L)),
    "short": (_p(0, 0, SHORT_Z), _p(W, 0, SHORT_Z)),
    "half": (_p(HALF_X, 0, SHORT_Z), _p(HALF_X, 0, L)),
    "box_left_inner": (_p(BOX_INNER_X_L, 0, SHORT_Z), _p(BOX_INNER_X_L, 0, BOX_BACK_Z)),
    "box_left_back": (_p(0, 0, BOX_BACK_Z), _p(BOX_INNER_X_L, 0, BOX_BACK_Z)),
    "box_right_inner": (_p(BOX_INNER_X_R, 0, SHORT_Z), _p(BOX_INNER_X_R, 0, BOX_BACK_Z)),
    "box_right_back": (_p(BOX_INNER_X_R, 0, BOX_BACK_Z), _p(W, 0, BOX_BACK_Z)),
}
NAMES = list(LINES)


def _across(a, b):
    """Unit vector across a line, within the surface it's painted on (floor, end wall or side
    wall); signed to point up, right or back. A surveyed line moves along this."""
    d = (b - a) / np.linalg.norm(b - a)
    if a[1] == 0 and b[1] == 0:
        surf = np.array([0.0, 1.0, 0.0])            # floor
    elif a[2] == b[2]:
        surf = np.array([0.0, 0.0, 1.0])            # front or back wall
    else:
        surf = np.array([1.0, 0.0, 0.0])            # side wall
    n = np.cross(surf, d)
    n /= np.linalg.norm(n)
    return n if n[np.argmax(np.abs(n))] > 0 else -n


class Court:
    """The court's lines: regulation positions plus per-line offsets (m, along each line's
    `across` direction) from a survey of a particular court. Regulation if no offsets."""

    def __init__(self, offsets=None, mirrored=None):
        self.offsets = {n: float(v) for n, v in (offsets or {}).items()}
        self.mirrored = dict(mirrored or {})     # line -> partner its offset was copied from
        unknown = set(self.offsets) - set(NAMES)
        if unknown:
            raise ValueError(f"unknown lines: {sorted(unknown)}")
        self.across = {n: _across(a, b) for n, (a, b) in LINES.items()}
        self.lines = {n: (a + self.offsets.get(n, 0.0) * self.across[n],
                          b + self.offsets.get(n, 0.0) * self.across[n])
                      for n, (a, b) in LINES.items()}
        self._cache = {}

    def sample(self, step=0.05):
        """Points along every line at most `step` apart: (points (N,3), unit directions (N,3),
        line index per point (N,)), indices into NAMES."""
        if step not in self._cache:
            pts, dirs, ids = [], [], []
            for i, (a, b) in enumerate(self.lines.values()):
                n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
                pts.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
                dirs.append(np.repeat(((b - a) / np.linalg.norm(b - a))[None], n, 0))
                ids.append(np.full(n, i))
            self._cache[step] = (np.concatenate(pts), np.concatenate(dirs), np.concatenate(ids))
        return self._cache[step]

    def to_dict(self):
        d = {"offsets_m": self.offsets}
        if self.mirrored:
            d["mirrored_from"] = self.mirrored
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(d.get("offsets_m"), d.get("mirrored_from"))


# Lines that swap under the court's left-right mirror, with the sign their offsets swap with
# (offsets run along `across`: +X for the box inner lines, so mirroring flips them).
MIRROR_PARTNER = {
    "box_left_inner": ("box_right_inner", -1), "box_right_inner": ("box_left_inner", -1),
    "box_left_back": ("box_right_back", 1), "box_right_back": ("box_left_back", 1),
    "side_out_left": ("side_out_right", 1), "side_out_right": ("side_out_left", 1),
}


REGULATION = Court()


def sample_lines(step=0.05):
    """Regulation court samples (see Court.sample)."""
    return REGULATION.sample(step)


def mirror_x(X):
    """Reflect points across the court's long centre plane X = W/2 (the court's symmetry)."""
    X = np.array(X, float)
    X[..., 0] = W - X[..., 0]
    return X


# Same court in balltrack's frame (origin back-left floor corner, +X right, +Y toward the front
# wall, +Z up): handy for comparing with the ball tracker's outputs.
def to_balltrack(X):
    X = np.asarray(X, float)
    return np.stack([X[..., 0], L - X[..., 2], X[..., 1]], -1)


def from_balltrack(X):
    X = np.asarray(X, float)
    return np.stack([X[..., 0], X[..., 2], L - X[..., 1]], -1)

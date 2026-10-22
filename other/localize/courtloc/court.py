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

# Wall corners: the vertical creases where two walls meet. Not painted lines but edges (a
# brightness step: the walls catch the light differently; at the glass back wall, white side wall
# against the view through the glass). They pin the robot's position along the wall it faces,
# which the cross-court lines on that wall can't. Each corner is used in pieces: from 15 cm up
# (clear of the floor) to below the out line, skipping JUNCTION_GAP either side of where a
# painted line ends at the corner. A stripe ending makes a far stronger sideways step than the
# crease itself and would drag the measurement around.
JUNCTION_GAP = 0.08


def _corner(x, z, top, crossings):
    cuts = [0.15]
    for y in sorted(crossings):
        cuts += [y - JUNCTION_GAP, y + JUNCTION_GAP]
    cuts.append(top - JUNCTION_GAP)
    return [(_p(x, a, z), _p(x, b, z)) for a, b in zip(cuts[::2], cuts[1::2]) if b - a > 0.1]


EDGES = {
    "corner_front_left": _corner(0, 0, FRONT_OUT_Y, (TIN_Y, SERVICE_Y)),
    "corner_front_right": _corner(W, 0, FRONT_OUT_Y, (TIN_Y, SERVICE_Y)),
    "corner_back_left": _corner(0, L, BACK_OUT_Y, ()),
    "corner_back_right": _corner(W, L, BACK_OUT_Y, ()),
}
# A surveyed corner moves along this: the back corners along the side wall (where the side
# wall really meets the back wall, e.g. a glass wall set in a little), the front corners
# sideways (the court isn't exactly 6.40 m wide).
EDGE_ACROSS = {
    "corner_front_left": np.array([1.0, 0, 0]), "corner_front_right": np.array([1.0, 0, 0]),
    "corner_back_left": np.array([0, 0, 1.0]), "corner_back_right": np.array([0, 0, 1.0]),
}
NAMES = list(LINES) + list(EDGES)
IS_EDGE = np.array([n in EDGES for n in NAMES])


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
            raise ValueError(f"unknown lines or corners: {sorted(unknown)}")
        self.across = {**{n: _across(a, b) for n, (a, b) in LINES.items()}, **EDGE_ACROSS}
        self.lines = {n: (a + self.offsets.get(n, 0.0) * self.across[n],
                          b + self.offsets.get(n, 0.0) * self.across[n])
                      for n, (a, b) in LINES.items()}
        # Every feature as a list of segments, in NAMES order.
        shift = lambda n: self.offsets.get(n, 0.0) * self.across[n]
        self.features = {**{n: [ab] for n, ab in self.lines.items()},
                         **{n: [(a + shift(n), b + shift(n)) for a, b in segs]
                            for n, segs in EDGES.items()}}
        self._cache = {}

    def sample(self, step=0.05):
        """Points along every line and wall corner at most `step` apart: (points (N,3), unit
        directions (N,3), feature index per point (N,)), indices into NAMES."""
        if step not in self._cache:
            pts, dirs, ids = [], [], []
            for i, segs in enumerate(self.features.values()):
                for a, b in segs:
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
    "corner_front_left": ("corner_front_right", -1), "corner_front_right": ("corner_front_left", -1),
    "corner_back_left": ("corner_back_right", 1), "corner_back_right": ("corner_back_left", 1),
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

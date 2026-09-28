"""Regulation singles squash court geometry in court coordinates (metres).

Origin: floor corner where the back wall meets the left wall (facing the front wall).
+X toward the right wall, +Y toward the front wall, +Z up.

Lines are 50 mm wide. Regulation distances are to a line's upper edge (walls) or its edge
farthest from the front wall (floor); everything here is the line *centre*, which is what
gets clicked.
"""
import numpy as np

WIDTH = 6.40
LENGTH = 9.75
LINE_W = 0.05
_H = LINE_W / 2

FRONT_OUT_Z = 4.57 - _H
SERVICE_Z = 1.78 - _H
TIN_Z = 0.48 - _H
BACK_OUT_Z = 2.13 - _H
SHORT_Y = LENGTH - 5.44 + _H
HALF_X = WIDTH / 2
_BOX = 1.60
BOX_INNER_X_L = _BOX - _H
BOX_INNER_X_R = WIDTH - _BOX + _H
BOX_BACK_Y = LENGTH - 5.44 - _BOX + _H

W, L = WIDTH, LENGTH

LANDMARKS = {
    "fw_floor_L": (0, L, 0), "fw_floor_R": (W, L, 0),
    "fw_tin_L": (0, L, TIN_Z), "fw_tin_R": (W, L, TIN_Z),
    "fw_service_L": (0, L, SERVICE_Z), "fw_service_R": (W, L, SERVICE_Z),
    "fw_out_L": (0, L, FRONT_OUT_Z), "fw_out_R": (W, L, FRONT_OUT_Z),
    "short_L": (0, SHORT_Y, 0), "short_R": (W, SHORT_Y, 0), "T": (HALF_X, SHORT_Y, 0),
    "box_L_front_inner": (BOX_INNER_X_L, SHORT_Y, 0),
    "box_L_back_inner": (BOX_INNER_X_L, BOX_BACK_Y, 0),
    "box_L_back_wall": (0, BOX_BACK_Y, 0),
    "box_R_front_inner": (BOX_INNER_X_R, SHORT_Y, 0),
    "box_R_back_inner": (BOX_INNER_X_R, BOX_BACK_Y, 0),
    "box_R_back_wall": (W, BOX_BACK_Y, 0),
    "half_back": (HALF_X, 0, 0),
    "bw_floor_L": (0, 0, 0), "bw_floor_R": (W, 0, 0),
    "bw_out_L": (0, 0, BACK_OUT_Z), "bw_out_R": (W, 0, BACK_OUT_Z),
}


def _p(x, y, z):
    return np.array([x, y, z], dtype=float)


LINES = [
    ("floor_front", _p(0, L, 0), _p(W, L, 0)),
    ("floor_back", _p(0, 0, 0), _p(W, 0, 0)),
    ("floor_left", _p(0, 0, 0), _p(0, L, 0)),
    ("floor_right", _p(W, 0, 0), _p(W, L, 0)),
    ("corner_front_left", _p(0, L, 0), _p(0, L, FRONT_OUT_Z)),
    ("corner_front_right", _p(W, L, 0), _p(W, L, FRONT_OUT_Z)),
    ("corner_back_left", _p(0, 0, 0), _p(0, 0, BACK_OUT_Z)),
    ("corner_back_right", _p(W, 0, 0), _p(W, 0, BACK_OUT_Z)),
    ("front_out", _p(0, L, FRONT_OUT_Z), _p(W, L, FRONT_OUT_Z)),
    ("service", _p(0, L, SERVICE_Z), _p(W, L, SERVICE_Z)),
    ("tin", _p(0, L, TIN_Z), _p(W, L, TIN_Z)),
    ("back_out", _p(0, 0, BACK_OUT_Z), _p(W, 0, BACK_OUT_Z)),
    ("side_out_left", _p(0, L, FRONT_OUT_Z), _p(0, 0, BACK_OUT_Z)),
    ("side_out_right", _p(W, L, FRONT_OUT_Z), _p(W, 0, BACK_OUT_Z)),
    ("short", _p(0, SHORT_Y, 0), _p(W, SHORT_Y, 0)),
    ("half", _p(HALF_X, SHORT_Y, 0), _p(HALF_X, 0, 0)),
    ("box_left_inner", _p(BOX_INNER_X_L, SHORT_Y, 0), _p(BOX_INNER_X_L, BOX_BACK_Y, 0)),
    ("box_left_back", _p(0, BOX_BACK_Y, 0), _p(BOX_INNER_X_L, BOX_BACK_Y, 0)),
    ("box_right_inner", _p(BOX_INNER_X_R, SHORT_Y, 0), _p(BOX_INNER_X_R, BOX_BACK_Y, 0)),
    ("box_right_back", _p(BOX_INNER_X_R, BOX_BACK_Y, 0), _p(W, BOX_BACK_Y, 0)),
]


def segment_points(p0, p1, step=0.02):
    """Points from p0 to p1 inclusive, at most `step` metres apart (at least 2 points)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
    return p0 + np.linspace(0.0, 1.0, n)[:, None] * (p1 - p0)

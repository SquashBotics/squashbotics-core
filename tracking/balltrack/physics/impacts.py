"""Which surface an impact hit, and how the ball came off it.

Classified by where the impact happened, checked in order: floor (low, and falling before /
rising after), front, left, right, back wall (within WALL_M of it), else racket (mid-air).
Restitution is the share of the speed into the surface that survives; grip is the share of the
speed along it (squash balls grab the floor and lose a lot of it).
"""
import numpy as np

from ..court import LENGTH, WIDTH
from .flight import BALL_R

SURFACES = ("floor", "front", "left", "right", "back", "racket")
FLOOR_Z, WALL_M = 0.15, 0.25
# surface -> (axis, value): the ball centre's plane at contact (one radius off the surface)
PLANES = {"floor": (2, BALL_R), "front": (1, LENGTH - BALL_R), "left": (0, BALL_R),
          "right": (0, WIDTH - BALL_R), "back": (1, BALL_R)}


def classify(X, v_in, v_out):
    x, y, z = X
    if z < FLOOR_Z and v_in[2] < 0 < v_out[2]:
        return "floor"
    if y > LENGTH - WALL_M:
        return "front"
    if x < WALL_M:
        return "left"
    if x > WIDTH - WALL_M:
        return "right"
    if y < WALL_M:
        return "back"
    return "racket"


def bounce(surface, v_in, v_out):
    """(restitution, grip) for a wall or floor impact; (None, None) for a racket."""
    if surface not in PLANES:
        return None, None
    n = np.zeros(3)
    n[PLANES[surface][0]] = 1.0
    v_in, v_out = np.asarray(v_in, float), np.asarray(v_out, float)
    vn_in, vn_out = abs(v_in @ n), abs(v_out @ n)
    t_in, t_out = np.linalg.norm(v_in - (v_in @ n) * n), np.linalg.norm(v_out - (v_out @ n) * n)
    return (float(vn_out / vn_in) if vn_in > 1e-9 else None,
            float(t_out / t_in) if t_in > 1e-9 else None)

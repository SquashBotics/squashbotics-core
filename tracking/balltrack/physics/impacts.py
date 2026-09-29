"""Which surface an impact hit, and how the ball came off it.

A bounce off a surface reverses the velocity into it, so an impact is:
- floor: low (z < FLOOR_Z) and falling before, rising after;
- a wall: the velocity into that wall reverses (forward -> back for the front wall, and so on)
  within NEAR_M of it; in a corner, the wall with the bigger reversal wins;
- racket: anything else (mid-air, e.g. a ball coming back that is sent forward again), and any
  "bounce" that leaves the surface faster than it arrived (more than MAX_GAIN x): walls and the
  floor only take energy away, so that is a racket hit near a wall or the floor.
Pass 1's positions are noisy in depth (up to ~0.4 m at the front wall), so the wall margins
are wide and the reversal carries the decision; height is precise, so the floor's is tight. Restitution is the share of the speed into the surface
that survives; grip is the share of the speed along it (squash balls grab the floor).
"""
import numpy as np

from ..court import LENGTH, WIDTH
from .flight import BALL_R

SURFACES = ("floor", "front", "left", "right", "back", "racket")
MAX_GAIN = 1.1     # a surface bounce can't add speed into it (10% allowed for noise)
FLOOR_Z, NEAR_M = 0.15, 1.5    # height is precise (cameras look ~horizontally); depth is not
# surface -> (axis, value): the ball centre's plane at contact (one radius off the surface)
PLANES = {"floor": (2, BALL_R), "front": (1, LENGTH - BALL_R), "left": (0, BALL_R),
          "right": (0, WIDTH - BALL_R), "back": (1, BALL_R)}
# wall -> (axis, sign of the velocity into it, is the position near it?)
_WALLS = {"front": (1, +1, lambda X: X[1] > LENGTH - NEAR_M), "back": (1, -1, lambda X: X[1] < NEAR_M),
          "left": (0, -1, lambda X: X[0] < NEAR_M), "right": (0, +1, lambda X: X[0] > WIDTH - NEAR_M)}


def classify(X, v_in, v_out):
    if X[2] < FLOOR_Z and v_in[2] < 0 < v_out[2]:
        return "floor" if v_out[2] <= -MAX_GAIN * v_in[2] else "racket"
    best, flip = "racket", 0.0
    for wall, (axis, sign, near) in _WALLS.items():
        into, back = sign * v_in[axis], sign * v_out[axis]
        if near(X) and into > 0 > back and -back <= MAX_GAIN * into and into - back > flip:
            best, flip = wall, into - back
    return best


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

"""Carry a ball forward: gravity + drag between bounces, and bounces off the floor and walls.

At a bounce the velocity into the surface is reversed and scaled by that surface's restitution,
and the velocity along it by its grip (params from predict/params.py). The contact moment is
found within the 2.5 ms step by interpolation, so bounce points are accurate to ~mm. A row stops
after its second floor bounce (the rally is over by then). Batched over rows (e.g. draws from
the fit's uncertainty).
"""
import numpy as np

from ..court import LENGTH, WIDTH
from ..physics.flight import BALL_R, _accel
from .params import restitution

STEP = 0.0025        # s: RK4 step; a hit is interpolated within it (position error ~a h^2/8 < 0.1 mm)
# surface -> (axis, plane of the ball centre, sign of "beyond it", params group)
SURFACES = {"floor": (2, BALL_R, -1, "floor"), "left": (0, BALL_R, -1, "side"),
            "right": (0, WIDTH - BALL_R, +1, "side"), "back": (1, BALL_R, -1, "back"),
            "front": (1, LENGTH - BALL_R, +1, "side")}
MAX_FLOOR = 2
_AX = np.array([a for a, _, _, _ in SURFACES.values()])
_PL = np.array([pl for _, pl, _, _ in SURFACES.values()])
_SG = np.array([sg for _, _, sg, _ in SURFACES.values()])


def _rk4(p, v, h, g, k):
    a1 = _accel(v, g, k)
    v2 = v + 0.5 * h * a1
    a2 = _accel(v2, g, k)
    v3 = v + 0.5 * h * a2
    a3 = _accel(v3, g, k)
    v4 = v + h * a3
    a4 = _accel(v4, g, k)
    return p + h / 6 * (v + 2 * v2 + 2 * v3 + v4), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)


def propagate(p, v, t0, params, horizon=2.0, dt=0.005):
    """{"t": (N,) absolute times, "X": (B, N, 3) (NaN once a row has stopped), "events": per row
    [{surface, t, X, v_in, v_out}]}."""
    p, v = np.array(p, float), np.array(v, float)
    B = len(p)
    g, k = params["g"], params["k"]
    every = int(round(dt / STEP))
    n = int(round(horizon / STEP))
    ts = t0 + STEP * np.arange(0, n + 1, every)
    X = np.full((B, len(ts), 3), np.nan)
    X[:, 0] = p
    events = [[] for _ in range(B)]
    floors = np.zeros(B, int)
    live = np.ones(B, bool)
    for i in range(1, n + 1):
        if not live.any():
            break
        pn, vn = _rk4(p, v, STEP, g, k)
        if not ((_SG * (pn[:, _AX] - _PL) > 0) & (_SG * vn[:, _AX] > 0))[live].any():
            p, v = pn, vn                       # no surface reached this step (the usual case)
            if i % every == 0:
                X[live, i // every] = p[live]
            continue
        for name, (axis, plane, sign, group) in SURFACES.items():
            hit = live & (sign * (pn[:, axis] - plane) > 0) & (sign * vn[:, axis] > 0)
            for r in np.nonzero(hit)[0]:
                f = (plane - p[r, axis]) / (pn[r, axis] - p[r, axis])
                xh, vh = p[r] + f * (pn[r] - p[r]), v[r] + f * (vn[r] - v[r])
                xh[axis] = plane
                e, grip = float(restitution(params[group], np.linalg.norm(vh))), params[group]["grip"]
                vo = vh * grip
                vo[axis] = -e * vh[axis]
                pn[r], vn[r] = xh + vo * (1 - f) * STEP, vo
                events[r].append({"surface": name, "t": float(t0 + (i - 1 + f) * STEP), "X": xh.tolist(),
                                  "v_in": vh.tolist(), "v_out": vo.tolist()})
                if name == "floor":
                    floors[r] += 1
        p, v = pn, vn
        if i % every == 0:
            X[live, i // every] = p[live]
        live &= floors < MAX_FLOOR
    return {"t": ts, "X": X, "events": events}

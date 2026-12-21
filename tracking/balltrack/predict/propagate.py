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


try:
    import numba as _nb
except ImportError:
    _nb = None

if _nb is not None:
    @_nb.njit(cache=True, error_model="numpy")
    def _until_hit(p, v, live, g, k, h, i0, n, every, X, AX, PL, SG):
        """Steps i0..n while no live row reaches a surface (recording X); returns the first
        step that reaches one with its uncommitted state, or n + 1."""
        B = p.shape[0]
        pn, vn = np.empty_like(p), np.empty_like(v)
        a = np.empty((4, 3))
        vs = np.empty((4, 3))
        for i in range(i0, n + 1):
            for r in range(B):
                vs[0] = v[r]
                for s in range(4):
                    if s > 0:
                        c = 0.5 * h if s < 3 else h
                        for d in range(3):
                            vs[s, d] = v[r, d] + c * a[s - 1, d]
                    sp = np.sqrt(vs[s, 0] ** 2 + vs[s, 1] ** 2 + vs[s, 2] ** 2)
                    for d in range(3):
                        a[s, d] = -k * sp * vs[s, d]
                    a[s, 2] -= g
                for d in range(3):
                    pn[r, d] = p[r, d] + h / 6 * (vs[0, d] + 2 * vs[1, d] + 2 * vs[2, d] + vs[3, d])
                    vn[r, d] = v[r, d] + h / 6 * (a[0, d] + 2 * a[1, d] + 2 * a[2, d] + a[3, d])
            for r in range(B):
                if live[r]:
                    for j in range(AX.shape[0]):
                        if SG[j] * (pn[r, AX[j]] - PL[j]) > 0 and SG[j] * vn[r, AX[j]] > 0:
                            return i, pn, vn
            p[:] = pn
            v[:] = vn
            if i % every == 0:
                for r in range(B):
                    if live[r]:
                        X[r, i // every] = p[r]
        return n + 1, pn, vn


if _nb is not None:
    @_nb.njit(cache=True, error_model="numpy")
    def _run(p, v, g, k, h, n, every, X, AX, PL, SG, LAW, E, EA, EB, GRIP, is_floor, max_floor):
        """All of propagate's stepping and bounces; events as rows (row, surface, t step, X, v_in, v_out)."""
        B = p.shape[0]
        live = np.ones(B, np.bool_)
        floors = np.zeros(B, np.int64)
        cap = 64 * B + 16
        ev_r, ev_s = np.empty(cap, np.int64), np.empty(cap, np.int64)
        ev_t, ev = np.empty(cap), np.empty((cap, 9))
        ne = 0
        i = 0
        while i < n:
            i += 1
            any_live = False
            for r in range(B):
                any_live = any_live or live[r]
            if not any_live:
                break
            i, pn, vn = _until_hit(p, v, live, g, k, h, i, n, every, X, AX, PL, SG)
            if i > n:
                break
            for j in range(AX.shape[0]):
                axis, plane, sign = AX[j], PL[j], SG[j]
                for r in range(B):
                    if not (live[r] and sign * (pn[r, axis] - plane) > 0 and sign * vn[r, axis] > 0):
                        continue
                    dn = pn[r, axis] - p[r, axis]
                    f = min(max((plane - p[r, axis]) / dn, 0.0), 1.0) if dn != 0 else 0.0   # (a row starting beyond the plane: hit at once)
                    xh = p[r] + f * (pn[r] - p[r])
                    vh = v[r] + f * (vn[r] - v[r])
                    xh[axis] = plane
                    if LAW[j]:
                        sp = np.sqrt(vh[0] * vh[0] + vh[1] * vh[1] + vh[2] * vh[2])
                        e = min(max(EA[j] * max(sp, 1.0) ** -EB[j], 0.05), 0.95)
                    else:
                        e = E[j]
                    vo = vh * GRIP[j]
                    vo[axis] = -e * vh[axis]
                    pn[r] = xh + vo * (1 - f) * h
                    vn[r] = vo
                    if ne < cap:
                        ev_r[ne], ev_s[ne], ev_t[ne] = r, j, i - 1 + f
                        ev[ne, :3], ev[ne, 3:6], ev[ne, 6:] = xh, vh, vo
                        ne += 1
                    if is_floor[j]:
                        floors[r] += 1
            p[:] = pn
            v[:] = vn
            if i % every == 0:
                for r in range(B):
                    if live[r]:
                        X[r, i // every] = p[r]
            for r in range(B):
                live[r] = live[r] and floors[r] < max_floor
        return ev_r[:ne], ev_s[:ne], ev_t[:ne], ev[:ne]


def _law_arrays(params):
    names = list(SURFACES)
    law = np.array(["e_a" in params[SURFACES[s][3]] for s in names])
    e = np.array([float(params[SURFACES[s][3]].get("e", 0.0)) for s in names])
    ea = np.array([float(params[SURFACES[s][3]].get("e_a", 0.0)) for s in names])
    eb = np.array([float(params[SURFACES[s][3]].get("e_b", 0.0)) for s in names])
    grip = np.array([float(params[SURFACES[s][3]]["grip"]) for s in names])
    return law, e, ea, eb, grip, np.array([s == "floor" for s in names])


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
    if _nb is not None:                         # compiled, bounces included
        rr, ss, tt, ee = _run(p, v, float(g), float(k), STEP, n, every, X, _AX, _PL, _SG, *_law_arrays(params), MAX_FLOOR)
        names = list(SURFACES)
        for r, j, ti, e in zip(rr.tolist(), ss.tolist(), tt.tolist(), ee.tolist()):
            events[r].append({"surface": names[j], "t": float(t0 + ti * STEP), "X": e[:3], "v_in": e[3:6], "v_out": e[6:]})
        return {"t": ts, "X": X, "events": events}
    i = 0
    while i < n:
        i += 1
        if not live.any():
            break
        if _nb is not None:                     # compiled: straight to the next step that reaches a surface
            i, pn, vn = _until_hit(p, v, live, float(g), float(k), STEP, i, n, every, X, _AX, _PL, _SG)
            if i > n:
                break
        else:
            pn, vn = _rk4(p, v, STEP, g, k)
            if not ((_SG * (pn[:, _AX] - _PL) > 0) & (_SG * vn[:, _AX] > 0))[live].any():
                p, v = pn, vn                   # no surface reached this step (the usual case)
                if i % every == 0:
                    X[live, i // every] = p[live]
                continue
        for name, (axis, plane, sign, group) in SURFACES.items():
            hit = live & (sign * (pn[:, axis] - plane) > 0) & (sign * vn[:, axis] > 0)
            for r in np.nonzero(hit)[0]:
                dn = pn[r, axis] - p[r, axis]
                f = min(max((plane - p[r, axis]) / dn, 0.0), 1.0) if dn != 0 else 0.0   # (a row starting beyond the plane: hit at once)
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

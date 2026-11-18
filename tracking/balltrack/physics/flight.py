"""Squash ball flight between impacts: gravity plus quadratic air drag, a = g - k|v|v.

k = rho * C_d * A / (2 m) ~ 0.016 per metre for a standard 24 g, 40 mm ball. The ODE is
integrated with RK4 on a fine grid (forwards and, for times before the start, backwards) and
positions are read off at arbitrary times by cubic Hermite interpolation, which uses the
velocities too. Everything is batched over leading dimensions of p0 / v0, so a fit can
evaluate many parameter sets (a Jacobian) in one call.
"""
import numpy as np

G = 9.81            # m/s^2
K_DRAG = 0.016      # 1/m
BALL_R = 0.02       # m
DT = 0.01           # s: RK4 step (max error 4e-9 m over 2.3 s at up to 40 m/s, vs a 0.5 ms step; 0.002 cost 5x the time)
MAX_T = 60.0        # s: simulate_each returns NaN for rows read further from their start (no real flight is that long)


def _accel(v, g, k):
    """g, k: scalars, or arrays broadcasting against v[..., :1] (per batch row)."""
    a = -k * np.sqrt((v * v).sum(axis=-1, keepdims=True)) * v    # (np.linalg.norm: 3x slower here)
    a[..., 2:3] -= g
    return a


try:                                    # optional: compiled RK4, ~the same numbers, far less overhead
    import numba as _nb
except ImportError:                     # (plain numpy below otherwise)
    _nb = None

if _nb is not None:
    @_nb.njit(cache=True, error_model="numpy")
    def _rk4_rows(p0, v0, g, k, n, h):
        M = p0.shape[0]
        P = np.empty((n + 1, M, 3))
        V = np.empty((n + 1, M, 3))
        P[0], V[0] = p0, v0
        a = np.empty((4, 3))
        vs = np.empty((4, 3))
        for m in range(M):
            p = p0[m].copy()
            v = v0[m].copy()
            for i in range(n):
                vs[0] = v
                for s in range(4):
                    if s > 0:
                        c = 0.5 * h if s < 3 else h
                        for d in range(3):
                            vs[s, d] = v[d] + c * a[s - 1, d]
                    sp = np.sqrt(vs[s, 0] ** 2 + vs[s, 1] ** 2 + vs[s, 2] ** 2)
                    for d in range(3):
                        a[s, d] = -k[m] * sp * vs[s, d]
                    a[s, 2] -= g[m]
                for d in range(3):
                    p[d] = p[d] + h / 6 * (vs[0, d] + 2 * vs[1, d] + 2 * vs[2, d] + vs[3, d])
                    v[d] = v[d] + h / 6 * (a[0, d] + 2 * a[1, d] + 2 * a[2, d] + a[3, d])
                P[i + 1, m] = p
                V[i + 1, m] = v
        return P, V


def _integrate(p0, v0, T, g, k, dt):
    """States at n+1 evenly spaced times from 0 to T (T may be negative)."""
    n = max(1, int(np.ceil(abs(T) / dt)))
    h = T / n
    if _nb is not None:
        p0, v0 = np.asarray(p0, float), np.asarray(v0, float)
        if p0.shape != v0.shape:
            p0, v0 = np.broadcast_arrays(p0, v0)
        shp = p0.shape
        m = p0.size // 3
        gg, kk = np.asarray(g, float), np.asarray(k, float)
        gg = gg.reshape(-1) if gg.size == m else np.broadcast_to(gg, shp[:-1] + (1,)).reshape(-1)
        kk = kk.reshape(-1) if kk.size == m else np.broadcast_to(kk, shp[:-1] + (1,)).reshape(-1)
        P, V = _rk4_rows(np.ascontiguousarray(p0.reshape(-1, 3)), np.ascontiguousarray(v0.reshape(-1, 3)),
                         np.ascontiguousarray(gg), np.ascontiguousarray(kk), n, h)
        grid = np.arange(n + 1) * h                         # (= np.linspace(0, T, n + 1))
        grid[-1] = T
        return grid, P.reshape((n + 1,) + shp), V.reshape((n + 1,) + shp)
    P, V = [p0], [v0]
    p, v = p0, v0
    for _ in range(n):
        a1 = _accel(v, g, k)
        v2 = v + 0.5 * h * a1
        a2 = _accel(v2, g, k)
        v3 = v + 0.5 * h * a2
        a3 = _accel(v3, g, k)
        v4 = v + h * a3
        a4 = _accel(v4, g, k)
        p = p + h / 6 * (v + 2 * v2 + 2 * v3 + v4)
        v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        P.append(p)
        V.append(v)
    return np.linspace(0.0, T, n + 1), np.stack(P), np.stack(V)


def _hermite(grid, P, V, g, k, ts):
    """Positions/velocities at ts from grid states (grid ascending)."""
    i = np.clip(np.searchsorted(grid, ts, side="right") - 1, 0, len(grid) - 2)
    h = grid[i + 1] - grid[i]
    s = (ts - grid[i]) / h
    p0, p1, v0, v1 = P[i], P[i + 1], V[i], V[i + 1]
    a0, a1 = _accel(v0, g, k), _accel(v1, g, k)
    shape = (-1,) + (1,) * (P.ndim - 1)
    s, h = s.reshape(shape), h.reshape(shape)
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    pos = h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1
    # velocity: Hermite on v with the accelerations as slopes (more accurate than d/dt of pos)
    vel = h00 * v0 + h10 * h * a0 + h01 * v1 + h11 * h * a1
    return pos, vel


def simulate(p0, v0, ts, g=G, k=K_DRAG, dt=DT):
    """Positions and velocities (..., N, 3) at times ts (N,) seconds after the state (p0, v0).
    Times before the start (negative) are integrated backwards."""
    p0, v0 = np.asarray(p0, float), np.asarray(v0, float)
    ts = np.asarray(ts, float)
    lo, hi = min(0.0, float(ts.min(initial=0.0))), max(0.0, float(ts.max(initial=0.0)))
    grid, P, V = _grid(p0, v0, lo, hi, g, k, dt)
    pos, vel = _hermite(grid, P, V, g, k, ts)             # (N, ..., 3)
    return np.moveaxis(pos, 0, -2), np.moveaxis(vel, 0, -2)


def _grid(p0, v0, lo, hi, g, k, dt):
    grids, Ps, Vs = [], [], []
    if lo < 0:
        t, P, V = _integrate(p0, v0, lo, g, k, dt)
        grids.append(t[::-1][:-1]), Ps.append(P[::-1][:-1]), Vs.append(V[::-1][:-1])
    t, P, V = _integrate(p0, v0, hi if hi > 0 else dt, g, k, dt)
    grids.append(t), Ps.append(P), Vs.append(V)
    return np.concatenate(grids), np.concatenate(Ps), np.concatenate(Vs)


if _nb is not None:
    @_nb.njit(cache=True, error_model="numpy")
    def _hermite_each(grid, P, V, ts, g, k):
        """simulate_each's read-out: row b of the grid states at its own times ts[b]."""
        B, N = ts.shape
        M = grid.shape[0]
        pos, vel = np.empty((B, N, 3)), np.empty((B, N, 3))
        a0, a1 = np.empty(3), np.empty(3)
        for b in range(B):
            for j in range(N):
                t = ts[b, j]
                i = np.searchsorted(grid, t, side="right") - 1
                i = min(max(i, 0), M - 2)
                h = grid[i + 1] - grid[i]
                s = (t - grid[i]) / h
                w0, w1 = V[i, b], V[i + 1, b]
                n0 = np.sqrt(w0[0] * w0[0] + w0[1] * w0[1] + w0[2] * w0[2])
                n1 = np.sqrt(w1[0] * w1[0] + w1[1] * w1[1] + w1[2] * w1[2])
                for d in range(3):
                    a0[d] = -k[b] * n0 * w0[d]
                    a1[d] = -k[b] * n1 * w1[d]
                a0[2] -= g[b]
                a1[2] -= g[b]
                h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
                h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
                for d in range(3):
                    pos[b, j, d] = h00 * P[i, b, d] + h10 * h * w0[d] + h01 * P[i + 1, b, d] + h11 * h * w1[d]
                    vel[b, j, d] = h00 * w0[d] + h10 * h * a0[d] + h01 * w1[d] + h11 * h * a1[d]
        return pos, vel


if _nb is not None:
    @_nb.njit(cache=True, error_model="numpy")
    def _each(p0, v0, ts, g, k, dt):
        """simulate_each in one call: _grid's grid and states (same steps), then the read-out."""
        lo, hi = 0.0, 0.0
        for b in range(ts.shape[0]):
            for j in range(ts.shape[1]):
                lo, hi = min(lo, ts[b, j]), max(hi, ts[b, j])
        B = p0.shape[0]
        T = hi if hi > 0 else dt
        nf = max(1, int(np.ceil(abs(T) / dt)))
        Pf, Vf = _rk4_rows(p0, v0, g, k, nf, T / nf)
        gf = np.arange(nf + 1) * (T / nf)
        gf[-1] = T
        if lo < 0:
            nb = max(1, int(np.ceil(abs(lo) / dt)))
            Pb, Vb = _rk4_rows(p0, v0, g, k, nb, lo / nb)
            gb = np.arange(nb + 1) * (lo / nb)
            gb[-1] = lo
            M = nb + nf + 1
            grid, P, V = np.empty(M), np.empty((M, B, 3)), np.empty((M, B, 3))
            for i in range(nb):                       # backwards part, ascending, without its t = 0
                grid[i], P[i], V[i] = gb[nb - i], Pb[nb - i], Vb[nb - i]
            grid[nb:], P[nb:], V[nb:] = gf, Pf, Vf
        else:
            grid, P, V = gf, Pf, Vf
        return _hermite_each(grid, P, V, ts, g, k)


def simulate_each(p0, v0, ts, g=G, k=K_DRAG, dt=DT):
    """Like simulate, but row b of the batch (B, 3) is read at its own times ts[b] (B, N).
    g and k may be scalars or per-row arrays (B,)."""
    p0, v0, ts = np.asarray(p0, float), np.asarray(v0, float), np.asarray(ts, float)
    B = len(p0)
    bad = ~np.all(np.isfinite(ts.reshape(B, -1)) & (np.abs(ts.reshape(B, -1)) <= MAX_T), axis=1)
    if bad.any():                     # e.g. a wild trial step of a fit: NaN rows (rejected), not a grid of 1e9 steps
        ts = np.where(bad.reshape((B,) + (1,) * (ts.ndim - 1)), 0.0, ts)
        pos, vel = simulate_each(p0, v0, ts, g, k, dt)
        pos[bad], vel[bad] = np.nan, np.nan
        return pos, vel
    if _nb is not None:
        g, k = np.asarray(g, float), np.asarray(k, float)
        gg = g if g.shape == (B,) else np.broadcast_to(g, (B,))
        kk = k if k.shape == (B,) else np.broadcast_to(k, (B,))
        return _each(np.ascontiguousarray(p0), np.ascontiguousarray(v0), np.ascontiguousarray(ts.reshape(B, -1)),
                     np.ascontiguousarray(gg), np.ascontiguousarray(kk), float(dt))
    g = np.broadcast_to(np.asarray(g, float), (B,))[:, None]
    k = np.broadcast_to(np.asarray(k, float), (B,))[:, None]
    lo, hi = min(0.0, float(ts.min(initial=0.0))), max(0.0, float(ts.max(initial=0.0)))
    grid, P, V = _grid(p0, v0, lo, hi, g, k, dt)             # (M,), (M, B, 3)
    i = np.clip(np.searchsorted(grid, ts, side="right") - 1, 0, len(grid) - 2)   # (B, N)
    rows = np.arange(B)[:, None]
    h = (grid[i + 1] - grid[i])[..., None]
    s = ((ts - grid[i]) / h[..., 0])[..., None]
    q0, q1, w0, w1 = P[i, rows], P[i + 1, rows], V[i, rows], V[i + 1, rows]
    gg, kk = g[:, :, None], k[:, :, None]
    a0, a1 = _accel(w0, gg, kk), _accel(w1, gg, kk)
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return (h00 * q0 + h10 * h * w0 + h01 * q1 + h11 * h * w1,
            h00 * w0 + h10 * h * a0 + h01 * w1 + h11 * h * a1)

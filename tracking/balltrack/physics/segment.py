"""Pass 1: split a run of tracked 3D points into flights (gravity + drag arcs) and find the
impacts between them.

Each triangulated point is precise sideways but noisy in depth (along the line of sight from
the cameras), so residuals are whitened: sideways error / (sigma_px Z / f), depth error /
(sigma_px Z^2 / (f b)). A flight is fitted robustly (soft-L1) and split where two gravity parabolas fit best,
recursively, whenever two arcs explain its points significantly better than one: the drop in
(outlier-clipped) chi-square must beat a BIC penalty for the 7 extra unknowns. A fixed RMS
cut-off misses bounces that mostly change the motion along the line of sight, where depth is
noisy. Adjacent flights that pass the same test the other way are merged back. Flights with
fewer than MIN_PAIRS inliers, an RMS still above DROP_RMS, or a mean speed under MIN_SPEED (a
stationary shoe the tracker sat on, "fitted" as a small toss) or a speed over MAX_SPEED are
dropped. Adjacent flights share an impact (the split is the impact); across a gap left by
dropped points, only if their arcs meet (within MEET noise units). Surfaces here come from
noisy velocities; pass 2 re-labels them from its refined ones.
"""
import numpy as np

from .flight import G, K_DRAG, simulate
from .impacts import bounce, classify
from .lsq import solve

MAX_GAP = 8            # pairs bridged inside a run
MIN_PAIRS = 8          # shortest flight (70 ms); 5 points against 6 unknowns overfit
SIGMA_PX = 1.0
DROP_RMS = 3.0
SPLIT_PARAMS = 7       # a split adds 6 flight unknowns plus where to split
OUTLIER = 4.0          # whitened residual (per component RMS) above which a point is an outlier
MIN_SPEED = 2.0        # m/s: mean speed below which a "flight" is not a ball in play
MAX_SPEED = 80.0       # m/s: faster than any squash ball (record ~78 m/s): an overfitted piece
MAX_BRIDGE_S = 0.25    # s: two flights this far apart can still meet at an impact...
MEET = 5.0             # ...if their arcs come this close, in units of the expected 3D noise
IMPACT_SLACK = 0.02    # s searched either side of the gap between two flights


def runs(ks, max_gap=MAX_GAP):
    out = []
    for k in sorted(ks):
        if out and k - out[-1][-1] <= max_gap + 1:     # up to max_gap missing pairs
            out[-1].append(k)
        else:
            out.append([k])
    return out


def whiteners(X, cams):
    """(N, 3, 3) matrices turning a 3D error at X into units of its expected noise."""
    c0, c1 = cams["cam0"].center(), cams["cam1"].center()
    cm, b = (c0 + c1) / 2, float(np.linalg.norm(c1 - c0))
    f = float(np.mean([cams[c].K[0, 0] for c in ("cam0", "cam1")]))
    d = np.asarray(X, float) - cm
    Z = np.linalg.norm(d, axis=1)
    u = d / Z[:, None]
    uu = u[:, :, None] * u[:, None, :]
    lat, dep = SIGMA_PX * Z / f, SIGMA_PX * Z ** 2 / (f * b)
    return (np.eye(3)[None] - uu) / lat[:, None, None] + uu / dep[:, None, None]


def _parabola(t, X, W, g):
    """Weighted linear fit of p0 + v0 tau - g tau^2 / 2 (no drag): (p0, v0, clipped cost)."""
    tau = t - t[0]
    A = np.zeros((len(t), 3, 6))
    A[:, :, :3] = np.eye(3)
    A[:, :, 3:] = tau[:, None, None] * np.eye(3)
    y = X.copy()
    y[:, 2] += 0.5 * g * tau ** 2
    WA, Wy = W @ A, (W @ y[:, :, None])[:, :, 0]
    th = np.linalg.lstsq(WA.reshape(-1, 6), Wy.ravel(), rcond=None)[0]
    r2 = np.sum(((WA @ th) - Wy) ** 2, axis=1)
    return th[:3], th[3:], float(np.sum(np.minimum(r2, 3 * OUTLIER ** 2)))


def _fit(t, X, W, g, kd):
    p0, v0, _ = _parabola(t, X, W, g)
    tau = t - t[0]

    def fun(P):
        pos = simulate(P[:, :3], P[:, 3:], tau, g, kd)[0]
        return np.einsum("nij,bnj->bni", W, pos - X[None]).reshape(len(P), -1)

    r = solve(fun, np.concatenate([p0, v0]))
    e = np.linalg.norm(r.residuals.reshape(-1, 3), axis=1) / np.sqrt(3)
    return r.x[:3], r.x[3:], e


def _chi2(e):
    return float(np.sum(np.minimum(3 * e ** 2, 3 * OUTLIER ** 2)))


def _piece(ix, t, X, W, g, kd):
    p0, v0, e = _fit(t[ix], X[ix], W[ix], g, kd)
    inl = e < OUTLIER
    rms = float(np.sqrt(np.mean(e[inl] ** 2))) if inl.any() else np.inf
    return {"ix": ix, "p0": p0, "v0": v0, "inl": inl, "rms": rms, "chi2": _chi2(e)}


def _better_split(one, two, n):
    return one["chi2"] - sum(p["chi2"] for p in two) > SPLIT_PARAMS * np.log(3 * n)


def _keep(p):
    return p["inl"].sum() >= MIN_PAIRS and p["rms"] <= DROP_RMS


def _segment(ix, t, X, W, g, kd):
    if len(ix) < MIN_PAIRS:
        return []
    p = _piece(ix, t, X, W, g, kd)
    if len(ix) >= 2 * MIN_PAIRS:
        cost = lambda a: _parabola(t[a], X[a], W[a], g)[2]
        s = min(range(MIN_PAIRS, len(ix) - MIN_PAIRS + 1), key=lambda s: cost(ix[:s]) + cost(ix[s:]))
        two = [_piece(ix[:s], t, X, W, g, kd), _piece(ix[s:], t, X, W, g, kd)]
        if _better_split(p, two, len(ix)):
            return _segment(ix[:s], t, X, W, g, kd) + _segment(ix[s:], t, X, W, g, kd)
    return [p] if _keep(p) else []


def _merge(pieces, t, X, W, g, kd):
    i = 0
    while i < len(pieces) - 1:
        a, b = pieces[i], pieces[i + 1]
        if b["ix"][0] == a["ix"][-1] + 1:            # adjacent: nothing dropped between them
            m = _piece(np.concatenate([a["ix"], b["ix"]]), t, X, W, g, kd)
            if _keep(m) and not _better_split(m, [a, b], len(m["ix"])):
                pieces[i:i + 2] = [m]
                continue
        i += 1
    return pieces


def _plausible(p, t, g, kd):
    ts = t[p["ix"]] - t[p["ix"][0]]
    speed = np.linalg.norm(simulate(p["p0"], p["v0"], ts, g, kd)[1], axis=1)
    return speed.mean() >= MIN_SPEED and speed.max() <= MAX_SPEED


def _impact(a, b, g, kd, cams):
    adjacent = b["i0"] == a["i1"] + 1
    if not adjacent and b["t0"] - a["t1"] > MAX_BRIDGE_S:
        return None
    ts = np.arange(a["t1"] - IMPACT_SLACK, b["t0"] + IMPACT_SLACK, 0.0005)
    pa, va = simulate(a["p0"], a["v0"], ts - a["t0"], g, kd)
    pb, vb = simulate(b["p0"], b["v0"], ts - b["t0"], g, kd)
    W = whiteners((pa + pb) / 2, cams)
    d = np.linalg.norm(np.einsum("nij,nj->ni", W, pa - pb), axis=1) / np.sqrt(3)
    j = int(np.argmin(d))
    if not adjacent and d[j] > MEET:
        return None
    X, v_in, v_out = (pa[j] + pb[j]) / 2, va[j], vb[j]
    surface = classify(X, v_in, v_out)
    e, grip = bounce(surface, v_in, v_out)
    return {"t": float(ts[j]), "X": X.tolist(), "v_in": v_in.tolist(), "v_out": v_out.tolist(),
            "surface": surface, "speed_in": float(np.linalg.norm(v_in)),
            "speed_out": float(np.linalg.norm(v_out)), "restitution": e, "grip": grip}


def pass1(k, t, X, cams, g=G, kd=K_DRAG):
    """Flights and impacts for one run of tracked points (pairs k, times t, 3D points X)."""
    k, t, X = np.asarray(k), np.asarray(t, float), np.asarray(X, float)
    if len(k) < MIN_PAIRS:
        return {"flights": [], "impacts": [], "g": g, "k": kd}
    W = whiteners(X, cams)
    pieces = _merge(_segment(np.arange(len(k)), t, X, W, g, kd), t, X, W, g, kd)
    flights = []
    for p in pieces:
        if not _plausible(p, t, g, kd):
            continue
        ix = p["ix"]
        flights.append({"t0": float(t[ix[0]]), "t1": float(t[ix[-1]]), "i0": int(ix[0]), "i1": int(ix[-1]),
                        "p0": p["p0"].tolist(),
                        "v0": p["v0"].tolist(), "pairs": k[ix[p["inl"]]].tolist(),
                        "outliers": k[ix[~p["inl"]]].tolist(), "rms": p["rms"]})
    impacts = []
    for i in range(len(flights) - 1):
        imp = _impact(flights[i], flights[i + 1], g, kd, cams)
        if imp is not None:
            impacts.append(dict(imp, flight_before=i, flight_after=i + 1))
    return {"flights": flights, "impacts": impacts, "g": g, "k": kd}


def evaluate(flights, ts, g=G, kd=K_DRAG, slack=3 / 114.0):
    """Fitted positions (N, 3) at times ts; NaN where no flight covers t."""
    ts = np.asarray(ts, float)
    out = np.full((len(ts), 3), np.nan)
    if not flights:
        return out
    starts = np.array([f["t0"] for f in flights])
    idx = np.searchsorted(starts, ts, side="right") - 1
    for i in np.unique(idx[idx >= 0]):
        f = flights[i]
        m = (idx == i) & (ts <= f["t1"] + slack)
        if m.any():
            out[m] = simulate(np.array(f["p0"]), np.array(f["v0"]), ts[m] - f["t0"], g, kd)[0]
    return out

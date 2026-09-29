"""Pass 2: refine each rally (a chain of flights joined by impacts) against the pixels.

Unknowns per chain: the first flight's start (p0, v0), then per impact its time and the outgoing
velocity. The impact position is where the incoming arc is at that time, so consecutive
flights meet by construction. Residuals:
- every pixel observation vs the arc at that camera's own capture time, projected through the
  full lens model (soft-L1, 1 px scale);
- a wall or floor impact must lie on its plane (the ball centre one radius off the surface),
  held within PLANE_SIGMA as an exact quadratic penalty. This anchors depth at every bounce;
- with g and k free, a weak prior keeps k near the textbook value.
Surfaces are re-labelled from the refined velocities, refitting once if any changed. A chain
whose fit fails or ends worse than pass 1 in median pixel error keeps pass 1.

g and k are shared by a whole segment: each chain with enough data is fitted with them free,
the values are pooled by inverse variance, and every chain is refitted with them fixed.
"""
from dataclasses import dataclass

import numpy as np

from .flight import G, K_DRAG, simulate, simulate_each
from .impacts import PLANES, bounce, classify
from .lsq import solve

CAMS = ("cam0", "cam1")
PX = 1.0
PLANE_SIGMA = 0.0005       # m: tight; a few hundred pixel residuals pull on it
K_PRIOR = (K_DRAG, 0.008)  # 1/m
SLACK = 0.03               # s: observations this far outside a flight may still belong to it
MIN_OBS_GK = 60            # observations for a chain to help estimate g and k


@dataclass
class Obs:
    cam: np.ndarray        # (N,) 0 / 1
    t: np.ndarray          # (N,) that camera's capture time, s
    uv: np.ndarray         # (N, 2) px
    k: np.ndarray          # (N,) pair index

    def take(self, m):
        return Obs(self.cam[m], self.t[m], self.uv[m], self.k[m])


def chains(p1):
    """Split a pass-1 result into chains of flights joined by impacts."""
    after = {imp["flight_before"]: imp for imp in p1["impacts"]}
    out, cur = [], None
    for i, f in enumerate(p1["flights"]):
        if cur is None:
            cur = {"flights": [f], "impacts": []}
        else:
            cur["flights"].append(f)
        if i in after:
            cur["impacts"].append(after[i])
        else:
            out.append(cur)
            cur = None
    return out


class _Chain:
    def __init__(self, chain, obs, cams, g, kd, free_gk, surfaces):
        fl = chain["flights"]
        self.cams, self.g, self.kd, self.free = cams, g, kd, free_gk
        self.T0, self.T1 = fl[0]["t0"], fl[-1]["t1"]
        self.tau0 = np.array([imp["t"] for imp in chain["impacts"]])
        self.surfaces = list(surfaces)
        self.obs = obs.take((obs.t >= self.T0 - SLACK) & (obs.t <= self.T1 + SLACK))
        bounds = np.concatenate([[self.T0 - SLACK], self.tau0, [self.T1 + SLACK]])
        self.sets = [np.nonzero((self.obs.t >= bounds[j] - SLACK) & (self.obs.t <= bounds[j + 1] + SLACK))[0]
                     for j in range(len(fl))]
        self.planes = [(j, PLANES[s]) for j, s in enumerate(self.surfaces) if s in PLANES]
        # initial parameters from pass 1
        x = list(fl[0]["p0"]) + list(fl[0]["v0"])
        for j, imp in enumerate(chain["impacts"]):
            f = fl[j + 1]
            v = simulate(np.array(f["p0"]), np.array(f["v0"]), [imp["t"] - f["t0"]], g, kd)[1][0]
            x += [0.0] + list(v)
        if free_gk:
            x += [g, kd]
        self.x0 = np.array(x)

    def unpack(self, X):
        n = len(self.tau0)
        p0, v0 = X[:, :3], X[:, 3:6]
        imp = X[:, 6:6 + 4 * n].reshape(len(X), n, 4)
        taus, vouts = self.tau0[None] + imp[:, :, 0], imp[:, :, 1:]
        if self.free:
            g, kd = X[:, -2], X[:, -1]
        else:
            g, kd = np.full(len(X), self.g), np.full(len(X), self.kd)
        return p0, v0, taus, vouts, g, kd

    def starts(self, X):
        """Per flight: (start time (B,), start position (B, 3), start velocity (B, 3))."""
        p0, v0, taus, vouts, g, kd = self.unpack(X)
        out = [(np.full(len(X), self.T0), p0, v0)]
        for j in range(taus.shape[1]):
            t, p, v = out[-1]
            pj = simulate_each(p, v, (taus[:, j] - t)[:, None], g, kd)[0][:, 0]
            out.append((taus[:, j], pj, vouts[:, j]))
        return out, g, kd

    def positions(self, X):
        st, g, kd = self.starts(X)
        B, N = len(X), len(self.obs.t)
        pos = np.full((B, N, 3), np.nan)
        for j, ix in enumerate(self.sets):
            if not len(ix):
                continue
            t, p, v = st[j]
            P = simulate_each(p, v, self.obs.t[ix][None] - t[:, None], g, kd)[0]
            lo = t[:, None]
            hi = st[j + 1][0][:, None] if j + 1 < len(st) else np.full((B, 1), np.inf)
            first = -np.inf if j == 0 else lo
            mine = (self.obs.t[ix][None] >= first) & (self.obs.t[ix][None] < hi)
            cur = pos[:, ix]
            cur[mine] = P[mine]
            pos[:, ix] = cur
        return pos, st

    def pixels(self, pos):
        uv = np.empty(pos.shape[:2] + (2,))
        for ci, c in enumerate(CAMS):
            m = self.obs.cam == ci
            if m.any():
                uv[:, m] = self.cams[c].project(pos[:, m].reshape(-1, 3)).reshape(len(pos), -1, 2)
        return uv

    def residuals(self, X):
        pos, st = self.positions(X)
        r = [((self.pixels(np.nan_to_num(pos, nan=1e3)) - self.obs.uv[None]) / PX).reshape(len(X), -1)]
        if self.free:
            r.append(((X[:, -1] - K_PRIOR[0]) / K_PRIOR[1])[:, None])
        exact = [((st[j][1][:, axis] - value) / PLANE_SIGMA)[:, None] for j, (axis, value) in
                 ((j + 1, pl) for j, pl in self.planes)]
        return np.hstack(r + exact)

    @property
    def n_exact(self):
        return len(self.planes)


def _px_errors(model, X):
    pos, _ = model.positions(X[None])
    return np.linalg.norm(model.pixels(pos)[0] - model.obs.uv, axis=1)


def _pass1_px(chain, model, g, kd):
    """Median pixel error of the pass-1 arcs (not joined) on the same observations."""
    fl = chain["flights"]
    starts = np.array([f["t0"] for f in fl])
    j = np.clip(np.searchsorted(starts, model.obs.t, side="right") - 1, 0, len(fl) - 1)
    pos = np.empty((len(model.obs.t), 3))
    for i in np.unique(j):
        f = fl[i]
        m = j == i
        pos[m] = simulate(np.array(f["p0"]), np.array(f["v0"]), model.obs.t[m] - f["t0"], g, kd)[0]
    return float(np.median(np.linalg.norm(model.pixels(pos[None])[0] - model.obs.uv, axis=1)))


def _result(chain, model, X, res):
    st, g, kd = model.starts(X[None])
    flights, impacts = [], []
    for j, f in enumerate(chain["flights"]):
        t0, p, v = float(st[j][0][0]), st[j][1][0], st[j][2][0]
        t1 = float(st[j + 1][0][0]) if j + 1 < len(st) else f["t1"]
        flights.append(dict(f, t0=t0, t1=t1, p0=p.tolist(), v0=v.tolist()))
    for j, imp in enumerate(chain["impacts"]):
        t, X_imp, v_out = float(st[j + 1][0][0]), st[j + 1][1][0], st[j + 1][2][0]
        v_in = simulate(np.array(flights[j]["p0"]), np.array(flights[j]["v0"]), [t - flights[j]["t0"]],
                        float(g[0]), float(kd[0]))[1][0]
        surface = classify(X_imp, v_in, v_out)
        e, grip = bounce(surface, v_in, v_out)
        impacts.append(dict(imp, t=t, X=X_imp.tolist(), v_in=v_in.tolist(), v_out=v_out.tolist(),
                            surface=surface, speed_in=float(np.linalg.norm(v_in)),
                            speed_out=float(np.linalg.norm(v_out)), restitution=e, grip=grip))
    return {"flights": flights, "impacts": impacts, "g": float(g[0]), "k": float(kd[0]),
            "cov_gk": res.cov[-2:, -2:].tolist() if model.free else None}


def refine_chain(chain, obs, cams, g=G, kd=K_DRAG, free_gk=False):
    """A fit that wanders off (overflow, NaN) ends in the pass-1 fallback, so numpy's warnings on
    the way are expected."""
    with np.errstate(all="ignore"):
        return _refine_chain(chain, obs, cams, g, kd, free_gk)


def _refine_chain(chain, obs, cams, g, kd, free_gk):
    surfaces = [imp["surface"] for imp in chain["impacts"]]
    model = _Chain(chain, obs, cams, g, kd, free_gk, surfaces)
    px1 = _pass1_px(chain, model, g, kd) if len(model.obs.t) else np.inf
    fallback = dict(chain, g=g, k=kd, cov_gk=None, px_median=px1, px_median_pass1=px1, ok=False)
    if len(model.obs.t) < 3 * len(model.x0):
        return fallback
    for _ in range(2):
        res = solve(model.residuals, model.x0, f_scale=PX, n_exact=model.n_exact)
        if not res.ok:
            return fallback
        out = _result(chain, model, res.x, res)
        new = [imp["surface"] for imp in out["impacts"]]
        if new == model.surfaces:
            break
        model = _Chain(chain, obs, cams, g, kd, free_gk, new)
    px2 = float(np.median(_px_errors(model, res.x)))
    if not np.isfinite(px2) or px2 > px1:
        return fallback
    return dict(out, px_median=px2, px_median_pass1=px1, ok=True)


def refine(chain_list, obs, cams):
    """(refined chains, g, k, number of chains that kept pass 1)."""
    gs, ks, wg, wk = [], [], [], []
    for c in chain_list:
        m = (obs.t >= c["flights"][0]["t0"] - SLACK) & (obs.t <= c["flights"][-1]["t1"] + SLACK)
        if m.sum() < MIN_OBS_GK:
            continue
        r = refine_chain(c, obs, cams, free_gk=True)
        if r["ok"] and r["cov_gk"] is not None:
            cov = np.array(r["cov_gk"])
            if np.all(np.isfinite(cov)) and cov[0, 0] > 0 and cov[1, 1] > 0:
                gs.append(r["g"]), ks.append(r["k"]), wg.append(1 / cov[0, 0]), wk.append(1 / cov[1, 1])
    g = float(np.average(gs, weights=wg)) if gs else G
    kd = float(np.average(ks, weights=wk)) if ks else K_DRAG
    out = [refine_chain(c, obs, cams, g, kd) for c in chain_list]
    return out, g, kd, sum(not c["ok"] for c in out)

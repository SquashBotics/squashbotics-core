"""The live prediction engine: once the ball comes off the front wall, its remaining path.

Feed it the tracker's output one frame at a time, `update(k, frame)` (None when the tracker had
nothing), and it returns the current Prediction or None. It only ever sees the past.

- Wall detection: a gravity arc fitted to the last PRE_S of frames moving toward the front wall
  predicts when the ball reaches the wall's plane. Once a frame after that moment arrives, the
  ball has come off the wall (the incoming arc would have gone through it).
- Each frame after that: a joint fit, against the pixels in both cameras, of the incoming flight
  and the rebound, meeting at the wall and held on its plane (M4's pass-2 chain model). The
  incoming flight has many frames, so it pins where and when the ball hit the wall; the first
  frames after only have to fix the rebound velocity. They can't at first: the rebound heads back
  roughly along the cameras' line of sight, which barely moves in the images. So the rebound has
  a physical prior from the measured front-wall bounces (restitution into the wall, grip along
  it, with generous spreads); as frames arrive the pixels take over.
- The rebound is propagated with bounces off the floor and walls (predict/propagate.py), for the
  best fit and for N_DRAWS draws from the fit's uncertainty, giving the spread of the landing.
- Once the ball is clearly past a predicted bounce (side wall, floor...), that bounce joins the
  fit as another impact held on its plane, with the same kind of prior from that surface's
  measured bounces, so the fit keeps refining through bounces. After MAX_BOUNCES the prediction
  is held. It ends when new frames disagree with it by more than DEVIATE_PX (a racket hit),
  after MAX_MISS frames without the ball, or when its path is over.
"""
from dataclasses import dataclass, field

import numpy as np

from ..court import LENGTH, WIDTH
from ..physics.flight import BALL_R, simulate
from ..physics.impacts import PLANES
from ..physics.lsq import solve
from ..physics.fit import _cams_at
from ..physics.refine import Obs, _Chain
from ..physics.segment import OUTLIER, _parabola, whiteners
from .params import restitution
from .propagate import propagate

CAMS = ("cam0", "cam1")
WALL_Y = LENGTH - BALL_R
BUFFER_S = 0.6        # s of tracked frames kept
PRE_S = 0.3           # s of incoming flight used
MIN_PRE = 6           # frames of incoming flight needed
MIN_VY = 1.0          # m/s toward the front wall
MAX_MISS = 8          # frames without the ball before giving up
DEVIATE_PX = 30.0     # observed vs predicted, px, in either camera (a different shot)
DEVIATE_HELD_PX = 60.0  # the same once the prediction is held past a predicted bounce
CHECK_FROM = 3        # frames after the wall before disagreement can end a prediction
MIN_POST = 2          # frames after the fitted wall moment before a prediction is published
MAX_WAIT = 15         # fits tried after a detection without any usable prediction: give up (or 3x this many frames)
N_DRAWS = int(__import__("os").environ.get("PREDICT_DRAWS", 64))
FIT_TOL = float(__import__("os").environ.get("PREDICT_FIT_TOL", 1e-6))   # relative cost change to stop the per-frame fit (1e-10: 1.5x the time, same paths; iteration caps of 2-4 break paths)
FIT_ITER = int(__import__("os").environ.get("PREDICT_FIT_ITER", 100))
FIT_ITER_EARLY = int(__import__("os").environ.get("PREDICT_FIT_ITER_EARLY", 8))   # in the first EARLY_POST frames after the wall the fit is ill-posed (depth along the line of sight): left to run (~24 iterations, up to 78) it often runs off and is rejected
EARLY_POST = int(__import__("os").environ.get("PREDICT_EARLY_POST", 20))   # (10: the fits just after it took 31 ms on average vs 26, and 7 fewer shots got a prediction at 200-300 s)
HORIZON = 2.0         # s of path from the wall
PRIOR_N = tuple(float(x) for x in __import__("os").environ.get("PREDICT_PRIOR_N", "0.08,0.3").split(","))   # prior spread of the rebound into the wall: 8% of the speed in + 0.3 m/s (measured: ~7% robust)
PRIOR_T = tuple(float(x) for x in __import__("os").environ.get("PREDICT_PRIOR_T", "0.15,0.5").split(","))   # ...and along it: 15% + 0.5 m/s (measured grip: ~5% robust, 9% sd)
PX_SIGMA = float(__import__("os").environ.get("PREDICT_PX_SIGMA", 3.0))   # px: a pixel's noise against the priors (a moving robot's predicted poses: ~3 px p95, smooth from frame to frame)
BOUNCE_SEEN_S = 3 / 114  # a predicted bounce joins the fit once the ball is this far past it
MAX_BOUNCES = 3          # bounces after the front wall that join the fit; then the prediction is held
GROUP = {"front": "front", "left": "side", "right": "side", "back": "back", "floor": "floor"}
LOCAL_S = 0.15          # s of the newest tracked frames for the local restart (mid-flight)...
LOCAL_MIN = 8           # ...at least this many, all after the last impact
LOCAL_GATE = 0.30       # m: a restart further than this from the newest measured ball is a bad arc (stray frames)
WALL_EARLY_S = 2 / 114  # the arc may say the wall is still this far ahead...
WALL_LATE_S = 8 / 114   # ...or already this long ago (depth, so timing, is noisy at the wall)
EARLY = __import__("os").environ.get("PREDICT_EARLY", "1") == "1"   # 1: also predict on the way IN, from just off the racket to the front wall
EARLY_S = 0.12          # s of the newest frames for the incoming arc...
EARLY_MIN = 5           # ...at least this many (~45 ms after the hit at 114 fps)
EARLY_REFIT = int(__import__("os").environ.get("PREDICT_EARLY_REFIT", 6))   # frames an early prediction is reused while the ball stays on it (refitting every frame: ~30x the time per in-flight frame)


def robust_arc(t, X, cams, g):
    """Gravity arc (p0, v0 at t[0]) through 3D points, dropping the worst point and refitting
    while any is more than OUTLIER noise units off (junk frames right before the wall would
    otherwise flip it). Returns the fit and the mask of points kept."""
    W = whiteners(X, cams)
    a = np.array([0.0, 0.0, -g])
    keep = np.ones(len(t), bool)
    while True:
        p1, v1, _ = _parabola(t[keep], X[keep], W[keep], g)
        d = t[keep][0] - t[0]                       # re-reference the fit to t[0]
        p0, v0 = p1 - v1 * d + 0.5 * a * d ** 2, v1 - a * d
        tau = (t - t[0])[:, None]
        e = np.linalg.norm(np.einsum("nij,nj->ni", W, p0 + v0 * tau + 0.5 * a * tau ** 2 - X), axis=1) / np.sqrt(3)
        worst = int(np.argmax(np.where(keep, e, -1)))
        if e[worst] < OUTLIER or keep.sum() <= max(3, 2 * len(t) // 3):
            return p0, v0, keep
        keep[worst] = False


@dataclass
class Frame:
    k: int
    t: float                  # pair (mid) time, s
    t_cam: dict               # cam -> that camera's capture time
    uv: dict                  # cam -> (u, v) px
    X: np.ndarray             # triangulated point


@dataclass
class Prediction:
    k: int                    # frame it was made at
    t_made: float
    n_post: int               # frames after the wall used
    wall: dict                # {"t", "X"}
    path: dict                # {"t": (N,), "X": (N, 3)} from the wall on (NaN after the end)
    events: list              # predicted bounces [{surface, t, X, v_in, v_out}]
    landing: dict | None      # first floor bounce {"X", "t", "sd_m", "sd_t"}
    held: bool = False        # past the first predicted bounce: not refitted
    extra: dict = field(default_factory=dict)

    def at(self, t):
        """Predicted position at time t (NaN outside the path)."""
        ts = self.path["t"]
        if not ts[0] <= t <= ts[-1]:
            return np.full(3, np.nan)
        return np.array([np.interp(t, ts, self.path["X"][:, i]) for i in range(3)])

    def to_json(self):
        return {"k": self.k, "t_made": self.t_made, "n_post": self.n_post, "held": self.held,
                "wall": self.wall, "landing": self.landing, "events": self.events,
                "path": self._path_json()}

    @classmethod
    def from_json(cls, d):
        X = np.array([[np.nan if v is None else v for v in row] for row in d["path"]["X"]], float).reshape(-1, 3)
        ts = d["path"]["t0"] + d["path"]["dt"] * np.arange(len(X))
        return cls(d["k"], d["t_made"], d["n_post"], d["wall"], {"t": ts, "X": X}, d["events"], d["landing"],
                   d.get("held", False))

    def _path_json(self, dt=0.01):
        """The path resampled every dt (10 ms keeps predictions_*.json small), NaN as null."""
        ts = self.path["t"]
        grid = np.arange(ts[0], ts[-1] + 1e-9, dt)
        X = np.column_stack([np.interp(grid, ts, self.path["X"][:, i]) for i in range(3)])
        X[grid > ts[np.isfinite(self.path["X"][:, 0])][-1] + 1e-9] = np.nan
        return {"t0": float(grid[0]), "dt": dt,
                "X": [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in X]}


class Predictor:
    def __init__(self, cams, params, seed=0, local=False, early=None):
        """cams: {cam: Camera} (a parked rig) or camera.MovingCameras (a robot: each frame's
        pixels are fitted with that pair's own camera poses). local: mid-flight, restart the
        path from a gravity arc through just the newest frames, propagated with the same bounce
        physics. For a moving robot: each frame's pose has its own error, so the joint fit
        reaching back to the wall hit is biased, and the fresh local state predicts the next
        0.1-0.5 s about twice as well. With parked cameras (exact poses) the joint fit is better."""
        self.cams, self.params, self.local = cams, params, local
        self.early_on = EARLY if early is None else early   # early: also the incoming shot's path (display only, n_post 0)
        self.buf = []
        self.rng = np.random.default_rng(seed)
        self.last_wall = -np.inf
        self._reset()

    def _reset(self):
        if getattr(self, "active", False) and (self.pred is None or self.pred.n_post < CHECK_FROM + 2):
            self.last_wall = -np.inf            # died at once: that wall hit may be detected again
        self.active, self.pred, self.miss, self.pre, self.post, self.impacts = False, None, 0, [], [], []
        self.tries = 0                          # fits tried since the detection (fit=False frames: none)
        self.early, self.early_age = None, 0    # the last early prediction and frames since it was fitted

    # --- frames ---------------------------------------------------------------------------
    def update(self, k, frame, fit=True):
        """fit=False: take the frame (buffers, checks) without refitting; returns the last prediction."""
        if frame is None:
            self.miss += 1
            if self.active and self.miss > MAX_MISS:
                self._reset()
            return self.pred if self.active else None
        self.miss = 0
        self.buf = [f for f in self.buf if f.t >= frame.t - BUFFER_S] + [frame]
        if self.active:
            if self.pred is not None and len(self.post) >= CHECK_FROM and self._deviates(frame):
                self._reset()
            elif self.pred is not None and frame.t > self.pred.path["t"][np.isfinite(self.pred.path["X"][:, 0])][-1]:
                self._reset()                                   # its path is over
            elif self.pred is not None and frame.t > self.pred.wall["t"] + HORIZON:
                self._reset()                                   # past the horizon (a rolling ball must not keep it alive)
            elif self.pred is None and (self.tries >= MAX_WAIT or len(self.post) >= 3 * MAX_WAIT):
                self._reset()                                   # detected, but nothing usable came of it
            else:
                self.post.append(frame)
                if not fit:
                    return self.pred
                self.tries += 1                                 # (fitting every frame: = len(post))
                return self._predict(frame)
        if not self.active and self._detect(frame):
            return self._predict(frame) if fit else None
        if not self.active and self.early_on and fit:
            return self._early(frame)
        return None

    def _early(self, frame):
        """Before the front wall: the incoming shot's whole path, from a gravity arc through the
        newest frames (all moving toward the front wall), propagated through the front-wall
        bounce and on with the same bounce physics. Display only: n_post 0, so it is never
        scored; the joint fit takes over once the ball comes off the wall. Reused for up to
        EARLY_REFIT frames while the newest ball stays within LOCAL_GATE of its path."""
        p = self.early
        if p is not None and self.early_age < EARLY_REFIT and frame.t < p.wall["t"]:
            X = p.at(frame.t)
            if np.isfinite(X).all() and np.linalg.norm(X - np.asarray(frame.X, float)) <= LOCAL_GATE:
                self.early_age += 1
                return p
        self.early, self.early_age = self._early_fit(frame), 0
        return self.early

    def _early_fit(self, frame):
        fs = [f for f in self.buf if f.t >= frame.t - EARLY_S]
        if len(fs) < EARLY_MIN:
            return None
        t = np.array([f.t for f in fs])
        X = np.array([f.X for f in fs])
        g = self.params["g"]
        with np.errstate(all="ignore"):
            p0, v0, keep = robust_arc(t, X, _cams_at(self.cams, frame.k), g)
        if not keep[-1] or keep.sum() < EARLY_MIN:
            return None
        tau, a = frame.t - t[0], np.array([0.0, 0.0, -g])
        pn, vn = p0 + v0 * tau + 0.5 * a * tau ** 2, v0 + a * tau
        if (not np.isfinite(pn).all() or vn[1] < MIN_VY or pn[1] >= WALL_Y
                or np.linalg.norm(pn - np.asarray(frame.X, float)) > LOCAL_GATE):
            return None                         # not heading in, already at the wall, or a bad arc
        out = propagate(pn[None], vn[None], frame.t, self.params, horizon=HORIZON)
        events = out["events"][0]
        front = next((e for e in events if e["surface"] == "front"), None)
        if front is None or not (0 <= front["X"][0] <= WIDTH and 0 < front["X"][2] < 5.0):
            return None                         # misses the front wall: not a shot to it
        floor = next((e for e in events if e["surface"] == "floor" and e["t"] > front["t"]), None)
        landing = None if floor is None else {"X": floor["X"], "t": floor["t"], "sd_m": None, "sd_t": None}
        return Prediction(frame.k, frame.t, 0, {"t": front["t"], "X": front["X"], "v": front["v_out"]},
                          {"t": out["t"], "X": out["X"][0]}, events, landing, False, {"early": True})

    def _deviates(self, frame):
        X = self.pred.at(frame.t)
        if not np.isfinite(X).all():
            return False
        lim = DEVIATE_HELD_PX if self.pred.held else DEVIATE_PX
        cams = _cams_at(self.cams, frame.k)
        return any(np.linalg.norm(cams[c].project(X[None])[0] - np.asarray(frame.uv[c])) > lim for c in CAMS)

    # --- wall detection -------------------------------------------------------------------
    def _detect(self, frame):
        """Off the wall once the incoming arc says the ball should have reached it by now. Its
        timing is loose (depth is noisy at the wall); the joint fit then solves for it."""
        if len(self.buf) < MIN_PRE + 1:
            return False
        post = self.buf[-1:]
        pre = [f for f in self.buf[:-1] if f.t >= frame.t - PRE_S]
        if len(pre) < MIN_PRE:
            return False
        t = np.array([f.t for f in pre])
        X = np.array([f.X for f in pre])
        p0, v0, keep = robust_arc(t, X, _cams_at(self.cams, frame.k), self.params["g"])
        if v0[1] < MIN_VY or keep.sum() < MIN_PRE or not keep[-1]:
            return False
        tau = t[0] + (WALL_Y - p0[1]) / v0[1]
        if not frame.t - WALL_LATE_S <= tau <= frame.t + WALL_EARLY_S or tau <= self.last_wall + 0.05:
            return False
        a = np.array([0.0, 0.0, -self.params["g"]])
        Xw = p0 + v0 * (tau - t[0]) + 0.5 * a * (tau - t[0]) ** 2
        if not (0 <= Xw[0] <= WIDTH and 0 < Xw[2] < 5.0):
            return False
        tau = float(np.clip(tau, pre[-1].t, frame.t))
        self.active, self.pre, self.post = True, [f for f, kk in zip(pre, keep) if kk], list(post)
        self.pre_fit = (t[0], p0, v0)
        vw = v0 + a * (tau - t[0])
        f = self.params["front"]
        e = float(restitution(f, np.linalg.norm(vw)))
        self.impacts = [("front", tau, [f["grip"] * vw[0], -e * vw[1], f["grip"] * vw[2]])]
        self.last_wall = tau
        return True

    # --- per-frame fit and prediction -----------------------------------------------------
    def _chain(self, until):
        """The flights so far: incoming, then one per stretch between observed impacts."""
        t0, p0, v0 = self.pre_fit
        fl = [{"t0": float(t0), "t1": float(self.pre[-1].t), "p0": list(p0), "v0": list(v0),
               "pairs": [f.k for f in self.pre], "outliers": []}]
        imps = []
        for j, (surface, tau, v_out) in enumerate(self.impacts):
            end = self.impacts[j + 1][1] if j + 1 < len(self.impacts) else until
            fl.append({"t0": float(tau), "t1": float(end), "p0": [0.0, 0.0, 0.0], "v0": list(v_out),
                       "pairs": [], "outliers": []})
            imps.append({"t": float(tau), "surface": surface, "flight_before": j, "flight_after": j + 1})
        return {"flights": fl, "impacts": imps}

    def _obs(self, frames):
        rows = [(ci, f.t_cam[c], *f.uv[c], f.k) for f in frames for ci, c in enumerate(CAMS)]
        a = np.array(rows, float)
        return Obs(a[:, 0].astype(int), a[:, 1], a[:, 2:4], a[:, 4].astype(int))

    def _seen_bounce(self, frame):
        """The next predicted bounce, once the ball is clearly past it (then it joins the fit)."""
        if self.pred is None:
            return None
        last = self.impacts[-1][1]
        nxt = next((e for e in self.pred.events if e["t"] > last + 1e-3), None)
        return nxt if nxt is not None and frame.t > nxt["t"] + BOUNCE_SEEN_S else None

    def _predict(self, frame):
        nxt = self._seen_bounce(frame)
        if nxt is not None:
            if len(self.impacts) > MAX_BOUNCES or nxt["surface"] == "front":   # (front again: a new shot)
                self.pred = Prediction(**{**self.pred.__dict__, "k": frame.k, "t_made": frame.t, "held": True})
                return self.pred
            self.impacts.append((nxt["surface"], nxt["t"], nxt["v_out"]))
        g, kd = self.params["g"], self.params["k"]
        with np.errstate(all="ignore"):
            model = _Chain(self._chain(frame.t), self._obs(self.pre + self.post), self.cams, g, kd, False,
                           [s for s, _, _ in self.impacts])
            npx = 2 * len(model.obs.t)

            def fun(X):
                r = model.residuals(X)
                r[:, :npx] /= PX_SIGMA                    # (the plane terms after them stay exact)
                return np.hstack([r, self._bounce_prior(X, model)])
            res = solve(fun, model.x0, f_scale=1.0, n_exact=model.n_exact + 3 * len(self.impacts),
                        tol=FIT_TOL, max_iter=FIT_ITER_EARLY if len(self.post) < EARLY_POST else FIT_ITER)
            if not res.ok:
                return self.pred
            taus = model.unpack(res.x[None])[2][0]
            if not np.isfinite(taus).all() or (taus > frame.t + BOUNCE_SEEN_S).any():
                return self.pred                # a seen bounce can't be in the future: the fit ran off
            D = self._draws(res)
            if len(D):
                td = model.unpack(D)[2]
                D = D[np.isfinite(td).all(axis=1) & (td <= frame.t + BOUNCE_SEEN_S + 0.05).all(axis=1)]
            X = np.vstack([res.x, D])
            st, _, _ = model.starts(X)
        if not all(np.isfinite(st[j][1][0]).all() and np.isfinite(st[j][2][0]).all() for j in range(len(st))):
            return self.pred
        tw = st[1][0][0]
        n_after = int(sum(f.t > tw for f in self.pre + self.post))
        if n_after < MIN_POST:
            return self.pred                    # not enough of the rebound seen yet
        self.pre_fit = (model.T0, res.x[:3], res.x[3:6])
        self.impacts = [(s, float(st[j + 1][0][0]), st[j + 1][2][0].tolist()) for j, (s, _, _) in enumerate(self.impacts)]
        self.pred = self._prediction(frame, model, st, n_after)
        if self.local:
            self.pred = self._restart(frame, self.pred)
        return self.pred

    def _restart(self, frame, p):
        """p restarted at frame from a gravity arc through the newest frames since the last
        impact (seen or passed), if there are LOCAL_MIN of them in the last LOCAL_S."""
        last = max([p.wall["t"]] + [e["t"] for e in p.events if e["t"] <= frame.t])
        fs = [f for f in self.buf if f.t > last + 0.01 and f.t >= frame.t - LOCAL_S]
        if len(fs) < LOCAL_MIN:
            return p
        t = np.array([f.t for f in fs])
        X = np.array([f.X for f in fs])
        g = self.params["g"]
        p0, v0, _ = robust_arc(t, X, _cams_at(self.cams, frame.k), g)
        tau, a = frame.t - t[0], np.array([0.0, 0.0, -g])
        pn, vn = p0 + v0 * tau + 0.5 * a * tau ** 2, v0 + a * tau
        if not np.isfinite(pn).all() or np.linalg.norm(pn - np.asarray(frame.X, float)) > LOCAL_GATE:
            return p                            # the arc misses the ball it was fitted to: keep the joint fit
        ts, Xs = p.path["t"], p.path["X"]
        i = int(np.searchsorted(ts, frame.t))
        if 0 < i < len(ts) and np.isfinite(Xs[i - 1:i + 1]).all() and ts[i] > ts[i - 1]:
            if vn @ ((Xs[i] - Xs[i - 1]) / (ts[i] - ts[i - 1])) < 0:
                return p                        # reversed with no impact: stray frames (racket, player), keep the joint fit
        end = p.path["t"][np.isfinite(p.path["X"][:, 0])][-1]
        if end <= frame.t:
            return p                            # its path is over: don't extend it past HORIZON
        out = propagate(pn[None], vn[None], frame.t, self.params, horizon=max(end - frame.t, 0.05))
        before = p.path["t"] < frame.t
        path = {"t": np.concatenate([p.path["t"][before], out["t"]]),
                "X": np.concatenate([p.path["X"][before], out["X"][0]])}
        events = [e for e in p.events if e["t"] < frame.t] + out["events"][0]
        floor = next((e for e in events if e["surface"] == "floor"), None)
        landing = p.landing if floor is None or p.landing is None else {**p.landing, "X": floor["X"], "t": floor["t"]}
        if floor is not None and p.landing is None:
            landing = {"X": floor["X"], "t": floor["t"], "sd_m": None, "sd_t": None}
        return Prediction(p.k, p.t_made, p.n_post, p.wall, path, events, landing, p.held, {**p.extra, "local": True})

    def _prediction(self, frame, model, st, n_after):
        g, kd = self.params["g"], self.params["k"]
        tw, t_last = st[1][0][0], st[-1][0][0]
        out = propagate(st[-1][1], st[-1][2], float(t_last), self.params, horizon=max(HORIZON - (t_last - tw), 0.05))
        ts, Xs, events = [], [], []
        for j in range(1, len(st) - 1):                 # fitted stretches between observed bounces
            t0, t1 = st[j][0][0], st[j + 1][0][0]
            grid = np.arange(t0, t1, 0.005)
            ts.append(grid), Xs.append(simulate(st[j][1][0], st[j][2][0], grid - t0, g, kd)[0])
            v_in = simulate(st[j][1][0], st[j][2][0], [t1 - t0], g, kd)[1][0]
            events.append({"surface": self.impacts[j][0], "t": float(t1), "X": st[j + 1][1][0].tolist(),
                           "v_in": v_in.tolist(), "v_out": st[j + 1][2][0].tolist(), "seen": True})
        ts.append(out["t"]), Xs.append(out["X"][0])
        events += out["events"][0]
        wall = {"t": float(tw), "X": st[1][1][0].tolist(), "v": st[1][2][0].tolist()}
        return Prediction(frame.k, frame.t, n_after, wall, {"t": np.concatenate(ts), "X": np.concatenate(Xs)},
                          events, self._landing(events, st, out))

    def _bounce_prior(self, X, model):
        """(B, 3 per impact) residuals: each outgoing velocity against its surface's bounce model
        applied to the incoming velocity: restitution into the surface, grip along it."""
        st, _, _ = model.starts(X)
        vins = model.incoming(X)
        out = []
        for j, (surface, _, _) in enumerate(self.impacts):
            v_out, v_in = st[j + 1][2], vins[j]
            b, axis = self.params[GROUP[surface]], PLANES[surface][0]
            expect = v_in * b["grip"]
            expect[:, axis] = -restitution(b, np.linalg.norm(v_in, axis=1)) * v_in[:, axis]
            sd = PRIOR_T[0] * np.abs(v_in) + PRIOR_T[1]
            sd[:, axis] = PRIOR_N[0] * np.abs(v_in[:, axis]) + PRIOR_N[1]
            out.append((v_out - expect) / sd)
        return np.hstack(out)

    def _draws(self, res):
        """Draws from the fit's covariance; none if it isn't usable (e.g. singular right after the wall)."""
        cov = 0.5 * (res.cov + res.cov.T)
        if not np.isfinite(cov).all():
            return np.empty((0, len(res.x)))
        try:
            w, V = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            return np.empty((0, len(res.x)))
        L = V * np.sqrt(np.clip(w, 0, None))
        return res.x[None] + self.rng.standard_normal((N_DRAWS, len(res.x))) @ L.T

    def _landing(self, events, st, out):
        """First floor bounce, seen (fitted) or predicted, with its spread over the draws."""
        first = next((e for e in events if e["surface"] == "floor"), None)
        if first is None:
            return None
        if first.get("seen"):
            j = 1 + next(i for i, (s, _, _) in enumerate(self.impacts) if s == "floor")
            d = np.column_stack([st[j][1][1:, :2], st[j][0][1:]])
        else:
            fl = [next((e for e in ev if e["surface"] == "floor"), None) for ev in out["events"][1:]]
            d = np.array([f["X"][:2] + [f["t"]] for f in fl if f is not None]).reshape(-1, 3)
        ok = len(d) > 1
        return {"X": first["X"], "t": first["t"],
                "sd_m": float(np.sqrt(np.var(d[:, 0]) + np.var(d[:, 1]))) if ok else None,
                "sd_t": float(np.std(d[:, 2])) if ok else None}

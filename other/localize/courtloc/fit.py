"""Fit the rig pose to the painted lines in one or more camera images.

Model-based, like edge tracking: project the court's lines with the current pose, and at points
along each projected line search *perpendicular to it* for the nearest stripe of line evidence.
Then move the pose to shrink those perpendicular gaps (robust Gauss-Newton), and repeat with a
narrowing search window.

Which line a measurement belongs to is decided by geometry alone: each sample only looks for
evidence near where its own line projects, and only for a stripe running parallel to that line
(the profile is averaged along the line's direction). A red box line beside the half-court line
is just another stripe in the wrong place.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import court
from .camera import rotvec
from .pose import perturb

STEP_M = 0.05             # model sample spacing along each line

SPACING_PX = 9.0          # gap between samples along a projected line ...
MIN_PER_LINE = 16         # ... unless that leaves a line with fewer samples than this
ALONG = (-4, -2, 0, 2, 4)  # px along the line the profile is averaged over (rejects blobs)
MIN_PEAK = 10.0           # weakest evidence (grey levels) that counts as a stripe
MIN_EDGE = 2.0            # weakest step (grey levels / px) that counts as a corner edge
CORNER_MAX_RADIUS = 6     # corners join the fit once the search window is this narrow (px)
INLIER_PX = 2.5           # residual that counts as on the line in the final tally
SCHEDULE = (24, 24, 16, 16, 10, 10, 6, 6, 4, 3)   # search half-widths per iteration (px), cold start
TRACK_SCHEDULE = (6, 3)                  # seeded from the previous frame's pose
EXTRA_ITERS = 3           # more iterations at the last radius until the pose stops moving
MARGIN_PX = 6             # profile reaches this far past the search radius (stripe centring)
STOP_ROT = float(__import__("os").environ.get("FIT_STOP_ROT", 5e-5))   # rad: a step this small (and ...
STOP_M = float(__import__("os").environ.get("FIT_STOP_M", 5e-4))       # ... this, m) ends the fit


@dataclass
class View:
    """One camera's image for a fit: its lens, line evidence, and valid-pixel mask (the
    evidence is zeroed outside the mask)."""
    lens: object
    evidence: np.ndarray
    mask: np.ndarray
    grey: np.ndarray = None       # evidence.grey(img) for the wall corners; None leaves them out

    def __post_init__(self):
        self.evidence = self.evidence * (self.mask > 0)


class _Model:
    """A court's samples at the fit's spacing."""

    def __init__(self, crt):
        self.court = crt
        self.P, self.D, self.ids = crt.sample(STEP_M)


_MODELS = {}


def _model(crt):
    crt = crt or court.REGULATION
    if id(crt) not in _MODELS:
        _MODELS[id(crt)] = _Model(crt)
    return _MODELS[id(crt)]


@dataclass
class Fit:
    R: np.ndarray
    t: np.ndarray
    ok: bool = False
    n_samples: int = 0            # model samples that projected into valid image area
    n_inliers: int = 0            # samples with evidence within INLIER_PX of the fitted line
    rms_px: float = np.inf        # rms residual of the inliers
    support: float = 0.0          # n_inliers / n_samples
    lines: dict = field(default_factory=dict)   # line name -> inlier count
    cov: np.ndarray = None        # 6x6 covariance of the pose increment (rot rad, trans m)
    cost: float = np.inf          # robust mean cost per visible sample (lower is better)
    iters: int = 0

    @property
    def score(self):
        """How much of the court this pose explains: inliers minus twice the samples that found
        no line. Ranks competing poses; a mean cost alone favours poses that see almost nothing."""
        return self.n_inliers - 2 * (self.n_samples - self.n_inliers)


_FAST = __import__("os").environ.get("COURTLOC_FAST_SEARCH", "1") == "1"   # the numba kernel (_fastsearch), if installed


def _project(view, R, t, m, idx=None):
    P = m.P if idx is None else m.P[idx]
    Xc = P @ R.T + t
    uv, ok = view.lens.project_cam(Xc)
    if ok.any():
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, view.mask.shape[1] - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, view.mask.shape[0] - 1)
        ok &= view.mask[vi, ui] > 0
    return uv, ok


def _samples(view, R, t, m):
    """Indices into the model's samples of visible ones, about SPACING_PX apart in the image,
    plus their pixel positions and unit image normals."""
    if _FAST:
        from . import _fastsearch
        if _fastsearch.njit is not None:
            return _fastsearch.samples(view, R, t, m, SPACING_PX, MIN_PER_LINE)
    return _samples_np(view, R, t, m)


def _samples_np(view, R, t, m):
    uv, ok = _project(view, R, t, m)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return idx, np.zeros((0, 2)), np.zeros((0, 2))
    uv = uv[idx]
    # Image direction of each line at each sample, from a point 2 cm further along it.
    Xc2 = (m.P[idx] + 0.02 * m.D[idx]) @ R.T + t
    uv2, ok2 = view.lens.project_cam(Xc2)
    tang = uv2 - uv
    nrm = np.linalg.norm(tang, axis=1)
    good = ok2 & (nrm > 1e-6)
    idx, uv, tang, nrm = idx[good], uv[good], tang[good], nrm[good]
    tang /= nrm[:, None]
    # Thin each visible run of a line to ~SPACING_PX in the image, but keep at least
    # MIN_PER_LINE samples on it: short lines in the image (a side-out line far away) are often
    # the only ones pinning the robot's sideways position.
    newrun = np.r_[True, (np.diff(idx) != 1) | (np.diff(m.ids[idx]) != 0)]
    seg = np.r_[0.0, np.linalg.norm(np.diff(uv, axis=0), axis=1)]
    seg[newrun] = 0.0
    run = np.cumsum(newrun) - 1
    cum = np.cumsum(seg)
    arc = cum - cum[np.flatnonzero(newrun)][run]
    length = np.maximum.reduceat(arc, np.flatnonzero(newrun))
    spacing = np.clip(length / MIN_PER_LINE, 3.0, SPACING_PX)[run]
    q = np.floor(arc / spacing)
    keep = newrun | (q != np.r_[-1.0, q[:-1]])
    normal = np.stack([-tang[keep, 1], tang[keep, 0]], 1)
    return idx[keep], uv[keep], normal


def _search(view, uv, normal, radius, edge=None):
    """Signed offset (px, along normal) to the centre of the nearest feature peaking within
    +-radius, NaN if none: a stripe of line evidence, or for samples flagged in `edge` a step in
    brightness across the normal (either way round). The profile is averaged along the feature so
    only ones parallel to it count, and runs MARGIN_PX past the radius so wide stripes can be
    centred."""
    off = np.full(len(uv), np.nan)
    top = np.zeros(len(uv))
    edge = np.zeros(len(uv), bool) if edge is None else edge
    for sel, is_edge in ((~edge, False), (edge, True)):
        if sel.any() and (not is_edge or view.grey is not None):
            off[sel], top[sel] = _search_kind(view, uv[sel], normal[sel], radius, is_edge)
    return off, top


def _search_kind(view, uv, normal, radius, is_edge):
    if _FAST:
        from . import _fastsearch
        if _fastsearch.njit is not None:
            return _fastsearch.search_kind(view, uv, normal, radius, is_edge, ALONG, MARGIN_PX, MIN_PEAK, MIN_EDGE)
    return _search_kind_np(view, uv, normal, radius, is_edge)


def _search_kind_np(view, uv, normal, radius, is_edge):
    s = np.arange(-radius - MARGIN_PX, radius + MARGIN_PX + 1, dtype=np.float32)
    a = np.array(ALONG, dtype=np.float32)
    tang = np.stack([normal[:, 1], -normal[:, 0]], 1).astype(np.float32)
    n32 = normal.astype(np.float32)
    base = uv.astype(np.float32)[:, None, None, :]
    pts = (base + s[None, :, None, None] * n32[:, None, None, :]
           + a[None, None, :, None] * tang[:, None, None, :])
    N, S, A = pts.shape[:3]
    flat = pts.reshape(N, S * A, 2)
    sample = lambda im: cv2.remap(im, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(N, S, A)
    if is_edge:
        # Brightness averaged along the edge, then its change across it (central difference):
        # a step either way round. Zero where the profile leaves the valid image (the lens rim
        # is a far stronger step than any wall corner).
        g = sample(view.grey).mean(2)
        inside = cv2.remap(view.mask, flat[..., 0], flat[..., 1], cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(N, S, A)
        inside = inside.min(2) > 0
        prof = np.zeros_like(g)
        prof[:, 1:-1] = np.abs(g[:, 2:] - g[:, :-2]) / 2 * (inside[:, 2:] & inside[:, :-2])
    else:
        prof = sample(view.evidence).mean(2)
    floor = MIN_EDGE if is_edge else MIN_PEAK
    # Local maxima above MIN_PEAK (plateaus included); take the one nearest the prediction.
    c = prof[:, 1:-1]
    peak = (c >= prof[:, :-2]) & (c >= prof[:, 2:]) & (c >= floor)
    within = peak & (np.abs(s[1:-1]) <= radius)[None, :]
    if is_edge:
        # A wall corner is a faint step: the nearest bump could be noise, so take the strongest.
        dist = np.where(within, -c, np.inf)
    else:
        dist = np.where(within, np.abs(s[1:-1])[None, :], np.inf)
    j = np.argmin(dist, 1) + 1
    rows = np.arange(N)
    found = np.isfinite(dist[rows, j - 1])
    # Stripe centre: midpoint of the half-maximum crossings either side of the peak. A near
    # line is several px wide with a flat top, so the peak pixel alone would be off by up to
    # half its width.
    top = prof[rows, j]
    half = 0.5 * top[:, None]
    k = np.arange(S)[None, :]
    below = prof < half
    lf = np.where(below & (k < j[:, None]), k, -1).max(1)
    rt = np.where(below & (k > j[:, None]), k, S).min(1)
    whole = (lf >= 0) & (rt < S)
    lf1, rt1 = np.clip(lf, 0, S - 2), np.clip(rt, 1, S - 1)
    p0, p1 = prof[rows, lf1], prof[rows, lf1 + 1]
    xl = lf1 + (half[:, 0] - p0) / np.where(p1 - p0 == 0, 1, p1 - p0)
    q0, q1 = prof[rows, rt1 - 1], prof[rows, rt1]
    xr = rt1 - 1 + (q0 - half[:, 0]) / np.where(q0 - q1 == 0, 1, q0 - q1)
    off = s[0] + 0.5 * (xl + xr)
    # A stripe cut off by the window edge can't be centred: leave it for a wider search.
    ok = found & whole
    return np.where(ok, off, np.nan), np.where(ok, top, 0.0)


def _weights(r, sigma, tukey):
    u = np.abs(r) / sigma
    if tukey:
        c = 4.685
        return np.where(u < c, (1 - (u / c) ** 2) ** 2, 0.0)
    c = 1.345
    return np.where(u <= c, 1.0, c / np.maximum(u, 1e-12))


def _residuals(views, rig, R, t, obs, m):
    """Perpendicular residuals (px) of the stored measurements at pose (R, t)."""
    out = []
    for i, (idx, target, normal) in obs:
        Ri, ti = rig.cam(i, R, t)
        uv, _ = views[i].lens.project_cam(m.P[idx] @ Ri.T + ti)
        out.append(np.sum((uv - target) * normal, 1))
    return np.concatenate(out) if out else np.zeros(0)


def _residuals_jac(views, rig, R, t, obs, m):
    """_residuals and their Jacobian (N, 6) for perturb()'s increment (rotation vector,
    translation in camera-0 coordinates): X0 -> X0 + w x X0 + dt, so a residual with gradient
    q0 in camera 0's frame changes by (X0 x q0) . w + q0 . dt."""
    rs, Js = [], []
    for i, (idx, target, normal) in obs:
        X0 = m.P[idx] @ R.T + t
        uv, q = views[i].lens.project_grad(X0 @ rig.R[i].T + rig.t[i], normal)
        rs.append(np.sum((uv - target) * normal, 1))
        q0 = q @ rig.R[i]
        Js.append(np.concatenate([np.cross(X0, q0), q0], 1))
    if not rs:
        return np.zeros(0), np.zeros((0, 6))
    return np.concatenate(rs), np.concatenate(Js)


def _floor_terms(rig, R, t, floor):
    """Prior residuals (dimensionless, like a 1 px residual) for a robot on a flat floor: rig
    midpoint height, and camera-0 pitch and roll, against their nominal values."""
    from .pose import ypr
    _, pitch, roll = ypr(R)
    h = rig.midpoint(R, t)[1]
    return np.array([(h - floor["height"]) / floor["sigma_h"],
                     (pitch - floor["pitch"]) / floor["sigma_deg"],
                     (roll - floor["roll"]) / floor["sigma_deg"]])


def _observe(views, rig, R, t, radius, m, corners=True):
    obs, sizes = [], []
    for i, v in enumerate(views):
        if v is None:
            continue
        Ri, ti = rig.cam(i, R, t)
        idx, uv, normal = _samples(v, Ri, ti, m)
        if not corners or v.grey is None or radius > CORNER_MAX_RADIUS:
            # Corners not measured, or the pose isn't close enough yet: a wide window would
            # take whatever strong edge is nearby (a glass frame, a person) for the corner.
            keep = ~court.IS_EDGE[m.ids[idx]]
            idx, uv, normal = idx[keep], uv[keep], normal[keep]
        sizes.append(len(idx))
        if len(idx) == 0:
            continue
        off, _ = _search(v, uv, normal, radius, court.IS_EDGE[m.ids[idx]])
        good = np.isfinite(off)
        obs.append((i, (idx[good], uv[good] + off[good, None] * normal[good], normal[good])))
    return obs, sum(sizes)


def fit_pose(views, rig, R, t, schedule=SCHEDULE, prior=None, floor=None, court=None,
             corners=False):
    """Fit the camera-0 pose starting from (R, t). `views[i]` is camera i's View (or None).

    prior: optional (sigma_rot_rad, sigma_trans_m) pulling toward the starting pose, which keeps
    the fit well-posed when few lines are in view (tracking uses a weak one).
    floor: optional {"height", "pitch", "roll", "sigma_h", "sigma_deg"}: the robot drives on a
    flat floor, so its cameras keep their height and tilt. With only distant lines in view
    (facing the front wall), a pitch error and a height error look alike; this settles it.
    court: a surveyed court.Court (default: regulation).
    corners: also fit the wall corners (views need a grey image). Off by default: people and
    furniture sit by the corners, so the tracker brings them in only when the lines alone leave
    the position along a wall free.
    """
    m = _model(court)
    R0, t0 = R.copy(), t.copy()
    eps = 1e-5
    schedule = tuple(schedule) + (schedule[-1],) * EXTRA_ITERS
    for it, radius in enumerate(schedule):
        obs, n_samples = _observe(views, rig, R, t, radius, m, corners)
        r, J = _residuals_jac(views, rig, R, t, obs, m)
        if len(r) < 12:
            return Fit(R, t, iters=it)
        sigma = max(1.0, 1.4826 * np.median(np.abs(r)))
        w = _weights(r, sigma, tukey=radius <= 10)
        A = J.T @ (w[:, None] * J)
        g = J.T @ (w * r)
        if floor is not None:
            fr = _floor_terms(rig, R, t, floor)
            Jf = np.empty((3, 6))
            for k in range(6):
                d = np.zeros(6)
                d[k] = eps
                Jf[:, k] = (_floor_terms(rig, *perturb(R, t, d), floor) - fr) / eps
            A += Jf.T @ Jf
            g += Jf.T @ fr
        if prior is not None:
            # Prior on the increment from the start pose, linearised at the current pose.
            dp = _pose_diff(R, t, R0, t0)
            Pw = np.diag(1 / np.r_[[prior[0]] * 3, [prior[1]] * 3] ** 2)
            A += Pw
            g += Pw @ dp
        lam = 1e-3 * np.trace(A) / 6
        step = -np.linalg.solve(A + lam * np.eye(6), g)
        R, t = perturb(R, t, step)
        small = np.linalg.norm(step[:3]) < STOP_ROT and np.linalg.norm(step[3:]) < STOP_M
        if small and it >= len(schedule) - EXTRA_ITERS - 1:
            break
    # The last step was tiny: score the final pose against the last search's measurements
    # (taken at the final radius) rather than searching the images again.
    return _evaluate(views, rig, R, t, it + 1, m, (obs, n_samples) if radius <= 3 else None,
                     corners)


def _pose_diff(R, t, R0, t0):
    """d such that perturb(R0, t0, d) ~= (R, t)."""
    dR = R @ R0.T
    return np.r_[rotvec(dR), t - dR @ t0]


def _evaluate(views, rig, R, t, iters, m, measured=None, corners=False):
    """Final measurements at a small radius: inliers, rms, per-line support, covariance.
    measured: (obs, n_samples) already taken at radius 3 near this pose, to reuse."""
    obs, n_samples = measured or _observe(views, rig, R, t, 3, m, corners)
    r, J = _residuals_jac(views, rig, R, t, obs, m)
    f = Fit(R, t, n_samples=n_samples, iters=iters)
    if len(r) == 0 or n_samples == 0:
        return f
    inl = np.abs(r) < INLIER_PX
    f.n_inliers = int(inl.sum())
    f.support = f.n_inliers / n_samples
    f.rms_px = float(np.sqrt(np.mean(r[inl] ** 2))) if f.n_inliers else np.inf
    ids = np.concatenate([m.ids[idx] for _, (idx, _, _) in obs])
    f.lines = {court.NAMES[k]: int(c) for k, c in
               zip(*np.unique(ids[inl], return_counts=True))}
    # Robust cost over *all* visible samples: a missing or far measurement costs the most.
    rho = np.minimum(r ** 2, INLIER_PX ** 2)
    f.cost = float((rho.sum() + (n_samples - len(r)) * INLIER_PX ** 2) / n_samples)
    Ji = J[inl]
    A = Ji.T @ Ji / max(f.rms_px, 0.5) ** 2
    try:
        f.cov = np.linalg.inv(A + 1e-9 * np.eye(6))
    except np.linalg.LinAlgError:
        f.cov = np.full((6, 6), np.inf)
    f.ok = True
    return f


def center_sigma(f, rig):
    """1-sigma uncertainty (m) of the rig midpoint along world X, Y, Z, from the fit covariance."""
    if f.cov is None or not np.all(np.isfinite(f.cov)):
        return np.full(3, np.inf)
    J = np.empty((3, 6))
    c0 = rig.midpoint(f.R, f.t)
    for k in range(6):
        d = np.zeros(6)
        d[k] = 1e-6
        J[:, k] = (rig.midpoint(*perturb(f.R, f.t, d)) - c0) / 1e-6
    return np.sqrt(np.maximum(np.diag(J @ f.cov @ J.T), 0))

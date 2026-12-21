"""Global pose search: where is the robot when we have no previous pose to start from?

The robot stands on the floor, so its cameras sit at a near-known height with little roll. That
leaves floor position, yaw and a little pitch: few enough to score every combination on a grid.
Each hypothesis is scored with an orientation-aware chamfer test: project the court's lines and
ask, point by point, whether there's line evidence nearby *running the same way*. The best
distinct hypotheses are then refined with the full fit and the lowest-cost one wins.
"""
import cv2
import numpy as np

from . import court as courtmod
from .fit import fit_pose
from .pose import angle_deg, center, from_center_ypr, mirror

N_BINS = 12               # orientation bins over 180 degrees
TAU = 20.0                # px; chamfer distances are truncated here
EV_THRESH = 12.0


def orientation_maps(view):
    """Per orientation bin, truncated distance (px) to the nearest line-evidence pixel whose
    stripe runs within one bin of that orientation."""
    ev = view.evidence * (view.mask > 0)
    on = ev > EV_THRESH
    g = cv2.GaussianBlur(ev, (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2.5)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2.5)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2.5)
    # The gradient across a stripe is perpendicular to it: stripe angle = gradient angle + 90.
    ang = (0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2) % np.pi
    b = np.floor(ang / np.pi * N_BINS).astype(int) % N_BINS
    maps = np.empty((N_BINS,) + ev.shape, np.float32)
    for k in range(N_BINS):
        sel = on & ((b == k) | (b == (k + 1) % N_BINS) | (b == (k - 1) % N_BINS))
        src = np.where(sel, 0, 255).astype(np.uint8)
        maps[k] = np.minimum(cv2.distanceTransform(src, cv2.DIST_L2, 3), TAU)
    return maps


def _score(view, maps, R, Cs, P, D):
    """Score for each camera centre in Cs at rotation R: matched minus unmatched projected line
    length (px), orientation-aware."""
    lens = view.lens
    h, w = view.mask.shape
    Xc = (P @ R.T)[None] - (Cs @ R.T)[:, None]          # (nC, nP, 3)
    Xc2 = Xc + 0.05 * (D @ R.T)[None]
    # Cull outside the lens's cone before the (expensive) distortion: most points are.
    cos = lens._cos_max
    inside = ((Xc[..., 2] > cos * np.linalg.norm(Xc, axis=2))
              & (Xc2[..., 2] > cos * np.linalg.norm(Xc2, axis=2)))
    hyp, pt = np.nonzero(inside)
    uv, ok = lens.project_cam(Xc[hyp, pt])
    uv2, ok2 = lens.project_cam(Xc2[hyp, pt])
    tang = uv2 - uv
    seg = np.hypot(tang[:, 0], tang[:, 1])
    ang = np.arctan2(tang[:, 1], tang[:, 0]) % np.pi
    b = (ang * (N_BINS / np.pi)).astype(int) % N_BINS
    ui = np.clip(uv[:, 0].astype(int), 0, w - 1)
    vi = np.clip(uv[:, 1].astype(int), 0, h - 1)
    ok &= ok2 & (view.mask[vi, ui] > 0)
    m = np.clip(1 - maps[b, vi, ui] / TAU, 0, 1)
    contrib = (2 * m - 1) * np.minimum(seg * 2, 10.0) * ok   # image length each point stands for
    return np.bincount(hyp, contrib, minlength=len(Cs))


def global_search(views, rig, height=0.61, pitches=(-6.0, 0.0, 6.0), yaw_step=6.0,
                  xy_step=0.3, keep=10, maps=None, floor=None, court=None):
    """Fits from the `keep` best distinct grid hypotheses, best (highest score) first."""
    P, D, ids = (court or courtmod.REGULATION).sample(0.2)
    lines = ~courtmod.IS_EDGE[ids]               # the chamfer score only knows painted lines
    P, D = P[lines], D[lines]
    xs = np.arange(0.25, courtmod.WIDTH - 0.2, xy_step)
    zs = np.arange(0.25, courtmod.LENGTH - 0.2, xy_step)
    centres = np.array([(x, height, z) for x in xs for z in zs])
    yaws = np.arange(-180, 180, yaw_step)
    rots = [(y, p) for p in pitches for y in yaws]
    maps = maps or [None if v is None else orientation_maps(v) for v in views]
    total = np.zeros((len(rots), len(centres)), np.float32)
    for i, v in enumerate(views):
        if v is None:
            continue
        # Camera i sits at a fixed offset from camera 0: score it at its own pose.
        off = center(rig.R[i], rig.t[i])               # camera i's centre, camera-0 coordinates
        for k, (y, p) in enumerate(rots):
            R0, _ = from_center_ypr((0, 0, 0), y, p)
            total[k] += _score(v, maps[i], rig.R[i] @ R0, centres + R0.T @ off, P, D)
    order = np.argsort(total.ravel())[::-1]
    picks = []
    for flat in order:
        k, c = divmod(int(flat), len(centres))
        C, (y, p) = centres[c], rots[k]
        if all(np.linalg.norm(C - C2) > 0.75 or abs((y - y2 + 180) % 360 - 180) > 20
               for C2, y2, _ in picks):
            picks.append((C, y, p))
        if len(picks) >= keep:
            break
    fits = []
    for C, y, p in picks:
        f = fit_pose(views, rig, *from_center_ypr(C, y, p), floor=floor, court=court)
        if f.ok:
            fits.append(f)
    return sorted(fits, key=lambda f: -f.score)


def _mirror_floor(floor):
    """The mirrored pose rolls the other way."""
    return dict(floor, roll=-floor["roll"])


def mirror_check(views, rig, best, floor=None, court=None):
    """Refit from the mirror image of `best`. Returns (mirror fit, cost ratio, same_pose).

    A squash court is left-right symmetric, so a view of mostly symmetric lines can fit nearly as
    well from the mirrored pose. same_pose means the mirrored start converged back onto `best`
    (the view is unambiguous); otherwise the ratio says how much worse the mirror fits. A mirror
    that explains clearly less of the court (score) counts as infinitely worse.
    """
    m = fit_pose(views, rig, *mirror(best.R, best.t), floor=floor and _mirror_floor(floor),
                 court=court)
    if not m.ok or m.score < 0.8 * best.score:
        return m, np.inf, False
    same = (np.linalg.norm(center(m.R, m.t) - center(best.R, best.t)) < 0.15
            and angle_deg(m.R, best.R) < 3)
    return m, m.cost / max(best.cost, 1e-6), same

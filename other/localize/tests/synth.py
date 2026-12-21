"""Synthetic camera images of the court's painted lines, at a known pose, through a real lens.

Lines are drawn as their true 50 mm width (filled quads per 5 cm piece), box lines red and the
rest dark, on a mottled light background, so the evidence and fit see something like footage.
"""
from pathlib import Path

import cv2
import numpy as np

from courtloc import court as courtmod
from courtloc.camera import Lens, load_factory_conf
from courtloc.pose import Rig, from_center_ypr

CALIB = Path(__file__).resolve().parents[3] / "tracking" / "calib"
SERIALS = ("307897933", "305972320")
RED = (40, 40, 200)
DARK = (60, 60, 60)
# The rig as calibrated on 2026-10-16: camera 1 about 52 cm to the right of camera 0.
RIG = Rig([np.eye(3), np.eye(3)], [np.zeros(3), np.array([-0.52, 0.0, 0.0])])


def lenses():
    return [Lens(*load_factory_conf(CALIB / f"SN{s}.conf")) for s in SERIALS]


def _normal(a, b):
    """Unit vector in the line's surface, across the line."""
    d = (b - a) / np.linalg.norm(b - a)
    if np.isclose(a[1], 0) and np.isclose(b[1], 0):
        surf = np.array([0.0, 1.0, 0.0])            # floor
    elif np.isclose(a[2], b[2]):
        surf = np.array([0.0, 0.0, 1.0])            # front / back wall
    else:
        surf = np.array([1.0, 0.0, 0.0])            # side wall
    n = np.cross(surf, d)
    return n / np.linalg.norm(n)


def render(lens, R, t, colors=None, hide=(), seed=0, court=courtmod.REGULATION, walls=True):
    """BGR image of the court lines seen by a camera at (R, t). `colors` maps line names to BGR
    (default: box lines red, the rest dark); `hide` leaves lines out; `court` can be one painted
    off regulation. With `walls`, each wall and the floor get their own grey (lit differently),
    so the wall corners show as brightness steps, as in the footage."""
    w, h = lens.size
    rng = np.random.default_rng(seed)
    img = _surfaces(lens, R, t) if walls else np.full((h, w), 205.0, np.float32)
    noise = cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (0, 0), 2)
    img = np.clip(img[..., None] + noise[..., None], 0, 255).astype(np.uint8).repeat(3, 2)
    colors = colors or {}
    for name, (a, b) in court.lines.items():
        if name in hide:
            continue
        col = colors.get(name, RED if name.startswith("box") else DARK)
        n = _normal(a, b) * courtmod.LINE_W / 2
        k = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.05)) + 1)
        pts = a + np.linspace(0, 1, k)[:, None] * (b - a)
        for p, q in zip(pts[:-1], pts[1:]):
            quad = np.array([p - n, q - n, q + n, p + n])
            uv, ok = lens.project_cam(quad @ R.T + t)
            if ok.all():
                cv2.fillConvexPoly(img, np.round(uv * 16).astype(np.int32), col, cv2.LINE_AA, 4)
    # The lens's dark rim, like the real footage.
    yy, xx = np.mgrid[0:h, 0:w]
    rim = ((xx - w / 2) / (0.49 * w)) ** 2 + ((yy - h / 2) / (0.62 * h)) ** 2 > 1
    img[rim] = 20
    return img


SHADES = {"floor": 190.0, "front": 214.0, "back": 200.0, "left": 204.0, "right": 180.0}


def _surfaces(lens, R, t):
    """Grey level per pixel from the surface its ray hits first (inside the court's box)."""
    w, h = lens.size
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pix = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
    xy = cv2.undistortPoints(pix, lens.K, lens.dist).reshape(-1, 2)
    d = np.c_[xy, np.ones(len(xy))] @ R                   # ray directions in the world
    C = -R.T @ t
    planes = [("floor", 1, 0.0), ("front", 2, 0.0), ("back", 2, courtmod.LENGTH),
              ("left", 0, 0.0), ("right", 0, courtmod.WIDTH)]
    best = np.full(len(d), np.inf)
    shade = np.full(len(d), 120.0)                         # nothing hit (above the walls)
    for name, axis, val in planes:
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (val - C[axis]) / d[:, axis]
        P = C + s[:, None] * d
        inside = ((s > 0) & (P[:, 0] >= -1e-6) & (P[:, 0] <= courtmod.WIDTH + 1e-6)
                  & (P[:, 2] >= -1e-6) & (P[:, 2] <= courtmod.LENGTH + 1e-6) & (P[:, 1] >= -1e-6)
                  & (P[:, 1] <= 6.0))
        hit = inside & (s < best)
        best[hit] = s[hit]
        shade[hit] = SHADES[name]
    return cv2.GaussianBlur(shade.reshape(h, w).astype(np.float32), (0, 0), 0.7)


def stereo(C, yaw, pitch=-1.0, roll=0.5, rig=RIG, **kw):
    """Camera-0 pose and both cameras' images for a rig whose camera 0 sits at C."""
    R, t = from_center_ypr(C, yaw, pitch, roll)
    ls = lenses()
    imgs = [render(ls[k], *rig.cam(k, R, t), **kw) for k in (0, 1)]
    return R, t, imgs

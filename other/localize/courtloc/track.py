"""Frame-to-frame pose tracking with failure flags.

Each frame's fit starts from the last trusted pose (moved on at constant velocity). A frame that
fails a check is flagged with its reasons; a hard failure never becomes the seed. After a run of
hard failures the tracker drops the pose: it then refits from where it last was every frame and
searches the whole court every few frames, and any recovered pose must pass the mirror check.
Every frame gets a record, good or not, so downstream code decides what to do with flagged ones.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import court, evidence
from .fit import SCHEDULE, TRACK_SCHEDULE, View, center_sigma, fit_pose
from .camera import rodrigues, rotvec
from .pose import angle_deg, ypr
from .search import global_search, mirror_check


@dataclass
class Gates:
    min_inliers: int = 60            # samples on a line, both cameras together
    min_support: float = 0.55        # fraction of visible model samples that found their line
    min_seed_support: float = 0.35   # below this the pose isn't trusted even as a seed
    max_rms_px: float = 1.6
    min_lines: int = 3               # lines with at least `line_inliers` inliers
    line_inliers: int = 8
    max_sigma_m: float = 0.05        # position 1-sigma from the fit covariance
    max_speed: float = 4.0           # m/s; faster than the robot can move is a bad fit
    max_turn: float = 360.0          # deg/s
    jump_slack_m: float = 0.10       # added to speed * dt (timestamps jitter, small dt)
    jump_slack_deg: float = 4.0
    max_height_dev_m: float = 0.06   # from the rig's nominal camera height (robot on the floor)
    max_tilt_dev_deg: float = 4.0    # pitch / roll from nominal
    floor_sigma_h: float = 0.015     # floor prior in the fit (see fit_pose); None turns it off
    floor_sigma_deg: float = 1.0
    min_mirror_ratio: float = 1.5    # mirror fit must cost this many times more, or be the same pose
    lost_after: int = 15             # consecutive hard failures before the pose is dropped
    search_every: int = 12           # while lost, a full-court search at most every N frames
    search_every_in_view: int = 4    # ... or every N when lines are in view (a search is ~5 s)
    mirror_every: int = 60           # also run the mirror check every N tracked frames


@dataclass
class Record:
    pair: int
    t: float
    ok: bool
    mode: str                        # track | retry | recover | search | lost
    flags: list = field(default_factory=list)
    xyz: tuple = (np.nan,) * 3       # rig midpoint (world, m)
    yaw: float = np.nan              # degrees: 0 faces the front wall, + turns toward +X
    pitch: float = np.nan
    roll: float = np.nan
    sigma: tuple = (np.nan,) * 3     # 1-sigma of xyz (m)
    rms_px: float = np.nan
    inliers: int = 0
    samples: int = 0
    support: float = 0.0
    lines: dict = field(default_factory=dict)
    mirror_ratio: float = np.nan     # mirror cost / this cost when checked; inf: no competitor
    ms: float = 0.0
    R: np.ndarray = None             # camera-0 world -> camera pose of the fit
    t_vec: np.ndarray = None


# A frame with any flag is reported as not ok. Soft flags still let a pose that is continuous
# with the last one seed the next frame (e.g. a player hides half the lines); hard flags mean the
# pose itself can't be trusted, so it never becomes a seed.
# Which world axes each line pins down. A line parallel to X (the front-wall lines, the short
# line) slides along itself when the robot moves sideways, so it says nothing about X; likewise
# lines parallel to Z (half line, box inners) say nothing about Z. A fit whose inlier lines are
# all parallel to one axis has that axis free, whatever its covariance claims (lens distortion
# curves the lines in the image, which the linearised covariance mistakes for information).
_DIR = {n: (b - a) / np.linalg.norm(b - a)
        for n, (a, b) in {**court.LINES, **{k: v[0] for k, v in court.EDGES.items()}}.items()}
PINS_X = {n for n, d in _DIR.items() if abs(d[0]) < 0.9}
PINS_Z = {n for n, d in _DIR.items() if abs(d[2]) < 0.9}

HARD = {"no_fit", "few_inliers", "very_low_support", "few_lines", "weak_geometry", "jump",
        "mirror_ambiguous"}


def _extrapolate(a, b, t):
    """Pose at time t, constant velocity from (R, t_vec, time) states a then b."""
    Ra, ta, sa = a
    Rb, tb, sb = b
    if sb <= sa:
        return Rb, tb
    k = (t - sb) / (sb - sa)
    dR = Rb @ Ra.T                   # motion a -> b: T_b = D T_a, D = (dR, dt)
    dt = tb - dR @ ta
    Rk = rodrigues(k * rotvec(dR))   # D scaled to the time since b (first order)
    return Rk @ Rb, Rk @ tb + k * dt


class Tracker:
    def __init__(self, lenses, rig, masks, nominal=None, gates=None, court=None, corners=True):
        """corners: when the lines leave X or Z free, also fit the vertical wall corners."""
        self.lenses, self.rig, self.masks, self.court = lenses, rig, masks, court
        self.corners = corners
        self._pool = ThreadPoolExecutor(max_workers=len(lenses))
        self.nominal = nominal or {}
        self.g = gates or Gates()
        self.seed = None             # (R, t, time) of the last trusted fit; None when lost
        self.prev_seed = None        # the one before, for constant-velocity prediction
        self.last_seen = None        # last trusted fit, kept while lost
        self.fails = 0
        self.since_mirror = 0
        self.since_search = None
        self.floor = None
        if {"height", "pitch", "roll"} <= set(self.nominal) and self.g.floor_sigma_h:
            self.floor = dict(height=self.nominal["height"], pitch=self.nominal["pitch"],
                              roll=self.nominal["roll"], sigma_h=self.g.floor_sigma_h,
                              sigma_deg=self.g.floor_sigma_deg)

    def views(self, imgs):
        # One thread per camera: OpenCV releases the GIL, so the two run side by side.
        feats = list(self._pool.map(evidence.features if self.corners else
                                    lambda im: (evidence.line_evidence(im), None), imgs))
        return [View(l, ev, m, g) for l, (ev, g), m in zip(self.lenses, feats, self.masks)]

    def predict(self, t):
        """Seed pose for time t: constant velocity over the last two trusted fits when they're
        recent, else the last trusted fit."""
        R, tv, ts = self.seed
        if self.prev_seed is not None and 0 < ts - self.prev_seed[2] < 0.1 and t - ts < 0.1:
            return _extrapolate(self.prev_seed, self.seed, t)
        return R, tv

    def step(self, pair, t, imgs):
        t_start = time.perf_counter()
        views = self.views(imgs)
        mirror_ratio, f, check_mirror = np.nan, None, False
        if self.seed is not None:
            mode = "track"
            R0, t0 = self.predict(t)
            f = fit_pose(views, self.rig, R0, t0, TRACK_SCHEDULE, prior=(0.3, 0.5),
                         floor=self.floor, court=self.court)
            if self._flags(f, t, self.seed)[1]:
                mode = "retry"
                f = fit_pose(views, self.rig, R0, t0, SCHEDULE, prior=(0.5, 1.0),
                             floor=self.floor, court=self.court)
            f = self._with_corners(views, f)
        else:
            # Lost: a cheap refit from where we last were, and every few frames a full search.
            mode = "recover"
            if self.last_seen is not None:
                f = self._with_corners(views, fit_pose(
                    views, self.rig, *self.last_seen[:2], SCHEDULE, floor=self.floor,
                    court=self.court))
            failed = f is None or self._flags(f, t, None)[1]
            # Lines in view but the old pose doesn't explain them: worth searching soon.
            # Nothing in view (a bare wall): only every search_every frames.
            in_view = f is not None and f.ok and f.n_inliers >= self.g.min_inliers
            wait = self.g.search_every_in_view if in_view else self.g.search_every
            if failed and (self.since_search is None or self.since_search >= wait):
                mode = "search"
                self.since_search = 0
                kw = {"height": self.nominal.get("height", 0.61), "floor": self.floor,
                      "court": self.court}
                if "pitch" in self.nominal:
                    kw["pitches"] = (self.nominal["pitch"],)
                fits = global_search(views, self.rig, **kw)
                f = fits[0] if fits else None
                if f is not None:
                    f = self._with_corners(views, fit_pose(
                        views, self.rig, f.R, f.t, TRACK_SCHEDULE, floor=self.floor,
                        court=self.court))
            if mode != "search" and self.since_search is not None:
                self.since_search += 1
            check_mirror = True
        flags, hard = self._flags(f, t, self.seed)
        if mode in ("recover", "search"):
            hard = bool(flags)       # acquiring: no benefit of the doubt
        if not hard and (check_mirror or self.since_mirror >= self.g.mirror_every):
            _, mirror_ratio, same = mirror_check(views, self.rig, f, self.floor, self.court)
            if same:
                mirror_ratio = np.inf    # the mirror start came back here: no competing pose
            self.since_mirror = 0
            if not same and mirror_ratio < self.g.min_mirror_ratio:
                flags.append("mirror_ambiguous")
                hard = True
        rec = self._record(pair, t, not flags, mode, flags, f, mirror_ratio)
        if not hard:
            self.prev_seed = self.seed
            self.seed = self.last_seen = (f.R, f.t, t)
            self.fails = 0
            self.since_mirror += 1
            self.since_search = None
        else:
            self.fails += 1
            if self.seed is not None and self.fails >= self.g.lost_after:
                self.seed = self.prev_seed = None      # stop trusting the old pose
                rec.mode = "lost"
        rec.ms = (time.perf_counter() - t_start) * 1e3
        return rec

    def _with_corners(self, views, f):
        """Refit with the wall corners when the lines leave X or Z free (facing a wall, say).
        Only then: elsewhere a person by a corner can pass for it and pull a good pose off."""
        if not self.corners or f is None or not f.ok:
            return f
        strong = {n for n, c in f.lines.items() if c >= self.g.line_inliers}
        if strong & PINS_X and strong & PINS_Z:
            return f
        return fit_pose(views, self.rig, f.R, f.t, TRACK_SCHEDULE, prior=(0.3, 0.5),
                        floor=self.floor, court=self.court, corners=True)

    def _flags(self, f, t, seed):
        """(flags, any_hard) for a fit; seed is the (R, t, time) it must be continuous with."""
        g, flags = self.g, []
        if f is None or not f.ok:
            return ["no_fit"], True
        if f.n_inliers < g.min_inliers:
            flags.append("few_inliers")
        if f.support < g.min_seed_support:
            flags.append("very_low_support")
        elif f.support < g.min_support:
            flags.append("low_support")
        if f.rms_px > g.max_rms_px:
            flags.append("high_rms")
        if sum(c >= g.line_inliers for c in f.lines.values()) < g.min_lines:
            flags.append("few_lines")
        strong = {n for n, c in f.lines.items() if c >= g.line_inliers}
        if (not strong & PINS_X or not strong & PINS_Z
                or np.max(center_sigma(f, self.rig)) > g.max_sigma_m):
            flags.append("weak_geometry")
        C = self.rig.midpoint(f.R, f.t)
        yaw, pitch, roll = ypr(f.R)
        if "height" in self.nominal and abs(C[1] - self.nominal["height"]) > g.max_height_dev_m:
            flags.append("height")
        if "pitch" in self.nominal and (abs(pitch - self.nominal["pitch"]) > g.max_tilt_dev_deg
                                        or abs(roll - self.nominal["roll"]) > g.max_tilt_dev_deg):
            flags.append("tilt")
        if seed is not None:
            R0, t0, tl = seed
            dt = max(t - tl, 0.0)
            far = np.linalg.norm(C - self.rig.midpoint(R0, t0)) > g.max_speed * dt + g.jump_slack_m
            turned = angle_deg(f.R, R0) > g.max_turn * dt + g.jump_slack_deg
            if far or turned:
                flags.append("jump")
        return flags, any(x in HARD for x in flags)

    def _record(self, pair, t, ok, mode, flags, f, mirror_ratio):
        rec = Record(pair, t, ok, mode, flags, mirror_ratio=mirror_ratio)
        if f is not None and f.ok:
            yaw, pitch, roll = ypr(f.R)
            rec.xyz = tuple(self.rig.midpoint(f.R, f.t))
            rec.yaw, rec.pitch, rec.roll = yaw, pitch, roll
            rec.sigma = tuple(center_sigma(f, self.rig))
            rec.rms_px, rec.inliers, rec.samples = f.rms_px, f.n_inliers, f.n_samples
            rec.support, rec.lines = f.support, f.lines
            rec.R, rec.t_vec = f.R, f.t
        return rec

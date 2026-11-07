"""The ball, seen from the moving robot: the ball tracker's detection, stereo matching and online
tracking (tracking/balltrack), fed with the robot's camera poses from the localizer.

The ball tracker was built for cameras that never move: it finds the ball by differencing each
frame against its neighbours and against a background median. On the robot every frame moves,
so first the neighbouring frames are warped into the current view. The localizer knows each
camera's pose and the court is a box of known planes, so every pixel can be followed: cast its
ray to the floor or wall it lands on, then project that point into the other frame's camera.
After that, only things that really move (the ball, players) differ. Things seen through the
glass back wall aren't on any plane and don't warp right; the robot isn't meant to face it.

No trained model is needed: candidates are the ball tracker's motion blobs, and stereo pairs are
scored by how well the two views agree and how strongly they move. That mistakes shoes and
rackets for the ball now and then; given the ball tracker's trained heatmap network
(detector.pt, which lives with the take it was trained on), its peaks replace the blobs.
"""
import sys
import warnings
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import court
from .camera import MAX_ANGLE_DEG

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.bodies import ball_factor, build_scene        # noqa: E402
from balltrack.camera import Camera as BallCamera            # noqa: E402
from balltrack.detect.rerank import KEEP_PAIRS, PAIR_MIN, SHORTLIST   # noqa: E402
from balltrack.detect.motion import motion_candidates        # noqa: E402
from balltrack.stereo import match_candidates                # noqa: E402
from balltrack.track.online import NET, OnlineTracker, Settings   # noqa: E402

STEP = 2                  # difference against frames k-STEP and k+STEP (as the ball tracker)
BG = (-40, -20, 0, 20, 40)  # nearby frames whose warped median is the background where keyframes aren't
HALF = max(STEP, *map(abs, BG))
# Background from keyframes: a frame pair every KEY_EVERY pairs is kept for KEY_KEEP of them; the
# background is the median of the ones about KEY_AGES s old, warped into the current view. A ball
# held or bounced in one place for a few seconds is in few of them, so it stays visible (in the
# nearby frames it would be part of the background). Pixels fewer than MIN_KEYS of them see use
# the nearby frames.
FPS = 114.0
KEY_EVERY = int(__import__("os").environ.get("LIVE_KEY_EVERY", 58))   # pairs between keyframes (and background rebuilds)
KEY_KEEP = -(-36 * 29 // KEY_EVERY)   # ~9 s of them, whatever the spacing
KEY_AGES = (1.0, 2.0, 4.0, 8.0)
MIN_KEYS = 3
GRID = 4                  # px: warps are computed on this grid, then interpolated
CEILING = 6.0             # m: rays that miss the walls end here
MAX_STEREO_ERR = 4.0      # px: worst reprojection error of a stereo pair (cameras up to ~2 ms apart)
PLAYERS_EVERY = 12        # with a player detector: players every this many pairs (they move slowly)
# Without a trained scorer the stereo values are lower than the re-ranker's ~1.0 for real balls.
BALL = Settings(spawn_min=0.15, out_min=0.08)

# Court frames: this package's (origin front-left floor corner, Y up, Z back) and the ball
# tracker's (origin back-left floor corner, Y toward the front wall, Z up). X_ball = A X + b.
_A = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
_b = np.array([0.0, court.LENGTH, 0.0])


def to_ball_camera(lens, R, t):
    """The ball tracker's Camera for a camera at world -> camera pose (R, t) in this frame."""
    Rb = R @ _A.T
    tb = t - Rb @ _b
    return BallCamera(lens.K, lens.dist, cv2.Rodrigues(Rb)[0].ravel(), tb, lens.size)


def from_ball_frame(X):
    return _A.T @ (np.asarray(X, float) - _b)


def surface_points(C, d):
    """Where rays from C along directions d (N,3) first meet the court's box (floor, four walls,
    a ceiling at CEILING): (N,3) points, NaN where a ray points away from everything."""
    best = np.full(len(d), np.inf)
    planes = [(1, 0.0), (1, CEILING), (2, 0.0), (2, court.LENGTH), (0, 0.0), (0, court.WIDTH)]
    for axis, val in planes:
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (val - C[axis]) / d[:, axis]
            P = C + s[:, None] * d
        ok = ((s > 1e-6) & (P[:, 0] >= -1e-3) & (P[:, 0] <= court.WIDTH + 1e-3)
              & (P[:, 2] >= -1e-3) & (P[:, 2] <= court.LENGTH + 1e-3)
              & (P[:, 1] >= -1e-3) & (P[:, 1] <= CEILING + 1e-3))
        best = np.where(ok & (s < best), s, best)
    out = C + best[:, None] * d
    out[~np.isfinite(best)] = np.nan
    return out


def plausible(a, b, frames, move_m=0.05, turn_deg=3.0):
    """Two poses `frames` apart that a robot could really have moved between (the localizer
    can jump when it's lost; such a frame can't be used to warp)."""
    Ra, ta = a
    Rb, tb = b
    dR = Ra @ Rb.T
    ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    return (np.linalg.norm(Ra.T @ ta - Rb.T @ tb) < move_m * frames
            and ang < turn_deg * frames)


def still(a, b, move_m=0.003, turn_deg=0.03):
    """Two world -> camera poses closer than the localizer can tell apart."""
    Ra, ta = a
    Rb, tb = b
    dR = Ra @ Rb.T
    ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    return np.linalg.norm(Ra.T @ ta - Rb.T @ tb) < move_m and ang < turn_deg


class Warper:
    """Warps one camera's frames from another pose into the current pose, via the court's
    surfaces. The camera's pixel rays are fixed, so they're worked out once."""

    def __init__(self, lens, grid=GRID):
        self.lens, self.grid = lens, grid
        GRID = grid                                         # noqa: N806  (this warper's grid)
        w, h = lens.size
        self.gw, self.gh = (w + GRID - 1) // GRID + 1, (h + GRID - 1) // GRID + 1
        gu, gv = np.meshgrid(np.arange(self.gw) * GRID, np.arange(self.gh) * GRID)
        pix = np.stack([gu.ravel(), gv.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
        n = cv2.undistortPoints(pix, lens.K, lens.dist).reshape(-1, 2)
        rays = np.c_[n, np.ones(len(n))]
        cosang = 1 / np.linalg.norm(rays, axis=1)
        self.rays = rays
        self.valid = cosang > np.cos(np.radians(MAX_ANGLE_DEG))
        # Full-resolution pixel -> grid coordinates, for interpolating the coarse warp exactly
        # (cv2.resize aligns pixel centres, which would shift the warp by GRID * 3/8 px).
        fx, fy = np.meshgrid(np.arange(w, dtype=np.float32) / GRID,
                             np.arange(h, dtype=np.float32) / GRID)
        self.fine = (fx, fy)

    def points(self, cur):
        """Where each grid pixel's ray meets the court, for a camera at pose cur. The same for
        every frame warped into this view, so it's worked out once per frame."""
        R, t = cur
        key = (R.tobytes(), t.tobytes())
        if getattr(self, "_key", None) != key:
            self._key, self._P = key, surface_points(-R.T @ t, self.rays @ R)  # R^T x == x @ R
        return self._P

    def maps(self, cur, src):
        """Remap tables: for each pixel of the current view, where to read the source frame.
        cur, src: (R, t) world -> camera poses."""
        P = self.points(cur)
        Rs, ts = src
        uv, ok = self.lens.project_cam(np.nan_to_num(P) @ Rs.T + ts)
        ok &= self.valid & np.isfinite(P[:, 0])
        uv[~ok] = -1e4                                      # off-image: reads as black
        mx = uv[:, 0].reshape(self.gh, self.gw).astype(np.float32)
        my = uv[:, 1].reshape(self.gh, self.gw).astype(np.float32)
        up = lambda m: cv2.remap(m, *self.fine, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return up(mx), up(my)

    def _box_points(self, cur, box):
        """For box in the view at pose cur: (its grid rays' court points, which are usable, the
        box pixels' grid coordinates, grid shape). The same for every frame warped into that box
        this frame (neighbours, background), so it's kept until cur or the box changes."""
        key = (cur[0].tobytes(), cur[1].tobytes(), tuple(box))
        cache = getattr(self, "_boxes", None)
        if cache is None or cache[0] != key[:2]:
            cache = self._boxes = (key[:2], {})
        hit = cache[1].get(key[2])
        if hit is not None:
            return hit
        x0, y0, x1, y1 = box
        G = self.grid                                                         # noqa: N806
        gx0, gy0 = x0 // G, y0 // G
        gx1, gy1 = min((x1 - 1) // G + 2, self.gw), min((y1 - 1) // G + 2, self.gh)
        rays = self.rays.reshape(self.gh, self.gw, 3)[gy0:gy1, gx0:gx1].reshape(-1, 3)
        R, t = cur
        P = surface_points(-R.T @ t, rays @ R)
        ok = self.valid.reshape(self.gh, self.gw)[gy0:gy1, gx0:gx1].ravel() & np.isfinite(P[:, 0])
        fx, fy = np.meshgrid(np.arange(x0, x1, dtype=np.float32) / G - gx0,
                             np.arange(y0, y1, dtype=np.float32) / G - gy0)
        hit = cache[1][key[2]] = (np.nan_to_num(P), ok, fx, fy, (gy1 - gy0, gx1 - gx0))
        return hit

    def box_coarse(self, cur, src, box):
        """For warp_box on the device (gpuwarp): (where the box's coarse grid points read the
        source, (gh, gw, 2) px, -1e4 where nowhere; the box pixels' grid columns (w,), rows
        (h,)), or None when the camera is still (the source as it is)."""
        if still(cur, src):
            return None
        P, ok0, fx, fy, shape = self._box_points(cur, box)
        Rs, ts = src
        uv, ok = self.lens.project_cam(P @ Rs.T + ts)
        uv[~(ok & ok0)] = -1e4
        return uv.reshape(*shape, 2), fx[0], fy[:, 0]

    def warp_box(self, img, cur, src, box, src_mask=None):
        """warp() for only the pixels of box = (x0, y0, x1, y1): (crop, valid crop or None).
        The work is the box's, not the frame's (for searching a few small windows live)."""
        x0, y0, x1, y1 = box
        if still(cur, src):
            return img[y0:y1, x0:x1], None if src_mask is None else src_mask[y0:y1, x0:x1]
        P, ok0, fx, fy, shape = self._box_points(cur, box)
        Rs, ts = src
        uv, ok = self.lens.project_cam(P @ Rs.T + ts)
        uv[~(ok & ok0)] = -1e4
        up = lambda m: cv2.remap(m.reshape(shape).astype(np.float32), fx, fy, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        mx, my = up(uv[:, 0]), up(uv[:, 1])
        out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = None
        if src_mask is not None:
            valid = cv2.remap(src_mask.astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT) > 0
        return out, valid

    def warp(self, img, cur, src, src_mask=None):
        """(img taken at pose src, as seen from pose cur; where that is valid, from src_mask).
        Unchanged when the camera moved less than the localizer's own jitter: resampling would
        only blur it. (A global image shift on top doesn't help: near and far walls move by
        different amounts, so lining up one misaligns the other.)"""
        if still(cur, src):
            return img, src_mask
        mx, my = self.maps(cur, src)
        out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = None
        if src_mask is not None:
            # Only pixels that came from inside the source frame's lens circle: the dark rim is
            # fixed to the camera, so warping moves it onto good pixels.
            valid = cv2.remap(src_mask.astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT) > 0
        return out, valid


class BallFinder:
    """Per frame pair: ball candidates in each camera, stereo pairs, and the online tracker's
    pick. Feed it windows of frames around the pair (see frames_needed)."""

    def __init__(self, lenses, rig, masks, net=None, players=None):
        """net: the ball tracker's trained heatmap network (balltrack.net.infer.NetDetector) to
        use instead of motion blobs; it tells the ball from shoes and rackets far better.
        players: with net, the ball tracker's player detector (balltrack.players), whose bodies
        and rackets down-weight stereo pairs on them, as in its own detect step."""
        self.lenses, self.rig, self.net, self.players = lenses, rig, net, players
        self.scene, self.since_players = None, PLAYERS_EVERY
        self.masks = [m > 0 for m in masks]
        self.warpers = [Warper(l) for l in lenses]
        self.tracker = OnlineTracker(NET if net is not None else BALL)
        self.keys = deque(maxlen=KEY_KEEP)          # (pair, images, camera-0 pose)

    def _key_background(self, c, k, cur):
        """(background, pixels it covers) from the keyframes, or (None, None) without enough."""
        picked = []
        for age in KEY_AGES:
            want = k - age * FPS
            best = min(self.keys, key=lambda e: abs(e[0] - want), default=None)
            if best is not None and abs(best[0] - want) <= KEY_EVERY and all(best is not p for p in picked):
                picked.append(best)
        if len(picked) < MIN_KEYS:
            return None, None
        stack, valid = [], []
        for _, imgs, pose in picked:
            w, v = self.warpers[c].warp(imgs[c], cur, self.rig.cam(c, *pose), self.masks[c])
            stack.append(w)
            valid.append(v)
        valid = np.stack(valid)
        n = valid.sum(0)
        x = np.stack(stack).astype(np.float32)
        x[~valid] = np.nan
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN pixels: filled below
            bg = np.nanmedian(x, axis=0)
        ok = n >= MIN_KEYS
        return np.nan_to_num(bg).astype(np.uint8), ok

    @staticmethod
    def offsets():
        """Frame offsets around k that step() needs, in order."""
        return sorted({-STEP, STEP, *BG})

    def step(self, k, window):
        """window: {offset: (images [cam0, cam1], camera-0 pose (R, t) or None)} for offsets()
        and 0. Returns (ball or None, per-camera candidates) for pair k. The ball has X in this
        package's world frame, plus its pixel position in each camera."""
        imgs0, pose0 = window[0]
        if pose0 is None:
            self.tracker.step(k, [])
            return None, [[], []]
        cands, cams = [], []
        for c in (0, 1):
            cur = self.rig.cam(c, *pose0)
            warped, mask = {}, self.masks[c].copy()
            key_bg, key_ok = self._key_background(c, k, cur)
            need_near = key_bg is None or not key_ok[self.masks[c]].all()
            for o in self.offsets():
                if o not in (-STEP, STEP) and not need_near:
                    continue
                imgs, pose = window.get(o, (None, None))
                if imgs is None or pose is None or not plausible(pose0, pose, abs(o)):
                    continue
                warped[o], valid = self.warpers[c].warp(imgs[c], cur, self.rig.cam(c, *pose),
                                                        self.masks[c])
                if o in (-STEP, STEP):
                    mask &= valid
            if -STEP not in warped or STEP not in warped:
                cands.append([])
                cams.append(to_ball_camera(self.lenses[c], *cur))
                continue
            # Background: the median of the frames around, the current one only if they're
            # missing (near the start or end of a clip). Standing in the current frame for
            # missing ones would put the ball itself into the background.
            if need_near:
                bg_frames = [warped[o] for o in BG if o and o in warped] or [imgs0[c]]
                if len(bg_frames) == 2:
                    bg_frames.append(imgs0[c])
                bg = np.median(np.stack(bg_frames), axis=0).astype(np.uint8)
            if key_bg is not None:
                bg = key_bg if not need_near else np.where(key_ok[..., None], key_bg, bg)
            if self.net is not None:
                cands.append(self.net.detect(warped[-STEP], imgs0[c], warped[STEP], bg,
                                             mask.astype(np.float32), k=5))
            else:
                cands.append(motion_candidates(warped[-STEP], imgs0[c], warped[STEP], bg, mask,
                                               k=8))
            cams.append(to_ball_camera(self.lenses[c], *cur))
        if self.net is not None and self.players is not None and len(cams) == 2:
            if self.since_players >= PLAYERS_EVERY:
                fp = [self.players.detect(imgs0[c]) for c in (0, 1)]
                self.scene = build_scene(fp[0], fp[1], cams[0], cams[1])
                self.since_players = 0
            self.since_players += 1
        pairs = []
        if self.net is not None:
            # As the ball tracker's detect: P0 * P1 * player factor, the best KEEP_PAIRS >= PAIR_MIN.
            c0, c1 = (sorted(cands[c], key=lambda x: -x[2])[:SHORTLIST] for c in (0, 1))
            for m in match_candidates(c0, c1, cams[0], cams[1], max_err=MAX_STEREO_ERR):
                a, b = c0[m["i"]], c1[m["j"]]
                f = 1.0 if self.scene is None else float(ball_factor(
                    self.scene, np.asarray(m["X"]), {"cam0": a[:2], "cam1": b[:2]}))
                pairs.append({"cam0": list(a[:2]), "cam1": list(b[:2]), "X": m["X"],
                              "value": float(a[2] * b[2]) * f})
            pairs = sorted((p for p in pairs if p["value"] >= PAIR_MIN), key=lambda p: -p["value"])[:KEEP_PAIRS]
        else:
            for m in match_candidates(cands[0], cands[1], cams[0], cams[1], max_err=MAX_STEREO_ERR):
                a, b = cands[0][m["i"]], cands[1][m["j"]]
                motion = min(a[2], b[2])
                value = float(np.exp(-m["err"] / 2.0) * np.clip(motion / 40.0, 0.2, 1.0))
                pairs.append({"cam0": list(a[:2]), "cam1": list(b[:2]), "X": m["X"], "value": value})
        out = self.tracker.step(k, pairs)
        if out is not None:                 # (X_ball: the ball tracker's frame, for its fit)
            out = dict(out, X=from_ball_frame(out["X"]).tolist(), X_ball=list(out["X"]))
        if k % KEY_EVERY == 0:
            self.keys.append((k, imgs0, pose0))
        return out, cands

"""Live robot and ball: the localizer and the ball tracker's live search (balltrack.live) for a
robot that moves (`python -m courtloc live`).

balltrack.live searches small crops of each frame (windows on the ball, a few scan tiles, leads)
for cameras that never move. Here the cameras move, so for each crop:

* the neighbouring frames (k-STEP, k+STEP) are warped into frame k's view for the crop only
  (Warper.warp_box: ray-cast through the court's planes with the localizer's poses);
* the background is the median of keyframes 1-8 s old (one kept every KEY_EVERY pairs), warped
  likewise; where fewer than MIN_KEYS cover a pixel, frames NEAR pairs back stand in. Only the
  past is used.

The cameras of each pair come from the localizer, which runs its full fit every POSE_EVERY pairs
and its constant-velocity prediction in between (the robot moves millimetres per pair).

It writes what `play --detector` writes (ball.csv, balltrack.json, balltrack_cams.npz), so
fit-ball and compose --played take it as they are, plus live.json with the timings.
"""
import csv
import json
import sys
import time
import warnings
from collections import deque
from pathlib import Path

import numpy as np

from .ball import KEY_AGES, KEY_EVERY, KEY_KEEP, MIN_KEYS, FPS, Warper, from_ball_frame, to_ball_camera
from .calib import masks_for
from .track import Tracker

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.live import STEP, LiveBall      # noqa: E402
from balltrack.net.data import make_input       # noqa: E402

POSE_EVERY = 4            # the localizer's full fit every this many pairs, its prediction between
NEAR = (60, 40, 20)       # pairs back: the background where keyframes don't reach


class LiveRobot(LiveBall):
    def __init__(self, lenses, rig, masks, net, players=None, half=None):
        self.lenses, self.rig = lenses, rig
        self.warpers = [Warper(l) for l in lenses]
        self.vmask = [m > 0 for m in masks]
        self.keys = deque(maxlen=KEY_KEEP)            # (pair, images, camera-0 pose)
        self.past = deque(maxlen=max(NEAR) + 1)       # (pair, images, camera-0 pose)
        h, w = masks[0].shape[:2]
        dummy = {f"cam{c}": np.zeros((h, w, 3), np.uint8) for c in (0, 1)}
        super().__init__({}, dummy, net, players, half)
        self.mask = {f"cam{c}": self.vmask[c].astype(np.float32) for c in (0, 1)}
        self.timing["warp"] = 0.0

    # -- per frame ------------------------------------------------------------------------
    def _begin(self, k, images, pose):
        if pose is None or any(e is None for e in self.extras):
            return False
        self.pose = pose
        self.cams = {f"cam{c}": to_ball_camera(self.lenses[c], *self.rig.cam(c, *pose)) for c in (0, 1)}
        ages = [k - a * FPS for a in KEY_AGES]
        picked = []
        for want in ages:
            best = min(self.keys, key=lambda e: abs(e[0] - want), default=None)
            if best is not None and abs(best[0] - want) <= KEY_EVERY and all(best is not p for p in picked):
                picked.append(best)
        self.picked = picked if len(picked) >= MIN_KEYS else []
        near = {e[0]: e for e in self.past}
        self.near = [near[k - n] for n in NEAR if k - n in near]
        return True

    def _end(self, k, images, pose, ball):
        if pose is not None and k % KEY_EVERY == 0:
            self.keys.append((k, images, pose))

    def _input(self, c, box, frames):
        t0 = time.perf_counter()
        ci = int(c[-1])
        cur = self.rig.cam(ci, *self.pose)
        warp = lambda img, pose: self.warpers[ci].warp_box(img[ci] if isinstance(img, list) else img[c],
                                                          cur, self.rig.cam(ci, *pose), box, self.vmask[ci])
        x0, y0, x1, y1 = box
        prev, cur_img, nxt = frames
        eprev, _, enxt = self.extras
        p, vp = warp(prev, eprev)
        n, vn = warp(nxt, enxt)
        mask = self.vmask[ci][y0:y1, x0:x1] & (vp if vp is not None else True) & (vn if vn is not None else True)
        bg = self._background(ci, c, box, cur, warp)
        self.timing["warp"] += time.perf_counter() - t0
        return make_input(p, cur_img[c][y0:y1, x0:x1], n, bg), mask.astype(np.float32)

    def _background(self, ci, c, box, cur, warp):
        """Median of the keyframes (and where they don't reach, the near past) for the box."""
        x0, y0, x1, y1 = box
        src = self.picked or self.near
        if not src:
            return np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        stack, valid = [], []
        for _, imgs, pose in src:
            w, v = warp(imgs, pose)
            stack.append(w)
            valid.append(np.ones(w.shape[:2], bool) if v is None else v)
        x = np.stack(stack).astype(np.float32)
        ok = np.stack(valid)
        x[~ok] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bg = np.nanmedian(x, axis=0)
        holes = ok.sum(0) < (MIN_KEYS if self.picked else 1)
        if self.picked and holes.any() and self.near:
            nx = np.stack([warp(imgs, pose)[0] for _, imgs, pose in self.near]).astype(np.float32)
            bg[holes] = np.median(nx, axis=0)[holes]
        return np.nan_to_num(bg).astype(np.uint8)

    def push_pair(self, k, images, pose):
        """images: {cam: BGR}; pose: camera-0 (R, t) or None. Returns push()'s result."""
        out = self.push(k, images, pose)
        self.past.append((k, images, pose))
        return out


def run(take, rig, nominal, crt, out, net, start, stop, players=None, corners=True, log=print):
    lenses = [take.lens(0), take.lens(1)]
    masks = masks_for(take)
    trk = Tracker(lenses, rig, masks, nominal, court=crt, corners=corners)
    live = LiveRobot(lenses, rig, masks, net, players)
    out.mkdir(parents=True, exist_ok=True)
    n_pairs = len(take.pairs)
    rv = {c: np.full((n_pairs, 3), np.nan) for c in (0, 1)}
    tv = {c: np.full((n_pairs, 3), np.nan) for c in (0, 1)}
    tracked, poses = {}, {}
    t_pose, n_fit, seen = 0.0, 0, 0
    fh = open(out / "ball.csv", "w", newline="")
    w = csv.DictWriter(fh, ["pair", "t", "seen", "x", "y", "z", "u0", "v0", "u1", "v1", "track", "value"])
    w.writeheader()
    t_wall = time.perf_counter()
    for i, (pair, a0, a1) in enumerate(take.frames(start, stop)):
        t = take.pair_time(pair)
        t0 = time.perf_counter()
        if i % POSE_EVERY == 0 or trk.seed is None:
            rec = trk.step(pair, t, [a0, a1])
            pose = (rec.R, rec.t_vec) if rec.R is not None else None
            n_fit += 1
        else:
            pose = trk.predict(t) if trk.seed is not None else None
        t_pose += time.perf_counter() - t0
        poses[pair] = pose
        ball = live.push_pair(pair, {"cam0": a0, "cam1": a1}, pose)
        if ball == "pending":
            continue
        k = pair - STEP
        p = poses.pop(k, None)
        if p is not None:
            for c in (0, 1):
                cam = to_ball_camera(lenses[c], *rig.cam(c, *p))
                rv[c][k], tv[c][k] = cam.rvec, cam.tvec
        row = {"pair": k, "t": f"{take.pair_time(k):.4f}", "seen": int(ball is not None)}
        if ball is not None:
            seen += 1
            tracked[k] = {"cam0": ball["cam0"], "cam1": ball["cam1"], "X": ball["X"], "value": ball["value"]}
            x, y, z = from_ball_frame(ball["X"])
            row.update(x=f"{x:.4f}", y=f"{y:.4f}", z=f"{z:.4f}", u0=f"{ball['cam0'][0]:.1f}",
                       v0=f"{ball['cam0'][1]:.1f}", u1=f"{ball['cam1'][0]:.1f}", v1=f"{ball['cam1'][1]:.1f}",
                       track=ball["track"], value=f"{ball['value']:.3f}")
        else:
            tracked[k] = None
        w.writerow(row)
        if (i + 1) % 300 == 0:
            r = live.report()
            log(f"pair {pair}: ball seen {seen}, {r['ms_per_frame_total']} ms/frame ball + "
                f"{1000 * t_pose / (i + 1):.1f} ms/frame pose, {r['pixels_vs_whole_frames']:.0%} of the pixels")
    fh.close()
    rep = live.report()
    n = max(rep["frames"], 1)
    rep["ms_per_frame"]["warp (in net)"] = round(1000 * live.timing["warp"] / n, 2)
    rep["ms_per_frame"]["pose"] = round(1000 * t_pose / n, 2)
    rep["pose_fits_per_frame"] = round(n_fit / n, 3)
    rep["ball_seen"] = seen
    rep["wall_s"] = round(time.perf_counter() - t_wall, 1)
    (out / "balltrack.json").write_text(json.dumps({"stereo": {str(k): v for k, v in tracked.items()}, "cams": {}}))
    times = {f"cam{c}": take.times[c][take.pairs[:, c]] / 1e9 for c in (0, 1)}
    np.savez(out / "balltrack_cams.npz", rvec0=rv[0], tvec0=tv[0], rvec1=rv[1], tvec1=tv[1],
             t0=times["cam0"], t1=times["cam1"], tmid=np.array([take.pair_time(p) for p in range(n_pairs)]))
    (out / "live.json").write_text(json.dumps(rep, indent=1))
    return rep

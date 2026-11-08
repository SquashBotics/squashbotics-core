"""Live robot and ball: the localizer and the ball tracker's live search (balltrack.live) for a
robot that moves (`python -m courtloc live`).

balltrack.live searches small crops of each frame (windows on the ball, a few scan tiles, leads)
for cameras that never move. Here the cameras move, so for each crop:

* the neighbouring frames (k-STEP, k+STEP) are warped into frame k's view for the crop only
  (Warper.warp_box: ray-cast through the court's planes with the localizer's poses);
* the background is the median of keyframes 1-8 s old (one kept every KEY_EVERY pairs), warped
  likewise; where fewer than MIN_KEYS cover a pixel, frames NEAR pairs back stand in. Only the
  past is used.

Warping resamples, so a small mark on the floor or a wall can differ from its warped background,
look like a ball and, being a real point, pair in stereo. Unlike a ball it stays put in the court
while the robot moves, on a surface: a track that stays within FIXTURE_M for FIXTURE_FRAMES on a
surface is a fixture. It isn't shown, and later pairs within FIXTURE_M of it are dropped. A
track isn't shown while it has stayed that still on a surface since it began (a ball in play
moves centimetres a frame, so a real bounce is never held back).

The cameras of each pair come from the localizer, which runs its full fit every POSE_EVERY pairs
and its constant-velocity prediction in between (the robot moves millimetres per pair).

It writes what `play --detector` writes (ball.csv, balltrack.json, balltrack_cams.npz), so
fit-ball and compose --played take it as they are, plus live.json with the timings.
"""
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from .ball import KEY_AGES, KEY_EVERY, KEY_KEEP, MIN_KEYS, FPS, Warper, from_ball_frame, to_ball_camera
from .calib import masks_for
from .gpuwarp import WarpBatch, valid_median
from .track import Tracker, _extrapolate

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.live import STEP, LiveBall      # noqa: E402
from balltrack.court import LENGTH, WIDTH        # noqa: E402
from balltrack.net.data import make_input       # noqa: E402

FIXTURE_M = 0.06         # a track this still (m)... (detections wobble a few cm)
FIXTURE_FRAMES = 6       # ...this many frames...
SURFACE_M = 0.06         # ...this close to the floor or a wall is a fixture, not a ball
POSE_EVERY = int(__import__("os").environ.get("LIVE_POSE_EVERY", 4))   # the localizer's full fit every this many pairs, its prediction between
POSE_INTERP = __import__("os").environ.get("LIVE_POSE_INTERP", "1") == "1"   # poses between fits interpolated (_interpolated); 0: extrapolated
PIPELINE = 3             # pairs the localizer may run ahead of the ball
BOX_GRID = 8             # px: a crop's warp is computed on this grid (the court is planes: smooth)
NEAR = (60, 40, 20)       # pairs back: the background where keyframes don't reach


def _net_median(v):
    """Median of the k = len(v) <= 4 equal-shape uint8 arrays in v (the mean of the middle two
    for an even k, rounded down, as the sorting median), by min/max only."""
    if len(v) == 1:
        return v[0]
    if len(v) == 2:
        return ((v[0].astype(np.uint16) + v[1]) // 2).astype(np.uint8)
    if len(v) == 3:
        a, b, c = v
        return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
    a, b, c, d = v
    lo = np.maximum(np.minimum(a, b), np.minimum(c, d)).astype(np.uint16)
    return ((lo + np.minimum(np.maximum(a, b), np.maximum(c, d))) // 2).astype(np.uint8)


def _valid_median(x, ok):
    """Per-pixel median of x (n, h, w[, 3]) over the n where ok (n, h, w); 0 where none are.
    Up to 4 uint8 images: each pattern of which images are valid at a pixel takes a min/max
    network over just those (exact, ~10x faster than sorting); more, a sort."""
    if len(x) > 4 or x.dtype != np.uint8:
        return _sorted_median(x, ok)
    code = np.zeros(ok.shape[1:], np.uint8)
    for i in range(len(x)):
        code |= ok[i].astype(np.uint8) << i
    out = np.zeros(x.shape[1:], np.uint8)
    full = (1 << len(x)) - 1
    m = code == full
    if m.all():
        return _net_median(list(x))
    if m.any():
        out[m] = _net_median([xi[m] for xi in x])
    for c in np.unique(code):
        if c in (0, full):
            continue
        m = code == c
        out[m] = _net_median([x[i][m] for i in range(len(x)) if c >> i & 1])
    return out


def _sorted_median(x, ok):
    ch = (lambda a: a[..., None]) if x.ndim == ok.ndim + 1 else (lambda a: a)
    x = np.where(ch(ok), x.astype(np.float32), np.inf)
    x.sort(axis=0)
    n = ch(ok.sum(0)[None])
    lo = np.take_along_axis(x, np.maximum((n - 1) // 2, 0), axis=0)[0]
    hi = np.take_along_axis(x, np.maximum(n // 2, 0), axis=0)[0]
    out = np.where(n[0] > 0, (lo + hi) / 2, 0)
    return np.nan_to_num(out, posinf=0).astype(np.uint8)


def _on_surface(X):
    """X (the ball tracker's frame: z up, y toward the front wall) within SURFACE_M of the floor
    or a wall."""
    x, y, z = X
    return min(z, x, WIDTH - x, y, LENGTH - y) < SURFACE_M


class LiveRobot(LiveBall):
    stereo_err = float(__import__("os").environ.get("LIVE_STEREO_ERR", 3.0))   # (moving: poses predicted between fits)
    CTX = LiveBall.CTX + ("pose", "picked", "near", "bg_cache", "bg_key")

    def __init__(self, lenses, rig, masks, net, players=None, half=None, batch=1, helpers=None):
        """helpers: the player detector and the keyframe background on a thread of their own
        (default: env LIVE_ASYNC, else on), so neither stalls the ball now and then."""
        self.lenses, self.rig = lenses, rig
        if helpers is None:
            helpers = __import__("os").environ.get("LIVE_ASYNC", "1") != "0"
        self.box_warpers = [Warper(l, grid=BOX_GRID) for l in lenses]    # the crops searched, and the keyframes
        self.bg_warpers = [Warper(l, grid=BOX_GRID) for l in lenses]     # (the background's own: its thread)
        self.bg_job = None
        self.vmask = [m > 0 for m in masks]
        self.keys = deque(maxlen=KEY_KEEP)            # (pair, images, camera-0 pose)
        self.past = deque(maxlen=max(NEAR) + 1)       # (pair, images, camera-0 pose)
        self.colour = deque(maxlen=2 * STEP + 2)       # (pair, BGR images): for the player detector
        h, w = masks[0].shape[:2]
        dummy = {f"cam{c}": np.zeros((h, w, 3), np.uint8) for c in (0, 1)}
        super().__init__({}, dummy, net, players, half, batch, helpers)
        self.mask = {f"cam{c}": self.vmask[c].astype(np.float32) for c in (0, 1)}
        # The crops' warps on the network's device (gpuwarp; off: cv2 on the CPU, as before).
        self.gpu_warp = __import__("os").environ.get("LIVE_GPU_WARP", "0") == "1"
        self.timing["warp"] = 0.0                      # crops' neighbours and background (inside "net")
        self.timing["background"] = 0.0                # the keyframe median, once per KEY_EVERY pairs
        self.track_X, self.fixtures = {}, []
        self.bg_cache, self.bg_key = None, None           # recent X per track id; fixture points

    # -- per frame ------------------------------------------------------------------------
    def _begin(self, k, images, pose):
        if pose is None or any(e is None for e in self.extras):
            return False
        self.pose = pose
        self.cams = {f"cam{c}": to_ball_camera(self.lenses[c], *self.rig.cam(c, *pose)) for c in (0, 1)}
        # The keyframes about KEY_AGES old, counted back from the newest: the set changes only when
        # a keyframe is added (so the background is recomputed once per KEY_EVERY pairs).
        back = [round(a * FPS / KEY_EVERY) for a in KEY_AGES]
        picked = [self.keys[-b] for b in back if b <= len(self.keys)]
        self.picked = picked if len(picked) >= MIN_KEYS else []
        near = {e[0]: e for e in self.past}
        self.near = [near[k - n] for n in NEAR if k - n in near and near[k - n][2] is not None]   # (some pairs had no pose)
        key = tuple(p[0] for p in self.picked)
        if self.bg_job is not None and self.bg_job[1].done():
            k_done, fut = self.bg_job
            self.bg_job = None
            if k_done == self.bg_key:
                self.bg_cache = fut.result()
        if key and key != self.bg_key:
            # The keyframes changed (every KEY_EVERY pairs): their median once, whole frame, in
            # this view; each crop then warps just that one image. On the helper thread, the
            # previous one serves meanwhile (each crop warps it from the pose it was made at).
            self.bg_key = key
            if self.pool is not None:
                self.bg_job = (key, self.pool.submit(self._build_background, pose, list(self.picked), list(self.near)))
            else:
                self.bg_cache = self._build_background(pose, self.picked, self.near)
        elif not key:
            self.bg_cache, self.bg_key = None, None
        return True

    def _build_background(self, pose, picked, near):
        if self.gpu_warp:
            return self._build_background_dev(pose, picked, near)
        t0 = time.perf_counter()
        full = (0, 0, self.W, self.H)
        out = {}
        for ci in (0, 1):
            cur = self.rig.cam(ci, *pose)
            warp = lambda img, ps, ci=ci, cur=cur: self.bg_warpers[ci].warp_box(
                img[f"cam{ci}"], cur, self.rig.cam(ci, *ps), full, self.vmask[ci])
            out[ci] = (self._median(warp, picked, near), cur)
        self.timing["background"] += time.perf_counter() - t0
        return out

    def _build_background_dev(self, pose, picked, near):
        """_build_background with the warps and the median on the network's device (gpu_warp)."""
        t0 = time.perf_counter()
        full = (0, 0, self.W, self.H)
        src = picked or near
        out = {}
        for ci in (0, 1):
            cur = self.rig.cam(ci, *pose)
            bw, vm, c = self.bg_warpers[ci], self.vmask[ci], f"cam{ci}"
            wb = WarpBatch(self.H, self.W)

            def add(imgs, ps, mask=True):
                s = bw.box_coarse(cur, self.rig.cam(ci, *ps), full)
                m = vm if mask else None
                return wb.add_direct(imgs[c], m) if s is None else wb.add_warp(imgs[c], m, *s)

            r_src = [add(imgs, ps) for _, imgs, ps in src]
            r_near = [add(imgs, ps, False) for _, imgs, ps in near] if picked else []
            with self.gpu, torch.no_grad():
                x, ok = wb.images(self.dev, r_src + r_near)
                ns = len(r_src)
                bg = valid_median(x[:ns], ok[:ns])
                if r_near:
                    # Where fewer than MIN_KEYS keyframes reach: the near past's plain median.
                    holes = ok[:ns].sum(0) < MIN_KEYS
                    nx = x[ns:]
                    bg = torch.where(holes, valid_median(nx, torch.ones_like(nx, dtype=torch.bool)), bg)
                bg = bg.cpu().numpy()
            out[ci] = (bg, cur)
        self.timing["background"] += time.perf_counter() - t0
        return out

    def _player_frames(self, k, images):
        return next((im for kk, im in self.colour if kk == k), images)

    def _filter(self, k, pairs):
        return [p for p in pairs if not any(np.linalg.norm(np.subtract(p["X"], f)) < FIXTURE_M
                                            for f in self.fixtures)]

    def _vet(self, k, ball):
        if ball is None:
            return None
        xs = self.track_X.setdefault(ball["track"], [])
        if len(xs) <= FIXTURE_FRAMES:                   # (a track is judged on its first frames)
            xs.append(np.asarray(ball["X"], float))
        m = np.median(np.array(xs), axis=0)
        if max(np.linalg.norm(x - m) for x in xs) < FIXTURE_M and _on_surface(m):
            if len(xs) >= FIXTURE_FRAMES:
                self.fixtures.append(m)
            return None                    # still on a surface so far: not shown (yet)
        return ball

    def _end(self, k, images, pose, ball):
        if pose is not None and k % KEY_EVERY == 0:
            self.keys.append((k, images, pose))

    def _input_raw(self, c, box, frames):
        """((4, h, w) uint8: frames k-2 and k+2 warped into frame k's view, frame k, the
        background; valid mask) for camera c's box."""
        t0 = time.perf_counter()
        ci = int(c[-1])
        cur = self.rig.cam(ci, *self.pose)
        warp = lambda img, pose: self.box_warpers[ci].warp_box(img[ci] if isinstance(img, list) else img[c],
                                                          cur, self.rig.cam(ci, *pose), box, self.vmask[ci])
        x0, y0, x1, y1 = box
        prev, cur_img, nxt = frames
        eprev, _, enxt = self.extras
        p, vp = warp(prev, eprev)
        n, vn = warp(nxt, enxt)
        mask = self.vmask[ci][y0:y1, x0:x1] & (vp if vp is not None else True) & (vn if vn is not None else True)
        bg = self._background(ci, c, box, cur, warp)
        self.timing["warp"] += time.perf_counter() - t0
        return np.stack([p, cur_img[c][y0:y1, x0:x1], n, bg]), mask.astype(np.float32)

    def _side_inputs(self, jobs, idx, items):
        """With gpu_warp: _input_raw for all of jobs[idx] at once, warped on the device."""
        if not self.gpu_warp:
            return super()._side_inputs(jobs, idx, items)
        t0 = time.perf_counter()
        b0 = jobs[idx[0]][2]
        wb = WarpBatch(b0[3] - b0[1], b0[2] - b0[0])
        refs = []
        for i in idx:
            ii, c, box = jobs[i]
            self._ctx_load(items[ii][0])                    # (that frame's pose, neighbours...)
            ci = int(c[-1])
            cur = self.rig.cam(ci, *self.pose)
            x0, y0, x1, y1 = box
            prev, cur_img, nxt = items[ii][1]
            bw = self.box_warpers[ci]
            vm = self.vmask[ci]

            def src(img, pose, mask):
                s = bw.box_coarse(cur, self.rig.cam(ci, *pose), box)
                if s is None:
                    return wb.add_direct(img[y0:y1, x0:x1], None if mask is None else mask[y0:y1, x0:x1])
                return wb.add_warp(img, mask, *s)

            eprev, _, enxt = self.extras
            r_p = src(prev[c], eprev, vm)
            r_n = src(nxt[c], enxt, vm)
            r_c = wb.add_direct(cur_img[c][y0:y1, x0:x1], vm[y0:y1, x0:x1])
            if self.bg_cache:
                img, s = self.bg_cache[ci]
                r_b = self._bg_ref(wb, bw, img, cur, s, box)
            else:
                warp = lambda im, pose: bw.warp_box(im[ci] if isinstance(im, list) else im[c],
                                                    cur, self.rig.cam(ci, *pose), box, vm)
                r_b = wb.add_direct(self._background(ci, c, box, cur, warp))
            refs.append(((r_p, r_c, r_n, r_b), (r_c, r_p, r_n)))
        with self.gpu, torch.no_grad():
            x, m = wb.build(self.dev, refs)
        self.timing["warp"] += time.perf_counter() - t0
        return x, m

    @staticmethod
    def _bg_ref(wb, bw, img, cur, src_pose, box):
        """The cached background (whole frame, made at src_pose) for box, as warp_box."""
        x0, y0, x1, y1 = box
        s = bw.box_coarse(cur, src_pose, box)
        return wb.add_direct(img[y0:y1, x0:x1]) if s is None else wb.add_warp(img, None, *s)

    def _background(self, ci, c, box, cur, warp):
        """The box's background: the cached keyframe median warped into this view, or before
        there are keyframes, the near past's median for the box."""
        x0, y0, x1, y1 = box
        if self.bg_cache:
            img, src = self.bg_cache[ci]
            return self.box_warpers[ci].warp_box(img, cur, src, box)[0]
        if not self.near:
            return np.zeros((y1 - y0, x1 - x0), np.uint8)
        return self._median(warp)

    def _median(self, warp, picked=None, near=None):
        """Median of the picked keyframes warped by `warp` (where fewer than MIN_KEYS reach, the
        near past's), or of the near past's when there are no keyframes."""
        picked = self.picked if picked is None else picked
        near = self.near if near is None else near
        src = picked or near
        stack, valid = [], []
        for _, imgs, pose in src:
            w, v = warp(imgs, pose)
            stack.append(w)
            valid.append(np.ones(w.shape[:2], bool) if v is None else v)
        ok = np.stack(valid)
        bg = _valid_median(np.stack(stack), ok)
        holes = ok.sum(0) < (MIN_KEYS if picked else 1)
        if picked and holes.any() and near:
            nx = np.stack([warp(imgs, pose)[0] for _, imgs, pose in near]).astype(np.float32)
            bg[holes] = np.median(nx, axis=0)[holes]
        return bg

    def push_pair(self, k, images, pose):
        """images: {cam: BGR}; pose: camera-0 (R, t) or None. Returns push()'s result.
        Everything is searched and warped in grey (all the network sees): a third of the work
        of colour; the colour frames are kept only for the player detector."""
        self.colour.append((k, images))
        images = {c: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for c, v in images.items()}
        out = self.push(k, images, pose)
        self.past.append((k, images, pose))
        return out


def _interpolated(items, pair_time):
    """The pairs between two full localizer fits with their poses interpolated between those fits
    instead of extrapolated from the two before (pose error p95 ~0.5 -> ~0.25 deg on the moving
    stretches): each waits for the next fit, which the ball stage, answering for pair k only at
    k + STEP, mostly has by then (at most one pair of extra latency, for the pair after a fit)."""
    buf, last = [], None
    for it in items:
        i, pair, a0, a1, pose = it
        if i % POSE_EVERY:
            if last is None:
                yield it
            else:
                buf.append(it)
            continue
        if pose is not None and last is not None:
            cur = (pose[0], pose[1], pair_time(pair))
            for bi, bp, b0, b1, bpose in buf:
                yield bi, bp, b0, b1, None if bpose is None else _extrapolate(last, cur, pair_time(bp))
        else:
            yield from buf
        buf = []
        yield it
        last = None if pose is None else (pose[0], pose[1], pair_time(pair))
    yield from buf


def _localizer_process(take, rig, nominal, crt, corners, start, stop, q):
    """The localizer on its own (a separate process): reads the same frames, sends each pair's
    camera-0 pose ("pose", pair, (R, t) or None), then ("done", seconds spent, full fits)."""
    import traceback
    try:
        trk = Tracker([take.lens(0), take.lens(1)], rig, masks_for(take), nominal, court=crt, corners=corners)
        t_pose, fits = 0.0, 0
        for i, (pair, a0, a1) in enumerate(take.frames(start, stop)):
            t = take.pair_time(pair)
            t0 = time.perf_counter()
            if i % POSE_EVERY == 0 or trk.seed is None:
                rec = trk.step(pair, t, [a0, a1])
                pose = (rec.R, rec.t_vec) if rec.R is not None else None
                fits += 1
            else:
                pose = trk.predict(t) if trk.seed is not None else None
            t_pose += time.perf_counter() - t0
            q.put(("pose", pair, pose))
        q.put(("done", t_pose, fits))
    except Exception:
        q.put(("error", traceback.format_exc()))


def run(take, rig, nominal, crt, out, net, start, stop, players=None, corners=True, log=print, batch=None):
    """batch: frames searched per network call (default: env LIVE_BATCH, else 1). On a GPU most of
    a small call's cost is fixed, so batching cuts it; each frame's answer comes batch - 1 frames
    later."""
    batch = batch or int(__import__("os").environ.get("LIVE_BATCH", 1))
    lenses = [take.lens(0), take.lens(1)]
    masks = masks_for(take)
    trk = Tracker(lenses, rig, masks, nominal, court=crt, corners=corners)
    live = LiveRobot(lenses, rig, masks, net, players, batch=batch)
    out.mkdir(parents=True, exist_ok=True)
    n_pairs = len(take.pairs)
    rv = {c: np.full((n_pairs, 3), np.nan) for c in (0, 1)}
    tv = {c: np.full((n_pairs, 3), np.nan) for c in (0, 1)}
    tracked, poses, peaks = {}, {}, {}
    seen, t_all = 0, 0.0
    # LIVE_PREDICT=<fitted.json of other runs, comma-separated>: the predictor in its own process
    # beside this loop, fed every frame; what it publishes is kept as it arrives (k, t_made: the
    # frame it reached this loop at) in live_predictions.json, scorable with predict-ball --rescore.
    pp, delivered = None, {}
    # LIVE_WEAK_RUN=n (default 6; 0: off): don't report the ball from its n-th weak sighting (value < 0.03: a peak kept only
    # for lying in the ball's gate) in a row on one track; the search itself is unchanged.
    weak_run, weak_n, weak_track, weak_hidden = int(__import__("os").environ.get("LIVE_WEAK_RUN", 6)), 0, None, 0
    weak_value = float(__import__("os").environ.get("LIVE_WEAK_VALUE", 0.03))
    if __import__("os").environ.get("LIVE_PREDICT"):
        from balltrack.predict.worker import PredictorProcess
        from .predictball import params_from
        paths = __import__("os").environ["LIVE_PREDICT"].split(",")
        g = float(np.mean([json.loads(Path(q).read_text())["params"]["g"] for q in paths]))
        pp = PredictorProcess({f"cam{c}": (take.lens(c).K, take.lens(c).dist) for c in (0, 1)},
                              tuple(take.lens(0).size), params_from(paths, g))
    fh = open(out / "ball.csv", "w", newline="")
    w = csv.DictWriter(fh, ["pair", "t", "seen", "x", "y", "z", "u0", "v0", "u1", "v1", "track", "value"])
    w.writeheader()
    t_wall = time.perf_counter()
    # Two stages, as on the robot: the localizer (CPU) on a thread of its own, one pair ahead
    # of the ball (network on the GPU), so their times overlap instead of adding up.
    import queue
    import threading
    stat = {"pose": 0.0, "fits": 0}

    def localized():
        for i, (pair, a0, a1) in enumerate(take.frames(start, stop)):
            t = take.pair_time(pair)
            t0 = time.perf_counter()
            if i % POSE_EVERY == 0 or trk.seed is None:
                rec = trk.step(pair, t, [a0, a1])
                pose = (rec.R, rec.t_vec) if rec.R is not None else None
                stat["fits"] += 1
            else:
                pose = trk.predict(t) if trk.seed is not None else None
            stat["pose"] += time.perf_counter() - t0
            yield i, pair, a0, a1, pose

    # (With the network on the CPU too, the stages share the cores and overlapping them only
    # slows both: then one after the other.) LIVE_PARALLEL: "process" (default with a GPU: the
    # localizer in a process of its own, so neither waits on Python's one-thread-at-a-time lock;
    # on a MacBook that is ~2 ms a frame), "1" a thread, "0" one after the other.
    mode = __import__("os").environ.get("LIVE_PARALLEL", "") or ("process" if str(net.device) != "cpu" else "0")
    parallel = mode in ("1", "process")
    proc = None
    if mode == "process":
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        pq = ctx.Queue(maxsize=4 * PIPELINE)
        proc = ctx.Process(target=_localizer_process, args=(take, rig, nominal, crt, corners, start, stop, pq),
                           daemon=True)
        proc.start()

        def from_process():
            for i, (pair, a0, a1) in enumerate(take.frames(start, stop)):
                msg = pq.get()
                if msg[0] == "error":
                    raise RuntimeError("the localizer process failed:\n" + msg[1])
                _, pair_l, pose = msg
                assert pair_l == pair, (pair_l, pair)
                yield i, pair, a0, a1, pose
            msg = pq.get()                                    # ("done", pose seconds, fits)
            stat["pose"], stat["fits"] = msg[1], msg[2]

        items = from_process()
    elif parallel:
        q = queue.Queue(maxsize=PIPELINE)

        def feed():
            try:
                for item in localized():
                    q.put(item)
            finally:
                q.put(None)

        th = threading.Thread(target=feed, daemon=True)
        th.start()
        items = iter(q.get, None)
    else:
        items = localized()
    if POSE_INTERP:
        items = _interpolated(items, take.pair_time)
    for item in items:
        i, pair, a0, a1, pose = item
        t0 = time.perf_counter()
        poses[pair] = pose
        ball = live.push_pair(pair, {"cam0": a0, "cam1": a1}, pose)
        t_all += time.perf_counter() - t0
        if ball == "pending":
            continue
        k = pair - live.latency
        p = poses.pop(k, None)
        if p is not None:
            for c in (0, 1):
                cam = to_ball_camera(lenses[c], *rig.cam(c, *p))
                rv[c][k], tv[c][k] = cam.rvec, cam.tvec
        kc = live.cands_by_k.pop(k, None)
        if kc is not None and p is not None:
            peaks[str(k)] = {c: [[float(v) for v in q[:3]] for q in kc[c]] for c in ("cam0", "cam1")}
        if weak_run and ball is not None:
            weak = ball["value"] < weak_value
            weak_n = (weak_n + 1 if ball["track"] == weak_track else 1) if weak else 0
            weak_track = ball["track"]
            if weak_n >= weak_run:
                ball, weak_hidden = None, weak_hidden + 1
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
        if pp is not None:
            ok = p is not None
            pp.send(k, tracked[k], {f"cam{c}": (rv[c][k] if ok else None, tv[c][k] if ok else None) for c in (0, 1)},
                    take.pair_time(k), {f"cam{c}": take.times[c][take.pairs[k, c]] / 1e9 for c in (0, 1)})
            for k_made, d in pp.poll():
                delivered[k] = {**d, "k": k, "t_made": take.pair_time(k), "made_at": k_made}
        if (i + 1) % 300 == 0:
            r = live.report()
            pose_txt = "pose in its own process" if proc is not None else \
                f"{1000 * stat['pose'] / (i + 1):.1f} ms/frame pose{' (in parallel)' if parallel else ''}"
            log(f"pair {pair}: ball seen {seen}, {1000 * t_all / (i + 1):.1f} ms/frame ball, {pose_txt}, "
                f"{r['pixels_vs_whole_frames']:.0%} of the pixels")
    fh.close()
    if pp is not None:
        pp.close()                              # (fits still running at the end arrive too late to use)
        (out / "live_predictions.json").write_text(json.dumps({str(k): v for k, v in delivered.items()}))
    if live.pool is not None:
        live.pool.shutdown(wait=True)
    rep = live.report()
    rep["helpers_on_own_thread"] = live.pool is not None   # (then players and background aren't in the ball's time)
    n = max(rep["frames"], 1)
    rep["ms_per_frame"]["warp (in net)"] = round(1000 * live.timing["warp"] / n, 2)
    if mode == "1":
        th.join()
    if proc is not None:
        proc.join(timeout=10)
    n_fit, t_pose = stat["fits"], stat["pose"]
    rep["ms_per_frame"]["pose"] = round(1000 * t_pose / n, 2)
    rep["ms_per_frame"]["background"] = round(1000 * live.timing["background"] / n, 2)
    # The pipeline keeps up if each stage does: the slower one sets the pace (~8.8 ms real time).
    rep["ms_per_frame_ball"] = round(1000 * t_all / n, 2)
    rep["ms_per_frame_all"] = round((max(t_all, t_pose) if parallel else t_all + t_pose) * 1000 / n, 2)
    rep["localizer_in_parallel"] = {"process": "process", "1": "thread"}.get(mode, False)
    rep["batch"] = batch
    rep["pose_fits_per_frame"] = round(n_fit / n, 3)
    rep["ball_seen"] = seen
    if weak_run:
        rep["weak_run_hidden"] = weak_hidden
    if pp is not None:
        rep["predictor"] = {**pp.report(), "delivered": len(delivered)}
    rep["wall_s"] = round(time.perf_counter() - t_wall, 1)
    (out / "balltrack.json").write_text(json.dumps({"stereo": {str(k): v for k, v in tracked.items()}, "cams": peaks}))
    times = {f"cam{c}": take.times[c][take.pairs[:, c]] / 1e9 for c in (0, 1)}
    np.savez(out / "balltrack_cams.npz", rvec0=rv[0], tvec0=tv[0], rvec1=rv[1], tvec1=tv[1],
             t0=times["cam0"], t1=times["cam1"], tmid=np.array([take.pair_time(p) for p in range(n_pairs)]))
    (out / "live.json").write_text(json.dumps(rep, indent=1))
    return rep

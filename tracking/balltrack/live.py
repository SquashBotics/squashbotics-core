"""Live ball tracking: the same detector, stereo pairing, player check and causal tracker as
`detect` + `track`, rearranged to keep up with the cameras (~114 fps, ~8.7 ms per frame pair).

Offline, the network sees every whole frame of both cameras and YOLO runs on every frame. Live,
the network's cost is about proportional to the pixels it sees, so each frame gets a few small
crops instead:

* Windows where the ball is. While a track is being followed (the shown ball's, or with none
  shown, the newest tracks still being confirmed), the network sees a window around where it is
  predicted, one tracker gate (+ EDGE) each side: the tracker can't link anything further out.
  The network is fully convolutional, so inside a crop, away from its edge, the heatmap is the
  whole frame's; peaks within EDGE px of a cut edge are dropped.
* A scan of camera 0 for everything else. The frame is covered by overlapping tiles and a few
  are searched per frame: SCAN_LOST per frame while there is no ball, one every SCAN_EVERY
  frames while there is (to notice a ball the windows missed). Tiles where balls were found
  lately go first, and a tile's turn grows with the time since it was searched, so all get
  searched. A whole frame is never searched at once, so no frame stalls the stream.
* Leads: a strong peak in one camera with no partner in the other (a scan tile's ball, or one
  whose partner fell outside the windows) has the box along its epipolar band in the other
  camera (rays from DEPTHS[0] to DEPTHS[-1] m, projected with the calibration) searched at once,
  in a second network call; and for the next LEAD_AGE frames, a window there and that box.
* Every crop is SIDES[0] or SIDES[1] square (grown, or split with overlap, to fit), so a frame
  makes at most two network calls; in half precision on a GPU.
* Players (YOLO) every PLAYERS_EVERY frames; they move far slower than the ball.

Each frame needs the one STEP after it (the network compares k-STEP, k, k+STEP), so the answer
for frame k comes out when frame k+STEP arrives: STEP frames (~18 ms) of latency.
"""
import time
from collections import deque

import cv2
import numpy as np
import torch

from .bodies import ball_factor, build_scene
from .detect.bootstrap import NET_MIN_PAIR
from .detect.motion import valid_mask
from .detect.rerank import KEEP_PAIRS, pick_suggestion
from .net.data import make_input
from .stereo import match_candidates
from .net.infer import peaks
from .net.model import fuse_for_inference
from .take import CAMS
from .track.online import NET, OnlineTracker

STEP = 2
EDGE = 24                 # px: peaks this close to a cut edge are dropped
SIDES = (128, 256)        # px: every crop is one of these squares
WINDOW_GATES = 1.0        # window half-side = this many tracker gates + EDGE
MAX_AGE = 2               # frames since a track was seen for its window to be trusted
MAX_FOLLOW = 3            # tracks followed with windows while there is no ball
DEPTHS = np.geomspace(1.5, 14.0, 8)   # m: depths a ball can be at, for epipolar boxes
SCAN_LOST = int(__import__("os").environ.get("LIVE_SCAN_LOST", 2))   # camera 0 tiles per frame while there is no ball
SCAN_EVERY = 4            # one tile every this many frames while there is
HISTORY_WEIGHT = 4.0      # scan order: the share of recent balls in a tile x this, plus its age in sweeps
HISTORY_DECAY = 0.999     # per frame (half-life ~6 s)
LEAD_MIN = 0.3            # a peak this strong in one camera with no partner in the other is a lead:
LEAD_AGE = 2              # ...for this many frames, look there and along its epipolar band
MAX_LEADS = 2
PLAYERS_EVERY = int(__import__("os").environ.get("LIVE_PLAYERS_EVERY", 48))   # YOLO every this many frames (~2.4 Hz; players move slowly)
# Following the ball: inside the shown ball's tracker gate (both cameras), peaks down to GATE_THR
# count (within WEAK_GATE of the gate: near a hit, the racket's rim is often inside the gate), the
# player/racket factor doesn't apply (it's there to stop new tracks on shoes, not to
# drop the ball on a racket or in a hand) and a pair's value is at least GATE_VALUE.
GATE_THR = 0.05
GATE_VALUE = 0.02
WEAK_GATE = 0.5           # ...peaks under the network's own threshold only this fraction of the gate out


class _nolock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _to_input(raw):
    """(B, 4, h, w) uint8 (k-2, k, k+2, background) -> (B, 6, h, w) float32 as make_input."""
    x = raw.float() / 255.0
    p, c, n = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return torch.cat([x, (c - p).abs(), (c - n).abs()], 1)


def _clamp(x0, y0, w, h, W, H):
    """(x0, y0, x1, y1) of a w x h box moved (not shrunk) to lie inside the W x H image."""
    w, h = min(w, W - W % 8), min(h, H - H % 8)
    x0 = int(np.clip(x0, 0, W - w))
    y0 = int(np.clip(y0, 0, H - h))
    return x0, y0, x0 + w, y0 + h


def _starts(lo, hi, side, edge=EDGE):
    """Starts of side-long pieces covering [lo, hi), overlapping by >= 2 * edge, so every point
    at least edge inside [lo, hi) is at least edge inside some piece."""
    if hi - lo <= side:
        return [(lo + hi - side) // 2]
    s = list(range(lo, hi - side, side - 2 * edge))
    return s + [hi - side]


def crops(box, W, H, sides=SIDES):
    """A box as crops of the smallest side in `sides` that holds it (grown about its centre),
    or split into overlapping crops of the largest; all inside the W x H image."""
    x0, y0, x1, y1 = box
    side = next((s for s in sides if x1 - x0 <= s and y1 - y0 <= s), sides[-1])
    return [_clamp(x, y, side, side, W, H)
            for y in _starts(y0, y1, side) for x in _starts(x0, x1, side)]


def epipolar_box(cam_a, cam_b, box, W, H, edge=EDGE):
    """Box in camera b that holds everything camera a sees in `box`'s trusted interior at any
    depth in DEPTHS, with an edge margin of its own."""
    x0, y0, x1, y1 = box
    g = np.linspace(0, 1, 5)
    uv = np.array([(x0 + edge + a * (x1 - x0 - 2 * edge), y0 + edge + b * (y1 - y0 - 2 * edge))
                   for a in g for b in g if a in (0, 1) or b in (0, 1)], np.float64)
    n = cv2.undistortPoints(uv.reshape(-1, 1, 2), cam_a.K, cam_a.dist).reshape(-1, 2)
    rays = np.c_[n, np.ones(len(n))] @ cam_a.R          # world directions (unit z in camera a)
    q = cam_b.project(cam_a.center() + (rays[:, None, :] * DEPTHS[None, :, None]).reshape(-1, 3))
    lo, hi = np.floor(q.min(0)) - edge, np.ceil(q.max(0)) + edge
    return (max(int(lo[0]), 0), max(int(lo[1]), 0), min(int(hi[0]), W), min(int(hi[1]), H))


def tiles(W, H, side=SIDES[-1]):
    """Scan tiles covering a W x H image, overlapping so every pixel is in some tile's interior."""
    return [_clamp(x, y, side, side, W, H) for y in _starts(0, H, side) for x in _starts(0, W, side)]


class LiveBall:
    stereo_err = 3.0      # px: worst reprojection error of a stereo pair (as the ball tracker's detect)

    """Feed frame pairs in order with push(); each call returns the ball for the frame
    `latency` pairs earlier ({cam0, cam1, X, p, value, track}, None, or "pending" at first)."""

    def __init__(self, cams, backgrounds, net, players=None, half=None, batch=1, helpers=False):
        """cams: {cam: Camera}; backgrounds: {cam: BGR median image}; net: NetDetector;
        players: an UltralyticsPlayers-like detector (or None: no player check); batch: frames
        searched per network call (latency grows by batch - 1 frames); helpers: run the player
        detector on a thread of its own (its ~40 ms every PLAYERS_EVERY frames then doesn't stall
        the ball; the players' scene arrives a few frames later, and they move slowly)."""
        self.cams, self.net, self.players = cams, net, players
        self.bg = backgrounds
        self.mask = {c: valid_mask(backgrounds[c]).astype(np.float32) for c in CAMS}
        self.H, self.W = backgrounds["cam0"].shape[:2]
        self.tiles = tiles(self.W, self.H)
        self.tile_age, self.since_scan = np.zeros(len(self.tiles)), SCAN_EVERY
        self.history = np.zeros(len(self.tiles))      # recent balls per tile (camera 0, decaying)
        self.dev = torch.device(net.device)
        self.half = (self.dev.type in ("cuda", "mps")) if half is None else half
        model = net.model
        if isinstance(model, torch.nn.Module):
            model = fuse_for_inference(model).to(self.dev)        # (BatchNorm folded in: same output)
        self.model = model.half() if self.half else model
        self.tracker = OnlineTracker(NET)
        self.buf = deque(maxlen=2 * STEP + 1)       # (k, {cam: BGR}) for k-2STEP .. k
        self.batch, self.latency = batch, STEP + batch - 1
        self.ready, self.outbox, self.cands_by_k, self.ahead = [], deque(), {}, 0
        self.extras, self.frames_now, self.last_cands = None, None, None
        self.scene, self.since_players, self.leads, self.ball_gate = None, PLAYERS_EVERY, [], None
        self.pool, self.player_job = None, None
        import threading
        self.gpu = threading.Lock()     # one model on the device at a time (Apple's GPU, MPS, crashes
                                        # if two threads encode work at once; on CUDA it's no loss)
        if helpers:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(1)
        self.timing = {"net": 0.0, "players": 0.0, "pair": 0.0, "track": 0.0, "frames": 0,
                       "inputs": 0, "pixels": 0, "calls": 0}

    # -- where to look --------------------------------------------------------------------
    def _followed(self, k):
        """Tracks worth a window this frame: the shown ball's while it's fresh; with no ball,
        the newest tracks still being confirmed, so a ball found again is confirmed at the
        camera's rate."""
        fresh = [t for t in self.tracker.tracks if k - t.k <= MAX_AGE + self.ahead]
        out = next((t for t in fresh if t.id == self.tracker.out_id), None)
        if out is not None:
            return [out], True
        return sorted(fresh, key=lambda t: -t.values[-1])[:MAX_FOLLOW], False

    def _boxes(self, k):
        """[(cam, box)] to run the network on for frame k (before cutting into crops)."""
        follow, has_ball = self._followed(k)
        leads = [l for l in self.leads if k - l[0] <= LEAD_AGE + self.ahead] if not has_ball else []
        boxes = []
        for t in follow:
            pred, gate = t.predict(k), t.gate(k)
            for c in CAMS:
                h = int(WINDOW_GATES * gate[c] + EDGE)
                boxes.append((c, (round(pred[c][0]) - h, round(pred[c][1]) - h,
                                  round(pred[c][0]) + h, round(pred[c][1]) + h)))
        for _, c, u, v, _ in leads:
            other = CAMS[1 - CAMS.index(c)]
            own = _clamp(round(u) - SIDES[0] // 2, round(v) - SIDES[0] // 2, SIDES[0], SIDES[0], self.W, self.H)
            boxes += [(c, own), (other, epipolar_box(self.cams[c], self.cams[other], own, self.W, self.H))]
        n = SCAN_LOST if not has_ball else int(self.since_scan >= SCAN_EVERY)
        self.since_scan = 0 if n else self.since_scan + 1
        self.tile_age += 1
        if n:
            # Where balls have been lately first; a tile's age grows its turn, so all get searched.
            share = self.history / max(self.history.sum(), 1e-9)
            pick = np.argsort(-(HISTORY_WEIGHT * share + self.tile_age / len(self.tiles)))[:n]
            self.tile_age[pick] = 0
            boxes += [("cam0", self.tiles[i]) for i in pick]
        return boxes

    # -- the network ----------------------------------------------------------------------
    def _heat(self, raws, mask=None):
        """Heatmaps for (4, h, w) uint8 stacks: uploaded as bytes (a sixth of the float input),
        the network input built on the device. raws may be a (B, 4, h, w) uint8 tensor already
        on the device (with its (B, h, w) valid mask: applied before the download)."""
        with self.gpu, torch.no_grad():
            raw = raws if torch.is_tensor(raws) else torch.from_numpy(np.stack(raws)).to(self.dev)
            x = _to_input(raw)
            x = x.half() if self.half else x
            h = torch.sigmoid(self.model(x))[:, 0].float()
            if mask is not None:
                h = h * mask
            return h.cpu().numpy()

    def _side_inputs(self, jobs, idx, items):
        """The (4, h, w) uint8 stacks and valid masks for jobs[idx] (all one crop side), each in
        its own frame's context. (A subclass may return them on the device: see _heat.)"""
        stacks, masks = [], []
        for i in idx:
            ii, c, b = jobs[i]
            self._ctx_load(items[ii][0])                    # (that frame's cameras, neighbours...)
            stack, m = self._input_raw(c, b, items[ii][1])
            stacks.append(stack)
            masks.append(m)
        return stacks, masks

    def _candidates(self, frames, boxes):
        """{cam: [(u, v, score), ...]} in full-image pixels, best first."""
        net = self._network([(self._ctx_save(), frames, boxes)])
        return self._decode(net, 0)

    def _network(self, items):
        """items: [(context, frames, boxes)], one per frame. Every frame's crops in one network
        call per crop side (a GPU's cost per call is mostly fixed: fewer, bigger calls). Returns
        (jobs [(item, cam, crop)], heatmaps, masks) for _decode."""
        jobs = []
        for ii, (_, _, boxes) in enumerate(items):
            mine = []
            for c, b in boxes:
                for cr in crops(b, self.W, self.H):
                    if (c, cr) not in mine:
                        mine.append((c, cr))
            jobs += [(ii, c, cr) for c, cr in mine]
        heats, masks = [None] * len(jobs), [None] * len(jobs)
        here = self._ctx_save()
        for side in SIDES:
            idx = [i for i, (_, _, b) in enumerate(jobs) if b[2] - b[0] == side]
            if not idx:
                continue
            stacks, ms = self._side_inputs(jobs, idx, items)
            if torch.is_tensor(ms):                         # (masks on the device: applied there)
                hs, ms = self._heat(stacks, ms), [1.0] * len(idx)
            else:
                hs = self._heat(stacks)
            for i, h, m in zip(idx, hs, ms):
                heats[i], masks[i] = h, m
            self.timing["calls"] += 1
            self.timing["inputs"] += len(idx)
            self.timing["pixels"] += len(idx) * side * side
        self._ctx_load(here)
        return jobs, heats, masks

    def _decode(self, net, item):
        """{cam: [(u, v, score), ...]}: item's peaks from _network's heatmaps (with the current
        ball gate), in full-image pixels, best first."""
        jobs, heats, masks = net
        out = {c: [] for c in CAMS}
        for (ii, c, (x0, y0, x1, y1)), heat, mask in zip(jobs, heats, masks):
            if ii != item:
                continue
            ok = lambda u, v: ((x0 == 0 or u >= EDGE) and (x1 == self.W or u < x1 - x0 - EDGE) and
                               (y0 == 0 or v >= EDGE) and (y1 == self.H or v < y1 - y0 - EDGE))
            low = self.ball_gate is not None
            for u, v, s in peaks(heat * mask, KEEP_PAIRS, GATE_THR if low else self.net.thr):
                if s < self.net.thr and not self._in_gate(c, (u + x0, v + y0), WEAK_GATE):
                    continue
                if ok(u, v) and all(np.hypot(u + x0 - a, v + y0 - b) > 2 for a, b, _ in out[c]):
                    out[c].append((u + x0, v + y0, s))    # (overlapping crops: each peak once)
        return {c: sorted(out[c], key=lambda x: -x[2])[:KEEP_PAIRS] for c in CAMS}

    def _in_gate(self, c, uv, frac=1.0):
        if self.ball_gate is None:
            return False
        pred, gate = self.ball_gate
        return float(np.hypot(uv[0] - pred[c][0], uv[1] - pred[c][1])) <= frac * gate[c]

    def _gated_pairs(self, cands, s):
        """s's pairs, plus stereo pairs of in-gate candidates scored without the player factor
        and at least GATE_VALUE (replacing the same pair if it scored lower)."""
        if self.ball_gate is None:
            return s["pairs"]
        g = {c: [x for x in cands[c] if self._in_gate(c, x[:2])] for c in CAMS}
        pairs = list(s["pairs"])
        for m in match_candidates(g["cam0"], g["cam1"], self.cams["cam0"], self.cams["cam1"], max_err=self.stereo_err):
            a, b = g["cam0"][m["i"]], g["cam1"][m["j"]]
            p = {"cam0": [float(a[0]), float(a[1])], "cam1": [float(b[0]), float(b[1])], "X": m["X"],
                 "value": max(float(a[2] * b[2]), GATE_VALUE), "gated": True}
            same = [q for q in pairs if max(np.hypot(*np.subtract(q[c], p[c])) for c in CAMS) <= 1]
            if same and max(q["value"] for q in same) >= p["value"]:
                continue
            pairs = [q for q in pairs if q not in same] + [p]
        return sorted(pairs, key=lambda q: -q["value"])[:KEEP_PAIRS]

    def _input_raw(self, c, box, frames):
        """((4, h, w) uint8: frames k-2, k, k+2 and the background, grey; valid mask (h, w))
        for camera c's box. Fixed cameras: the frames and the background as they are. (A moving
        rig overrides this.) The network input is built from it on the device (_to_input)."""
        x0, y0, x1, y1 = box
        grey = lambda f: f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return (np.stack([grey(f[c][y0:y1, x0:x1]) for f in (*frames, self.bg)]),
                self.mask[c][y0:y1, x0:x1])

    def _input(self, c, box, frames):
        """(network input (6, h, w) float32, valid mask) for camera c's box (as make_input)."""
        raw, mask = self._input_raw(c, box, frames)
        return make_input(*raw), mask

    def _player_frames(self, k, images):
        """The frames the player detector sees for frame k. (A subclass that searches grey
        frames keeps the colour ones for this.)"""
        return images

    def _begin(self, k, images, extra):
        """Before frame k is searched; False skips it. (A moving rig sets its cameras here.)"""
        return True

    def _end(self, k, images, extra, ball):
        """After frame k. (A moving rig keeps keyframes here.)"""

    def _filter(self, k, pairs):
        """Stereo pairs for the tracker. (A moving rig drops fixtures here.)"""
        return pairs

    def _vet(self, k, ball):
        """The tracker's ball, or None to show nothing. (A moving rig rejects fixtures here.)"""
        return ball

    @staticmethod
    def _unpaired(k, cands, s):
        """Leads: candidates at least LEAD_MIN strong that no stereo pair uses."""
        paired = {c: [p[c] for p in s["pairs"]] for c in CAMS}
        return [(k, c, u, v, sc) for c in CAMS for u, v, sc in cands[c] if sc >= LEAD_MIN
                and all(np.hypot(u - a, v - b) > 2 for a, b in paired[c])]

    # -- one frame ------------------------------------------------------------------------
    CTX = ("cams", "extras", "frames_now", "scene", "ball_gate")   # per-frame state (_ctx_save)

    def _ctx_save(self):
        return {a: getattr(self, a, None) for a in self.CTX}

    def _ctx_load(self, ctx):
        for a, v in ctx.items():
            setattr(self, a, v)

    def push(self, k, images, extra=None):
        """images: {cam: frame k}; extra: anything a subclass needs with it (a pose). Returns the
        ball for frame k - latency: "pending" until there is one. With batch > 1, frames are
        searched `batch` at a time (where to look predicted from the tracker as of the batch's
        start; one network call per crop side for all of them), then tracked one by one."""
        self.buf.append((k, images, extra))
        if len(self.buf) <= STEP:
            return "pending"
        j = len(self.buf) - 1 - STEP
        kj, cur, ecur = self.buf[j]
        _, prev, eprev = self.buf[j - STEP] if j >= STEP else self.buf[-1]   # mirrored at the start
        self.ready.append((kj, (prev, cur, images), (eprev, ecur, extra)))
        if len(self.ready) >= self.batch:
            self.outbox.extend(self._batch(self.ready))
            self.ready = []
        return self.outbox.popleft() if self.outbox else "pending"

    def _batch(self, frames):
        tm = self.timing
        items, keep = [], []
        # 1. Where to look, per frame (the tracker as of the batch's start, predicted ahead: so
        # a track's age, for its windows, counts from the batch's start).
        for self.ahead, (kj, fr, ex) in enumerate(frames):
            self.extras, self.frames_now = ex, fr
            tm["frames"] += 1
            if not self._begin(kj, fr[1], ex[1]):
                keep.append(False)
                items.append((self._ctx_save(), fr, []))
                continue
            keep.append(True)
            if self.player_job is not None and self.player_job.done():
                self.scene, self.player_job = self.player_job.result(), None
            if self.players is not None and self.since_players >= PLAYERS_EVERY and self.player_job is None:
                src, cams = self._player_frames(kj, fr[1]), dict(self.cams)
                if self.pool is not None:
                    self.player_job = self.pool.submit(self._scene, src, cams)
                else:
                    self.scene = self._scene(src, cams)
                self.since_players = 0
            self.since_players += 1
            self.history *= HISTORY_DECAY
            t = next((t for t in self.tracker.tracks if t.id == self.tracker.out_id and kj - t.k <= MAX_AGE + self.ahead), None)
            self.ball_gate = None if t is None else (t.predict(kj), t.gate(kj))
            items.append((self._ctx_save(), fr, self._boxes(kj)))
        self.ahead = 0
        # 2. The network, once for the batch.
        t0 = time.perf_counter()
        net = self._network(items)
        tm["net"] += time.perf_counter() - t0
        # 3. Pairs per frame; partners of leads (a strong peak in one camera only) in one more call.
        t0 = time.perf_counter()
        found, extra = [None] * len(frames), []
        for i, ((kj, _, _), ok) in enumerate(zip(frames, keep)):
            if not ok:
                continue
            self._ctx_load(items[i][0])
            cands = self._decode(net, i)
            s = self._suggest(cands)
            new = self._unpaired(kj, cands, s)
            found[i] = (cands, s, new)
            boxes = []
            for _, c, u, v, _ in new:
                other = CAMS[1 - CAMS.index(c)]
                own = _clamp(round(u) - SIDES[0] // 2, round(v) - SIDES[0] // 2, SIDES[0], SIDES[0], self.W, self.H)
                boxes.append((other, epipolar_box(self.cams[c], self.cams[other], own, self.W, self.H)))
            extra.append((items[i][0], items[i][1], boxes))
        tm["pair"] += time.perf_counter() - t0
        more = None
        if any(b for _, _, b in extra):
            t1 = time.perf_counter()
            more = self._network(extra)
            tm["net"] += time.perf_counter() - t1
        # 4. Track, frame by frame.
        outs, e = [], 0
        for i, ((kj, fr, ex), ok) in enumerate(zip(frames, keep)):
            self._ctx_load(items[i][0])
            if not ok:
                self.tracker.step(kj, [])
                self.cands_by_k[kj] = None
                outs.append(None)
                continue
            t0 = time.perf_counter()
            cands, s, new = found[i]
            if extra[e][2]:
                m = self._decode(more, e)
                for c in CAMS:
                    cands[c] = sorted(cands[c] + [x for x in m[c] if all(np.hypot(x[0] - a, x[1] - b) > 2
                                                                         for a, b, _ in cands[c])],
                                      key=lambda x: -x[2])[:KEEP_PAIRS]
                s = self._suggest(cands)
                new = self._unpaired(kj, cands, s)
            e += 1
            self.last_cands = self.cands_by_k[kj] = cands       # this frame's peaks per camera
            self.leads = sorted(new + [l for l in self.leads if kj - l[0] < LEAD_AGE],
                                key=lambda l: (-l[0], -l[4]))[:MAX_LEADS]
            t = next((t for t in self.tracker.tracks if t.id == self.tracker.out_id and kj - t.k <= MAX_AGE), None)
            self.ball_gate = None if t is None else (t.predict(kj), t.gate(kj))   # (the tracker as of now)
            tm["pair"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            out = self._vet(kj, self.tracker.step(kj, self._filter(kj, self._gated_pairs(cands, s))))
            if out is not None:
                u, v = out["cam0"]
                self.history += [x0 + EDGE <= u < x1 - EDGE and y0 + EDGE <= v < y1 - EDGE
                                 for x0, y0, x1, y1 in self.tiles]
            tm["track"] += time.perf_counter() - t0
            self._end(kj, fr[1], ex[1], out)
            outs.append(out)
        while len(self.cands_by_k) > 4 * self.batch + 8:
            self.cands_by_k.pop(next(iter(self.cands_by_k)))
        return outs

    def _scene(self, src, cams):
        t0 = time.perf_counter()
        shared = str(getattr(self.players, "device", self.dev.type)) == self.dev.type
        with self.gpu if shared else _nolock():       # (on another device it needn't wait for the ball)
            fp = {c: self.players.detect(src[c]) for c in CAMS}
        scene = build_scene(fp["cam0"], fp["cam1"], cams["cam0"], cams["cam1"])
        self.timing["players"] += time.perf_counter() - t0
        return scene

    def _suggest(self, cands):
        probs = {c: np.array([x[2] for x in cands[c]], np.float32) for c in CAMS}
        adjust = None
        if self.scene is not None:
            scene = self.scene
            adjust = lambda X, uv: ball_factor(scene, X, uv)
        return pick_suggestion(cands, probs, self.cams, adjust=adjust, min_pair=NET_MIN_PAIR, max_err=self.stereo_err)

    def report(self):
        tm, n = self.timing, max(self.timing["frames"], 1)
        ms = {s: round(1000 * tm[s] / n, 2) for s in ("net", "players", "pair", "track")}
        return {"frames": tm["frames"], "ms_per_frame": ms, "ms_per_frame_total": round(sum(ms.values()), 2),
                "network_calls_per_frame": round(tm["calls"] / n, 2),
                "network_inputs_per_frame": round(tm["inputs"] / n, 2),
                "pixels_vs_whole_frames": round(tm["pixels"] / n / (2 * self.W * self.H), 3)}


def run_take(take, first=None, players=True, half=None, progress=print, detector=None):
    """LiveBall over a take's frames in order (reading frames from disk isn't timed).
    detector: a detector.pt (default: the take's models/detector.pt).
    Returns ({pair: ball or None}, timing report)."""
    from pathlib import Path
    from .net.infer import NetDetector
    from .players import UltralyticsPlayers
    path = Path(detector) if detector else take.out_dir / "models" / "detector.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    bgs = {}
    for c in CAMS:
        bgs[c] = cv2.imread(str(take.median_path(c)))
        if bgs[c] is None:
            raise FileNotFoundError(f"missing {take.median_path(c)}: run calib-frames first")
    live = LiveBall(take.cameras(), bgs, NetDetector(path), UltralyticsPlayers() if players else None, half)
    k0, k1 = take.pair_range()
    if first:
        k1 = min(k1, k0 + first)
    stores = {c: take.frames(c) for c in CAMS}
    res, t_wall = {}, time.perf_counter()
    for k in range(k0, k1):
        b = live.push(k, {c: stores[c].frame(k) for c in CAMS})
        if b != "pending":
            res[k - live.latency] = b
        if (k - k0 + 1) % 500 == 0:
            r = live.report()
            progress(f"{k - k0 + 1}/{k1 - k0} pairs, {r['ms_per_frame_total']} ms/frame, "
                     f"{r['pixels_vs_whole_frames']:.0%} of the whole frames' pixels")
    rep = live.report()            # (a stream has no end: the last STEP frames get no answer)
    rep["wall_s"] = round(time.perf_counter() - t_wall, 1)
    return res, rep

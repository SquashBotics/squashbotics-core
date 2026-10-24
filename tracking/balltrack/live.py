"""Live ball tracking: the same detector, stereo pairing, player check and causal tracker as
`detect` + `track`, rearranged to keep up with the cameras (~114 fps, ~8.7 ms per frame pair).

Offline, the network sees every whole frame of both cameras and YOLO runs on every frame. Live,
every frame gets a small, bounded amount of network work instead:

* Windows where the ball is. The network only sees a window around where a track is predicted
  to be (a couple of the tracker's own gates wide): the shown ball's track, or while there is
  none, the newest tracks still being confirmed. The network is fully convolutional, so inside
  a window, away from its edge, the heatmap is the whole frame's; peaks within EDGE px of a cut
  edge are dropped.
* A scan for everything else. The frame is covered by overlapping tiles and a few are searched
  per frame: SCAN_LOST per frame while there is no ball, one every SCAN_EVERY frames while there
  is (to notice a ball the windows missed). Tiles where balls were found lately go first, and a
  tile's turn grows with the time since it was searched, so all get searched. A whole frame is never
  searched at once, so no frame stalls the stream. Camera 1 searches, with each tile, the box
  where anything in that tile can appear in camera 1 (rays from DEPTHS[0] to DEPTHS[-1] m,
  projected with the calibration), so a ball found in the tile always gets its stereo partner.
* Leads: a strong peak in one camera that found no partner in the other (its partner fell
  outside the search) gets, for the next LEAD_AGE frames, a window there and a box along its
  epipolar band in the other camera, so a half-seen ball is paired a frame later.
* Same-sized inputs share one network call, in half precision on a GPU.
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
from .net.infer import peaks
from .take import CAMS
from .track.online import NET, OnlineTracker

STEP = 2
EDGE = 24                 # px: peaks this close to a cut edge are dropped
WINDOW_MIN = 128          # px: smallest window side (sides are multiples of 64)
WINDOW_GATES = 2.0        # window half-side >= this many tracker gates + EDGE
MAX_AGE = 2               # frames since a track was seen for its window to be trusted
MAX_FOLLOW = 3            # tracks followed with windows while there is no ball
TILE = 256                # px: scan tile side in camera 0
DEPTHS = np.geomspace(1.5, 14.0, 8)   # m: depths a ball can be at, for camera 1's partner boxes
SCAN_LOST = 2             # tiles per frame while there is no ball
SCAN_EVERY = 4            # one tile every this many frames while there is
HISTORY_WEIGHT = 4.0      # scan order: the share of recent balls in a tile x this, plus its age in sweeps
HISTORY_DECAY = 0.999     # per frame (half-life ~6 s)
LEAD_MIN = 0.3            # a peak this strong in one camera with no partner in the other is a lead:
LEAD_AGE = 2              # ...for this many frames, look there (and along its epipolar band)
MAX_LEADS = 2
LEAD_SIDE = 128
PLAYERS_EVERY = 12        # YOLO every this many frames (~10 Hz)


def _clamp(x0, y0, w, h, W, H):
    """(x0, y0, x1, y1) of a w x h box moved (not shrunk) to lie inside the W x H image."""
    w, h = min(w, W - W % 8), min(h, H - H % 8)
    x0 = int(np.clip(x0, 0, W - w))
    y0 = int(np.clip(y0, 0, H - h))
    return x0, y0, x0 + w, y0 + h


def partner_box(cam0, cam1, box, W, H, edge=EDGE, round_to=8):
    """Box in camera `cam1` that holds everything `cam0` sees in `box`'s trusted interior at any
    depth in DEPTHS, with an edge margin of its own; sides multiples of round_to."""
    x0, y0, x1, y1 = box
    g = np.linspace(0, 1, 5)
    uv = np.array([(x0 + edge + a * (x1 - x0 - 2 * edge), y0 + edge + b * (y1 - y0 - 2 * edge))
                   for a in g for b in g if a in (0, 1) or b in (0, 1)], np.float64)
    n = cv2.undistortPoints(uv.reshape(-1, 1, 2), cam0.K, cam0.dist).reshape(-1, 2)
    rays = np.c_[n, np.ones(len(n))] @ cam0.R          # world directions (unit z in camera 0)
    pts = cam0.center() + (rays[:, None, :] * DEPTHS[None, :, None]).reshape(-1, 3)
    q = cam1.project(pts)
    lo = np.floor(q.min(0)) - edge
    hi = np.ceil(q.max(0)) + edge
    w, h = (np.ceil((hi - lo) / round_to) * round_to).astype(int)
    return _clamp(int(lo[0]), int(lo[1]), int(w), int(h), W, H)


def tiles(W, H, tile=TILE, edge=EDGE):
    """Top-left corners of tiles covering a W x H image, overlapping by 2 * edge so every
    pixel is at least edge from a cut edge in some tile."""
    def starts(n):
        step = tile - 2 * edge
        s = list(range(0, max(n - tile, 0) + 1, step))
        if s[-1] + tile < n:
            s.append(n - tile)
        return s
    return [(x, y) for y in starts(H) for x in starts(W)]


class LiveBall:
    """Feed frame pairs in order with push(); each call returns the ball for the frame STEP
    pairs earlier ({cam0, cam1, X, p, value, track}, None, or "pending" for the first STEP)."""

    def __init__(self, cams, backgrounds, net, players=None, half=None):
        """cams: {cam: Camera}; backgrounds: {cam: BGR median image}; net: NetDetector;
        players: an UltralyticsPlayers-like detector (or None: no player check)."""
        self.cams, self.net, self.players = cams, net, players
        self.bg = backgrounds
        self.mask = {c: valid_mask(backgrounds[c]).astype(np.float32) for c in CAMS}
        self.H, self.W = backgrounds["cam0"].shape[:2]
        self.tiles = tiles(self.W, self.H)
        boxes = [partner_box(cams["cam0"], cams["cam1"], _clamp(x, y, TILE, TILE, self.W, self.H),
                             self.W, self.H) for x, y in self.tiles]
        w, h = (max(b[i + 2] - b[i] for b in boxes) for i in (0, 1))   # one size: one network call
        self.partner = [_clamp((b[0] + b[2] - w) // 2, (b[1] + b[3] - h) // 2, w, h, self.W, self.H)
                        for b in boxes]
        self.tile_age, self.since_scan = np.zeros(len(self.tiles)), SCAN_EVERY
        self.history = np.zeros(len(self.tiles))      # recent balls per tile (camera 0, decaying)
        self.dev = torch.device(net.device)
        self.half = (self.dev.type in ("cuda", "mps")) if half is None else half
        self.model = net.model.half() if self.half else net.model
        self.tracker = OnlineTracker(NET)
        self.buf = deque(maxlen=2 * STEP + 1)       # (k, {cam: BGR}) for k-2STEP .. k
        self.scene, self.since_players, self.leads = None, PLAYERS_EVERY, []
        self.timing = {"net": 0.0, "players": 0.0, "pair": 0.0, "track": 0.0, "frames": 0,
                       "inputs": 0, "pixels": 0}

    # -- where to look --------------------------------------------------------------------
    def _followed(self, k):
        """Tracks worth a window this frame: the shown ball's while it's fresh; with no ball,
        the newest tracks still being confirmed (a scan tile just spawned them), so a ball
        found again is confirmed at the camera's rate."""
        fresh = [t for t in self.tracker.tracks if k - t.k <= MAX_AGE]
        out = next((t for t in fresh if t.id == self.tracker.out_id), None)
        if out is not None:
            return [out], True
        return sorted(fresh, key=lambda t: -t.values[-1])[:MAX_FOLLOW], False

    def _boxes(self, k):
        """[(cam, (x0, y0, x1, y1))] to run the network on for frame k."""
        follow, has_ball = self._followed(k)
        boxes = []
        for t in follow:
            pred, gate = t.predict(k), t.gate(k)
            half = max(WINDOW_MIN / 2, max(WINDOW_GATES * gate[c] for c in CAMS) + EDGE)
            side = int(np.ceil(2 * half / 64) * 64)
            for c in CAMS:
                boxes.append((c, _clamp(round(pred[c][0]) - side // 2, round(pred[c][1]) - side // 2,
                                        side, side, self.W, self.H)))
        if not has_ball:
            for lk, c, u, v, _ in self.leads:
                if k - lk <= LEAD_AGE:
                    other = CAMS[1 - CAMS.index(c)]
                    own = _clamp(round(u) - LEAD_SIDE // 2, round(v) - LEAD_SIDE // 2, LEAD_SIDE, LEAD_SIDE,
                                 self.W, self.H)
                    boxes += [(c, own), (other, partner_box(self.cams[c], self.cams[other], own, self.W,
                                                            self.H, round_to=64))]
        n = SCAN_LOST if not has_ball else int(self.since_scan >= SCAN_EVERY)
        self.since_scan = 0 if n else self.since_scan + 1
        self.tile_age += 1
        if n:
            # Where balls have been lately first; a tile's age grows its turn, so all get searched.
            share = self.history / max(self.history.sum(), 1e-9)
            score = HISTORY_WEIGHT * share + self.tile_age / len(self.tiles)
            pick = np.argsort(-score)[:n]
            self.tile_age[pick] = 0
        for i in (pick if n else []):
            x, y = self.tiles[i]
            boxes.append(("cam0", _clamp(x, y, TILE, TILE, self.W, self.H)))
            boxes.append(("cam1", self.partner[i]))
        return boxes

    # -- the network ----------------------------------------------------------------------
    def _heat(self, stacks):
        x = torch.from_numpy(np.stack(stacks)).to(self.dev)
        x = x.half() if self.half else x
        with torch.no_grad():
            return torch.sigmoid(self.model(x))[:, 0].float().cpu().numpy()

    def _candidates(self, frames, boxes):
        """{cam: [(u, v, score), ...]} in full-image pixels, best first."""
        prev, cur, nxt = frames
        heats = [None] * len(boxes)
        for shape in sorted({(b[2] - b[0], b[3] - b[1]) for _, b in boxes}):
            idx = [i for i, (_, b) in enumerate(boxes) if (b[2] - b[0], b[3] - b[1]) == shape]
            stacks = []
            for i in idx:
                c, (x0, y0, x1, y1) = boxes[i]
                stacks.append(make_input(*(f[c][y0:y1, x0:x1] for f in (prev, cur, nxt, self.bg))))
            for i, h in zip(idx, self._heat(stacks)):
                heats[i] = h
            self.timing["inputs"] += len(idx)
            self.timing["pixels"] += len(idx) * shape[0] * shape[1]
        out = {c: [] for c in CAMS}
        for (c, (x0, y0, x1, y1)), heat in zip(boxes, heats):
            ok = lambda u, v: ((x0 == 0 or u >= EDGE) and (x1 == self.W or u < x1 - x0 - EDGE) and
                               (y0 == 0 or v >= EDGE) and (y1 == self.H or v < y1 - y0 - EDGE))
            for u, v, s in peaks(heat * self.mask[c][y0:y1, x0:x1], KEEP_PAIRS, self.net.thr):
                if ok(u, v) and all(np.hypot(u + x0 - a, v + y0 - b) > 2 for a, b, _ in out[c]):
                    out[c].append((u + x0, v + y0, s))    # (overlapping boxes: each peak once)
        return {c: sorted(out[c], key=lambda x: -x[2])[:KEEP_PAIRS] for c in CAMS}

    # -- one frame ------------------------------------------------------------------------
    def push(self, k, images):
        """images: {cam: BGR frame k}. Processes frame k-STEP."""
        self.buf.append((k, images))
        if len(self.buf) <= STEP:
            return "pending"
        j = len(self.buf) - 1 - STEP
        kj, cur = self.buf[j]
        prev = self.buf[j - STEP][1] if j >= STEP else images            # mirrored at the start
        tm = self.timing
        if self.players is not None and self.since_players >= PLAYERS_EVERY:
            t0 = time.perf_counter()
            fp = {c: self.players.detect(cur[c]) for c in CAMS}
            self.scene = build_scene(fp["cam0"], fp["cam1"], self.cams["cam0"], self.cams["cam1"])
            self.since_players = 0
            tm["players"] += time.perf_counter() - t0
        self.since_players += 1
        t0 = time.perf_counter()
        frames = (prev, cur, images)
        cands = self._candidates(frames, self._boxes(kj))
        tm["net"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        probs = {c: np.array([x[2] for x in cands[c]], np.float32) for c in CAMS}
        adjust = None
        if self.scene is not None:
            scene = self.scene
            adjust = lambda X, uv: ball_factor(scene, X, uv)
        s = pick_suggestion(cands, probs, self.cams, adjust=adjust, min_pair=NET_MIN_PAIR)
        paired = {c: [p[c] for p in s["pairs"]] for c in CAMS}
        new = [(kj, c, u, v, sc) for c in CAMS for u, v, sc in cands[c] if sc >= LEAD_MIN
               and all(np.hypot(u - a, v - b) > 2 for a, b in paired[c])]
        self.leads = sorted(new + [l for l in self.leads if kj - l[0] < LEAD_AGE], key=lambda l: (-l[0], -l[4]))[:MAX_LEADS]
        tm["pair"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        out = self.tracker.step(kj, s["pairs"])
        self.history *= HISTORY_DECAY
        if out is not None:
            u, v = out["cam0"]
            self.history += [x + EDGE <= u < x + TILE - EDGE and y + EDGE <= v < y + TILE - EDGE
                             for x, y in self.tiles]
        tm["track"] += time.perf_counter() - t0
        tm["frames"] += 1
        return out

    def report(self):
        tm, n = self.timing, max(self.timing["frames"], 1)
        ms = {s: round(1000 * tm[s] / n, 2) for s in ("net", "players", "pair", "track")}
        return {"frames": tm["frames"], "ms_per_frame": ms, "ms_per_frame_total": round(sum(ms.values()), 2),
                "network_inputs_per_frame": round(tm["inputs"] / n, 2),
                "pixels_vs_whole_frames": round(tm["pixels"] / n / (2 * self.W * self.H), 3)}


def run_take(take, first=None, players=True, half=None, progress=print):
    """LiveBall over a take's frames in order (reading frames from disk isn't timed).
    Returns ({pair: ball or None}, timing report)."""
    from .net.infer import NetDetector
    from .players import UltralyticsPlayers
    path = take.out_dir / "models" / "detector.pt"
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
            res[k - STEP] = b
        if (k - k0 + 1) % 500 == 0:
            r = live.report()
            progress(f"{k - k0 + 1}/{k1 - k0} pairs, {r['ms_per_frame_total']} ms/frame, "
                     f"{r['pixels_vs_whole_frames']:.0%} of the whole frames' pixels")
    rep = live.report()            # (a stream has no end: the last STEP frames get no answer)
    rep["wall_s"] = round(time.perf_counter() - t_wall, 1)
    return res, rep

"""Find a dark, round squash ball in a camera frame, and keep following it.

Brightness is the brightest colour channel (HSV value), so coloured markings such as a red court
line aren't "dark" the way a black ball is.

1. Where to look: regions much darker (DARKER_BY) than their neighbourhood (adaptive threshold, so
   lighting matters less), cleaned at several sizes (OPEN_PX) so thin dark things touching the
   ball (a cable, a court line) are cut off. Each dark blob is a place to look.
2. Is it a ball, and exactly where and how big: OpenCV's circle finder (HoughCircles, "ALT"
   mode) on the blob's brightness edges, requiring a near-perfect circle (PERFECTNESS). The ball's
   outline gives a clean arc even where a contact shadow blurs its bottom, while a square or an
   elongated blob doesn't pass. Balls under HOUGH_MIN_D px are too small for it: they are judged
   on the blob instead (round and filling its enclosing circle; a square fills 64%, a ball ~88%),
   with ~1 px taken off the size for the blur halo.
3. Every ball must be darker than the ring around it by MIN_CONTRAST; the score is that contrast.

Tracker: acquire over the whole frame (the best candidate seen on 2 consecutive frames at the
same place), then follow inside a window around the last position, taking the candidate nearest
it whose size is within SIZE_TOL of the current size; MAX_MISSES frames without one -> acquire
again. Size is smoothed as the median of the last SMOOTH_D detections (fingers over the ball make
single-frame glitches), the centre as the mean of the last SMOOTH_C.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

MIN_D = 6
MAX_D_FRAC = 1 / 3            # of the frame height
MIN_CIRCULARITY = 0.7         # small balls (blob test): 4 pi area / perimeter^2 ...
MIN_FILL = 0.75               # ... and area / enclosing circle area
HOUGH_MIN_D = 16              # px: from this size the circle finder judges and measures the ball
PERFECTNESS = 0.9             # HoughCircles ALT param2: how perfect a circle must be (0..1)
BLUR_PX = 1.0                 # the blur halo makes small blobs look ~1 px wider
MAX_CHECK = 12                # blobs given the full check per search, most promising first (a
                              # cluttered room gave ~180 blobs and 200 ms frames without a limit)
MIN_CONTRAST = 20             # grey levels darker than the surrounding ring
DARKER_BY = 40                # a pixel must be this much darker than its neighbourhood mean
OPEN_PX = (5, 9, 15, 25)      # clean-ups at several sizes: a ball survives any smaller than itself,
                              # while thin dark lines touching it (cables, edges) are cut off
SIZE_TOL = 0.35
WINDOW_K, WINDOW_MIN = 3.0, 80
MAX_MISSES = 10
SMOOTH_D, SMOOTH_C = 5, 3
ACQUIRE_PX = 30


@dataclass
class Candidate:
    cx: float
    cy: float
    d: float
    score: float


@dataclass
class Detection:
    cx: float                 # smoothed centre, px
    cy: float
    d: float                  # smoothed diameter, px
    raw: Candidate


def _gray(frame):
    """Brightness as the BRIGHTEST colour channel (HSV value), not grey: a black ball is dark in
    every channel, while a red court line (or skin, or a coloured object) is bright in one."""
    return frame.max(axis=2) if frame.ndim == 3 else frame


def _blobs(dark, H):
    """Dark blobs from the mask cleaned at several sizes: (contour, centre, enclosing radius)."""
    out = []
    for k in OPEN_PX:
        mask = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if MIN_D <= 2 * r and 2 * np.sqrt(max(cv2.contourArea(c), 0) / np.pi) <= MAX_D_FRAC * H:
                out.append((c, cx, cy, r))
    return out


def _circles(blur, cx, cy, r):
    """Near-perfect circles around a blob, from its brightness edges: [(x, y, diameter)]."""
    m = int(r * 0.6) + 6
    x0, y0 = max(0, int(cx - r - m)), max(0, int(cy - r - m))
    x1, y1 = min(blur.shape[1], int(cx + r + m)), min(blur.shape[0], int(cy + r + m))
    roi = blur[y0:y1, x0:x1]
    if roi.shape[0] < 8 or roi.shape[1] < 8:
        return []
    cs = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(4, r), param1=60,
                          param2=PERFECTNESS, minRadius=max(3, int(r * 0.35)), maxRadius=int(r * 1.15) + 2)
    return [] if cs is None else [(float(x) + x0, float(y) + y0, 2 * float(q)) for x, y, q in cs[0]]


def _contrast(blur, cx, cy, d):
    """How much darker the disc is than the ring just outside it (0 if unmeasurable). Works on a
    small patch around the circle: full-frame masks per blob were the main cost."""
    rr = d / 2
    R = int(rr * 1.6) + 4
    x0, y0 = max(0, int(cx) - R), max(0, int(cy) - R)
    patch = blur[y0:min(blur.shape[0], int(cy) + R + 1), x0:min(blur.shape[1], int(cx) + R + 1)]
    if patch.size == 0:
        return 0.0
    c = (int(round(cx)) - x0, int(round(cy)) - y0)
    inside, ring = np.zeros(patch.shape, np.uint8), np.zeros(patch.shape, np.uint8)
    cv2.circle(inside, c, max(1, int(rr * 0.8)), 255, -1)
    cv2.circle(ring, c, int(rr * 1.6) + 3, 255, -1)
    cv2.circle(ring, c, int(rr) + 2, 0, -1)
    if not inside.any() or not ring.any():
        return 0.0
    return float(cv2.mean(patch, ring)[0] - cv2.mean(patch, inside)[0])


def _promising(blobs):
    """Each blob once (it shows up in several clean-up masks), the MAX_CHECK most ball-shaped:
    round and filling its enclosing circle (a ball ~0.9, a square 0.64, a 2:1 ellipse 0.5).
    Shape, not contrast: dark clutter next to the ball lowers the ball's contrast."""
    uniq = []
    for b in blobs:
        if all(np.hypot(b[1] - u[1], b[2] - u[2]) > 0.5 * max(b[3], u[3]) or abs(b[3] - u[3]) > 0.3 * max(b[3], u[3])
               for u in uniq):
            uniq.append(b)

    def cheap(b):
        c, cx, cy, r = b
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        roundness = min(1.0, 4 * np.pi * area / (per * per)) if per > 0 else 0.0
        return roundness * area / (np.pi * r * r)
    return sorted(uniq, key=cheap, reverse=True)[:MAX_CHECK]


def candidates(frame, roi=None):
    """Balls, best first. roi = (x0, y0, x1, y1) to search only there."""
    full = _gray(frame)
    H = full.shape[0]
    x0 = y0 = 0
    g = full
    if roi is not None:
        x0, y0, x1, y1 = (int(v) for v in roi)
        g = full[y0:y1, x0:x1]
    if g.size == 0:
        return []
    blur = cv2.GaussianBlur(g, (5, 5), 0)
    block = int(max(31, min(201, 2 * (MAX_D_FRAC * H) // 2 * 2 + 1)))
    dark = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, DARKER_BY)
    out = []
    for c, cx, cy, r in _promising(_blobs(dark, H)):
        if 2 * r >= HOUGH_MIN_D:
            found = [(x, y, d) for x, y, d in _circles(blur, cx, cy, r)
                     if 0 <= int(y) < dark.shape[0] and 0 <= int(x) < dark.shape[1] and dark[int(y), int(x)]
                     and np.hypot(x - cx, y - cy) <= r]
        else:
            area, per = cv2.contourArea(c), cv2.arcLength(c, True)
            round_ = per > 0 and 4 * np.pi * area / (per * per) >= MIN_CIRCULARITY and area / (np.pi * r * r) >= MIN_FILL
            found = [(cx, cy, max(MIN_D, 2 * np.sqrt(area / np.pi) - BLUR_PX))] if round_ else []
        for x, y, d in found:
            k = _contrast(blur, x, y, d)
            if k >= MIN_CONTRAST:
                out.append(Candidate(x + x0, y + y0, d, k))
    best = []                                  # the same ball found from several blobs: keep one
    for c in sorted(out, key=lambda c: -c.score):
        if all(np.hypot(c.cx - b.cx, c.cy - b.cy) > max(b.d, c.d) / 2 for b in best):
            best.append(c)
    return best


class Tracker:
    def __init__(self):
        self.mode = "acquire"
        self.window = None
        self._reset()

    def _reset(self):
        self.ds, self.cs, self.misses, self.pending = deque(maxlen=SMOOTH_D), deque(maxlen=SMOOTH_C), 0, None

    def _detection(self, c):
        self.ds.append(c.d)
        self.cs.append((c.cx, c.cy))
        cx, cy = np.mean(self.cs, axis=0)
        return Detection(float(cx), float(cy), float(np.median(self.ds)), c)

    def update(self, frame):
        H, W = frame.shape[:2]
        if self.mode == "follow":
            d = float(np.median(self.ds))
            px, py = self.cs[-1]
            half = max(WINDOW_MIN, WINDOW_K * d) / 2
            self.window = (max(0, px - half), max(0, py - half), min(W, px + half), min(H, py + half))
            ok = [c for c in candidates(frame, self.window) if abs(c.d - d) <= SIZE_TOL * d]
            if ok:
                self.misses = 0
                return self._detection(min(ok, key=lambda c: np.hypot(c.cx - px, c.cy - py)))
            self.misses += 1
            if self.misses >= MAX_MISSES:
                self.mode, self.window = "acquire", None
                self._reset()
            return None
        self.window = None
        cs = candidates(frame)
        if not cs:
            self.pending = None
            return None
        best = cs[0]
        if self.pending is not None and np.hypot(best.cx - self.pending.cx, best.cy - self.pending.cy) < ACQUIRE_PX:
            self.mode = "follow"
            self._detection(self.pending)
            return self._detection(best)
        self.pending = best
        return None

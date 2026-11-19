"""Overlay video: the fitted court lines over both cameras (green when the frame passed, red
with its flags when it didn't), and beside them a top-down court with the robot's estimate."""
from collections import deque

import cv2
import numpy as np

from . import court

def draw(img, lens, R, t, color, crt=None):
    P, _, _ = (crt or court.REGULATION).sample(0.02)
    uv, ok = lens.project_cam(P @ R.T + t)
    out = img.copy()
    for u in uv[ok].astype(int):
        cv2.circle(out, (int(u[0]), int(u[1])), 1, color, -1)
    return out


BALL = (0, 215, 255)               # BGR yellow-orange


PRED_PX = (255, 60, 230)           # BGR magenta, as CourtPanel3D.PRED


def frame(imgs, lenses, rig, rec, crt=None, panel=None, ball_px=None, pred_path=None):
    """One video frame: both camera views with the fitted lines, then `panel` (a CourtPanel
    image) if given. ball_px: per camera, the ball's recent pixel positions (oldest first; the
    last is this frame's, or None if the ball isn't seen now). pred_path: the predicted ball
    path from now on (court-frame points), drawn into both views."""
    color = (0, 220, 0) if rec.ok else (0, 0, 255)
    tiles = []
    for k, (img, lens) in enumerate(zip(imgs, lenses)):
        out = img
        if rec.R is not None:
            out = draw(img, lens, *rig.cam(k, rec.R, rec.t_vec), color, crt)
        if ball_px is not None:
            out = out.copy() if out is img else out
            trail = [p for p in ball_px[k] if p is not None]
            for a, b in zip(trail, trail[1:]):
                cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), BALL, 1, cv2.LINE_AA)
            if ball_px[k] and ball_px[k][-1] is not None:
                u, v = map(int, ball_px[k][-1])
                cv2.circle(out, (u, v), 9, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.circle(out, (u, v), 9, BALL, 2, cv2.LINE_AA)
        if pred_path is not None and len(pred_path) > 1 and rec.R is not None:
            out = out.copy() if out is img else out
            R, t = rig.cam(k, rec.R, rec.t_vec)
            uv, ok = lens.project_cam(np.asarray(pred_path, float) @ R.T + t)
            for i in range(len(uv) - 1):
                if ok[i] and ok[i + 1]:
                    cv2.line(out, tuple(map(int, uv[i])), tuple(map(int, uv[i + 1])), PRED_PX, 3, cv2.LINE_AA)
        tiles.append(out)
    out = np.hstack(tiles)
    txt = (f"pair {rec.pair}  t={rec.t:7.3f}s  {rec.mode}  rms={rec.rms_px:4.2f}px  "
           f"{rec.inliers}/{rec.samples} samples on a line")
    _text(out, txt, (10, 22), 0.6, (255, 255, 255))
    if rec.flags:
        _text(out, "FLAGGED: " + ", ".join(rec.flags), (10, 48), 0.6, (0, 0, 255))
    return out if panel is None else np.hstack([out, panel])


def _text(img, s, org, scale, color, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class CourtPanel:
    """Top-down court (front wall at the top) showing where the robot thinks it is: position,
    heading, the cameras' field of view, the last few seconds' trail, and the numbers.

    Call update() with every frame's record (so the trail is complete), image() when drawing.
    """
    W, H = 420, 600
    PPM = 44                       # pixels per metre
    TRAIL_S = 3.0
    BALL_TRAIL_S = 0.6
    HALF_FOV = 55.0                # degrees either side of the heading (both cameras together)

    def __init__(self):
        cw = court.WIDTH * self.PPM
        self.ox, self.oy = (self.W - cw) / 2, 34
        self.trail = deque()
        self.last_good = None
        self.ball_trail = deque()          # (t, x, y, z) of the ball, last BALL_TRAIL_S
        self.ball = None                   # this frame's ball (x, y, z) or None
        self.base = self._court()

    def px(self, x, z):
        return int(round(self.ox + x * self.PPM)), int(round(self.oy + z * self.PPM))

    def _court(self):
        img = np.full((self.H, self.W, 3), 32, np.uint8)
        cv2.rectangle(img, self.px(0, 0), self.px(court.WIDTH, court.LENGTH), (205, 222, 232), -1)
        for name, (a, b) in court.LINES.items():
            if a[1] == 0 and b[1] == 0:
                col = (50, 50, 190) if name.startswith("box") else (70, 70, 70)
                cv2.line(img, self.px(a[0], a[2]), self.px(b[0], b[2]), col, 2, cv2.LINE_AA)
        cv2.rectangle(img, self.px(0, 0), self.px(court.WIDTH, court.LENGTH), (90, 90, 90), 2)
        cv2.line(img, self.px(0, 0), self.px(court.WIDTH, 0), (40, 40, 40), 5)
        # Metre ticks: X along the bottom edge, Z down the left edge.
        for m in range(0, 7):
            x, y = self.px(m, court.LENGTH)
            cv2.line(img, (x, y), (x, y + 5), (200, 200, 200), 1)
            cv2.putText(img, str(m), (x - 4, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (200, 200, 200), 1, cv2.LINE_AA)
        for m in range(0, 10):
            x, y = self.px(0, m)
            cv2.line(img, (x - 5, y), (x, y), (200, 200, 200), 1)
            cv2.putText(img, str(m), (x - 16, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (200, 200, 200), 1, cv2.LINE_AA)
        _text(img, "FRONT WALL", (self.W // 2 - 52, 24), 0.5, (230, 230, 230))
        # Axis hint: origin is the front-left floor corner.
        o = self.px(0, 0)
        cv2.arrowedLine(img, (o[0] + 6, o[1] + 8), (o[0] + 40, o[1] + 8), (230, 230, 230), 1,
                        cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(img, (o[0] + 6, o[1] + 8), (o[0] + 6, o[1] + 42), (230, 230, 230), 1,
                        cv2.LINE_AA, tipLength=0.25)
        _text(img, "X", (o[0] + 43, o[1] + 13), 0.4, (40, 40, 40))
        _text(img, "Z", (o[0] + 2, o[1] + 56), 0.4, (40, 40, 40))
        return img

    def update(self, rec):
        if rec.ok:
            self.trail.append((rec.t, rec.xyz[0], rec.xyz[2]))
            self.last_good = rec
        while self.trail and rec.t - self.trail[0][0] > self.TRAIL_S:
            self.trail.popleft()

    def update_ball(self, t, X):
        """This frame's ball in the world frame (x, y up, z), or None if not seen."""
        self.ball = None if X is None else tuple(X)
        if X is not None:
            self.ball_trail.append((t, *X))
        while self.ball_trail and t - self.ball_trail[0][0] > self.BALL_TRAIL_S:
            self.ball_trail.popleft()

    def _ball(self, img):
        """Ball trail and ball, coloured by height (yellow low, red high), with a drop line to
        its spot on the floor when it's in the air."""
        col = lambda y: (0, int(np.clip(215 - 60 * y, 40, 215)), 255)
        pts = list(self.ball_trail)
        for a, b in zip(pts, pts[1:]):
            if b[0] - a[0] < 0.05:                       # don't join across a gap
                cv2.line(img, self.px(a[1], a[3]), self.px(b[1], b[3]), col(b[2]), 2, cv2.LINE_AA)
        if self.ball is not None:
            x, y, z = self.ball
            c = self.px(x, z)
            r = int(4 + 2.5 * np.clip(y, 0, 4))          # higher -> bigger
            cv2.circle(img, c, r, col(y), -1, cv2.LINE_AA)
            cv2.circle(img, c, r, (20, 20, 20), 1, cv2.LINE_AA)

    def image(self, rec):
        img = self.base.copy()
        pts = list(self.trail)
        for i in range(1, len(pts)):
            f = i / len(pts)                      # older -> fainter
            col = tuple(int(c * f + 205 * (1 - f)) for c in (40, 160, 40))
            cv2.line(img, self.px(*pts[i - 1][1:]), self.px(*pts[i][1:]), col, 2, cv2.LINE_AA)
        self._ball(img)
        if rec.ok:
            self._robot(img, rec, (30, 190, 30), fill=True)
        else:
            if self.last_good is not None:
                self._robot(img, self.last_good, (150, 150, 150), fill=True)
            if np.isfinite(rec.xyz[0]):
                self._robot(img, rec, (40, 40, 230), fill=False)
        self._readout(img, rec)
        return img

    def _robot(self, img, rec, col, fill):
        x, z, yaw = rec.xyz[0], rec.xyz[2], np.radians(rec.yaw)
        c = self.px(x, z)
        if fill:
            # Field of view: a light wedge 1.5 m long.
            wedge = [c] + [self.px(x + 1.5 * np.sin(yaw + a), z - 1.5 * np.cos(yaw + a))
                           for a in np.radians(np.linspace(-self.HALF_FOV, self.HALF_FOV, 12))]
            over = img.copy()
            cv2.fillPoly(over, [np.array(wedge, np.int32)], col)
            cv2.addWeighted(over, 0.18, img, 0.82, 0, dst=img)
        tip = self.px(x + 0.55 * np.sin(yaw), z - 0.55 * np.cos(yaw))
        cv2.arrowedLine(img, c, tip, col, 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(img, c, 7, col, -1 if fill else 2, cv2.LINE_AA)
        cv2.circle(img, c, 7, (20, 20, 20), 1, cv2.LINE_AA)

    def _readout(self, img, rec):
        y0 = int(self.oy + court.LENGTH * self.PPM) + 40
        if rec.ok:
            x, y, z = rec.xyz
            _text(img, f"X {x:5.2f} m   Z {z:5.2f} m", (14, y0), 0.75, (255, 255, 255), 2)
            _text(img, f"heading {rec.yaw:+6.1f} deg   height {y:4.2f} m", (14, y0 + 28),
                  0.52, (225, 225, 225))
            s = 100 * max(rec.sigma[0], rec.sigma[2])
            _text(img, f"OK   +-{s:.1f} cm   t={rec.t:6.2f}s", (14, y0 + 52), 0.52,
                  (60, 220, 60))
        else:
            g = self.last_good
            if g is not None:
                _text(img, f"last good X {g.xyz[0]:5.2f}  Z {g.xyz[2]:5.2f}", (14, y0), 0.6,
                      (180, 180, 180), 1)
                _text(img, f"{rec.t - g.t:4.1f} s ago", (14, y0 + 26), 0.52, (180, 180, 180))
            reason = ", ".join(rec.flags[:2])
            _text(img, f"LOST / FLAGGED: {reason}", (14, y0 + 52), 0.5, (70, 70, 240))
        if self.ball is not None:
            x, y, z = self.ball
            _text(img, f"ball X {x:4.2f}  Z {z:4.2f}  height {y:4.2f} m", (14, y0 + 76), 0.52,
                  BALL)
        elif self.ball_trail:
            _text(img, "ball: not seen", (14, y0 + 76), 0.52, (150, 150, 150))


def trajectory(recs, path, ppm=70, every=60):
    """Top-down picture of a tracked take: the court's floor (front wall at the top), the rig's
    path (green: passed; orange: flagged but pose kept; red: hard failure), a heading tick every
    `every` passed frames, and underneath a timeline strip of passed / flagged frames."""
    pad = 30
    w, h = int(court.WIDTH * ppm) + 2 * pad, int(court.LENGTH * ppm) + 2 * pad
    strip = 40
    img = np.full((h + strip + pad, w, 3), 245, np.uint8)
    to_px = lambda x, z: (int(pad + x * ppm), int(pad + z * ppm))
    cv2.rectangle(img, to_px(0, 0), to_px(court.WIDTH, court.LENGTH), (60, 60, 60), 2)
    for name, (a, b) in court.LINES.items():
        if a[1] == 0 and b[1] == 0:
            cv2.line(img, to_px(a[0], a[2]), to_px(b[0], b[2]), (60, 60, 200) if "box" in name
                     else (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "front wall", (pad + 4, pad - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (60, 60, 60), 1, cv2.LINE_AA)
    from .track import HARD
    n_ok = 0
    for r in recs:
        if not np.isfinite(r.xyz[0]):
            continue
        hard = any(f in HARD for f in r.flags)
        col = (40, 170, 40) if r.ok else ((40, 40, 220) if hard else (30, 150, 240))
        p = to_px(r.xyz[0], r.xyz[2])
        cv2.circle(img, p, 1 if r.ok else 2, col, -1, cv2.LINE_AA)
        if r.ok:
            n_ok += 1
            if n_ok % every == 0:
                yaw = np.radians(r.yaw)
                q = to_px(r.xyz[0] + 0.3 * np.sin(yaw), r.xyz[2] - 0.3 * np.cos(yaw))
                cv2.arrowedLine(img, p, q, (120, 80, 20), 1, cv2.LINE_AA, tipLength=0.3)
    if recs:
        y0 = h + 4
        n = len(recs)
        for i, r in enumerate(recs):
            x = pad + int(i / n * (w - 2 * pad))
            col = (40, 170, 40) if r.ok else (40, 40, 220)
            cv2.line(img, (x, y0), (x, y0 + strip - 12), col, 1)
        t0, t1 = recs[0].t, recs[-1].t
        cv2.putText(img, f"{t0:.1f}s", (pad, y0 + strip + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(img, f"{t1:.1f}s", (w - pad - 40, y0 + strip + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


class CourtPanel3D(CourtPanel):
    """The same panel in 3D: the court seen from behind and above the back wall (front wall at
    the far end), so the ball is drawn where it really is, height included: the ball with its
    shadow on the floor and a line down to it, its recent path in 3D (coloured by height, as on
    the top-down panel), and the robot on the floor with its heading. Same size and readout."""
    EYE = np.array([court.WIDTH / 2 + 0.5, 6.0, court.LENGTH + 6.5])     # (x, height, z) m
    LOOK = np.array([court.WIDTH / 2, 0.9, court.LENGTH * 0.40])
    F = 455.0                                                            # px focal length
    VIEW_H = 470                                                         # px: the 3D view's height

    def __init__(self):
        fwd = self.LOOK - self.EYE
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        self.Rv = np.stack([right, -up, fwd])          # world -> view (x right, y down, z ahead)
        super().__init__()

    def p3(self, x, y, z):
        """World (x, height, z) -> panel pixel (floats)."""
        c = self.Rv @ (np.array([x, y, z], float) - self.EYE)
        return self.W / 2 + self.F * c[0] / c[2], self.VIEW_H * 0.40 + self.F * c[1] / c[2]

    def q(self, x, y, z):
        u, v = self.p3(x, y, z)
        return int(round(u)), int(round(v))

    def _poly(self, img, pts, col, alpha=1.0):
        poly = np.array([self.q(*p) for p in pts], np.int32)
        if alpha >= 1:
            cv2.fillPoly(img, [poly], col, cv2.LINE_AA)
        else:
            over = img.copy()
            cv2.fillPoly(over, [poly], col, cv2.LINE_AA)
            cv2.addWeighted(over, alpha, img, 1 - alpha, 0, dst=img)

    def _court(self):
        W_, L_ = court.WIDTH, court.LENGTH
        img = np.full((self.H, self.W, 3), 32, np.uint8)
        top_front, top_back = 4.57, 2.13
        self._poly(img, [(0, 0, 0), (W_, 0, 0), (W_, top_front, 0), (0, top_front, 0)], (150, 160, 170))   # front wall
        for x in (0, W_):                                                                                 # side walls
            self._poly(img, [(x, 0, 0), (x, 0, L_), (x, top_back, L_), (x, top_front, 0)], (120, 128, 136), 0.55)
        self._poly(img, [(0, 0, 0), (W_, 0, 0), (W_, 0, L_), (0, 0, L_)], (175, 200, 220))                  # floor
        for name, (a, b) in court.LINES.items():
            col = (50, 50, 190) if name.startswith(("box", "tin", "front_out", "side_out", "back_out")) else (70, 70, 70)
            cv2.line(img, self.q(*a), self.q(*b), col, 2, cv2.LINE_AA)
        for a, b in [((0, 0, 0), (0, 0, L_)), ((W_, 0, 0), (W_, 0, L_)), ((0, 0, L_), (W_, 0, L_)),
                     ((0, 0, 0), (W_, 0, 0)), ((0, 0, 0), (0, top_front, 0)), ((W_, 0, 0), (W_, top_front, 0))]:
            cv2.line(img, self.q(*a), self.q(*b), (90, 90, 90), 1, cv2.LINE_AA)
        _text(img, "FRONT WALL", self.q(W_ / 2 - 0.9, top_front + 0.25, 0), 0.5, (230, 230, 230))
        _text(img, "3D view from behind the court", (10, self.VIEW_H - 8), 0.42, (190, 190, 190))
        self.oy = self.VIEW_H - (court.LENGTH * self.PPM + 40) + 32       # (readout below the view)
        return img

    def _ball(self, img):
        col = lambda y: (0, int(np.clip(215 - 60 * y, 40, 215)), 255)
        pts = list(self.ball_trail)
        for a, b in zip(pts, pts[1:]):
            if b[0] - a[0] < 0.05:
                cv2.line(img, self.q(a[1], 0, a[3]), self.q(b[1], 0, b[3]), (120, 135, 150), 1, cv2.LINE_AA)
                cv2.line(img, self.q(*a[1:]), self.q(*b[1:]), col(b[2]), 2, cv2.LINE_AA)
        if self.ball is not None:
            x, y, z = self.ball
            y = max(y, 0.0)
            s = self.q(x, 0, z)
            depth = (self.Rv @ (np.array([x, y, z]) - self.EYE))[2]
            r = int(np.clip(self.F * 0.09 / max(depth, 0.5), 4, 12))          # (drawn ~3x size)
            cv2.ellipse(img, s, (r + 2, max(2, (r + 2) // 3)), 0, 0, 360, (90, 100, 110), -1, cv2.LINE_AA)
            c = self.q(x, y, z)
            cv2.line(img, s, c, (60, 60, 60), 1, cv2.LINE_AA)
            cv2.circle(img, c, r, col(y), -1, cv2.LINE_AA)
            cv2.circle(img, c, r, (20, 20, 20), 1, cv2.LINE_AA)

    PRED = (255, 60, 230)          # BGR magenta: the predicted path
    TARGET = (255, 210, 40)        # BGR cyan: where the robot is sent

    def update_prediction(self, t, pred):
        """pred: None, or {"path": (N, 3) world points from now on, "landing": (world point,
        1-sigma m or None, s from now), "target": (ball world point, robot floor point, slack s,
        reachable) or None}."""
        self.pred = pred

    def _prediction(self, img, rec):
        p = getattr(self, "pred", None)
        if not p:
            return
        path = p["path"]
        for a, b in zip(path, path[1:]):                       # floor shadow, then the path
            cv2.line(img, self.q(a[0], 0, a[2]), self.q(b[0], 0, b[2]), (170, 150, 190), 1, cv2.LINE_AA)
        for i, (a, b) in enumerate(zip(path, path[1:])):
            if (i // 3) % 2 == 0:                                # dashed: a prediction, not a track
                cv2.line(img, self.q(*a), self.q(*b), self.PRED, 2, cv2.LINE_AA)
        if p.get("landing"):
            X, sd, dt = p["landing"]
            r = max(sd or 0.0, 0.05)
            ring = [self.q(X[0] + r * np.cos(a), 0, X[2] + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 25)]
            cv2.polylines(img, [np.array(ring, np.int32)], True, self.PRED, 2, cv2.LINE_AA)
            cv2.drawMarker(img, self.q(X[0], 0, X[2]), self.PRED, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
        if p.get("target"):
            ball, go, slack, ok = p["target"]
            col = self.TARGET if ok else (80, 80, 230)
            c = self.q(*ball)
            cv2.circle(img, c, 9, col, 2, cv2.LINE_AA)
            cv2.line(img, c, self.q(ball[0], 0, ball[2]), col, 1, cv2.LINE_AA)
            g = self.q(go[0], 0, go[2])
            cv2.drawMarker(img, g, col, cv2.MARKER_SQUARE, 12, 2, cv2.LINE_AA)
            good = rec if rec.ok else self.last_good
            if good is not None and np.isfinite(good.xyz[0]):
                cv2.arrowedLine(img, self.q(good.xyz[0], 0, good.xyz[2]), g, col, 2, cv2.LINE_AA, tipLength=0.08)

    def _prediction_text(self, img):
        p = getattr(self, "pred", None)
        y = self.VIEW_H - 30
        if not p:
            return
        parts = []
        if p.get("landing"):
            parts.append(f"lands in {1000 * p['landing'][2]:.0f} ms")
        if p.get("target"):
            ball, _, slack, ok = p["target"]
            parts.append(f"intercept at {ball[1]:.2f} m high, {'+' if slack >= 0 else ''}{1000 * slack:.0f} ms to spare"
                         if ok else "intercept: can't reach in time")
        _text(img, "PREDICTED  " + "   ".join(parts), (10, y), 0.45, self.PRED, 1)

    def image(self, rec):
        img = self.base.copy()
        pts = list(self.trail)
        for i in range(1, len(pts)):
            f = i / len(pts)
            col = tuple(int(c * f + 205 * (1 - f)) for c in (40, 160, 40))
            cv2.line(img, self.q(pts[i - 1][1], 0, pts[i - 1][2]), self.q(pts[i][1], 0, pts[i][2]), col, 2, cv2.LINE_AA)
        good = rec if rec.ok else self.last_good
        if good is not None and np.isfinite(good.xyz[0]):
            self._robot3d(img, good, (30, 190, 30) if rec.ok else (150, 150, 150))
        self._prediction(img, rec)
        self._ball(img)
        self._prediction_text(img)
        self._readout(img, rec)
        return img

    def _robot3d(self, img, rec, col):
        x, h, z = rec.xyz
        yaw = np.radians(rec.yaw)
        base = self.q(x, 0, z)
        cv2.line(img, base, self.q(x, h, z), col, 3, cv2.LINE_AA)                       # mast to the cameras
        cv2.arrowedLine(img, self.q(x, h, z), self.q(x + 0.6 * np.sin(yaw), h, z - 0.6 * np.cos(yaw)), col, 2,
                        cv2.LINE_AA, tipLength=0.35)
        cv2.circle(img, base, 6, col, -1, cv2.LINE_AA)
        cv2.circle(img, base, 6, (20, 20, 20), 1, cv2.LINE_AA)

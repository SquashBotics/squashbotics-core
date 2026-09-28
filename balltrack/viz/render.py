"""Side-by-side cam0|cam1 video of per-frame ball guesses with a 3D court inset and optional
player outlines/skeletons, encoded with ffmpeg (hardware H.264 on macOS)."""
import json
import subprocess
from collections import deque

import cv2
import numpy as np

from ..calib.overlay import court_polylines
from ..camera import Camera, look_at
from ..take import CAMS

MW, MH, _F = 420, 300, 330.0
VCAM = Camera([[_F, 0, MW / 2], [0, _F, MH / 2 - 10], [0, 0, 1]], np.zeros(8),
              *look_at([-2.5, -5.0, 6.0], [3.4, 5.6, 0.8]), size=(MW, MH))
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]


def _court_base():
    base = np.full((MH, MW, 3), 30, np.uint8)
    for pl in court_polylines(VCAM, step=0.05):
        cv2.polylines(base, [np.round(pl * 16).astype(np.int32)], False, (170, 170, 170), 1,
                      cv2.LINE_AA, shift=4)
    cv2.putText(base, "3D court (front wall far end)", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (200, 200, 200), 1)
    return base


def _pix(X):
    return tuple(int(v) for v in np.round(VCAM.project(np.asarray(X, float)[None])[0]))


def _court3d(base, pts):
    m = base.copy()
    for i, (k, X) in enumerate(pts):
        if i and k - pts[i - 1][0] <= 3:
            a = (i + 1) / len(pts)
            cv2.line(m, _pix(pts[i - 1][1]), _pix(X), (0, int(160 + 95 * a), 255), 1, cv2.LINE_AA)
    if pts:
        X = pts[-1][1]
        floor = [X[0], X[1], 0.0]
        cv2.line(m, _pix(X), _pix(floor), (120, 120, 120), 1, cv2.LINE_AA)
        cv2.ellipse(m, _pix(floor), (5, 2), 0, 0, 360, (90, 90, 90), -1, cv2.LINE_AA)
        cv2.circle(m, _pix(X), 5, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(m, f"x {X[0]:.1f}  y {X[1]:.1f}  z {X[2]:.1f} m", (6, MH - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return m


def _draw_players(f, fp):
    over = f.copy()
    for p in fp.people:
        if p.polygon:
            cv2.fillPoly(over, [np.asarray(p.polygon, np.int32)], (255, 120, 0))
    for r in fp.rackets:
        if r.polygon:
            cv2.fillPoly(over, [np.asarray(r.polygon, np.int32)], (0, 90, 255))
    cv2.addWeighted(over, 0.25, f, 0.75, 0, dst=f)
    for p in fp.people:
        k = p.keypoints
        for a, b in SKELETON:
            if k[a][2] >= 0.3 and k[b][2] >= 0.3:
                cv2.line(f, (int(k[a][0]), int(k[a][1])), (int(k[b][0]), int(k[b][1])),
                         (255, 200, 0), 1, cv2.LINE_AA)


def render(take, detections_path, out, first=None, players=None, fps=114):
    d = json.loads(detections_path.read_text())
    k0, k1, det = d["k0"], d["k1"], d["stereo"]
    if first:
        k1 = min(k1, k0 + first)
    fs = {c: take.frames(c) for c in CAMS}
    W, H = 960, 600
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W}x{H}",
         "-r", str(fps), "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "8M", "-pix_fmt", "yuv420p",
         str(out)], stdin=subprocess.PIPE)
    base, trail = _court_base(), deque(maxlen=20)
    for k in range(k0, k1):
        s = det.get(str(k))
        trail.append((k, s))
        frames = [fs[c].frame(k) for c in CAMS]
        for f, c in zip(frames, CAMS):
            if players is not None and k in players[c]:
                _draw_players(f, players[c][k])
            pts = [(kk, ss) for kk, ss in trail if ss]
            for j in range(1, len(pts)):
                if pts[j][0] - pts[j - 1][0] <= 3:
                    p0, p1 = pts[j - 1][1][c], pts[j][1][c]
                    cv2.line(f, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (0, 200, 255), 1, cv2.LINE_AA)
            if s:
                cv2.circle(f, (int(round(s[c][0])), int(round(s[c][1]))), 9, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(f, c, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        canvas = np.hstack(frames)
        txt = f"pair {k}  t={fs['cam0'].t(k):6.2f}s  " + (
            f"X={s['X'][0]:.2f} Y={s['X'][1]:.2f} Z={s['X'][2]:.2f} m  P={s['p']:.2f}" if s else "no guess")
        cv2.putText(canvas, txt, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(canvas, txt, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        canvas[10:10 + MH, 2 * W - MW - 10:2 * W - 10] = _court3d(base, [(kk, ss["X"]) for kk, ss in trail if ss])
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out}")
    return out

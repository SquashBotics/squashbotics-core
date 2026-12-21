"""Three-panel video, cam0 | cam1 | 3D court, of per-frame ball guesses with optional player
outlines/skeletons in the camera views and 3D stick figures (with rackets) on the court, encoded
with ffmpeg (hardware H.264 on macOS).

With a physics fit (fitted_*.json), the court shows the fitted arc over the last ARC_S, the raw
triangulated points faintly, a cross per impact (coloured by surface, kept IMPACT_S) and the
fitted speed and height; each camera view shows the arc projected and a ring at the fitted
position, dimmer where only the arc (no detection) placed the ball."""
import json
import subprocess
import sys
from collections import deque

import cv2
import numpy as np

from ..bodies import figures
from ..calib.overlay import court_polylines
from ..camera import Camera, look_at
from ..take import CAMS

PANEL = PW, PH = 960, 600
_F = 700.0
VCAM = Camera([[_F, 0, PW / 2], [0, _F, PH / 2 - 20], [0, 0, 1]], np.zeros(8),
              *look_at([-2.5, -5.0, 6.0], [3.4, 5.6, 0.8]), size=PANEL)
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]
PLAYER_COLOURS = [(255, 170, 40), (200, 80, 255)]   # BGR: blue, magenta
EXTRA_COLOUR, RACKET_COLOUR = (160, 160, 160), (80, 230, 255)
HEAD_R, RACKET_HEAD_R = 0.11, 0.13                  # metres
# Hide bad triangulations (people cut off at an image edge): joints outside the court (with a
# margin) and bones longer than any real limb.
COURT_BOX = np.array([[-0.5, -0.5, -0.3], [6.9, 10.25, 2.6]])
MAX_BONE = 0.8
SURFACE_COLOURS = {"floor": (0, 140, 255), "front": (255, 90, 90), "left": (90, 210, 90),
                   "right": (90, 210, 90), "back": (220, 220, 90), "racket": (60, 60, 255)}
ARC_S, IMPACT_S = 0.5, 1.0
ARC_COLOUR, RAW_COLOUR = (0, 200, 255), (110, 110, 110)
RING_SEEN, RING_ARC = (255, 0, 255), (120, 50, 120)
PRED_COLOUR = (255, 90, 210)


def _court_base():
    base = np.full((PH, PW, 3), 30, np.uint8)
    for pl in court_polylines(VCAM, step=0.05):
        cv2.polylines(base, [np.round(pl * 16).astype(np.int32)], False, (170, 170, 170), 1,
                      cv2.LINE_AA, shift=4)
    cv2.putText(base, "3D court (front wall far end)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (200, 200, 200), 1)
    return base


def _pix(X):
    return tuple(int(v) for v in np.round(VCAM.project(np.asarray(X, float)[None])[0]))


def _radius_px(X, r):
    """Pixel radius of a sphere of radius r (m) at X in the court view."""
    a, b = VCAM.project(np.array([X, np.asarray(X) + [0.0, 0.0, r]], float))
    return max(2, int(round(np.linalg.norm(a - b))))


def _known(X, j):
    return not np.isnan(X[j]).any()


def _plausible(X):
    X = np.array(X, float)
    X[((X < COURT_BOX[0]) | (X > COURT_BOX[1])).any(axis=1)] = np.nan
    return X


def _centre(X):
    pts = _plausible(X)[[5, 6, 11, 12]]
    pts = pts[~np.isnan(pts).any(axis=1)]
    return pts.mean(axis=0) if len(pts) else None


def assign_colours(people, last):
    """Keep each player's colour from frame to frame: greedy nearest to where each colour's player
    was last seen. `last` (colour slot -> centre) is updated in place."""
    out, free = [EXTRA_COLOUR] * len(people), set(range(len(PLAYER_COLOURS)))
    cs = [(_centre(X), i) for i, X in enumerate(people)]
    pairs = sorted((np.linalg.norm(c - last[s]) if s in last else 1e3, i, s)
                   for c, i in cs if c is not None for s in free)
    done = set()
    for _, i, s in pairs:
        if i in done or s not in free:
            continue
        out[i] = PLAYER_COLOURS[s]
        last[s] = cs[i][0]
        free.discard(s)
        done.add(i)
    return out


def draw_figures(m, people, rackets, colours=None):
    """3D stick figures (joints in court metres, nan = unknown) and rackets onto the court view."""
    for i, X in enumerate(people):
        X = _plausible(X)
        col = colours[i] if colours else PLAYER_COLOURS[i % len(PLAYER_COLOURS)]
        feet = [X[j] for j in (15, 16) if _known(X, j)] or [X[j] for j in (11, 12) if _known(X, j)]
        if feet:
            f = np.mean(feet, axis=0)
            cv2.ellipse(m, _pix([f[0], f[1], 0.0]), (14, 5), 0, 0, 360, (70, 70, 70), -1, cv2.LINE_AA)
        for a, b in SKELETON:
            if _known(X, a) and _known(X, b) and np.linalg.norm(X[a] - X[b]) <= MAX_BONE:
                cv2.line(m, _pix(X[a]), _pix(X[b]), col, 2, cv2.LINE_AA)
        neck = (X[5] + X[6]) / 2 if _known(X, 5) and _known(X, 6) else None
        head = X[0] if _known(X, 0) else (neck + [0.0, 0.0, 0.25] if neck is not None else None)
        if head is not None:
            if neck is not None:
                cv2.line(m, _pix(neck), _pix(head), col, 2, cv2.LINE_AA)
            cv2.circle(m, _pix(head), _radius_px(head, HEAD_R), col, 2, cv2.LINE_AA)
    for a, b in rackets:
        if np.isnan(_plausible([a, b])).any():
            continue
        if not np.allclose(a, b):
            cv2.line(m, _pix(a), _pix(b), RACKET_COLOUR, 2, cv2.LINE_AA)
        cv2.circle(m, _pix(b), _radius_px(b, RACKET_HEAD_R), RACKET_COLOUR, 2, cv2.LINE_AA)


def _court3d(base, pts, people=(), rackets=(), colours=None):
    m = base.copy()
    draw_figures(m, people, rackets, colours)
    for i, (k, X) in enumerate(pts):
        if i and k - pts[i - 1][0] <= 3:
            a = (i + 1) / len(pts)
            cv2.line(m, _pix(pts[i - 1][1]), _pix(X), (0, int(160 + 95 * a), 255), 2, cv2.LINE_AA)
    if pts:
        X = pts[-1][1]
        floor = [X[0], X[1], 0.0]
        cv2.line(m, _pix(X), _pix(floor), (120, 120, 120), 1, cv2.LINE_AA)
        cv2.ellipse(m, _pix(floor), (7, 3), 0, 0, 360, (90, 90, 90), -1, cv2.LINE_AA)
        cv2.circle(m, _pix(X), 7, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(m, f"x {X[0]:.1f}  y {X[1]:.1f}  z {X[2]:.1f} m", (10, PH - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    return m


def draw_fit_court(m, arc, raw, entry, impacts):
    """Fitted arc (list of 3D points, oldest first), raw points, the fitted ball and impacts."""
    for X in raw:
        cv2.circle(m, _pix(X), 2, RAW_COLOUR, -1, cv2.LINE_AA)
    if len(arc) > 1:
        cv2.polylines(m, [np.array([_pix(X) for X in arc], np.int32)], False, ARC_COLOUR, 2, cv2.LINE_AA)
    for imp in impacts:
        u, v = _pix(imp["X"])
        col = SURFACE_COLOURS[imp["surface"]]
        cv2.line(m, (u - 8, v - 8), (u + 8, v + 8), col, 3)
        cv2.line(m, (u - 8, v + 8), (u + 8, v - 8), col, 3)
        cv2.putText(m, imp["surface"], (u + 10, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    if entry:
        X = entry["X"]
        cv2.line(m, _pix(X), _pix([X[0], X[1], 0.0]), (120, 120, 120), 1, cv2.LINE_AA)
        cv2.ellipse(m, _pix([X[0], X[1], 0.0]), (7, 3), 0, 0, 360, (90, 90, 90), -1, cv2.LINE_AA)
        cv2.circle(m, _pix(X), 7, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(m, f"{entry['speed_kmh']:.0f} km/h   height {X[2]:.2f} m", (10, PH - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def _future(pred, t_now):
    X = np.asarray(pred["path"]["X"], float)
    ts = pred["path"]["t0"] + pred["path"]["dt"] * np.arange(len(X))
    keep = (ts >= t_now) & np.isfinite(X).all(axis=1)
    return X[keep]


def draw_prediction_court(m, pred, t_now):
    """Live prediction (a predictions_*.json entry): its future path, the predicted landing with a
    1-sigma circle on the floor, and when it will land."""
    fut = _future(pred, t_now)
    if len(fut) > 1:
        cv2.polylines(m, [np.array([_pix(X) for X in fut], np.int32)], False, PRED_COLOUR, 2, cv2.LINE_AA)
    L = pred.get("landing")
    if L and L["t"] >= t_now:
        x, y = L["X"][0], L["X"][1]
        r = L["sd_m"] or 0.0
        if r > 0:
            ring = [[x + r * np.cos(a), y + r * np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, 40)]
            cv2.polylines(m, [np.array([_pix(X) for X in ring], np.int32)], True, PRED_COLOUR, 1, cv2.LINE_AA)
        u, v = _pix([x, y, 0.0])
        cv2.line(m, (u - 7, v), (u + 7, v), PRED_COLOUR, 2)
        cv2.line(m, (u, v - 7), (u, v + 7), PRED_COLOUR, 2)
        txt = f"prediction: lands in {L['t'] - t_now:.2f} s" + (f"  (+-{100 * r:.0f} cm)" if r else "")
        cv2.putText(m, txt, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PRED_COLOUR, 2)


def draw_prediction_camera(f, cam, pred, t_now):
    fut = _future(pred, t_now)
    if len(fut) > 1:
        uv = np.round(cam.project(fut)).astype(np.int32)
        cv2.polylines(f, [uv], False, PRED_COLOUR, 1, cv2.LINE_AA)


def draw_fit_camera(f, cam, arc, entry):
    """The fitted arc projected into a camera image, and a ring at the fitted ball."""
    if len(arc) > 1:
        uv = np.round(cam.project(np.array(arc))).astype(np.int32)
        cv2.polylines(f, [uv], False, ARC_COLOUR, 1, cv2.LINE_AA)
    if entry:
        u, v = (int(x) for x in np.round(cam.project(np.array([entry["X"]]))[0]))
        seen = entry["source"] != "arc"
        cv2.circle(f, (u, v), 14, RING_SEEN if seen else RING_ARC, 2 if seen else 1, cv2.LINE_AA)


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


def render(take, detections_path, out, first=None, players=None, fps=114, all_frames=False, fit=None,
           predictions=None):
    """all_frames=False writes every 2nd frame at fps/2 (still real time): QuickTime plays video
    above ~60 fps as slow motion (a 60 s clip at 114 fps showed as 3 min). `fit`: a loaded
    fitted_*.json to draw instead of the raw guess trail. `predictions`: {k: predictions_*.json
    entry made at frame k}, drawn live (only what was predicted by that frame)."""
    step = 1 if all_frames else 2
    d = json.loads(detections_path.read_text())
    k0, k1, det = d["k0"], d["k1"], d["stereo"]
    if first:
        k1 = min(k1, k0 + first)
    fs = {c: take.frames(c) for c in CAMS}
    cams = take.cameras() if players is not None or fit is not None or predictions is not None else None
    if fit is not None or predictions is not None:
        mid = take.pair_times()["mid"]
    if fit is not None:
        ff, n_arc = fit["frames"], int(ARC_S * fps)
    W, H = 960, 600
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W + PW}x{H}",
         "-r", str(fps // step), "-i", "-", "-c:v", "h264_videotoolbox" if sys.platform == "darwin" else "libx264", "-b:v", "8M", "-pix_fmt", "yuv420p",
         str(out)], stdin=subprocess.PIPE)
    base, trail, last = _court_base(), deque(maxlen=20), {}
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
        people, rackets = [], []
        if players is not None and all(k in players[c] for c in CAMS):
            people, rackets = figures(players["cam0"][k], players["cam1"][k], cams["cam0"], cams["cam1"])
        if fit is None:
            court = _court3d(base, [(kk, ss["X"]) for kk, ss in trail if ss], people, rackets,
                             assign_colours(people, last))
        else:
            arc = []
            for kk in range(k - n_arc, k + 1):
                if str(kk) in ff:
                    arc.append(np.array(ff[str(kk)]["X"]))
                elif kk < k:
                    arc = []                               # a gap breaks the arc
            entry = ff.get(str(k))
            imps = [i for i in fit["impacts"] if mid[k] - IMPACT_S <= i["t"] <= mid[k]]
            raw = [det[str(kk)]["X"] for kk in range(k - n_arc, k + 1) if det.get(str(kk))]
            court = base.copy()
            draw_figures(court, people, rackets, assign_colours(people, last))
            draw_fit_court(court, arc, raw, entry, imps)
            for f, c in zip(frames, CAMS):
                draw_fit_camera(f, cams[c], arc, entry)
        if predictions is not None and k in predictions:
            draw_prediction_court(court, predictions[k], mid[k])
            for f, c in zip(frames, CAMS):
                draw_prediction_camera(f, cams[c], predictions[k], mid[k])
        canvas = np.hstack(frames + [court])
        txt = f"pair {k}  t={fs['cam0'].t(k):6.2f}s  " + (
            f"X={s['X'][0]:.2f} Y={s['X'][1]:.2f} Z={s['X'][2]:.2f} m  P={s['p']:.2f}" if s else "no guess")
        cv2.putText(canvas, txt, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(canvas, txt, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if (k - k0) % step == 0:
            enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out}")
    return out

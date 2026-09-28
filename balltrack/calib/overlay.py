"""Draw the court wireframe and clicked landmarks through a camera's lens model."""
import cv2
import numpy as np

from ..court import LANDMARKS, LINES, segment_points

_SHIFT = 4                        # cv2 sub-pixel drawing: coordinates × 2**4


def _fx(pts):
    return np.round(np.asarray(pts) * (1 << _SHIFT)).astype(np.int32)


def court_polylines(cam, lines=LINES, step=0.02):
    """Image polylines for the visible stretches of each court line (curved by distortion)."""
    out = []
    for _, p0, p1 in lines:
        pts = segment_points(p0, p1, step)
        idx = np.flatnonzero(cam.visible(pts))
        if len(idx) < 2:
            continue
        uv = cam.project(pts)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) >= 2:
                out.append(uv[run])
    return out


def visible_landmarks(cam):
    names = list(LANDMARKS)
    X = np.array([LANDMARKS[n] for n in names], float)
    vis, uv = cam.visible(X), cam.project(X)
    return {n: uv[i] for i, n in enumerate(names) if vis[i]}


def draw_court(img, cam, lines=LINES, color=(0, 220, 255)):
    out = img.copy()
    for pl in court_polylines(cam, lines):
        cv2.polylines(out, [_fx(pl)], False, color, 1, cv2.LINE_AA, shift=_SHIFT)
    return out


def draw_clicks(img, cam, clicks):
    out = img.copy()
    names = [n for n in clicks if n in LANDMARKS]
    if not names:
        return out
    proj = cam.project(np.array([LANDMARKS[n] for n in names], float))
    for n, p in zip(names, proj):
        c = np.asarray(clicks[n], float)
        cv2.line(out, tuple(_fx(c)), tuple(_fx(p)), (0, 0, 255), 1, cv2.LINE_AA, shift=_SHIFT)
        cv2.circle(out, tuple(_fx(c)), 5 << _SHIFT, (0, 255, 0), 1, cv2.LINE_AA, shift=_SHIFT)
        px, py = _fx(p)
        s = 4 << _SHIFT
        cv2.line(out, (px - s, py), (px + s, py), (0, 0, 255), 1, cv2.LINE_AA, shift=_SHIFT)
        cv2.line(out, (px, py - s), (px, py + s), (0, 0, 255), 1, cv2.LINE_AA, shift=_SHIFT)
        cv2.putText(out, n, (int(c[0]) + 7, int(c[1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (0, 255, 0), 1, cv2.LINE_AA)
    return out

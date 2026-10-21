"""Overlay video: the fitted court lines over both cameras, green when the frame passed, red
with its flags when it didn't."""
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


def frame(imgs, lenses, rig, rec, crt=None):
    color = (0, 220, 0) if rec.ok else (0, 0, 255)
    tiles = []
    for k, (img, lens) in enumerate(zip(imgs, lenses)):
        out = img
        if rec.R is not None:
            out = draw(img, lens, *rig.cam(k, rec.R, rec.t_vec), color, crt)
        tiles.append(out)
    out = np.hstack(tiles)
    x, y, z = rec.xyz
    txt = (f"pair {rec.pair}  t={rec.t:7.3f}s  {rec.mode}  X={x:5.2f} Y={y:4.2f} Z={z:5.2f} m "
           f"yaw={rec.yaw:6.1f}  rms={rec.rms_px:4.2f}px  {rec.inliers}/{rec.samples}")
    cv2.putText(out, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if rec.flags:
        f = "FLAGGED: " + ", ".join(rec.flags)
        cv2.putText(out, f, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, f, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)
    return out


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

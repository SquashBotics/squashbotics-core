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

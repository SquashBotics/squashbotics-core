"""Calibration stages: median backgrounds + stability check, and pose solve + report."""
import json
import math

import cv2
import numpy as np

from ..camera import save_cameras
from ..take import CAMS
from .frames import image_shift, median_background
from .overlay import draw_clicks, draw_court
from .pose import MIN_POINTS, baseline, depth_error, rms, solve_pose

MAX_RMS_PX = 3.0
MOVED_PX = 1.0


class CalibrationError(Exception):
    pass


def calib_frames(take, n=60):
    """Player-free median image per camera, and how far the view drifted over the take
    (or over the take's segment)."""
    report = {}
    t0, t1 = take.time_range()
    dur = t1 - t0
    for cam in CAMS:
        video = take.video(cam)
        cv2.imwrite(str(take.median_path(cam)), median_background(video, t0, t1, n))
        k = max(3, n // 3)
        segs = [median_background(video, t0 + a * dur, t0 + b * dur, k)
                for a, b in ((0.0, 0.1), (0.45, 0.55), (0.9, 0.99))]
        mid, end = image_shift(segs[0], segs[1]), image_shift(segs[0], segs[2])
        worst = max(math.hypot(*mid), math.hypot(*end))
        report[cam] = {"mid_vs_start": list(mid), "end_vs_start": list(end),
                       "max_shift_px": worst, "moved": worst > MOVED_PX}
    (take.calib_dir / "stability.json").write_text(json.dumps(report, indent=2))
    return report


def calib_solve(take):
    clicks = take.load_clicks()
    for cam in CAMS:
        if len(clicks[cam]) < MIN_POINTS:
            raise CalibrationError(
                f"{cam}: {len(clicks[cam])} landmarks clicked, need {MIN_POINTS} (run calib-click)")
    cams, report = {}, {}
    for cam in CAMS:
        names = sorted(clicks[cam])
        K, dist = take.intrinsics(cam)
        camera, res = solve_pose(names, [clicks[cam][n] for n in names], K, dist)
        cams[cam] = camera
        report[cam] = {"rms_px": rms(res), "n_points": len(names),
                       "residuals_px": {n: float(r) for n, r in zip(names, res)},
                       "center_m": camera.center().tolist()}
        bg = cv2.imread(str(take.median_path(cam)))
        if bg is not None:
            out = draw_clicks(draw_court(bg, camera), camera, clicks[cam])
            cv2.imwrite(str(take.calib_dir / f"{cam}_overlay.png"), out)
    b = baseline(cams["cam0"], cams["cam1"])
    f = float(np.mean([c.K[0, 0] for c in cams.values()]))
    report["baseline_m"] = b
    report["depth_err_m_per_px"] = {"5m": depth_error(5.0, f, b), "9m": depth_error(9.0, f, b)}
    (take.calib_dir / "report.json").write_text(json.dumps(report, indent=2))
    bad = [f"{c} RMS {report[c]['rms_px']:.2f} px" for c in CAMS if report[c]["rms_px"] > MAX_RMS_PX]
    if bad:
        raise CalibrationError(f"{', '.join(bad)} > {MAX_RMS_PX} px: fix the worst clicks "
                               f"(see {take.calib_dir / 'report.json'})")
    save_cameras(take.cameras_path, cams, extra={"report": report})
    return report

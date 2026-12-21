"""Stereo rig extrinsics from court-line fits: no calibration target needed.

Each camera is tracked on its own; on frames where both pass, camera 0 -> camera 1 is
R = R1 R0^T, t = t1 - R t0, averaged over the take. Also records the rig's nominal height, pitch and
roll on the floor, which the tracker's height/tilt checks compare against.
"""
import numpy as np

from . import evidence
from .pose import Rig, average_rotation, center, relative, rotvec, ypr
from .track import Gates, Tracker


def masks_for(take, n=30):
    """Vignette masks per camera from the first n pairs."""
    imgs = [[], []]
    for _, a, b in take.frames(0, n):
        imgs[0].append(a)
        imgs[1].append(b)
    return [evidence.vignette_mask(f) for f in imgs]


EXPECTED_BASELINE = 0.525      # m, the rig as built
MAX_SIGMA = 0.01               # m: per-camera fits used for calibration must be this well pinned


def calibrate_rig(take, start=0, stop=None, step=10, log=print, court=None):
    """Use a take where both cameras see lines in several directions (floor lines near the robot
    as well as the front wall). Facing only the front wall, a single camera can't separate its
    height from its pitch, and the extrinsics come out wrong; those frames are rejected by the
    MAX_SIGMA test, and a baseline far from the built one is reported."""
    lenses = [take.lens(0), take.lens(1)]
    masks = masks_for(take)
    mono = Gates(min_inliers=40, max_sigma_m=MAX_SIGMA)
    trk = [Tracker([lenses[k]], Rig(), [masks[k]], gates=mono, court=court) for k in (0, 1)]
    rel, poses = [], []
    for p, a, b in take.frames(start, stop, step):
        t = take.pair_time(p)
        r = [trk[0].step(p, t, [a]), trk[1].step(p, t, [b])]
        if r[0].ok and r[1].ok:
            rel.append(relative(r[0].R, r[0].t_vec, r[1].R, r[1].t_vec))
            poses.append((r[0].R, r[0].t_vec, r[1].R, r[1].t_vec))
        log(f"pair {p}: cam0 {'ok' if r[0].ok else r[0].flags} cam1 {'ok' if r[1].ok else r[1].flags}")
    if len(rel) < 3:
        raise RuntimeError(f"only {len(rel)} frames where both cameras fit: can't calibrate the rig")
    R = average_rotation([r for r, _ in rel])
    tv = np.median([v for _, v in rel], 0)
    rig = Rig([np.eye(3), R], [np.zeros(3), tv])
    base = [np.linalg.norm(center(r, v)) for r, v in rel]
    ang = [np.degrees(np.linalg.norm(rotvec(r @ R.T))) for r, _ in rel]
    mids = [(center(R0, t0) + center(R1, t1)) / 2 for R0, t0, R1, t1 in poses]
    tilts = [ypr(R0) for R0, _, _, _ in poses]
    nominal = {"height": float(np.median([m[1] for m in mids])),
               "pitch": float(np.median([x[1] for x in tilts])),
               "roll": float(np.median([x[2] for x in tilts]))}
    stats = {"frames": len(rel), "baseline_m": rig.baseline,
             "baseline_std_m": float(np.std(base)), "rotation_spread_deg": float(np.median(ang))}
    if abs(rig.baseline - EXPECTED_BASELINE) > 0.02:
        stats["warning"] = (f"baseline {rig.baseline:.3f} m is far from the built "
                            f"{EXPECTED_BASELINE} m: calibrate on a take with floor lines in view")
    return rig, nominal, stats

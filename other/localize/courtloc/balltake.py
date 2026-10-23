"""A stretch of a robot take where the robot stands still, set up as a take for the ball tracker
(tracking/balltrack), `python -m courtloc balltrack-take`.

The ball tracker assumes cameras that never move, so it can run unmodified wherever the robot is
parked. This cuts that stretch out of the raw take (frame pairs and synced videos made the ball
tracker's way, with sync_frames.py and pair_videos.py) and writes its cameras.json from the
localizer's pose there instead of a calibration board. Times in the new take start at 0 at the
stretch's first pair; compose lines the two up by cam0 frame.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .ball import to_ball_camera
from .calib import masks_for
from .pose import center, from_center_ypr, ypr
from .track import Tracker

TRACKING = Path(__file__).resolve().parents[3] / "tracking"
sys.path.insert(0, str(TRACKING))
from balltrack.camera import save_cameras   # noqa: E402

POSE_STEP = 10            # localize every this many pairs (the robot is parked)
MAX_MOVE_M = 0.02         # more spread than this and the robot wasn't parked
MAX_TURN_DEG = 0.5


def subset_pairs(take_dir, out, t0, t1):
    """Pairs whose mid time is in [t0, t1) s, renumbered from 0 with times shifted to start at
    0, written as out/synced_frames.csv. Returns (pairs, offset_ns)."""
    sys.path.insert(0, str(TRACKING))
    from sync_frames import sync_take
    sync_take(take_dir)
    with open(take_dir / "synced_frames.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if t0 * 1e9 <= int(r["mid_ns"]) < t1 * 1e9]
    if not rows:
        raise ValueError(f"no frame pairs between {t0} and {t1} s")
    off = int(rows[0]["mid_ns"])
    with open(out / "synced_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "cam0_frame", "cam1_frame", "cam0_ns", "cam1_ns", "dt_ms", "mid_ns"])
        for k, r in enumerate(rows):
            w.writerow([k, r["cam0_frame"], r["cam1_frame"], int(r["cam0_ns"]) - off,
                        int(r["cam1_ns"]) - off, r["dt_ms"], int(r["mid_ns"]) - off])
    return rows, off


def synced_videos(take_dir, out, rows):
    """cam{0,1}_synced.mkv for the chosen pairs, built and checked by pair_videos.py."""
    from pair_videos import build, verify
    mids = [int(r["mid_ns"]) - int(rows[0]["mid_ns"]) for r in rows]
    for c, cam in enumerate(("cam0", "cam1")):
        link = out / f"{cam}.mkv"                  # build() reads <take>/<cam>.mkv
        link.unlink(missing_ok=True)
        link.symlink_to((take_dir / f"{cam}.mkv").resolve())
        try:
            frames = [int(r[f"{cam}_frame"]) for r in rows]
            verify(*build(out, cam, frames, mids)[:2], frames, mids, out / f"{cam}_synced.mkv")
        finally:
            link.unlink()


def parked_pose(take, rig, nominal, crt, t0, t1, log=print):
    """Median rig pose over the stretch, and its spread (centre m, yaw/pitch/roll deg)."""
    trk = Tracker([take.lens(0), take.lens(1)], rig, masks_for(take), nominal, court=crt)
    t = np.array([take.pair_time(p) for p in range(len(take.pairs))])
    p0, p1 = int(np.searchsorted(t, t0)), int(np.searchsorted(t, t1))
    poses = []
    for pair, a0, a1 in take.frames(p0, p1, POSE_STEP):
        rec = trk.step(pair, take.pair_time(pair), [a0, a1])
        if rec.ok:
            poses.append([*center(rec.R, rec.t_vec), *ypr(rec.R)])
        if len(poses) % 100 == 1:
            log(f"pair {pair}: {len(poses)} poses")
    if not poses:
        raise RuntimeError("the localizer found no pose in this stretch")
    a = np.array(poses)
    med, spread = np.median(a, 0), a.max(0) - a.min(0)
    if spread[:3].max() > MAX_MOVE_M or spread[3:].max() > MAX_TURN_DEG:
        raise RuntimeError(f"the robot moves in this stretch (spread {np.round(spread, 3)}): "
                           "the ball tracker needs it parked")
    return med, spread, len(poses)


def balltrack_take(take, rig, nominal, crt, t0, t1, out, segment="P", log=print):
    out.mkdir(parents=True, exist_ok=True)
    rows, off = subset_pairs(take.dir, out, t0, t1)
    log(f"{len(rows)} frame pairs; building synced videos")
    synced_videos(take.dir, out, rows)
    med, spread, n = parked_pose(take, rig, nominal, crt, t0, t1, log)
    R, t = from_center_ypr(med[:3], *med[3:])
    cams = {f"cam{c}": to_ball_camera(take.lens(c), *rig.cam(c, R, t)) for c in (0, 1)}
    info = json.loads((take.dir / "info.json").read_text())
    info["subset"] = {"from_take": take.dir.name, "t0": t0, "t1": t1, "offset_ns": off,
                      "pairs": len(rows)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    for name in ("cam0_timestamps.csv", "cam1_timestamps.csv"):
        (out / name).write_bytes((take.dir / name).read_bytes())
    seg_dir = out / "track" / segment
    seg_dir.mkdir(parents=True, exist_ok=True)
    (out / "track" / "segments.json").write_text(
        json.dumps({segment: {"t0": 0.0, "t1": float(t1 - t0)}}, indent=1))
    save_cameras(seg_dir / "cameras.json", cams,
                 {"report": {"source": f"courtloc pose, {take.dir.name} {t0}-{t1} s", "poses": n,
                             "pose_median": med.tolist(), "pose_spread": spread.tolist()}})
    return {"pairs": len(rows), "poses": n, "pose": np.round(med, 4).tolist(),
            "spread": np.round(spread, 4).tolist(), "out": str(out), "segment": segment}

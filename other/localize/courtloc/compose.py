"""One video from two trackers: the robot's pose from this package and the ball from SquashBot
(github.com/srbteam/squashbot) or from the ball tracker (tracking/balltrack), `python -m courtloc compose`.

SquashBot tracks the ball in each camera on its own: its CNN detector, trajectory linker and
Kalman smoothing (final_tracker.per_view_track) give a pixel track per camera, which is what it's
run for here (see README). Its own 3D stage is built for its old fixed rig and clicked court
poses, so the 3D is done here instead: each frame pair's two ball pixels are triangulated with
that frame's camera poses from the localizer, which also works while the robot moves.
"""
import csv
import json
import pickle
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .ball import _A, _b, from_ball_frame, to_ball_camera
from .calib import masks_for
from .render import CourtPanel, CourtPanel3D, frame
from .track import Tracker

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.stereo import in_court, triangulate   # noqa: E402

VIDEO_FPS = 30
MATCH_MS = 6.0            # a SquashBot sample belongs to the frame whose timestamp it's within
MAX_GAP_MS = 40.0         # interpolate between samples at most this far apart
MAX_REPROJ_PX = 10.0      # worse than this, the two cameras' balls aren't the same point
TRAIL = 30
PRED_KEEP = 10            # pairs a prediction is still shown after the last one made (~90 ms)


def prediction_view(pred, t, rec):
    """What the 3D panel draws for a live prediction at time t (render.CourtPanel3D
    .update_prediction): the path from now on, the landing spot, and where the intercept
    planner (placeholder robot) would send the robot from where it is."""
    from balltrack.predict.intercept import plan
    end = pred.path["t"][np.isfinite(pred.path["X"][:, 0])]
    if not len(end) or t > end[-1]:
        return None
    ts = np.arange(t, end[-1], 0.01)
    path = [from_ball_frame(X).tolist() for X in (pred.at(x) for x in ts) if np.isfinite(X).all()]
    if len(path) < 2:
        return None
    out = {"path": path, "landing": None, "target": None}
    if pred.landing and pred.landing["t"] > t:
        out["landing"] = (from_ball_frame(pred.landing["X"]).tolist(), pred.landing.get("sd_m"), pred.landing["t"] - t)
    if rec.ok and np.isfinite(rec.xyz[0]):
        robot = (_A @ np.asarray(rec.xyz, float) + _b)[:2]
        pl = plan(pred, t, robot)
        if pl is not None:
            go = from_ball_frame([pl["go"][0], pl["go"][1], 0.0]).tolist()
            out["target"] = (from_ball_frame(pl["X"]).tolist(), go, pl["slack"], pl["reachable"])
    return out
FIELDS = ["pair", "t", "seen0", "seen1", "measured", "x", "y", "z", "reproj_px"]


class PixelTrack:
    """One camera's SquashBot track: (time ms, u, v, detected) samples, looked up by time."""

    def __init__(self, samples):
        s = sorted(samples)
        self.t = np.array([x[0] for x in s])
        self.uv = np.array([[x[1], x[2]] for x in s])
        self.det = np.array([bool(x[3]) for x in s])

    def at(self, t_ms):
        """(u, v, detected) at this frame's time, or None. SquashBot skips frames that barely
        differ from the last one, so between two samples up to MAX_GAP_MS apart the position
        is interpolated (detected only if both are)."""
        if not len(self.t):
            return None
        i = int(np.clip(np.searchsorted(self.t, t_ms), 1, len(self.t) - 1))
        j = i - 1 if abs(self.t[i - 1] - t_ms) <= abs(self.t[i] - t_ms) else i
        if abs(self.t[j] - t_ms) <= MATCH_MS:
            return float(self.uv[j, 0]), float(self.uv[j, 1]), bool(self.det[j])
        a, b = i - 1, i
        if self.t[a] <= t_ms <= self.t[b] and self.t[b] - self.t[a] <= MAX_GAP_MS:
            f = (t_ms - self.t[a]) / (self.t[b] - self.t[a])
            u, v = (1 - f) * self.uv[a] + f * self.uv[b]
            return float(u), float(v), bool(self.det[a] and self.det[b])
        return None


def load_balltrack(take_dir, segment=None):
    """The ball tracker's own results for a balltrack take (tracking/balltrack: detect, track
    and optionally fit, run unmodified), keyed by cam0 frame index so they line up with this
    package's frame pairs: {cam0 frame: (X in this frame, (u0, v0), (u1, v1), fitted)}.
    The physics fit's position is used where the fit covers the frame, else the tracker's."""
    out = take_dir / "track" / segment if segment else take_dir / "track"
    tracked = json.loads((out / "tracked_net.json").read_text())["stereo"]
    fitted = out / "fitted_net.json"
    fitted = json.loads(fitted.read_text())["frames"] if fitted.is_file() else {}
    with open(take_dir / "synced_frames.csv", newline="") as f:
        cam0 = {int(r["pair"]): int(r["cam0_frame"]) for r in csv.DictReader(f)}
    balls = {}
    for k, v in tracked.items():
        fit = fitted.get(k)
        if v is None and fit is None:
            continue
        X = fit["X"] if fit else v["X"]
        px = (tuple(v["cam0"]), tuple(v["cam1"])) if v is not None else (None, None)
        balls[cam0[int(k)]] = (from_ball_frame(X).tolist(), *px, fit is not None)
    return balls


def load_played(take, play_dir):
    """`play`'s ball (play_dir/balltrack.json) and, if `fit-ball` ran, its fit (fitted.json),
    keyed by cam0 frame like load_balltrack."""
    tracked = json.loads((play_dir / "balltrack.json").read_text())["stereo"]
    fitted = play_dir / "fitted.json"
    fitted = json.loads(fitted.read_text())["frames"] if fitted.is_file() else {}
    balls = {}
    for k in set(tracked) | set(fitted):
        v, fit = tracked.get(k), fitted.get(k)
        if v is None and fit is None:
            continue
        px = (tuple(v["cam0"]), tuple(v["cam1"])) if v is not None else (None, None)
        balls[int(take.pairs[int(k), 0])] = (from_ball_frame(fit["X"] if fit else v["X"]).tolist(), *px,
                                             fit is not None)
    return balls


def compose(take, rig, nominal, crt, tracks, out, start_s, end_s, corners=True, log=print,
            balls=None, top_down=False, predictions=None):
    """top_down: the flat court map instead of the 3D view. tracks: SquashBot's per-camera pixel tracks, triangulated here with the localizer's
    poses; or balls: the ball tracker's 3D results (load_balltrack), used as they are.
    predictions: {pair: Prediction} (predict-ball's predictions.json), drawn on the 3D panel."""
    lenses = [take.lens(0), take.lens(1)]
    trk = Tracker(lenses, rig, masks_for(take), nominal, court=crt, corners=corners)
    panel = CourtPanel() if top_down else CourtPanel3D()
    t_pairs = np.array([take.pair_time(p) for p in range(len(take.pairs))])
    p0 = int(np.searchsorted(t_pairs, start_s))
    p1 = int(np.searchsorted(t_pairs, end_s))
    out.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out / "compose.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             VIDEO_FPS, (1920 + CourtPanel.W, 600))
    px = [deque(maxlen=TRAIL), deque(maxlen=TRAIL)]
    stats = {"frames": 0, "robot_ok": 0, "ball_in_both": 0, "ball_3d": 0, "ball_3d_measured": 0}
    next_t, cur, pred_path = None, None, None
    fh = open(out / "ball3d.csv", "w", newline="")
    w = csv.DictWriter(fh, FIELDS)
    w.writeheader()
    try:
        for pair, a0, a1 in take.frames(p0, p1):
            t = take.pair_time(pair)
            rec = trk.step(pair, t, [a0, a1])
            X, err, measured = None, None, False
            if balls is not None:
                b = balls.get(int(take.pairs[pair, 0]))
                seen = [None, None]
                if b is not None:
                    X, measured = b[0], b[3]
                    seen = [None if b[1 + c] is None else (*b[1 + c], True) for c in (0, 1)]
                    stats["ball_in_both"] += b[1] is not None
                    stats["ball_3d"] += 1
                    stats["ball_3d_measured"] += measured
            else:
                seen = [tracks[c].at(take.times[c][take.pairs[pair, c]] / 1e6) for c in (0, 1)]
            if balls is None and seen[0] and seen[1] and rec.R is not None:
                stats["ball_in_both"] += 1
                cams = [to_ball_camera(lenses[c], *rig.cam(c, rec.R, rec.t_vec)) for c in (0, 1)]
                Xb, errs = triangulate(cams[0], cams[1], seen[0][:2], seen[1][:2])
                err = max(errs)
                if err <= MAX_REPROJ_PX and in_court(Xb):
                    X = from_ball_frame(Xb).tolist()
                    measured = seen[0][2] and seen[1][2]
                    stats["ball_3d"] += 1
                    stats["ball_3d_measured"] += measured
            row = {"pair": pair, "t": f"{t:.4f}", "seen0": int(bool(seen[0])),
                   "seen1": int(bool(seen[1])), "measured": int(measured)}
            if X is not None:
                row.update(x=f"{X[0]:.4f}", y=f"{X[1]:.4f}", z=f"{X[2]:.4f}",
                           reproj_px="" if err is None else f"{err:.2f}")   # (none from balltrack)
            w.writerow(row)
            stats["frames"] += 1
            stats["robot_ok"] += rec.ok
            for c in (0, 1):
                px[c].append(None if seen[c] is None else seen[c][:2])
            panel.update(rec)
            panel.update_ball(t, X)
            if predictions is not None and not top_down:
                cur = predictions.get(pair, cur if cur is not None and pair - cur.k <= PRED_KEEP else None)
                view = None if cur is None else prediction_view(cur, t, rec)
                panel.update_prediction(t, view)
                pred_path = None if view is None else view["path"]
            if next_t is None or t >= next_t:
                writer.write(frame([a0, a1], lenses, rig, rec, crt, panel.image(rec),
                                   ball_px=[list(px[0]), list(px[1])], pred_path=pred_path))
                next_t = max((next_t or t) + 1 / VIDEO_FPS, t)
            if pair % 600 == 0:
                log(f"pair {pair}: robot {'ok' if rec.ok else rec.flags}, ball 3D "
                    f"{stats['ball_3d']}/{stats['frames']}")
    finally:
        writer.release()
        fh.close()
    (out / "compose_summary.json").write_text(json.dumps(stats, indent=1))
    return stats


def main(a, take, rig, nominal, crt, out):
    tracks, balls, predictions = [], None, None
    if a.balltrack:
        balls = load_balltrack(Path(a.balltrack), a.segment)
    elif a.played:
        balls = load_played(take, Path(a.played))
        if (Path(a.played) / "predictions.json").is_file() and not a.no_predictions:
            from .predictball import load_predictions
            predictions = load_predictions(Path(a.played))
    else:
        for path in a.squashbot:
            d = pickle.load(open(path, "rb"))
            tracks.append(PixelTrack(d["samples"]))
    s = compose(take, rig, nominal, crt, tracks, out, a.start_s, a.end_s,
                corners=not a.no_corners, log=lambda m: print(m, file=sys.stderr), balls=balls,
                top_down=a.top_down, predictions=predictions)
    print(json.dumps(s, indent=1))
    print(f"wrote {out / 'compose.mp4'} and {out / 'ball3d.csv'}")
    return 0


def _squashbot_one(job):
    repo, video, ckpt, start_s, end_s, device, out, threads = job
    sys.path.insert(0, str(repo / "src"))
    import torch
    torch.set_num_threads(threads)
    import final_tracker as ft                     # SquashBot's orchestrator, used as a library
    samples, _, meta = ft.per_view_track(str(video), start_s, end_s, 0.3, cnn_ckpt=str(ckpt),
                                         cnn_device=device)
    pickle.dump({"samples": samples, "meta": meta, "ckpt": str(ckpt), "start": start_s,
                 "end": end_s}, open(out, "wb"))
    return out, len(samples), int(sum(s[3] for s in samples))


def squashbot_track(take, repo, ckpt, start_s, end_s, out_dir, device="cpu"):
    """Run SquashBot's per-camera ball tracking (CNN detector, linker, Kalman smoothing) on both
    cameras of a take, in parallel; writes cam0.pkl, cam1.pkl for compose."""
    from multiprocessing import get_context
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt if ckpt.is_absolute() else repo / ckpt
    jobs = [(repo, take.dir / f"cam{c}.mkv", ckpt, start_s, end_s, device,
             out_dir / f"cam{c}.pkl", 2) for c in (0, 1)]
    with get_context("spawn").Pool(2) as pool:
        return pool.map(_squashbot_one, jobs)

"""`python -m courtloc <command> <take_dir>`.

  calib-rig  stereo extrinsics + nominal height/tilt from court-line fits -> rig.json
  track      pose for every frame pair -> poses.csv, summary.json, trajectory.png
             (and with --video, overlay.mp4: the fitted lines on both cameras beside a
             top-down court showing the robot's position, heading and coordinates, in real time)
  survey     where this court's lines really are, from tracked takes -> court.json

Typical first session on a court: calib-rig on a still take with floor lines in view, track,
survey over the tracked takes, then track again with --court.

A take directory holds cam0.mkv, cam1.mkv, cam{0,1}_timestamps.csv and info.json, as recorded.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .pose import Rig

VIDEO_FPS = 30
FIELDS = ["pair", "t", "ok", "mode", "flags", "x", "y", "z", "yaw", "pitch", "roll",
          "sx", "sy", "sz", "rms_px", "inliers", "samples", "support", "mirror_ratio", "ms",
          "lines"]


def _row(r):
    f = lambda v, n=4: "" if v is None or not np.isfinite(v) else f"{v:.{n}f}"
    return {"pair": r.pair, "t": f(r.t), "ok": int(r.ok), "mode": r.mode,
            "flags": ";".join(r.flags), "x": f(r.xyz[0]), "y": f(r.xyz[1]), "z": f(r.xyz[2]),
            "yaw": f(r.yaw, 3), "pitch": f(r.pitch, 3), "roll": f(r.roll, 3),
            "sx": f(r.sigma[0]), "sy": f(r.sigma[1]), "sz": f(r.sigma[2]),
            "rms_px": f(r.rms_px, 3), "inliers": r.inliers, "samples": r.samples,
            "support": f(r.support, 3),
            "mirror_ratio": "inf" if np.isposinf(r.mirror_ratio) else f(r.mirror_ratio, 2),
            "ms": f(r.ms, 1),
            "lines": " ".join(f"{k}:{v}" for k, v in sorted(r.lines.items()))}


def load_rig(path):
    d = json.loads(Path(path).read_text())
    return Rig.from_dict(d["rig"]), d.get("nominal", {})


def load_court(path):
    from .court import Court
    return Court.from_dict(json.loads(Path(path).read_text()))


def _survey(a):
    from . import evidence
    from .calib import masks_for
    from .fit import View
    from .survey import pick_frames, seed_pose, survey
    from .take import CALIB_DIR, Take
    rig, nominal = load_rig(a.rig)
    floor = dict(nominal, sigma_h=0.015, sigma_deg=1.0) if "height" in nominal else None
    frames = []
    for path in a.take:
        take = Take(path, a.calib_dir or CALIB_DIR)
        with open(take.dir / "localize" / "poses.csv", newline="") as fh:
            rows = {int(r["pair"]): r for r in pick_frames(list(csv.DictReader(fh)), a.frames)}
        masks = masks_for(take)
        lenses = [take.lens(0), take.lens(1)]
        for p, a0, a1 in take.frames(0, max(rows) + 1):
            if p in rows:
                views = [View(l, evidence.line_evidence(im), m, evidence.grey(im))
                         for l, im, m in zip(lenses, (a0, a1), masks)]
                frames.append((views, *seed_pose(rows[p], rig)))
        print(f"{take.name}: {len(rows)} frames", file=sys.stderr)
    from .court import EDGES
    free = None
    if a.free:
        free = set(EDGES) if a.free == "corners" else set(a.free.split(","))
    crt, counts, hist = survey(frames, rig, floor=floor, base=load_court(a.base) if a.base else None,
                               free=free, log=lambda s: print(s, file=sys.stderr))
    doc = {"takes": [Path(p).name for p in a.take], "frames": len(frames), **crt.to_dict(),
           "samples": counts}
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc, indent=1))
    return 0


def summarize(recs):
    ok = [r for r in recs if r.ok]
    flags = Counter(f for r in recs for f in r.flags)
    xyz = np.array([r.xyz for r in ok]) if ok else np.zeros((0, 3))
    # Jitter: frame-to-frame position change, with motion taken out by a 2nd difference
    # (x[k+1] - 2 x[k] + x[k-1]), /sqrt(6) for white noise. Only consecutive good pairs.
    pairs = np.array([r.pair for r in ok])
    jit = None
    if len(ok) >= 3:
        run = (np.diff(pairs[:-1]) == np.diff(pairs[1:])) & (np.diff(pairs[1:]) > 0)
        d2 = xyz[2:] - 2 * xyz[1:-1] + xyz[:-2]
        if run.any():
            jit = (np.sqrt(np.mean(d2[run] ** 2, 0)) / np.sqrt(6)).tolist()
    ms = np.array([r.ms for r in recs if r.mode == "track"])
    return {"frames": len(recs), "ok": len(ok), "flagged": len(recs) - len(ok),
            "flag_counts": dict(flags), "searches": sum(r.mode == "search" for r in recs),
            "lost_events": sum(r.mode == "lost" for r in recs),
            "jitter_m_xyz": jit,
            "track_ms_median": float(np.median(ms)) if len(ms) else None,
            "track_ms_p95": float(np.percentile(ms, 95)) if len(ms) else None,
            **_mirror_stats(recs),
            "flagged_stretches": _stretches(recs)}


def _stretches(recs, top=15):
    """The longest runs of consecutive flagged frames: when, how long, and the usual reasons."""
    runs, cur = [], []
    for r in recs + [None]:
        if r is not None and not r.ok:
            cur.append(r)
        elif cur:
            runs.append(cur)
            cur = []
    runs.sort(key=len, reverse=True)
    out = []
    for run in runs[:top]:
        c = Counter(f for r in run for f in r.flags)
        out.append({"from_s": round(run[0].t, 3), "to_s": round(run[-1].t, 3),
                    "frames": len(run), "pairs": [run[0].pair, run[-1].pair],
                    "flags": {k: v for k, v in c.most_common(4)}})
    return sorted(out, key=lambda d: d["from_s"])


def _mirror_stats(recs):
    """Mirror checks run, how many mirrors explained clearly less of the court (ratio inf), and
    the closest finite cost ratio (mirror / chosen; >= 1.5 passes)."""
    m = np.array([r.mirror_ratio for r in recs if not np.isnan(r.mirror_ratio)])
    finite = m[np.isfinite(m)]
    return {"mirror_checks": int(len(m)), "mirror_clearly_worse": int(np.sum(~np.isfinite(m))),
            "mirror_min_ratio": float(finite.min()) if len(finite) else None,
            "mirror_flagged": sum("mirror_ambiguous" in r.flags for r in recs)}


def main(argv=None):
    p = argparse.ArgumentParser(prog="courtloc")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("calib-rig", help="stereo extrinsics from court-line fits -> rig.json")
    s.add_argument("take")
    s.add_argument("--out", help="default: <take>/localize/rig.json")
    s.add_argument("--step", type=int, default=10, help="use every Nth pair")
    s.add_argument("--court", help="court.json from survey (default: regulation lines)")
    s = sub.add_parser("track", help="track the rig pose over a take")
    s.add_argument("take")
    s.add_argument("--rig", help="rig.json (default: <take>/localize/rig.json)")
    s.add_argument("--out", help="output directory (default: <take>/localize)")
    s.add_argument("--video", action="store_true", help="also write overlay.mp4")
    s.add_argument("--court", help="court.json from survey (default: regulation lines)")
    s.add_argument("--step", type=int, default=1,
                   help="track every Nth pair (e.g. 4 for ~30 Hz from 120 Hz footage)")
    s.add_argument("--no-corners", action="store_true",
                   help="fit the painted lines only, not the wall corners")
    s = sub.add_parser("play", help="robot position + ball tracking -> play.mp4, ball.csv")
    s.add_argument("take")
    s.add_argument("--rig", help="rig.json (default: <take>/localize/rig.json)")
    s.add_argument("--court", help="court.json from survey (default: regulation lines)")
    s.add_argument("--out", help="output directory (default: <take>/localize)")
    s.add_argument("--no-corners", action="store_true", help="fit the painted lines only")
    s.add_argument("--detector", help="the ball tracker's trained detector.pt (needs torch); "
                                      "default: motion blobs, no model")
    s.add_argument("--no-players", action="store_true",
                   help="with --detector: skip the player check (YOLO, the ball tracker's models/)")
    s.add_argument("--top-down", action="store_true", help="the flat court map, not the 3D view")
    s = sub.add_parser("squashbot-track",
                       help="SquashBot's ball tracking on both cameras -> cam0.pkl, cam1.pkl")
    s.add_argument("take")
    s.add_argument("--repo", required=True, help="a SquashBot checkout (github.com/srbteam/squashbot)")
    s.add_argument("--ckpt", default="checkpoints/wasb_squash_v3.pt", help="its detector checkpoint")
    s.add_argument("--start-s", type=float, required=True)
    s.add_argument("--end-s", type=float, required=True)
    s.add_argument("--device", default="cpu", help="cpu or cuda")
    s.add_argument("--out", help="default: <take>/squashbot")
    s = sub.add_parser("compose", help="robot position + the ball (SquashBot or balltrack) -> compose.mp4")
    s.add_argument("take")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--squashbot", nargs=2, metavar=("CAM0_PKL", "CAM1_PKL"),
                   help="tracks from squashbot-track")
    g.add_argument("--balltrack", help="a balltrack take of the same frames (detect, track, "
                                       "optionally fit already run), e.g. a paired subset")
    g.add_argument("--played", help="a `play --detector` output directory (with fit-ball's fit, if run)")
    s.add_argument("--segment", help="the balltrack take's segment")
    s.add_argument("--start-s", type=float, required=True)
    s.add_argument("--end-s", type=float, required=True)
    s.add_argument("--rig", help="rig.json (default: <take>/localize/rig.json)")
    s.add_argument("--court", help="court.json from survey (default: regulation lines)")
    s.add_argument("--out", help="output directory (default: <take>/localize)")
    s.add_argument("--no-corners", action="store_true", help="fit the painted lines only")
    s.add_argument("--top-down", action="store_true", help="the flat court map, not the 3D view")
    s.add_argument("--no-predictions", action="store_true",
                   help="don't draw --played's predictions.json (predict-ball) on the 3D panel")
    s = sub.add_parser("live", help="the real-time pipeline for a moving robot: pose + ball, "
                                    "searching small crops -> ball.csv, balltrack.json, live.json")
    s.add_argument("take")
    s.add_argument("--detector", required=True, help="the ball tracker's trained detector.pt")
    s.add_argument("--rig", help="rig.json (default: <take>/localize/rig.json)")
    s.add_argument("--court", help="court.json from survey (default: regulation lines)")
    s.add_argument("--out", help="output directory (default: <take>/localize/live)")
    s.add_argument("--no-corners", action="store_true", help="fit the painted lines only")
    s.add_argument("--no-players", action="store_true", help="skip the player check (YOLO)")
    s.add_argument("--batch", type=int, help="frames per network call (default 1; on a GPU 3-4 cuts "
                                             "the network's fixed cost per call, adding batch-1 frames of latency)")
    s = sub.add_parser("label-take", help="a stretch of moving footage made labellable with the "
                                          "ball tracker's tools (pick-frames, label)")
    s.add_argument("take")
    s.add_argument("--from-s", type=float, required=True)
    s.add_argument("--to-s", type=float, required=True)
    s.add_argument("--out", required=True, help="new take directory")
    s.add_argument("--detector", required=True, help="detector.pt for the live pipeline's guesses")
    s.add_argument("--rig", help="rig.json (default: <take>/localize/rig.json)")
    s.add_argument("--court", help="court.json from survey (default: regulation lines)")
    s.add_argument("--no-players", action="store_true")
    s.add_argument("--no-videos", action="store_true", help="skip the synced videos (not labelling by hand)")
    s = sub.add_parser("build-training", help="network inputs (warped, as live) at a label-take's labels")
    s.add_argument("take")
    s.add_argument("--labels", required=True, help="the label-take directory, labelled")
    s.add_argument("--out", required=True, help="directory for the .npz inputs")
    s.add_argument("--fit-labels", action="store_true", help="use fit-labels' labels (source fit) too, besides any clicked ones")
    s.add_argument("--every", type=int, default=1, help="keep ball labels on every Nth pair only (near-duplicates; look-alikes all kept)")
    s.add_argument("--rig", help="rig.json (default: <take>/localize/rig.json)")
    s.add_argument("--court", help="court.json from survey (default: regulation lines)")
    s = sub.add_parser("fit-labels", help="labels from the physics fit on a (no-videos) label-take")
    s.add_argument("take")
    s.add_argument("--labels", required=True, help="the label-take directory")
    s.add_argument("--split", default="train", help="train, or val for a held-out stretch")
    s = sub.add_parser("fit-ball", help="the ball tracker's physics fit on a `play --detector` ball")
    s.add_argument("take")
    s.add_argument("--played", required=True, help="the play output directory")
    s = sub.add_parser("drop-check", help="ball drops on marked spots as ground truth: the tracker's 3D "
                                          "error in cm, gravity (scale) and floor bounce, from a `live` output")
    s.add_argument("take")
    s.add_argument("--played", required=True, help="the live output directory")
    s.add_argument("--spots", help="the drops' spots in order, comma-separated (T, short_L, short_R, "
                                   "box_L/R_front_inner, box_L/R_back_inner); default: the nearest")
    s = sub.add_parser("label-packet", help="one self-contained .html of frames to hand-label (no repo "
                                            "needed to label), from a label-take")
    s.add_argument("take")
    s.add_argument("--labels", required=True, help="the label-take directory")
    s.add_argument("--out", required=True, help="the .html to write")
    s.add_argument("--n", type=int, default=400, help="about this many frame pairs")
    s = sub.add_parser("import-packet", help="a label packet's results_*.json into its label-take's labels")
    s.add_argument("take")
    s.add_argument("--labels", required=True, help="the label-take directory")
    s.add_argument("results", nargs="+")
    s = sub.add_parser("predict-ball", help="physics prediction of the ball's path, run causally on a "
                                            "`live` output, scored against its fit-ball")
    s.add_argument("take")
    s.add_argument("--played", required=True, help="the live output directory (after fit-ball)")
    s.add_argument("--params-from", nargs="*", default=[], metavar="FITTED_JSON",
                   help="other runs' fitted.json for the bounce values (default: --params)")
    s.add_argument("--params", default=str(Path(__file__).resolve().parents[1] / "config/2026-10-16/physics_params.json"),
                   help="saved bounce values (default: the Oct 16 take's)")
    s.add_argument("--rescore", action="store_true", help="score the saved predictions.json again (no rerun)")
    s = sub.add_parser("balltrack-take", help="a stretch where the robot is parked -> a balltrack take")
    s.add_argument("take")
    s.add_argument("--from-s", type=float, required=True)
    s.add_argument("--to-s", type=float, required=True)
    s.add_argument("--out", required=True, help="new take directory")
    s.add_argument("--segment", default="P", help="its segment name (default P)")
    s.add_argument("--rig", help="rig.json (default: <take>/localize/rig.json)")
    s.add_argument("--court", help="court.json from survey (default: regulation lines)")
    s = sub.add_parser("survey", help="measure this court's line positions -> court.json")
    s.add_argument("take", nargs="+", help="tracked takes (each needs localize/poses.csv)")
    s.add_argument("--rig", required=True, help="rig.json")
    s.add_argument("--out", required=True, help="court.json to write")
    s.add_argument("--frames", type=int, default=40, help="frames per take")
    s.add_argument("--base", help="court.json to start from (default: regulation)")
    s.add_argument("--free", help="comma-separated lines/corners to survey, or 'corners' "
                                  "(default: the painted lines); the rest stay as in --base")
    for s in sub.choices.values():
        s.add_argument("--start", type=int, default=0, help="first pair")
        s.add_argument("--stop", type=int, help="pair to stop before")
        s.add_argument("--calib-dir", help="dir of SN<serial>.conf (default: tracking/calib)")
    a = p.parse_args(argv)

    from .take import CALIB_DIR, Take
    if a.cmd == "survey":
        return _survey(a)
    take = Take(a.take, a.calib_dir or CALIB_DIR)
    out = Path(getattr(a, "out", None) or take.dir / "localize")
    if a.cmd == "calib-rig":
        from .calib import calibrate_rig
        rig, nominal, stats = calibrate_rig(take, a.start, a.stop, a.step,
                                            court=load_court(a.court) if a.court else None)
        path = Path(a.out) if a.out else out / "rig.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"take": take.name, "serials": [take.serial(0), take.serial(1)],
                                    "rig": rig.to_dict(), "nominal": nominal, "stats": stats},
                                   indent=1))
        print(json.dumps({"nominal": nominal, **stats}, indent=1))
        print(f"wrote {path}")
        return 0

    if a.cmd == "squashbot-track":
        from .compose import squashbot_track
        for path, n, det in squashbot_track(take, Path(a.repo).resolve(), Path(a.ckpt),
                                            a.start_s, a.end_s,
                                            Path(a.out) if a.out else take.dir / "squashbot",
                                            a.device):
            print(f"{path}: {n} samples, {det} detected")
        return 0
    if a.cmd == "live":
        from .live import run                     # (puts the ball tracker on the path)
        from balltrack.net.infer import NetDetector
        rig, nominal = load_rig(a.rig or out / "rig.json")
        players = None
        if not a.no_players:
            from balltrack.players import UltralyticsPlayers
            # LIVE_PLAYERS_DEVICE=cpu: the player detector on the CPU (on its helper thread then it
            # never waits for, or holds up, the ball network on the GPU)
            players = UltralyticsPlayers(device=os.environ.get("LIVE_PLAYERS_DEVICE") or None)
        rep = run(take, rig, nominal, load_court(a.court) if a.court else None,
                  Path(a.out) if a.out else out / "live", NetDetector(a.detector), a.start, a.stop,
                  players, corners=not a.no_corners, log=lambda m: print(m, file=sys.stderr), batch=a.batch)
        print(json.dumps(rep, indent=1))
        return 0
    if a.cmd == "fit-labels":
        from .fitlabels import fit_labels
        print(json.dumps(fit_labels(take, Path(a.labels), a.split, log=lambda m: print(m, file=sys.stderr)), indent=1))
        return 0
    if a.cmd in ("label-take", "build-training"):
        from . import labelling                      # (puts the ball tracker on the path)
        rig, nominal = load_rig(a.rig or out / "rig.json")
        crt = load_court(a.court) if a.court else None
        log = lambda m: print(m, file=sys.stderr)
        if a.cmd == "label-take":
            from balltrack.net.infer import NetDetector
            players = None
            if not a.no_players:
                from balltrack.players import UltralyticsPlayers
                players = UltralyticsPlayers()
            rep = labelling.label_take(take, rig, nominal, crt, a.from_s, a.to_s, Path(a.out),
                                       NetDetector(a.detector), players, log=log,
                                       videos=not a.no_videos)
            print(json.dumps(rep, indent=1))
        else:
            saved = labelling.build_training(take, rig, nominal, crt, Path(a.labels), Path(a.out), log=log,
                                             sources=("fit", "human") if a.fit_labels else ("human",), every=a.every)
            print(f"{len(saved)} inputs -> {a.out}")
        return 0
    if a.cmd == "fit-ball":
        from .ballfit import fit_ball
        rep = fit_ball(take, Path(a.played), log=lambda m: print(m, file=sys.stderr))
        print(json.dumps(rep, indent=1))
        print(f"wrote {Path(a.played) / 'fitted.json'}")
        return 0
    if a.cmd == "drop-check":
        from .drops import drop_check
        drop_check(Path(a.played), a.spots.split(",") if a.spots else None, log=lambda m: print(m, file=sys.stderr))
        print(f"wrote {Path(a.played) / 'drops.json'}")
        return 0
    if a.cmd == "label-packet":
        from .packet import build_packet
        build_packet(take, Path(a.labels), Path(a.out), a.n, log=lambda m: print(m, file=sys.stderr))
        return 0
    if a.cmd == "import-packet":
        from .packet import import_packet
        import_packet(Path(a.labels), a.results, log=lambda m: print(m, file=sys.stderr))
        return 0
    if a.cmd == "predict-ball":
        from .predictball import predict_ball
        predict_ball(take, Path(a.played), a.params_from, log=lambda m: print(m, file=sys.stderr), rescore=a.rescore, params_path=a.params)
        print(f"wrote {Path(a.played) / 'predictions.json'} and {Path(a.played) / 'prediction_score.json'}")
        return 0
    if a.cmd == "balltrack-take":
        from .balltake import balltrack_take
        rig, nominal = load_rig(a.rig or out / "rig.json")
        rep = balltrack_take(take, rig, nominal, load_court(a.court) if a.court else None,
                             a.from_s, a.to_s, Path(a.out), a.segment,
                             log=lambda m: print(m, file=sys.stderr))
        print(json.dumps(rep, indent=1))
        return 0
    if a.cmd == "compose":
        from .compose import main as compose_main
        rig, nominal = load_rig(a.rig or out / "rig.json")
        return compose_main(a, take, rig, nominal, load_court(a.court) if a.court else None, out)
    if a.cmd == "play":
        from .play import main as play_main
        rig, nominal = load_rig(a.rig or out / "rig.json")
        return play_main(a, take, rig, nominal, load_court(a.court) if a.court else None, out)

    from .calib import masks_for
    from .track import Tracker
    rig, nominal = load_rig(a.rig or out / "rig.json")
    crt = load_court(a.court) if a.court else None
    out.mkdir(parents=True, exist_ok=True)
    lenses = [take.lens(0), take.lens(1)]
    trk = Tracker(lenses, rig, masks_for(take), nominal, court=crt, corners=not a.no_corners)
    writer = None
    if a.video:
        import cv2
        from .render import CourtPanel, frame
        panel = CourtPanel()
        writer = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 VIDEO_FPS, (1920 + CourtPanel.W, 600))
        next_t = None
    recs = []
    with open(out / "poses.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for pair, a0, a1 in take.frames(a.start, a.stop, a.step):
            r = trk.step(pair, take.pair_time(pair), [a0, a1])
            recs.append(r)
            w.writerow(_row(r))
            if writer is not None:
                panel.update(r)
                # Sample by timestamp so the video plays in real time (pairs aren't evenly
                # spaced: each camera drops frames).
                if next_t is None or r.t >= next_t:
                    writer.write(frame([a0, a1], lenses, rig, r, crt, panel.image(r)))
                    next_t = (next_t or r.t) + 1 / VIDEO_FPS
                    next_t = max(next_t, r.t)
            if pair % 500 == 0:
                print(f"pair {pair}/{len(take.pairs)}: {'ok' if r.ok else r.flags} "
                      f"X={r.xyz[0]:.2f} Z={r.xyz[2]:.2f} yaw={r.yaw:.1f}", file=sys.stderr)
    if writer is not None:
        writer.release()
    summary = summarize(recs)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    from .render import trajectory
    trajectory(recs, out / "trajectory.png")
    print(json.dumps(summary, indent=1))
    return 0

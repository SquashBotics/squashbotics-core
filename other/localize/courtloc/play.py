"""Robot and ball together: the localizer's pose and the ball tracker's ball for every frame
pair, in one video (`python -m courtloc play`).

Frames are read in order and localized as they come. The ball finder needs frames on both
sides of the one it works on (it differences against neighbours), so it runs HALF frames
behind; the video follows the ball finder.
"""
import csv
import json
import sys
from collections import deque

import cv2

from .ball import HALF, BallFinder
from .calib import masks_for
from .render import CourtPanel, frame
from .track import Tracker

VIDEO_FPS = 30
TRAIL_PX_FRAMES = 30          # ball pixel trail drawn in the camera views (frames at ~120 Hz)
BALL_FIELDS = ["pair", "t", "seen", "x", "y", "z", "u0", "v0", "u1", "v1", "track", "value"]


def play(take, rig, nominal, crt, out, start=0, stop=None, corners=True, log=print, net=None,
         players=None):
    lenses = [take.lens(0), take.lens(1)]
    masks = masks_for(take)
    trk = Tracker(lenses, rig, masks, nominal, court=crt, corners=corners)
    finder = BallFinder(lenses, rig, masks, net, players)
    panel = CourtPanel()
    out.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out / "play.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS,
                             (1920 + CourtPanel.W, 600))
    buf = deque()                                  # (pair, t, imgs, record), centre = ball frame
    px_trail = [deque(maxlen=TRAIL_PX_FRAMES), deque(maxlen=TRAIL_PX_FRAMES)]
    next_t, n, seen = None, 0, 0
    fh = open(out / "ball.csv", "w", newline="")
    w = csv.DictWriter(fh, BALL_FIELDS)
    w.writeheader()

    def ball_step(i):
        nonlocal next_t, n, seen
        pair, t, imgs, rec = buf[i]
        window = {}
        for o in (0, *finder.offsets()):
            j = i + o
            if 0 <= j < len(buf) and buf[j][0] == pair + o:
                r = buf[j][3]
                window[o] = (buf[j][2], (r.R, r.t_vec) if r.R is not None else None)
        ball, _ = finder.step(pair, window)
        n += 1
        row = {"pair": pair, "t": f"{t:.4f}", "seen": int(ball is not None)}
        if ball is not None:
            seen += 1
            x, y, z = ball["X"]
            row.update(x=f"{x:.4f}", y=f"{y:.4f}", z=f"{z:.4f}", u0=f"{ball['cam0'][0]:.1f}",
                       v0=f"{ball['cam0'][1]:.1f}", u1=f"{ball['cam1'][0]:.1f}",
                       v1=f"{ball['cam1'][1]:.1f}", track=ball["track"],
                       value=f"{ball['value']:.3f}")
        w.writerow(row)
        for c in (0, 1):
            px_trail[c].append(None if ball is None else ball[f"cam{c}"])
        panel.update(rec)
        panel.update_ball(t, None if ball is None else ball["X"])
        if next_t is None or t >= next_t:
            writer.write(frame(imgs, lenses, rig, rec, crt, panel.image(rec),
                               ball_px=[list(px_trail[0]), list(px_trail[1])]))
            next_t = max((next_t or t) + 1 / VIDEO_FPS, t)
        if pair % 600 == 0:
            log(f"pair {pair}: robot {'ok' if rec.ok else rec.flags}, ball seen {seen}/{n}")

    try:
        for pair, a0, a1 in take.frames(start, stop):
            buf.append((pair, take.pair_time(pair), [a0, a1], trk.step(pair, take.pair_time(pair), [a0, a1])))
            if len(buf) == 2 * HALF + 1:
                ball_step(HALF)
                buf.popleft()
        for i in range(HALF, len(buf)):           # the last few frames, with what's left
            ball_step(i)
    finally:
        writer.release()
        fh.close()
    summary = {"frames": n, "ball_seen": seen}
    (out / "play_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(a, take, rig, nominal, crt, out):
    net = players = None
    if a.detector:
        from balltrack.net.infer import NetDetector       # needs torch (the tracking package)
        net = NetDetector(a.detector)
        if not a.no_players:
            from balltrack.players import UltralyticsPlayers   # its models/yolo11s-*.pt
            players = UltralyticsPlayers()
    s = play(take, rig, nominal, crt, out, a.start, a.stop, corners=not a.no_corners,
             log=lambda m: print(m, file=sys.stderr), net=net, players=players)
    print(json.dumps(s, indent=1))
    print(f"wrote {out / 'play.mp4'} and {out / 'ball.csv'}")
    return 0

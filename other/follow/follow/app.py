"""Live: Mac webcam -> find the target -> the drive command the robot would get. Nothing is sent.

    uv run python -m follow            # the printed ArUco marker (DICT_4X4_50 id 0), camera 0
    uv run python -m follow --target ball
    uv run python -m follow --jetson       # the Jetson's camera 1 stream, over the USB cable

Keys: t = this size is the distance to keep, c = clear it, + / - = speed cap, q = quit.
"""
import argparse
import time

import cv2

from .camera import LatestFrame
from .control import Controller, Settings, format_cmd
from .detect import Tracker
from .marker import MarkerTracker

GREEN, RED, YELLOW, GREY = (0, 220, 0), (0, 0, 255), (0, 220, 255), (160, 160, 160)


def annotate(frame, det, window, target, cmd, cap, fps):
    """The frame with the ball, search window, size vs target and the command drawn on a copy."""
    out = frame.copy()
    H, W = out.shape[:2]
    if window is not None:
        x0, y0, x1, y1 = (int(v) for v in window)
        cv2.rectangle(out, (x0, y0), (x1, y1), GREY, 1)
    if det is not None:
        cv2.circle(out, (int(det.cx), int(det.cy)), int(det.d / 2) + 3, GREEN, 2, cv2.LINE_AA)
        cv2.putText(out, f"{det.d:.0f} px", (int(det.cx + det.d / 2 + 8), int(det.cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
    cv2.line(out, (W // 2, 0), (W // 2, H), GREY, 1)
    moving = cmd != (0, 0, 0)
    if target is None:
        msg, col = "no target size: hold it at the distance to keep and press t", YELLOW
    elif det is None:
        msg, col = "STOP (target lost)", RED
    else:
        ratio = det.d / target
        msg = f"size {det.d:.0f} / target {target:.0f} px ({ratio:.2f}x)"
        col = GREEN
        bw = int(min(2.0, ratio) / 2.0 * 300)
        cv2.rectangle(out, (20, H - 70), (320, H - 50), GREY, 1)
        cv2.rectangle(out, (20, H - 70), (20 + bw, H - 50), col, -1)
        cv2.line(out, (170, H - 75), (170, H - 45), (255, 255, 255), 2)
    cv2.putText(out, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    cv2.putText(out, f"would send: {format_cmd(cmd)}" + ("" if moving else "  (stopped)"), (20, H - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN if moving else RED, 2)
    cv2.putText(out, f"cap {cap}%  {fps:.0f} fps  [t]arget [c]lear [+/-] cap [q]uit", (W - 560, H - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1)
    return out


def _display(frame, det, window, target, cmd, cap, fps):
    """Small frames (the Jetson's 640x400 stream) are enlarged for display only; detection and
    control use the original pixels, so the target size stays in stream pixels."""
    k = 2 if frame.shape[1] < 1000 else 1
    if k == 1:
        return annotate(frame, det, window, target, cmd, cap, fps)
    big = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
    sd = None if det is None else type(det)(det.cx * k, det.cy * k, det.d * k, det.raw)
    sw = None if window is None else tuple(v * k for v in window)
    return annotate(big, sd, sw, None if target is None else target * k, cmd, cap, fps)


def run(cam, tracker=None, show=True, keys=None, clock=None, settings=None):
    """Main loop over any frame source with .read(); returns the per-frame log."""
    tracker, ctrl = tracker or MarkerTracker(), Controller(settings or Settings())
    log, i, t_prev, fps = [], 0, None, 0.0
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        t = clock(i) if clock else time.monotonic()
        if frame is None:                        # live stream: no new frame right now
            cmd = ctrl.update(None, t)
            log.append({"t": t, "found": False, "d": None, "cx": None, "cmd": cmd, "no_video": True})
            if show and cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue
        if t_prev is not None and t > t_prev:
            fps = 0.9 * fps + 0.1 / (t - t_prev) if fps else 1 / (t - t_prev)
        t_prev = t
        det = tracker.update(frame)
        cmd = ctrl.update((det.cx, det.d, frame.shape[1]) if det else None, t)
        log.append({"t": t, "found": det is not None, "d": det.d if det else None,
                    "cx": det.cx if det else None, "cmd": cmd})
        if show:
            cv2.imshow("follow", _display(frame, det, tracker.window, ctrl.target, cmd, ctrl.s.cap, fps))
            k = cv2.waitKey(1) & 0xFF
        else:
            k = keys(i) if keys else -1
        if k == ord("q"):
            break
        if k == ord("t") and det is not None:
            ctrl.set_target(det.d)
        elif k == ord("c"):
            ctrl.clear()
        elif k in (ord("+"), ord("=")):
            ctrl.s.cap = min(100, ctrl.s.cap + 5)
        elif k == ord("-"):
            ctrl.s.cap = max(5, ctrl.s.cap - 5)
        i += 1
    if show:
        cv2.destroyAllWindows()
    return log


JETSON = "http://192.168.55.1:8080/cam%d"


def open_source(src, width=1280, height=720):
    """A newest-frame reader for a webcam index ("0") or a stream URL (reconnects if it drops)."""
    if str(src).isdigit():
        cam = cv2.VideoCapture(int(src))
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not cam.isOpened():
            raise SystemExit("couldn't open the camera: allow camera access for the terminal in "
                             "System Settings > Privacy & Security > Camera, then try again")
        return LatestFrame(cam)
    return LatestFrame(cv2.VideoCapture(src), timeout=0.2, reopen=lambda: cv2.VideoCapture(src))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", type=int, default=0, help="Mac webcam index")
    ap.add_argument("--jetson", nargs="?", type=int, const=1, default=None, metavar="CAM",
                    help="use the Jetson's camera stream instead (default camera 1)")
    ap.add_argument("--url", help="any MJPEG stream URL instead")
    ap.add_argument("--target", choices=("marker", "ball"), default="marker")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args(argv)
    src = a.url or (JETSON % a.jetson if a.jetson is not None else str(a.camera))
    cam = open_source(src, a.width, a.height)     # always the newest frame: no queue building up
    try:
        run(cam, MarkerTracker() if a.target == "marker" else Tracker())
    finally:
        cam.release()

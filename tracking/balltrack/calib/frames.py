"""Frame access via ffmpeg, player-free median backgrounds, and rig-stability shifts."""
import subprocess

import cv2
import numpy as np

from ..camera import SVGA


def _probe(video, *args):
    return subprocess.run(["ffprobe", "-v", "error", *args, "-of", "csv=p=0", str(video)],
                          check=True, capture_output=True, text=True).stdout.split()


def video_duration(video):
    """Seconds from the first to the last frame's pts.

    The container's `duration` field isn't reliable: mkvmerge writes the length, ffmpeg writes
    the end timestamp when the first pts is offset. So seek to the end and read the last pts.
    """
    start = float(_probe(video, "-show_entries", "format=start_time")[0])
    last = float(_probe(video, "-read_intervals", "99999999", "-select_streams", "v:0",
                        "-show_entries", "packet=pts_time")[-1])
    return last - start


def read_frame_at(video, t_s, size=SVGA):
    """BGR frame at t_s seconds after the video's first frame (input -ss is start-relative)."""
    w, h = size
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t_s:.4f}", "-i", str(video), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True)
    if r.returncode != 0 or len(r.stdout) != w * h * 3:
        raise RuntimeError(f"{video}: no frame at {t_s:.3f}s "
                           f"(got {len(r.stdout)} bytes; {r.stderr.decode(errors='replace').strip()[:300]})")
    return np.frombuffer(r.stdout, np.uint8).reshape(h, w, 3).copy()


def median_stack(frames):
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def median_background(video, t0, t1, n):
    """Per-pixel median of n frames evenly spaced over [t0, t1): removes moving players."""
    ts = np.linspace(t0, t1, n, endpoint=False)
    return median_stack([read_frame_at(video, t) for t in ts])


def _edges(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    h, w = mag.shape
    # Central crop: the lens vignette is fixed to the camera and would pull the estimate to 0.
    return np.ascontiguousarray(mag[h // 5: h - h // 5, w // 5: w - w // 5])


def image_shift(a, b):
    """(dx, dy) px such that b ≈ a translated by (dx, dy), from edge-image phase correlation."""
    ea, eb = _edges(a), _edges(b)
    win = cv2.createHanningWindow(ea.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ea, eb, win)
    return float(dx), float(dy)

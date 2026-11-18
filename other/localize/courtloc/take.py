"""A recorded take: cam0.mkv / cam1.mkv, per-frame timestamps, info.json with serials.

The cameras aren't frame-locked and each drops frames on its own, so frames are paired by
timestamp: mutual nearest neighbours within half a frame period (as tracking/sync_frames.py).
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .camera import Lens, load_factory_conf

CAMS = ("cam0", "cam1")
REPO = Path(__file__).resolve().parents[3]
CALIB_DIR = Path(__import__("os").environ.get("COURTLOC_CALIB", REPO / "tracking" / "calib"))   # lens confs (SN<serial>.conf)


def _times(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["frame"]) for r in rows] != list(range(len(rows))):
        raise ValueError(f"{path}: frame column isn't 0..N-1")
    return np.array([int(r["pts_ns_from_take_start"]) for r in rows], np.int64)


def pair_frames(t0, t1, tol_ns):
    """(i, j) index pairs: mutual nearest neighbours in time, at most tol_ns apart."""
    j = np.clip(np.searchsorted(t1, t0), 1, len(t1) - 1)
    n01 = np.where(np.abs(t1[j - 1] - t0) <= np.abs(t1[j] - t0), j - 1, j)
    i = np.clip(np.searchsorted(t0, t1), 1, len(t0) - 1)
    n10 = np.where(np.abs(t0[i - 1] - t1) <= np.abs(t0[i] - t1), i - 1, i)
    a = np.arange(len(t0))
    keep = (n10[n01] == a) & (np.abs(t1[n01] - t0) <= tol_ns)
    return np.stack([a[keep], n01[keep]], 1)


class Take:
    def __init__(self, path, calib_dir=CALIB_DIR):
        self.dir = Path(path)
        self.info = json.loads((self.dir / "info.json").read_text())
        self.calib_dir = Path(calib_dir)
        self.times = [_times(self.dir / f"{c}_timestamps.csv") for c in CAMS]
        period = self.info.get("sync", {}).get("frame_period_ms", 1000 / 120) * 1e6
        self.pairs = pair_frames(self.times[0], self.times[1], period / 2)

    @property
    def name(self):
        return self.dir.name

    def serial(self, k):
        return str(self.info["cameras"][str(k)]["serial"])

    def lens(self, k):
        return Lens(*load_factory_conf(self.calib_dir / f"SN{self.serial(k)}.conf"))

    def pair_time(self, p):
        """Seconds from take start of pair p (the mean of its two frames' timestamps)."""
        i, j = self.pairs[p]
        return float(self.times[0][i] + self.times[1][j]) / 2e9

    def frames(self, start=0, stop=None, step=1):
        """Yield (pair index, cam0 image, cam1 image) for pairs start, start+step, ... < stop.

        Decodes both videos from the beginning (seeking in MJPEG .mkv isn't frame-accurate);
        frames without a partner, or not asked for, are grabbed but never converted.
        """
        stop = len(self.pairs) if stop is None else min(stop, len(self.pairs))
        caps = [cv2.VideoCapture(str(self.dir / f"{c}.mkv")) for c in CAMS]
        pos = [0, 0]
        try:
            for p in range(start, stop, step):
                imgs = []
                for k in (0, 1):
                    target = int(self.pairs[p, k])
                    while pos[k] < target:
                        if not caps[k].grab():
                            return
                        pos[k] += 1
                    ok, img = caps[k].read()
                    if not ok:
                        return
                    pos[k] += 1
                    imgs.append(img)
                yield p, imgs[0], imgs[1]
        finally:
            for c in caps:
                c.release()

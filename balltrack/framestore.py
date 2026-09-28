"""Random access to the JPEG frames of an MJPEG .mkv by frame index.

For the synced videos, frame index == pair index. The index (byte offset, size and pts of every
frame) is built once with ffprobe and cached as .npz, keyed on the video's size and mtime.
Each frame's bytes are a complete JPEG, usable by cv2.imdecode or a browser as-is.
"""
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _build_index(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,size,pos", "-of", "compact=p=0", str(video)],
        check=True, capture_output=True, text=True).stdout
    rows = [dict(kv.split("=", 1) for kv in line.split("|")) for line in out.split()]
    n = len(rows)
    off, size, pts = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.float64)
    fd = os.open(video, os.O_RDONLY)
    try:
        for i, r in enumerate(rows):
            pos, size[i], pts[i] = int(r["pos"]), int(r["size"]), float(r["pts_time"])
            # `pos` is the Matroska block header; the JPEG starts at its SOI marker.
            j = os.pread(fd, 32, pos).find(b"\xff\xd8")
            if j < 0:
                raise ValueError(f"{video}: frame {i} at byte {pos} has no JPEG start marker")
            off[i] = pos + j
    finally:
        os.close(fd)
    return off, size, pts


class FrameStore:
    def __init__(self, video, cache=None):
        self.video = Path(video)
        st = self.video.stat()
        key = np.array([st.st_size, st.st_mtime_ns], np.int64)
        loaded = None
        if cache is not None and Path(cache).is_file():
            z = np.load(cache)
            if np.array_equal(z["key"], key):
                loaded = z["off"], z["size"], z["pts"]
        if loaded is None:
            loaded = _build_index(self.video)
            if cache is not None:
                Path(cache).parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, off=loaded[0], size=loaded[1], pts=loaded[2], key=key)
        self._off, self._size, pts = loaded
        self._t = pts - pts[0]
        self._fd = os.open(self.video, os.O_RDONLY)     # pread is thread-safe: no shared offset

    def __len__(self):
        return len(self._off)

    def __del__(self):
        fd = getattr(self, "_fd", None)
        if fd is not None:
            os.close(fd)

    def jpeg(self, k):
        if not 0 <= k < len(self):
            raise IndexError(f"frame {k} out of range 0..{len(self) - 1}")
        return os.pread(self._fd, int(self._size[k]), int(self._off[k]))

    def frame(self, k):
        return cv2.imdecode(np.frombuffer(self.jpeg(k), np.uint8), cv2.IMREAD_COLOR)

    def t(self, k):
        return float(self._t[k])

    def index_at(self, t):
        """First frame at or after t seconds (clipped to the video)."""
        return int(np.clip(np.searchsorted(self._t, t - 1e-6), 0, len(self) - 1))

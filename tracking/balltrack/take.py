"""File layout of one recorded take and its tracking outputs.

A take can be split into named segments (the rig was moved mid-take), defined in
`track/segments.json` as {"B": {"t0": 63.0, "t1": 307.0}, ...}: seconds from the start of the
synced videos. With a segment, outputs go under `track/<segment>/`; without, under `track/`.
"""
import json
from pathlib import Path

from .calib.frames import video_duration
from .camera import load_cameras, load_factory_conf

CAMS = ("cam0", "cam1")
REPO = Path(__file__).resolve().parents[1]


class Take:
    def __init__(self, path, segment=None):
        self.dir = Path(path)
        for p in [self.dir / "info.json", *(self.video(c) for c in CAMS)]:
            if not p.is_file():
                raise FileNotFoundError(f"missing {p}")
        self.info = json.loads((self.dir / "info.json").read_text())
        self.segment = segment
        if segment is not None and segment not in self.segments():
            raise ValueError(f"unknown segment {segment!r}; defined in {self.segments_path}: "
                             f"{sorted(self.segments())}")
        self._frames = {}

    @property
    def segments_path(self):
        return self.dir / "track" / "segments.json"

    def segments(self):
        return json.loads(self.segments_path.read_text()) if self.segments_path.is_file() else {}

    def time_range(self):
        """(t0, t1) seconds to use: the segment's, or the whole take (shorter camera)."""
        if self.segment is not None:
            s = self.segments()[self.segment]
            return float(s["t0"]), float(s["t1"])
        return 0.0, min(video_duration(self.video(c)) for c in CAMS)

    def video(self, cam):
        return self.dir / f"{cam}_synced.mkv"

    @property
    def track_dir(self):
        d = self.dir / "track"
        d.mkdir(exist_ok=True)
        return d

    @property
    def out_dir(self):
        d = self.track_dir / self.segment if self.segment is not None else self.track_dir
        d.mkdir(exist_ok=True)
        return d

    @property
    def calib_dir(self):
        d = self.out_dir / "calib"
        d.mkdir(exist_ok=True)
        return d

    def median_path(self, cam):
        return self.calib_dir / f"{cam}_median.png"

    @property
    def clicks_path(self):
        return self.calib_dir / "clicks.json"

    @property
    def cameras_path(self):
        return self.out_dir / "cameras.json"

    def serial(self, cam):
        return str(self.info["cameras"][cam.removeprefix("cam")]["serial"])

    def intrinsics(self, cam):
        return load_factory_conf(REPO / "calib" / f"SN{self.serial(cam)}.conf")

    def frames(self, cam):
        if cam not in self._frames:
            from .framestore import FrameStore
            cache = self.track_dir / "cache" / f"{cam}_index.npz"
            self._frames[cam] = FrameStore(self.video(cam), cache)
        return self._frames[cam]

    def pair_range(self):
        """(k0, k1) half-open pair indices covering time_range()."""
        t0, t1 = self.time_range()
        fs = self.frames("cam0")
        k1 = len(fs) if t1 >= fs.t(len(fs) - 1) else fs.index_at(t1)
        return fs.index_at(t0), k1

    def pair_times(self):
        """Capture times (s) per pair index: {"cam0", "cam1", "mid"}, from synced_frames.csv
        (each camera's own timestamp; they differ by about +-2 ms). Without that file, all three
        are the synced video's pts."""
        import numpy as np
        path = self.dir / "synced_frames.csv"
        if path.is_file():
            with path.open() as f:
                cols = f.readline().strip().split(",")
            d = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
            col = lambda name: d[:, cols.index(name)] / 1e9
            return {"cam0": col("cam0_ns"), "cam1": col("cam1_ns"), "mid": col("mid_ns")}
        fs = self.frames("cam0")
        t = np.array([fs.t(k) for k in range(len(fs))])
        return {"cam0": t, "cam1": t.copy(), "mid": t.copy()}

    def cameras(self):
        if not self.cameras_path.is_file():
            raise FileNotFoundError(f"missing {self.cameras_path}: run calib-solve first")
        return load_cameras(self.cameras_path)

    @property
    def labels_dir(self):
        d = self.out_dir / "labels"
        d.mkdir(exist_ok=True)
        return d

    def load_clicks(self):
        clicks = {c: {} for c in CAMS}
        if self.clicks_path.is_file():
            clicks.update(json.loads(self.clicks_path.read_text()))
        return clicks

    def save_clicks(self, clicks):
        tmp = self.clicks_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(clicks, indent=1))
        tmp.replace(self.clicks_path)

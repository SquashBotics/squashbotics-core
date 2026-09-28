"""File layout of one recorded take and its tracking outputs."""
import json
from pathlib import Path

from .camera import load_factory_conf

CAMS = ("cam0", "cam1")
REPO = Path(__file__).resolve().parents[1]


class Take:
    def __init__(self, path):
        self.dir = Path(path)
        for p in [self.dir / "info.json", *(self.video(c) for c in CAMS)]:
            if not p.is_file():
                raise FileNotFoundError(f"missing {p}")
        self.info = json.loads((self.dir / "info.json").read_text())

    def video(self, cam):
        return self.dir / f"{cam}_synced.mkv"

    @property
    def track_dir(self):
        d = self.dir / "track"
        d.mkdir(exist_ok=True)
        return d

    @property
    def calib_dir(self):
        d = self.track_dir / "calib"
        d.mkdir(exist_ok=True)
        return d

    def median_path(self, cam):
        return self.calib_dir / f"{cam}_median.png"

    @property
    def clicks_path(self):
        return self.calib_dir / "clicks.json"

    @property
    def cameras_path(self):
        return self.track_dir / "cameras.json"

    def serial(self, cam):
        return str(self.info["cameras"][cam.removeprefix("cam")]["serial"])

    def intrinsics(self, cam):
        return load_factory_conf(REPO / "calib" / f"SN{self.serial(cam)}.conf")

    def load_clicks(self):
        clicks = {c: {} for c in CAMS}
        if self.clicks_path.is_file():
            clicks.update(json.loads(self.clicks_path.read_text()))
        return clicks

    def save_clicks(self, clicks):
        tmp = self.clicks_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(clicks, indent=1))
        tmp.replace(self.clicks_path)

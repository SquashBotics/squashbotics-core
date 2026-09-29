"""Players and rackets per frame (pose keypoints, body/racket outlines), cached per take.

The model sits behind one small interface, `detect(frame) -> FramePlayers`, so it can be
swapped. The current implementation uses Ultralytics YOLO11 pose + segmentation, which is
AGPL-licensed: replace it with a permissively licensed model before any commercial release.
"""
import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from .take import REPO

POSE_WEIGHTS = REPO / "models" / "yolo11s-pose.pt"
SEG_WEIGHTS = REPO / "models" / "yolo11s-seg.pt"
PERSON, RACKET = 0, 38          # COCO classes: person, tennis racket
SAVE_EVERY = 500


@dataclass
class Person:
    box: list                    # [x0, y0, x1, y1] px
    keypoints: list              # 17 x [u, v, conf], COCO order
    polygon: list | None = None  # body outline [[u, v], ...]


@dataclass
class Racket:
    box: list
    conf: float
    polygon: list | None = None


@dataclass
class FramePlayers:
    people: list = field(default_factory=list)
    rackets: list = field(default_factory=list)

    def to_json(self):
        return {"people": [vars(p) for p in self.people], "rackets": [vars(r) for r in self.rackets]}

    @classmethod
    def from_json(cls, d):
        return cls([Person(**p) for p in d["people"]], [Racket(**r) for r in d["rackets"]])


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def _poly(xy, eps=1.5):
    pts = np.asarray(xy, np.float32).reshape(-1, 1, 2)
    if len(pts) < 3:
        return None
    return cv2.approxPolyDP(pts, eps, True).reshape(-1, 2).round(1).tolist()


class UltralyticsPlayers:
    def __init__(self, pose=POSE_WEIGHTS, seg=SEG_WEIGHTS, device=None, conf=0.3):
        import torch
        from ultralytics import YOLO
        self.pose, self.seg = YOLO(str(pose)), YOLO(str(seg))
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.conf = conf

    def detect(self, frame):
        rp = self.pose(frame, verbose=False, device=self.device, conf=self.conf)[0]
        rs = self.seg(frame, verbose=False, device=self.device, conf=self.conf,
                      classes=[PERSON, RACKET])[0]
        people = []
        if rp.boxes is not None and len(rp.boxes):
            kps = rp.keypoints.data.cpu().numpy()
            for b, k in zip(rp.boxes.xyxy.cpu().numpy(), kps):
                people.append(Person(b.round(1).tolist(), k.round(2).tolist()))
        rackets = []
        if rs.boxes is not None and len(rs.boxes):
            polys = rs.masks.xy if rs.masks is not None else [None] * len(rs.boxes)
            for b, c, cf, xy in zip(rs.boxes.xyxy.cpu().numpy(), rs.boxes.cls.cpu().numpy(),
                                    rs.boxes.conf.cpu().numpy(), polys):
                poly = _poly(xy) if xy is not None else None
                box = b.round(1).tolist()
                if int(c) == RACKET:
                    rackets.append(Racket(box, float(cf), poly))
                    continue
                best = max(people, key=lambda p: _iou(p.box, box), default=None)
                if best is not None and _iou(best.box, box) > 0.5:
                    best.polygon = best.polygon or poly
                else:                                  # outline without a skeleton
                    people.append(Person(box, [[0.0, 0.0, 0.0]] * 17, poly))
        return FramePlayers(people, rackets)


def _save(path, cache):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(path)


def players_for(take, cam, pairs, detector=None):
    """FramePlayers for each pair, from track/players/<cam>.json; detects only uncached pairs."""
    path = take.track_dir / "players" / f"{cam}.json"
    cache = json.loads(path.read_text()) if path.is_file() else {}
    missing = [k for k in pairs if str(k) not in cache]
    if missing:
        detector = detector or UltralyticsPlayers()
        fs = take.frames(cam)
        for i, k in enumerate(missing, 1):
            cache[str(k)] = detector.detect(fs.frame(k)).to_json()
            if i % SAVE_EVERY == 0 or i == len(missing):
                _save(path, cache)
    return {k: FramePlayers.from_json(cache[str(k)]) for k in pairs}

# Player-Aware Candidate Rejection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop ball guesses landing on players (shoes, clothing, limbs, rackets). Detect people
and rackets in both cameras, build 3D bodies, and multiply each stereo candidate's ball score by a
factor that is tiny on a body and softer on a racket. Then measure the effect on held-out labels,
count teleports over a minute of play, and render a video.

**Architecture:**
- `players.py` runs one model pair per frame and caches the results per take. It is the only
  model-specific code.
- `bodies.py` pairs people across cameras, triangulates their joints into capsules, and scores a
  3D point (`ball_factor`).
- `rerank.pick_suggestion` gains an `adjust` hook, and `bootstrap.suggest` builds the scene per
  frame when given players.
- `detect/run.py` adds range detection (resumable), a teleport count and a held-out comparison.
- `viz/render.py` turns detections into a video with a 3D court and player overlays.

**Tech Stack:** Python 3.12, NumPy, OpenCV 5 (headless), PyTorch, Ultralytics 8.4 (YOLO11s pose
and segmentation; weights in `models/`), pytest, ffmpeg.

**Spec:** `docs/superpowers/specs/2026-09-28-ball-3d-tracking-design.md`, section 3b.

## Global Constraints

- Constants, exactly as in spec 3b:
  - keypoint confidence 0.3
  - person pairing: median reprojection error ≤ 10 px over ≥ 4 joints
  - body capsule radii 0.10–0.22 m; foot capsule 0.15 m; racket capsule 0.22 m
  - `BODY_NEAR` 0.15, `BODY_FAR` 0.40, `BODY_FACTOR` 0.02, `RACKET_FACTOR` 0.3
  - `LOOSE_FACTOR` 0.05, `LOOSE_MARGIN` 4 px
  - teleport step 0.8 m
- Only `balltrack/players.py` imports ultralytics, and it does so lazily inside
  `UltralyticsPlayers`. Tests never need the real model, except one integration test that skips
  when the weights are missing.
- The player cache lives per take, not per segment: `track/players/cam{0,1}.json`, keyed by pair.
- Never `rm -rf`. Take paths contain spaces; subprocesses use list arguments.

## Review Focus

1. **A ball flying in front of a player** overlaps them in 2D but must not be penalised. Covered
   by `test_ball_in_front_of_player_is_not_penalised` (Task 2).
2. **A person seen by only one camera** (half out of view) still gets their outline respected.
   Covered by `test_loose_person_2d_fallback` (Task 2).
3. **A frame with no people or no rackets** must give factor 1, not crash. Covered by
   `test_empty_scene_is_neutral` (Task 2).
4. **Interrupting range detection** must keep finished batches and resume. Covered by
   `test_detect_range_resumes` (Task 4).
5. **Running without a trained re-ranker** must stop with a clear message. Covered by
   `test_cli_detect_without_reranker` (Task 4).

---

### Task 1: Player detection + cache

**Files:**
- Create: `balltrack/players.py`, `tests/test_players.py`
- Already done (dependency): `pyproject.toml` (ultralytics plus the `[tool.uv]` override that
  drops `opencv-python`), `uv.lock`

**Interfaces:**
- Produces:
  - dataclasses:
    - `Person(box, keypoints, polygon=None)`: keypoints are 17 × `[u, v, conf]`
    - `Racket(box, conf, polygon=None)`
    - `FramePlayers(people, rackets)` with `.to_json()` and `FramePlayers.from_json(d)`
  - `UltralyticsPlayers(pose=POSE_WEIGHTS, seg=SEG_WEIGHTS, device=None, conf=0.3).detect(frame)
    -> FramePlayers`
  - `players_for(take, cam, pairs, detector=None) -> dict[int, FramePlayers]`: it runs the
    detector only on pairs not already cached, and saves every 500 pairs and at the end.

#### File: tests/test_players.py
```python
import numpy as np
import pytest

from balltrack.players import POSE_WEIGHTS, FramePlayers, Person, Racket, players_for
from balltrack.take import Take
from conftest import make_video


def _fp():
    return FramePlayers([Person([1.0, 2.0, 30.0, 90.0], [[5.0, 6.0, 0.9]] * 17,
                                [[1.0, 2.0], [30.0, 2.0], [30.0, 90.0]])],
                        [Racket([40.0, 10.0, 60.0, 30.0], 0.6, None)])


def test_frameplayers_json_roundtrip():
    fp = _fp()
    assert FramePlayers.from_json(fp.to_json()) == fp
    assert FramePlayers.from_json(FramePlayers().to_json()) == FramePlayers()


class CountingDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        assert frame.shape == (600, 960, 3)
        self.calls += 1
        return _fp()


def test_players_for_caches_and_only_runs_missing(fake_take):
    for cam in ("cam0", "cam1"):
        make_video(fake_take / f"{cam}_synced.mkv", seconds=1.0)
    t = Take(fake_take)
    det = CountingDetector()
    got = players_for(t, "cam0", [0, 1, 2], det)
    assert det.calls == 3 and got[2] == _fp()
    assert (fake_take / "track" / "players" / "cam0.json").is_file()
    players_for(Take(fake_take), "cam0", [1, 2, 3, 4], det)
    assert det.calls == 5                      # only 3 and 4 were new


@pytest.mark.skipif(not POSE_WEIGHTS.is_file(), reason="YOLO weights not downloaded")
def test_ultralytics_adapter_runs_on_blank_frame():
    pytest.importorskip("ultralytics")
    from balltrack.players import UltralyticsPlayers
    fp = UltralyticsPlayers(device="cpu").detect(np.full((600, 960, 3), 170, np.uint8))
    assert isinstance(fp, FramePlayers) and fp.people == []
```

#### File: balltrack/players.py
```python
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
```

- [ ] **Step 1:** Write `tests/test_players.py`, then run `uv run pytest tests/test_players.py -q`.
  Expected: FAIL, `ModuleNotFoundError: balltrack.players`.
- [ ] **Step 2:** Write `balltrack/players.py`, then run the same command. Expected: 3 passed.
- [ ] **Step 3:** Commit: `feat: player/racket detection (YOLO pose+seg, AGPL, swappable) with per-take cache`

---

### Task 2: 3D bodies and the ball factor

**Files:**
- Create: `balltrack/bodies.py`, `tests/test_bodies.py`

**Interfaces:**
- Consumes: `stereo.triangulate`; `players.Person`, `Racket`, `FramePlayers`.
- Produces:
  - constants `KP_CONF`, `BODY_NEAR`, `BODY_FAR`, `BODY_FACTOR`, `RACKET_FACTOR`,
    `LOOSE_FACTOR`, `LOOSE_MARGIN`
  - `triangulate_person(p0, p1, cam0, cam1) -> (joints (17,3) with nan, median_err, n)`
  - `match_people(ppl0, ppl1, cam0, cam1, max_err=10.0, min_joints=4) -> [(i, j, joints)]`
  - `body_capsules(joints) -> [(a, b, r)]`
  - `racket_capsules(rk0, rk1, joints_list, cam0, cam1) -> [(a, b, r)]`
  - `capsule_distance(X, caps) -> float` (inf if there are no capsules)
  - `Scene(bodies, rackets, loose)`; `build_scene(fp0, fp1, cam0, cam1) -> Scene`
  - `ball_factor(scene, X, uv) -> float`, where uv is `{"cam0": (u, v), "cam1": (u, v)}`

#### File: tests/test_bodies.py
```python
import numpy as np
import pytest

from balltrack.bodies import (BODY_FACTOR, LOOSE_FACTOR, RACKET_FACTOR, Scene, ball_factor,
                              body_capsules, build_scene, capsule_distance, match_people)
from balltrack.players import FramePlayers, Person, Racket

JOINTS = {0: (0, 0, 1.70), 1: (-0.04, 0, 1.73), 2: (0.04, 0, 1.73), 3: (-0.08, 0, 1.70),
          4: (0.08, 0, 1.70), 5: (-0.2, 0, 1.45), 6: (0.2, 0, 1.45), 7: (-0.25, 0, 1.15),
          8: (0.25, 0, 1.15), 9: (-0.25, 0.1, 0.90), 10: (0.3, 0.2, 0.95), 11: (-0.12, 0, 0.95),
          12: (0.12, 0, 0.95), 13: (-0.12, 0, 0.50), 14: (0.12, 0, 0.50), 15: (-0.12, 0, 0.08),
          16: (0.12, 0, 0.08)}


def standing(x, y):
    return np.array([np.add(JOINTS[i], (x, y, 0.0)) for i in range(17)])


def seen(cam, X, conf=0.9):
    uv = cam.project(X)
    return Person([*uv.min(0).tolist(), *uv.max(0).tolist()], [[u, v, conf] for u, v in uv])


def _uv(cams, X):
    return {c: cams[c].project(np.asarray(X)[None])[0] for c in ("cam0", "cam1")}


def test_match_people_pairs_same_person_and_rejects_other(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    A, B = standing(2.0, 6.0), standing(4.5, 7.5)
    m = match_people([seen(c0, A), seen(c0, B)], [seen(c1, B), seen(c1, A)], c0, c1)
    assert sorted((i, j) for i, j, _ in m) == [(0, 1), (1, 0)]
    joints = {i: X for i, _, X in m}
    assert np.nanmax(np.abs(joints[0] - A)) < 1e-3


def test_body_capsules_cover_shoe_not_distant_point():
    caps = body_capsules(standing(3.0, 6.0))
    assert capsule_distance(np.array([2.88, 6.05, 0.03]), caps) < 0          # on the shoe
    assert capsule_distance(np.array([3.0, 7.6, 1.0]), caps) > 1.0            # 1.6 m away
    assert capsule_distance(np.array([0.0, 0.0, 0.0]), []) == np.inf


def _scene_with_player(cams, rackets=()):
    c0, c1 = cams["cam0"], cams["cam1"]
    P = standing(3.0, 6.0)
    fp0 = FramePlayers([seen(c0, P)], [r[0] for r in rackets])
    fp1 = FramePlayers([seen(c1, P)], [r[1] for r in rackets])
    return build_scene(fp0, fp1, c0, c1), P


def test_ball_factor_levels(synth_cams):
    scene, P = _scene_with_player(synth_cams)
    knee = P[13]
    assert ball_factor(scene, knee, _uv(synth_cams, knee)) == pytest.approx(BODY_FACTOR)
    far = np.array([5.5, 8.0, 1.5])
    assert ball_factor(scene, far, _uv(synth_cams, far)) == 1.0
    mid = P[14] + np.array([0.12 + 0.27, 0, 0])          # 0.27 m from the shin's surface
    f = ball_factor(scene, mid, _uv(synth_cams, mid))
    assert BODY_FACTOR < f < 1.0


def test_ball_in_front_of_player_is_not_penalised(synth_cams):
    """Between the cameras and the player: overlaps them in 2D, but 1.5 m away in 3D."""
    scene, P = _scene_with_player(synth_cams)
    c0 = synth_cams["cam0"]
    X = c0.center() + 0.7 * (P[11] - c0.center())       # on the ray to the hip, well in front
    assert np.linalg.norm(X - P[11]) > 1.0
    assert ball_factor(scene, X, _uv(synth_cams, X)) == 1.0


def test_racket_near_wrist_gets_racket_factor(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    P = standing(3.0, 6.0)
    R = P[10] + np.array([0.35, 0.25, 0.25])            # racket head beyond the right wrist
    box = lambda cam: [*(cam.project(R[None])[0] - 8).tolist(), *(cam.project(R[None])[0] + 8).tolist()]
    scene = build_scene(FramePlayers([seen(c0, P)], [Racket(box(c0), 0.6)]),
                        FramePlayers([seen(c1, P)], [Racket(box(c1), 0.6)]), c0, c1)
    assert len(scene.rackets) == 1
    tip = R + 0.1 * (R - P[10]) / np.linalg.norm(R - P[10])
    assert ball_factor(scene, tip, _uv(synth_cams, tip)) == pytest.approx(RACKET_FACTOR)


def test_loose_person_2d_fallback(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    X = np.array([2.5, 6.0, 1.3])
    u, v = c0.project(X[None])[0]
    square = [[u - 30, v - 30], [u + 30, v - 30], [u + 30, v + 30], [u - 30, v + 30]]
    loose = Person([u - 30, v - 30, u + 30, v + 30], [[0.0, 0.0, 0.0]] * 17, square)
    scene = build_scene(FramePlayers([loose], []), FramePlayers([], []), c0, c1)
    assert ball_factor(scene, X, _uv(synth_cams, X)) == LOOSE_FACTOR
    Y = np.array([5.0, 8.5, 2.5])
    assert ball_factor(scene, Y, _uv(synth_cams, Y)) == 1.0


def test_empty_scene_is_neutral(synth_cams):
    scene = build_scene(FramePlayers(), FramePlayers(), synth_cams["cam0"], synth_cams["cam1"])
    X = np.array([3.0, 6.0, 1.0])
    assert scene == Scene([], [], {"cam0": [], "cam1": []})
    assert ball_factor(scene, X, _uv(synth_cams, X)) == 1.0
```

#### File: balltrack/bodies.py
```python
"""3D player bodies from both cameras' pose keypoints, modelled as capsules, used to answer:
is this ball candidate actually on a player (shoe, clothing, limb, racket)?"""
from dataclasses import dataclass

import cv2
import numpy as np

from .stereo import triangulate

KP_CONF = 0.3
# COCO: 0 nose, 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees, 15/16 ankles
LIMBS = [(5, 7, 0.12), (7, 9, 0.10), (6, 8, 0.12), (8, 10, 0.10),
         (11, 13, 0.14), (13, 15, 0.12), (12, 14, 0.14), (14, 16, 0.12),
         (5, 6, 0.20), (11, 12, 0.20), (5, 11, 0.22), (6, 12, 0.22), (0, 5, 0.15), (0, 6, 0.15)]
FOOT_R, RACKET_R = 0.15, 0.22
WRISTS = (9, 10)
BODY_NEAR, BODY_FAR = 0.15, 0.40
BODY_FACTOR, RACKET_FACTOR = 0.02, 0.3
LOOSE_FACTOR, LOOSE_MARGIN = 0.05, 4.0


def triangulate_person(p0, p1, cam0, cam1):
    """(17, 3) joints (nan where either camera is unsure), median reprojection error, count."""
    X, errs = np.full((17, 3), np.nan), []
    for j in range(17):
        a, b = p0.keypoints[j], p1.keypoints[j]
        if a[2] >= KP_CONF and b[2] >= KP_CONF:
            X[j], (e0, e1) = triangulate(cam0, cam1, a[:2], b[:2])
            errs.append(max(e0, e1))
    return X, (float(np.median(errs)) if errs else np.inf), len(errs)


def match_people(ppl0, ppl1, cam0, cam1, max_err=10.0, min_joints=4):
    """One-to-one pairing of people across cameras by keypoint consistency, best first."""
    cands = []
    for i, a in enumerate(ppl0):
        for j, b in enumerate(ppl1):
            X, err, n = triangulate_person(a, b, cam0, cam1)
            if n >= min_joints and err <= max_err:
                cands.append((err, i, j, X))
    out, used0, used1 = [], set(), set()
    for _, i, j, X in sorted(cands, key=lambda c: c[0]):
        if i not in used0 and j not in used1:
            out.append((i, j, X))
            used0.add(i)
            used1.add(j)
    return out


def _known(X, j):
    return not np.isnan(X[j]).any()


def body_capsules(X):
    caps = [(X[a], X[b], r) for a, b, r in LIMBS if _known(X, a) and _known(X, b)]
    for j in (15, 16):                         # ankle down to the floor: shoes
        if _known(X, j):
            caps.append((X[j], np.array([X[j][0], X[j][1], 0.0]), FOOT_R))
    return caps


def _centre(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def racket_capsules(rk0, rk1, joints_list, cam0, cam1, max_err=15.0, reach=1.2):
    """Rackets seen in both cameras: nearest wrist -> just past the racket centre."""
    wrists = [X[w] for X in joints_list for w in WRISTS if _known(X, w)]
    caps = []
    for a in rk0:
        best = None
        for b in rk1:
            R, (e0, e1) = triangulate(cam0, cam1, _centre(a.box), _centre(b.box))
            if max(e0, e1) <= max_err and (best is None or max(e0, e1) < best[1]):
                best = (R, max(e0, e1))
        if best is None:
            continue
        R = best[0]
        W = min(wrists, key=lambda w: np.linalg.norm(w - R), default=None)
        if W is not None and np.linalg.norm(W - R) <= reach:
            d = (R - W) / max(np.linalg.norm(R - W), 1e-9)
            caps.append((W, R + 0.15 * d, RACKET_R))
        else:
            caps.append((R, R, RACKET_R + 0.1))
    return caps


def capsule_distance(X, caps):
    """Distance (m) from X to the nearest capsule surface (negative inside); inf if none."""
    best = np.inf
    for a, b, r in caps:
        ab = b - a
        t = np.clip(np.dot(X - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(a + t * ab - X)) - r)
    return best


@dataclass
class Scene:
    bodies: list        # capsules of people seen in both cameras
    rackets: list       # racket capsules
    loose: dict         # cam -> outlines of people seen only in that camera

    def __eq__(self, other):   # capsules hold arrays; compare structure for tests
        return (isinstance(other, Scene) and len(self.bodies) == len(other.bodies)
                and len(self.rackets) == len(other.rackets) and self.loose == other.loose)


def build_scene(fp0, fp1, cam0, cam1):
    matches = match_people(fp0.people, fp1.people, cam0, cam1)
    joints = [X for _, _, X in matches]
    m0, m1 = {i for i, _, _ in matches}, {j for _, j, _ in matches}
    loose = {"cam0": [p.polygon for i, p in enumerate(fp0.people) if i not in m0 and p.polygon],
             "cam1": [p.polygon for j, p in enumerate(fp1.people) if j not in m1 and p.polygon]}
    return Scene([c for X in joints for c in body_capsules(X)],
                 racket_capsules(fp0.rackets, fp1.rackets, joints, cam0, cam1), loose)


def _ramp(d, lo):
    return lo + (1.0 - lo) * float(np.clip((d - BODY_NEAR) / (BODY_FAR - BODY_NEAR), 0.0, 1.0))


def ball_factor(scene, X, uv):
    """Multiplier on P(ball) for a stereo candidate at X; uv = {cam: (u, v)}."""
    X = np.asarray(X, float)
    f = min(_ramp(capsule_distance(X, scene.bodies), BODY_FACTOR),
            _ramp(capsule_distance(X, scene.rackets), RACKET_FACTOR))
    for cam, polys in scene.loose.items():
        pt = tuple(float(v) for v in uv[cam])
        for poly in polys:
            if cv2.pointPolygonTest(np.asarray(poly, np.float32), pt, True) >= -LOOSE_MARGIN:
                f = min(f, LOOSE_FACTOR)
    return f
```

- [ ] **Step 1:** Write the tests, then run `uv run pytest tests/test_bodies.py -q`. Expected:
  FAIL, `ModuleNotFoundError: balltrack.bodies`.
- [ ] **Step 2:** Write `balltrack/bodies.py`, then run the same command. Expected: 7 passed.
- [ ] **Step 3:** Commit: `feat: 3D player bodies as capsules and the ball factor`

---

### Task 3: Apply the factor when picking suggestions

**Files:**
- Modify: `balltrack/detect/rerank.py` (`pick_suggestion` gains `adjust=None`)
- Modify: `balltrack/detect/bootstrap.py` (`suggest` gains `players=None`)
- Test: `tests/test_rerank.py` (append)

**Interfaces:**
- `pick_suggestion(cands, probs, cams, min_pair=MIN_PAIR, keep=3, shortlist=SHORTLIST,
  adjust=None)`: `adjust(X, uv) -> factor` multiplies each pair's P0·P1. The stereo dict gains
  `"factor"`.
- `suggest(take, pairs, scorer=None, workers=8, players=None)`: `players` is
  `{cam: {pair: FramePlayers}}`. When it and `scorer` are given, a `bodies.build_scene` per pair
  supplies `adjust`.

#### Test (append to tests/test_rerank.py)
```python
def test_pick_suggestion_adjust_demotes_pair_on_player(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    A, B = np.array([2.0, 6.0, 1.0]), np.array([3.5, 7.0, 1.5])
    cands = {"cam0": [(*c0.project(A[None])[0], 9.0), (*c0.project(B[None])[0], 5.0)],
             "cam1": [(*c1.project(A[None])[0], 9.0), (*c1.project(B[None])[0], 5.0)]}
    probs = {"cam0": np.array([0.95, 0.7]), "cam1": np.array([0.95, 0.7])}
    on_player = lambda X, uv: 0.02 if np.linalg.norm(np.asarray(X) - A) < 0.1 else 1.0
    s = pick_suggestion(cands, probs, synth_cams, adjust=on_player)
    assert np.allclose(s["stereo"]["cam0"], cands["cam0"][1][:2]) and s["stereo"]["factor"] == 1.0
    assert np.allclose(pick_suggestion(cands, probs, synth_cams)["stereo"]["cam0"], cands["cam0"][0][:2])
```

#### Change: balltrack/detect/rerank.py
In `pick_suggestion`, add the parameter `adjust=None`, and replace the block from
`best = None` down to the `best = {...}` assignment with:
```python
    best = None
    if m:
        def factor(x):
            if adjust is None:
                return 1.0
            uv = {"cam0": short["cam0"][x["i"]][0][:2], "cam1": short["cam1"][x["j"]][0][:2]}
            return float(adjust(np.asarray(x["X"]), uv))
        for x in m:
            x["factor"] = factor(x)
        pp = lambda x: float(short["cam0"][x["i"]][1] * short["cam1"][x["j"]][1]) * x["factor"]
        b = max(m, key=pp)
        if pp(b) >= min_pair:
            best = {"cam0": [float(v) for v in short["cam0"][b["i"]][0][:2]],
                    "cam1": [float(v) for v in short["cam1"][b["j"]][0][:2]],
                    "X": b["X"], "err": b["err"], "p": pp(b), "factor": b["factor"]}
```

#### Change: balltrack/detect/bootstrap.py
- `suggest` gets the signature `suggest(take, pairs, scorer=None, workers=8, players=None)`.
- In `one(k)`, replace `return k, pick_suggestion(cands, probs, cams)` with:
```python
        if scorer is not None:
            adjust = None
            if players is not None:
                scene = build_scene(players["cam0"][k], players["cam1"][k], cams["cam0"], cams["cam1"])
                adjust = lambda X, uv: ball_factor(scene, X, uv)
            return k, pick_suggestion(cands, probs, cams, adjust=adjust)
```
- Add the import `from ..bodies import ball_factor, build_scene`.

- [ ] **Step 1:** Append the test, then run `uv run pytest tests/test_rerank.py -q -k adjust`.
  Expected: FAIL, `TypeError: ... unexpected keyword argument 'adjust'`.
- [ ] **Step 2:** Apply both changes, then run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 3:** Commit: `feat: suggestions down-weight candidates on players via bodies.ball_factor`

---

### Task 4: Range detection, teleports, held-out comparison + CLI

**Files:**
- Create: `balltrack/detect/run.py`, `tests/test_run.py`
- Modify: `balltrack/cli.py` (commands `players`, `detect`, `evaluate-players`)

**Interfaces:**
- `detect_range(take, first=None, use_players=True, scorer=None, detector=None, workers=8,
  step=1000, out=None, progress=print) -> dict[int, stereo|None]`
  - It writes `{"k0", "k1", "stereo": {str(pair): ...}}` to `out` (default
    `take.out_dir/"detections.json"`, or `"detections_noplayers.json"` without players) after
    every batch, and resumes from it.
  - `scorer=None` loads `take.out_dir/"models"/"reranker.pt"`, and raises `FileNotFoundError`
    "... run rerank first" if it's missing.
- `teleports(stereo, max_step=0.8) -> int`
- `evaluate_players(take, n_splits=4, n_hold=4, epochs=40, workers=8, detector=None) -> {"with":
  acc, "without": acc}`. `acc` has `suggestion_accuracy` keys. It raises `ValueError` "need at
  least ..." with fewer than `n_hold + 1` labelled clips.
- CLI:
  - `players TAKE [--first N]`: fills the player cache for the session's clip pairs, or the
    first N pairs of the range.
  - `detect TAKE [--first N] [--no-players]`: prints the guess count and teleports.
  - `evaluate-players TAKE`: prints both accuracies.

#### File: tests/test_run.py
```python
import json

import numpy as np
import pytest

from balltrack.cli import main
from balltrack.detect.run import detect_range, evaluate_players, teleports
from balltrack.players import FramePlayers
from balltrack.take import Take


def test_teleports_counts_only_big_consecutive_jumps():
    s = {0: {"X": [1, 1, 1]}, 1: {"X": [1.2, 1, 1]}, 2: {"X": [4, 1, 1]}, 3: None,
         4: {"X": [9, 9, 9]}, 5: {"X": [9, 9, 9.5]}}
    assert teleports(s) == 1          # 1->2 only; 2->4 isn't consecutive, 4->5 is small


class NoPlayers:
    def detect(self, frame):
        return FramePlayers()


def test_detect_range_resumes(stereo_take):
    take_dir, _ = stereo_take
    calls = []
    scorer = lambda P: (calls.append(len(P)), np.full(len(P), 0.9, np.float32))[1]
    out = Take(take_dir).out_dir / "det.json"
    r1 = detect_range(Take(take_dir), first=10, scorer=scorer, detector=NoPlayers(), step=5,
                      out=out, progress=lambda *a: None)
    assert sorted(r1) == list(range(10)) and json.loads(out.read_text())["k1"] == 10
    n = len(calls)
    r2 = detect_range(Take(take_dir), first=20, scorer=scorer, detector=NoPlayers(), step=5,
                      out=out, progress=lambda *a: None)
    assert sorted(r2) == list(range(20))
    assert len(calls) - n == 2 * 10               # only the 10 new pairs x 2 cameras were scored
    assert sum(v is not None for v in r2.values()) >= 10


def test_evaluate_players_needs_labelled_clips(stereo_take):
    take_dir, _ = stereo_take
    from balltrack.detect.bootstrap import bootstrap
    bootstrap(Take(take_dir), n_frames=16, workers=2)
    with pytest.raises(ValueError, match="need at least"):
        evaluate_players(Take(take_dir), detector=NoPlayers())


def test_cli_detect_without_reranker(stereo_take, capsys):
    take_dir, _ = stereo_take
    assert main(["detect", str(take_dir), "--first", "5"]) == 1
    assert "run rerank first" in capsys.readouterr().err
```

#### File: balltrack/detect/run.py
```python
"""Detection over a whole take/segment range, teleport counting, and the held-out comparison of
suggestions with vs without player-aware down-weighting."""
import json

import numpy as np

from ..label.store import LabelStore
from ..players import players_for
from ..take import CAMS
from .bootstrap import suggest
from .rerank import suggestion_accuracy, training_set

TELEPORT_STEP = 0.8     # metres in one frame: faster than any squash ball at ~114 fps


def _load_scorer(take):
    from .rerank_model import load_scorer
    path = take.out_dir / "models" / "reranker.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}: run rerank first")
    return load_scorer(path)


def detect_range(take, first=None, use_players=True, scorer=None, detector=None, workers=8,
                 step=1000, out=None, progress=print):
    """Stereo guess for every pair of the take/segment (or its first `first` pairs).
    Saves after every batch and resumes from an earlier partial run of the same range."""
    k0, k1 = take.pair_range()
    if first:
        k1 = min(k1, k0 + first)
    scorer = scorer or _load_scorer(take)
    out = out or take.out_dir / ("detections.json" if use_players else "detections_noplayers.json")
    res, start = {}, k0
    if out.is_file():
        d = json.loads(out.read_text())
        if d["k0"] == k0:
            res = {int(k): v for k, v in d["stereo"].items()}
            start = d["k1"]
    for a in range(start, k1, step):
        pairs = list(range(a, min(a + step, k1)))
        pl = {c: players_for(take, c, pairs, detector) for c in CAMS} if use_players else None
        for k, v in suggest(take, pairs, scorer, workers, players=pl).items():
            res[k] = v["stereo"]
        out.write_text(json.dumps({"k0": k0, "k1": pairs[-1] + 1,
                                   "stereo": {str(k): v for k, v in sorted(res.items())}}))
        progress(f"{pairs[-1] + 1 - k0}/{k1 - k0} pairs")
    return {k: v for k, v in res.items() if k < k1}


def teleports(stereo, max_step=TELEPORT_STEP):
    """Consecutive pairs whose guesses are further apart than any ball moves in one frame."""
    ks = sorted(k for k, v in stereo.items() if v)
    return sum(1 for a, b in zip(ks, ks[1:])
               if b == a + 1 and np.linalg.norm(np.subtract(stereo[b]["X"], stereo[a]["X"])) > max_step)


def evaluate_players(take, n_splits=4, n_hold=4, epochs=40, workers=8, detector=None):
    """Held-out accuracy of the re-ranked guess with and without the player factor."""
    from .rerank_model import make_scorer, train
    clips = json.loads((take.labels_dir / "frames.json").read_text())["clips"]
    store = LabelStore(take.labels_dir)
    X, y, g = training_set(take, store, {k: c["clip"] for c in clips for k in c["pairs"]})
    labelled = sorted(set(g.tolist()))
    if len(labelled) < n_hold + 1:
        raise ValueError(f"need at least {n_hold + 1} labelled clips, have {len(labelled)}")
    tot = {name: {"visible": 0, "hit": 0, "invisible": 0, "quiet": 0} for name in ("without", "with")}
    for s in range(n_splits):
        hold = set(np.random.default_rng(100 + s).choice(labelled, n_hold, replace=False).tolist())
        keep = ~np.isin(g, list(hold))
        score = make_scorer(train(X[keep], y[keep], epochs, s))
        pairs = [k for c in clips if c["clip"] in hold for k in c["pairs"]]
        pl = {c: players_for(take, c, pairs, detector) for c in CAMS}
        for name, players in (("without", None), ("with", pl)):
            acc = suggestion_accuracy(suggest(take, pairs, score, workers, players=players), store, pairs)
            for key in acc:
                tot[name][key] += acc[key]
    return tot
```

#### Change: balltrack/cli.py
Add the parsers before the `--segment` loop:
```python
    s = sub.add_parser("players", help="detect players/rackets (cached) for the session or first N pairs")
    s.add_argument("take")
    s.add_argument("--first", type=int)
    s = sub.add_parser("detect", help="ball guesses for every pair (resumable)")
    s.add_argument("take")
    s.add_argument("--first", type=int)
    s.add_argument("--no-players", action="store_true")
    s = sub.add_parser("evaluate-players", help="held-out accuracy with vs without the player factor")
    s.add_argument("take")
```
Add the branches before `elif a.cmd == "label":`:
```python
        elif a.cmd == "players":
            from .players import players_for
            if a.first:
                k0, k1 = take.pair_range()
                pairs = list(range(k0, min(k1, k0 + a.first)))
            else:
                clips = json.loads((take.labels_dir / "frames.json").read_text())["clips"]
                pairs = [k for c in clips for k in c["pairs"]]
            for cam in ("cam0", "cam1"):
                got = players_for(take, cam, pairs)
                n = sum(len(fp.people) for fp in got.values())
                print(f"{cam}: {len(got)} frames, {n / max(len(got), 1):.2f} people/frame")
        elif a.cmd == "detect":
            from .detect.run import detect_range, teleports
            res = detect_range(take, a.first, use_players=not a.no_players)
            print(f"{sum(v is not None for v in res.values())}/{len(res)} pairs with a guess; "
                  f"{teleports(res)} teleports (> 0.8 m between consecutive frames)")
        elif a.cmd == "evaluate-players":
            from .detect.run import evaluate_players
            tot = evaluate_players(take)
            for name in ("without", "with"):
                r = tot[name]
                print(f"{name:7s} player factor: cyan guess on the ball {r['hit']}/{r['visible']}, "
                      f"no guess when no ball {r['quiet']}/{r['invisible']}")
```
Add `import json` at the top of `cli.py`.

- [ ] **Step 1:** Write the tests, then run `uv run pytest tests/test_run.py -q`. Expected: FAIL,
  `ModuleNotFoundError: balltrack.detect.run`.
- [ ] **Step 2:** Write `run.py` and the CLI changes, then run `uv run pytest -q`. Expected: all
  pass.
- [ ] **Step 3:** Commit: `feat: range detection, teleport count, player-factor evaluation commands`

---

### Task 5: Render command (3D court + player overlay)

**Files:**
- Create: `balltrack/viz/__init__.py`, `balltrack/viz/render.py`, `tests/test_render.py`
- Modify: `balltrack/cli.py` (the `render` command)

**Interfaces:**
- `render(take, detections_path, out, first=None, players=None, fps=114) -> Path`: a side-by-side
  video, with a 3D court inset, a guess circle and trail, and faint outlines and skeletons when
  `players` (`{cam: {pair: FramePlayers}}`) is given.
- CLI: `render TAKE [--first N] [--no-players]`. It reads `detections[_noplayers].json`, uses the
  player cache if present, and writes `track/<seg>/tracked[_noplayers].mp4`.

#### File: tests/test_render.py
```python
import subprocess

import numpy as np

from balltrack.detect.run import detect_range
from balltrack.players import FramePlayers, Person
from balltrack.take import Take
from balltrack.viz.render import render


def test_render_writes_video_with_all_frames(stereo_take):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    det = t.out_dir / "det.json"
    detect_range(t, first=12, scorer=lambda P: np.full(len(P), 0.9, np.float32),
                 use_players=False, out=det, progress=lambda *a: None)
    fp = FramePlayers([Person([100, 100, 200, 400], [[150, 150 + 10 * j, 0.9] for j in range(17)],
                              [[100, 100], [200, 100], [200, 400], [100, 400]])], [])
    out = render(t, det, t.out_dir / "v.mp4", players={c: {k: fp for k in range(12)} for c in ("cam0", "cam1")})
    n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(out)],
                       capture_output=True, text=True, check=True).stdout.strip()
    assert int(n) == 12
```

#### File: balltrack/viz/__init__.py
```python
"""Videos and views of tracking results."""
```

#### File: balltrack/viz/render.py
```python
"""Side-by-side cam0|cam1 video of per-frame ball guesses with a 3D court inset and optional
player outlines/skeletons, encoded with ffmpeg (hardware H.264 on macOS)."""
import json
import subprocess
from collections import deque

import cv2
import numpy as np

from ..calib.overlay import court_polylines
from ..camera import Camera, look_at
from ..take import CAMS

MW, MH, _F = 420, 300, 330.0
VCAM = Camera([[_F, 0, MW / 2], [0, _F, MH / 2 - 10], [0, 0, 1]], np.zeros(8),
              *look_at([-2.5, -5.0, 6.0], [3.4, 5.6, 0.8]), size=(MW, MH))
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]


def _court_base():
    base = np.full((MH, MW, 3), 30, np.uint8)
    for pl in court_polylines(VCAM, step=0.05):
        cv2.polylines(base, [np.round(pl * 16).astype(np.int32)], False, (170, 170, 170), 1,
                      cv2.LINE_AA, shift=4)
    cv2.putText(base, "3D court (front wall far end)", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (200, 200, 200), 1)
    return base


def _pix(X):
    return tuple(int(v) for v in np.round(VCAM.project(np.asarray(X, float)[None])[0]))


def _court3d(base, pts):
    m = base.copy()
    for i, (k, X) in enumerate(pts):
        if i and k - pts[i - 1][0] <= 3:
            a = (i + 1) / len(pts)
            cv2.line(m, _pix(pts[i - 1][1]), _pix(X), (0, int(160 + 95 * a), 255), 1, cv2.LINE_AA)
    if pts:
        X = pts[-1][1]
        floor = [X[0], X[1], 0.0]
        cv2.line(m, _pix(X), _pix(floor), (120, 120, 120), 1, cv2.LINE_AA)
        cv2.ellipse(m, _pix(floor), (5, 2), 0, 0, 360, (90, 90, 90), -1, cv2.LINE_AA)
        cv2.circle(m, _pix(X), 5, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(m, f"x {X[0]:.1f}  y {X[1]:.1f}  z {X[2]:.1f} m", (6, MH - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return m


def _draw_players(f, fp):
    over = f.copy()
    for p in fp.people:
        if p.polygon:
            cv2.fillPoly(over, [np.asarray(p.polygon, np.int32)], (255, 120, 0))
    for r in fp.rackets:
        if r.polygon:
            cv2.fillPoly(over, [np.asarray(r.polygon, np.int32)], (0, 90, 255))
    cv2.addWeighted(over, 0.25, f, 0.75, 0, dst=f)
    for p in fp.people:
        k = p.keypoints
        for a, b in SKELETON:
            if k[a][2] >= 0.3 and k[b][2] >= 0.3:
                cv2.line(f, (int(k[a][0]), int(k[a][1])), (int(k[b][0]), int(k[b][1])),
                         (255, 200, 0), 1, cv2.LINE_AA)


def render(take, detections_path, out, first=None, players=None, fps=114):
    d = json.loads(detections_path.read_text())
    k0, k1, det = d["k0"], d["k1"], d["stereo"]
    if first:
        k1 = min(k1, k0 + first)
    fs = {c: take.frames(c) for c in CAMS}
    W, H = 960, 600
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W}x{H}",
         "-r", str(fps), "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "8M", "-pix_fmt", "yuv420p",
         str(out)], stdin=subprocess.PIPE)
    base, trail = _court_base(), deque(maxlen=20)
    for k in range(k0, k1):
        s = det.get(str(k))
        trail.append((k, s))
        frames = [fs[c].frame(k) for c in CAMS]
        for f, c in zip(frames, CAMS):
            if players is not None and k in players[c]:
                _draw_players(f, players[c][k])
            pts = [(kk, ss) for kk, ss in trail if ss]
            for j in range(1, len(pts)):
                if pts[j][0] - pts[j - 1][0] <= 3:
                    p0, p1 = pts[j - 1][1][c], pts[j][1][c]
                    cv2.line(f, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (0, 200, 255), 1, cv2.LINE_AA)
            if s:
                cv2.circle(f, (int(round(s[c][0])), int(round(s[c][1]))), 9, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(f, c, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        canvas = np.hstack(frames)
        txt = f"pair {k}  t={fs['cam0'].t(k):6.2f}s  " + (
            f"X={s['X'][0]:.2f} Y={s['X'][1]:.2f} Z={s['X'][2]:.2f} m  P={s['p']:.2f}" if s else "no guess")
        cv2.putText(canvas, txt, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(canvas, txt, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        canvas[10:10 + MH, 2 * W - MW - 10:2 * W - 10] = _court3d(base, [(kk, ss["X"]) for kk, ss in trail if ss])
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out}")
    return out
```

#### Change: balltrack/cli.py
Add the parser before the `--segment` loop:
```python
    s = sub.add_parser("render", help="video of the ball guesses with a 3D court and players")
    s.add_argument("take")
    s.add_argument("--first", type=int)
    s.add_argument("--no-players", action="store_true")
```
Add the branch:
```python
        elif a.cmd == "render":
            from .players import players_for
            from .viz.render import render
            suffix = "_noplayers" if a.no_players else ""
            det = take.out_dir / f"detections{suffix}.json"
            if not det.is_file():
                raise FileNotFoundError(f"missing {det}: run detect first")
            d = json.loads(det.read_text())
            k1 = min(d["k1"], d["k0"] + a.first) if a.first else d["k1"]
            pl = {c: players_for(take, c, range(d["k0"], k1)) for c in ("cam0", "cam1")}
            out = render(take, det, take.out_dir / f"tracked{suffix}.mp4", a.first, pl)
            print(f"wrote {out}")
```

- [ ] **Step 1:** Write the test, then run `uv run pytest tests/test_render.py -q`. Expected:
  FAIL, `ModuleNotFoundError: balltrack.viz`.
- [ ] **Step 2:** Write the module and the CLI change, then run `uv run pytest -q`. Expected: all
  pass.
- [ ] **Step 3:** Commit: `feat: render command with 3D court inset and player overlays`

---

### Task 6: Real run on segment B

- [ ] **Step 1:** `players --first 6850` (the first minute), then `players` (the session clips).
  Record the people per frame.
- [ ] **Step 2:** `evaluate-players`. Record with versus without.
- [ ] **Step 3:** `detect --first 6850` and `detect --first 6850 --no-players`. Record the guess
  counts and the teleports of each.
- [ ] **Step 4:** `render --first 6850`, then make a copy under 30 MB and send it to the user with
  the numbers.

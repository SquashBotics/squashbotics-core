# Milestone 1 — Foundation & Court Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Solve each camera's pose in court coordinates for a take, from factory intrinsics and
human-clicked court landmarks. Produce `cameras.json`, court-overlay images, the camera
separation (baseline) and the expected depth accuracy.

**Architecture:** A `balltrack` Python package run by a `uv` project. Pure-geometry modules
(`court`, `camera`, `calib.pose`, `calib.overlay`) are unit-tested against synthetic cameras.
`calib.frames` pulls frames with ffmpeg to build player-free median backgrounds and check the
rig didn't move. A stdlib-HTTP click tool (`calib.server` plus one static HTML page) lets the
user place landmarks with live pose feedback. `calib.commands` plus `cli` wire everything into
`python -m balltrack calib-frames|calib-click|calib-solve <take_dir>`.

**Tech Stack:** Python 3.12, uv, NumPy, OpenCV (headless), pytest, and ffmpeg/ffprobe from
Homebrew (already installed). The click page is plain HTML and JavaScript with no build step.

**Spec:** `docs/superpowers/specs/2026-09-28-ball-3d-tracking-design.md`. This plan implements
the spec's Section 1 (Calibration) plus the shared foundation. Milestones 2–5 get their own
plans after this one's results, because the measured baseline drives decisions in later stages.

## Global Constraints

- Court frame:
  - origin at the floor corner where the back wall meets the left wall (facing the front wall)
  - +X toward the right wall (0 to 6.40), +Y toward the front wall (0 to 9.75), +Z up
  - metres
- Regulation singles court:
  - floor 9.75 × 6.40 m
  - front-wall out line 4.57 m, service line 1.78 m, tin 0.48 m, back-wall out line 2.13 m
  - short line 5.44 m from the front wall; service boxes 1.60 m square
  - lines 50 mm wide; landmark coordinates are line centres
- Intrinsics: the factory `[CAM_SVGA]` values (960×600) plus `[DISTO]` in OpenCV rational order
  `(k1, k2, p1, p2, k3, k4, k5, k6)`, from `calib/SN<serial>.conf`, held fixed. Serials come
  from `info.json` (`cameras["0"].serial` is cam0, `cameras["1"].serial` is cam1).
- Inputs per take: `cam0_synced.mkv`, `cam1_synced.mkv` and `info.json` in the take directory.
  Outputs go to `<take>/track/` (calibration intermediates in `<take>/track/calib/`).
- Take paths contain spaces and `@` (`videos @ ca/...`). Every subprocess call uses list
  arguments, never a shell string.
- Calibration stops (exit code 1, no `cameras.json` written) if any camera's landmark RMS is over
  3.0 px, or fewer than 6 landmarks are clicked. The target RMS is under 1.5 px.
- Pixel convention: OpenCV's (pixel centres at integers) everywhere in Python. The HTML canvas
  converts with `u = x/Z − 0.5`.
- Videos, model weights and `track/` outputs are never committed (the whole `videos @ ca/` tree
  is gitignored).

## Review Focus

1. **A mislabelled or misplaced click.** The user expects the offending landmark to stand out
   with a large residual, not a silently skewed pose. Covered by
   `test_swapped_labels_show_large_residual` (Task 4).
2. **Court points behind the camera or outside the field of view.** The user expects the
   overlay to omit them, not draw lines across the image from wrapped-around projections.
   Covered by `test_lines_behind_camera_are_not_drawn` (Task 6) and `test_visible` (Task 2).
3. **A take whose video timestamps don't start at 0** (e.g. `17-23-50` starts at 6.8 s),
   **plus a path with spaces and `@`.** Frame reads must still work. Covered by
   `test_read_frame_with_ts_offset_and_spaces` (Task 5).
4. **The rig got bumped mid-take.** The stability check must report the shift. Covered by
   `test_image_shift_detects_translation` (Task 5).
5. **A camera with fewer than 6 clicks, or degenerate clicks.** The tool must answer "need N
   more" or return an error, and `calib-solve` must refuse with a clear message, not crash.
   Covered by `test_solve_view_needs_more_points`, `test_solve_view_degenerate_does_not_raise`
   (Task 7) and `test_calib_solve_refuses_too_few_clicks` (Task 8).

---

## File Structure

```
squat/
  pyproject.toml                  uv project; deps numpy, opencv-python-headless; dev pytest
  balltrack/
    __init__.py
    __main__.py                   `python -m balltrack` → cli.main
    court.py                      court constants, LANDMARKS, LINES, segment_points
    camera.py                     load_factory_conf, Camera (project/visible/center), look_at, save/load
    take.py                       Take: paths, serials, intrinsics, clicks persistence
    cli.py                        argparse subcommands
    calib/
      __init__.py
      pose.py                     solve_pose, rms, baseline, depth_error, MIN_POINTS
      frames.py                   video_duration, read_frame_at, median_stack, median_background, image_shift
      overlay.py                  court_polylines, visible_landmarks, draw_court, draw_clicks
      server.py                   solve_view, make_server, serve
      static/click.html           click tool UI
      commands.py                 calib_frames, calib_solve, CalibrationError
  tests/
    conftest.py                   make_video, fixtures: intrinsics, synth_cams, fake_take
    test_court.py  test_camera.py  test_take.py  test_pose.py
    test_frames.py test_overlay.py test_server.py test_commands.py
```

---

### Task 1: Project scaffold + court geometry

**Files:**
- Create: `pyproject.toml`, `balltrack/__init__.py`, `balltrack/court.py`, `tests/conftest.py`, `tests/test_court.py`
- Modify: `.gitignore` (already ignores `.venv/`, `__pycache__/`; add `.pytest_cache/`)

**Interfaces:**
- Produces:
  - `balltrack.court`: `WIDTH=6.40`, `LENGTH=9.75`, `LINE_W=0.05`, `FRONT_OUT_Z`,
    `SERVICE_Z`, `TIN_Z`, `BACK_OUT_Z`, `SHORT_Y`, `HALF_X`, `BOX_INNER_X_L`,
    `BOX_INNER_X_R`, `BOX_BACK_Y` (floats)
  - `LANDMARKS: dict[str, tuple[float, float, float]]`
  - `LINES: list[tuple[str, np.ndarray, np.ndarray]]`
  - `segment_points(p0: np.ndarray, p1: np.ndarray, step: float = 0.02) -> np.ndarray` of
    shape `(N, 3)`, inclusive of both ends, N ≥ 2
  - `tests/conftest.py` fixtures used by later tasks: `make_video(path, seconds=2.0,
    offset=0.0)` (plain function), `intrinsics`, `synth_cams`, `fake_take`

- [ ] **Step 1: Create the uv project**

`pyproject.toml`:
```toml
[project]
name = "balltrack"
version = "0.1.0"
description = "3D squash ball tracking from two synchronised cameras"
requires-python = ">=3.12,<3.13"
dependencies = [
    "numpy>=2.0",
    "opencv-python-headless>=4.10",
]

[dependency-groups]
dev = ["pytest>=8"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["balltrack"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`balltrack/__init__.py`:
```python
"""3D squash ball tracking from two synchronised cameras."""
```

Run: `cd ~/squashrobot/squat && uv python install 3.12 && uv sync`
Expected: creates `.venv`, installs numpy, opencv-python-headless, pytest.

Append `.pytest_cache/` to `.gitignore`.

- [ ] **Step 2: Write shared test fixtures**

`tests/conftest.py` (imports of `balltrack` modules are inside the fixtures, so this file loads
before those modules exist):
```python
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SERIALS = {"cam0": "305972320", "cam1": "307897933"}
# Roughly the real rig: low in the back-left corner, looking toward the front wall.
CENTERS = {"cam0": (0.40, 0.30, 0.50), "cam1": (0.70, 0.30, 0.50)}
TARGET = (4.0, 9.75, 1.2)


def make_video(path, seconds=2.0, offset=0.0):
    """Write a 960x600 MJPEG mkv test pattern; `offset` shifts its first pts (seconds)."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
           "-i", f"testsrc=size=960x600:rate=30:duration={seconds}",
           "-c:v", "mjpeg", "-q:v", "3"]
    if offset:
        cmd += ["-output_ts_offset", str(offset)]
    subprocess.run(cmd + [str(path)], check=True)


@pytest.fixture
def intrinsics():
    from balltrack.camera import load_factory_conf
    return {cam: load_factory_conf(REPO / "calib" / f"SN{sn}.conf") for cam, sn in SERIALS.items()}


@pytest.fixture
def synth_cams(intrinsics):
    from balltrack.camera import Camera, look_at
    cams = {}
    for cam, center in CENTERS.items():
        K, dist = intrinsics[cam]
        rvec, tvec = look_at(np.array(center), np.array(TARGET))
        cams[cam] = Camera(K, dist, rvec, tvec)
    return cams


@pytest.fixture
def fake_take(tmp_path):
    """A take directory (name has spaces and @) with info.json and placeholder videos."""
    d = tmp_path / "videos @ ca" / "take one"
    d.mkdir(parents=True)
    info = {"cameras": {"0": {"serial": SERIALS["cam0"]}, "1": {"serial": SERIALS["cam1"]}}}
    (d / "info.json").write_text(json.dumps(info))
    for cam in SERIALS:
        (d / f"{cam}_synced.mkv").touch()
    return d
```

- [ ] **Step 3: Write the failing court tests**

`tests/test_court.py`:
```python
import numpy as np
import pytest

from balltrack import court


def test_line_centre_dimensions():
    assert court.SHORT_Y == pytest.approx(4.335)
    assert court.BOX_BACK_Y == pytest.approx(2.735)
    assert court.BOX_INNER_X_L == pytest.approx(1.575)
    assert court.BOX_INNER_X_R == pytest.approx(4.825)
    assert court.FRONT_OUT_Z == pytest.approx(4.545)
    assert court.SERVICE_Z == pytest.approx(1.755)
    assert court.TIN_Z == pytest.approx(0.455)
    assert court.BACK_OUT_Z == pytest.approx(2.105)


def test_every_landmark_lies_on_a_line():
    for name, p in court.LANDMARKS.items():
        p = np.array(p)
        dists = []
        for _, a, b in court.LINES:
            t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
            dists.append(np.linalg.norm(a + t * (b - a) - p))
        assert min(dists) < 1e-9, name


def test_landmarks_inside_court_box():
    for name, (x, y, z) in court.LANDMARKS.items():
        assert 0 <= x <= court.WIDTH and 0 <= y <= court.LENGTH and 0 <= z <= 5, name


def test_segment_points_inclusive_and_spaced():
    a, b = np.array([0.0, 0, 0]), np.array([1.0, 0, 0])
    pts = court.segment_points(a, b, step=0.25)
    assert pts.shape == (5, 3)
    np.testing.assert_allclose(pts[0], a)
    np.testing.assert_allclose(pts[-1], b)
    assert court.segment_points(a, a + 1e-4, step=0.25).shape[0] == 2
```

- [ ] **Step 4: Run to verify failure**

Run: `uv run pytest tests/test_court.py -v`
Expected: FAIL, `ImportError: cannot import name 'court'`.

- [ ] **Step 5: Implement `balltrack/court.py`**

```python
"""Regulation singles squash court geometry in court coordinates (metres).

Origin: floor corner where the back wall meets the left wall (facing the front wall).
+X toward the right wall, +Y toward the front wall, +Z up.

Lines are 50 mm wide. Regulation distances are to a line's upper edge (walls) or its edge
farthest from the front wall (floor); everything here is the line *centre*, which is what
gets clicked.
"""
import numpy as np

WIDTH = 6.40
LENGTH = 9.75
LINE_W = 0.05
_H = LINE_W / 2

FRONT_OUT_Z = 4.57 - _H
SERVICE_Z = 1.78 - _H
TIN_Z = 0.48 - _H
BACK_OUT_Z = 2.13 - _H
SHORT_Y = LENGTH - 5.44 + _H
HALF_X = WIDTH / 2
_BOX = 1.60
BOX_INNER_X_L = _BOX - _H
BOX_INNER_X_R = WIDTH - _BOX + _H
BOX_BACK_Y = LENGTH - 5.44 - _BOX + _H

W, L = WIDTH, LENGTH

LANDMARKS = {
    "fw_floor_L": (0, L, 0), "fw_floor_R": (W, L, 0),
    "fw_tin_L": (0, L, TIN_Z), "fw_tin_R": (W, L, TIN_Z),
    "fw_service_L": (0, L, SERVICE_Z), "fw_service_R": (W, L, SERVICE_Z),
    "fw_out_L": (0, L, FRONT_OUT_Z), "fw_out_R": (W, L, FRONT_OUT_Z),
    "short_L": (0, SHORT_Y, 0), "short_R": (W, SHORT_Y, 0), "T": (HALF_X, SHORT_Y, 0),
    "box_L_front_inner": (BOX_INNER_X_L, SHORT_Y, 0),
    "box_L_back_inner": (BOX_INNER_X_L, BOX_BACK_Y, 0),
    "box_L_back_wall": (0, BOX_BACK_Y, 0),
    "box_R_front_inner": (BOX_INNER_X_R, SHORT_Y, 0),
    "box_R_back_inner": (BOX_INNER_X_R, BOX_BACK_Y, 0),
    "box_R_back_wall": (W, BOX_BACK_Y, 0),
    "half_back": (HALF_X, 0, 0),
    "bw_floor_L": (0, 0, 0), "bw_floor_R": (W, 0, 0),
    "bw_out_L": (0, 0, BACK_OUT_Z), "bw_out_R": (W, 0, BACK_OUT_Z),
}


def _p(x, y, z):
    return np.array([x, y, z], dtype=float)


LINES = [
    ("floor_front", _p(0, L, 0), _p(W, L, 0)),
    ("floor_back", _p(0, 0, 0), _p(W, 0, 0)),
    ("floor_left", _p(0, 0, 0), _p(0, L, 0)),
    ("floor_right", _p(W, 0, 0), _p(W, L, 0)),
    ("corner_front_left", _p(0, L, 0), _p(0, L, FRONT_OUT_Z)),
    ("corner_front_right", _p(W, L, 0), _p(W, L, FRONT_OUT_Z)),
    ("corner_back_left", _p(0, 0, 0), _p(0, 0, BACK_OUT_Z)),
    ("corner_back_right", _p(W, 0, 0), _p(W, 0, BACK_OUT_Z)),
    ("front_out", _p(0, L, FRONT_OUT_Z), _p(W, L, FRONT_OUT_Z)),
    ("service", _p(0, L, SERVICE_Z), _p(W, L, SERVICE_Z)),
    ("tin", _p(0, L, TIN_Z), _p(W, L, TIN_Z)),
    ("back_out", _p(0, 0, BACK_OUT_Z), _p(W, 0, BACK_OUT_Z)),
    ("side_out_left", _p(0, L, FRONT_OUT_Z), _p(0, 0, BACK_OUT_Z)),
    ("side_out_right", _p(W, L, FRONT_OUT_Z), _p(W, 0, BACK_OUT_Z)),
    ("short", _p(0, SHORT_Y, 0), _p(W, SHORT_Y, 0)),
    ("half", _p(HALF_X, SHORT_Y, 0), _p(HALF_X, 0, 0)),
    ("box_left_inner", _p(BOX_INNER_X_L, SHORT_Y, 0), _p(BOX_INNER_X_L, BOX_BACK_Y, 0)),
    ("box_left_back", _p(0, BOX_BACK_Y, 0), _p(BOX_INNER_X_L, BOX_BACK_Y, 0)),
    ("box_right_inner", _p(BOX_INNER_X_R, SHORT_Y, 0), _p(BOX_INNER_X_R, BOX_BACK_Y, 0)),
    ("box_right_back", _p(BOX_INNER_X_R, BOX_BACK_Y, 0), _p(W, BOX_BACK_Y, 0)),
]


def segment_points(p0, p1, step=0.02):
    """Points from p0 to p1 inclusive, at most `step` metres apart (at least 2 points)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
    return p0 + np.linspace(0.0, 1.0, n)[:, None] * (p1 - p0)
```

- [ ] **Step 6: Run to verify pass**

Run: `uv run pytest tests/test_court.py -v`
Expected: 4 passed.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock .gitignore balltrack/__init__.py balltrack/court.py tests/conftest.py tests/test_court.py
git commit -m "feat: project scaffold and regulation court geometry"
```

---

### Task 2: Camera model

**Files:**
- Create: `balltrack/camera.py`, `tests/test_camera.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `SVGA = (960, 600)` (width, height); `MAX_ANGLE_DEG = 60.0`
  - `load_factory_conf(path) -> tuple[np.ndarray, np.ndarray]`: K (3×3), dist (8,) in order
    k1, k2, p1, p2, k3, k4, k5, k6
  - `look_at(center: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]`:
    (rvec (3,), tvec (3,)) with world +Z up
  - `@dataclass Camera(K, dist, rvec, tvec, size=SVGA)` with:
    - `.R -> (3,3)`
    - `.center() -> (3,)`
    - `.project(X (N,3)) -> (N,2)`
    - `.visible(X (N,3)) -> (N,) bool`
    - `.to_dict()`, `Camera.from_dict(d)`
  - `save_cameras(path, cams: dict[str, Camera], extra: dict | None = None)`;
    `load_cameras(path) -> dict[str, Camera]`

- [ ] **Step 1: Write the failing tests**

`tests/test_camera.py`:
```python
import numpy as np
import pytest

from balltrack.camera import Camera, load_cameras, load_factory_conf, look_at, save_cameras
from conftest import REPO


def test_load_factory_conf_svga():
    K, dist = load_factory_conf(REPO / "calib" / "SN305972320.conf")
    assert K[0, 0] == pytest.approx(367.02040602857)
    assert K[1, 1] == pytest.approx(367.00144323286)
    assert K[0, 2] == pytest.approx(480.84732362444)
    assert K[1, 2] == pytest.approx(285.78468116956)
    # OpenCV rational order: k1, k2, p1, p2, k3, k4, k5, k6
    np.testing.assert_allclose(dist[[0, 2, 4, 7]],
                               [0.01724949031625782, 3.3655580870237275e-05,
                                -0.006510183371656776, -0.013960800399760526])


def test_look_at_orientation(intrinsics):
    K, dist = intrinsics["cam0"]
    c, t = np.array([0.4, 0.3, 0.5]), np.array([4.0, 9.75, 1.2])
    cam = Camera(K, dist, *look_at(c, t))
    np.testing.assert_allclose(cam.center(), c, atol=1e-9)
    u, v = cam.project(t[None])[0]
    assert u == pytest.approx(K[0, 2], abs=1e-6) and v == pytest.approx(K[1, 2], abs=1e-6)
    fwd = (t - c) / np.linalg.norm(t - c)
    right = np.cross(fwd, [0, 0, 1])
    ur, _ = cam.project((t + 0.5 * right)[None])[0]
    _, vu = cam.project((t + [0, 0, 0.5])[None])[0]
    assert ur > K[0, 2]      # world-right appears image-right
    assert vu < K[1, 2]      # world-up appears image-up


def test_visible(synth_cams):
    cam = synth_cams["cam0"]
    c = cam.center()
    ahead = np.array([[4.0, 9.75, 1.2]])
    behind = (c - (ahead[0] - c))[None]
    beside = (c + np.array([-5.0, 0.0, 0.0]))[None]   # ~90° off-axis
    assert cam.visible(ahead)[0]
    assert not cam.visible(behind)[0]
    assert not cam.visible(beside)[0]


def test_save_load_roundtrip(tmp_path, synth_cams):
    p = tmp_path / "cameras.json"
    save_cameras(p, synth_cams, extra={"note": "x"})
    back = load_cameras(p)
    X = np.array([[1.0, 5.0, 0.0], [3.2, 9.75, 1.78]])
    for name, cam in synth_cams.items():
        np.testing.assert_allclose(back[name].project(X), cam.project(X), atol=1e-9)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_camera.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.camera'`.

- [ ] **Step 3: Implement `balltrack/camera.py`**

```python
"""Pinhole + rational-distortion camera in court coordinates (OpenCV conventions)."""
import configparser
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SVGA = (960, 600)          # (width, height) of the 2x2-binned recording mode
MAX_ANGLE_DEG = 60.0       # half the lens's 120° diagonal FOV; the model isn't trusted beyond


def load_factory_conf(path):
    """K and dist (k1,k2,p1,p2,k3,k4,k5,k6) for 960x600 from a Stereolabs SN<serial>.conf."""
    cp = configparser.ConfigParser()
    if not cp.read(path):
        raise FileNotFoundError(path)
    s, d = cp["CAM_SVGA"], cp["DISTO"]
    K = np.array([[float(s["fx"]), 0, float(s["cx"])],
                  [0, float(s["fy"]), float(s["cy"])],
                  [0, 0, 1]])
    dist = np.array([float(d[k]) for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])
    return K, dist


def look_at(center, target):
    """rvec, tvec for a camera at `center` looking at `target`, world +Z up, no roll."""
    center, target = np.asarray(center, float), np.asarray(target, float)
    fwd = target - center
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    rvec = cv2.Rodrigues(R)[0].ravel()
    return rvec, -R @ center


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    size: tuple = SVGA

    def __post_init__(self):
        self.K = np.asarray(self.K, float)
        self.dist = np.asarray(self.dist, float)
        self.rvec = np.asarray(self.rvec, float).ravel()
        self.tvec = np.asarray(self.tvec, float).ravel()
        self.size = tuple(self.size)

    @property
    def R(self):
        return cv2.Rodrigues(self.rvec)[0]

    def center(self):
        return -self.R.T @ self.tvec

    def project(self, X):
        X = np.asarray(X, float).reshape(-1, 1, 3)
        uv, _ = cv2.projectPoints(X, self.rvec, self.tvec, self.K, self.dist)
        return uv.reshape(-1, 2)

    def visible(self, X):
        """True where a point is in front of the camera, within the lens FOV, and in-image."""
        X = np.asarray(X, float).reshape(-1, 3)
        Xc = X @ self.R.T + self.tvec
        angle = np.degrees(np.arctan2(np.linalg.norm(Xc[:, :2], axis=1), Xc[:, 2]))
        ok = (Xc[:, 2] > 0) & (angle < MAX_ANGLE_DEG)
        uv = self.project(X)
        w, h = self.size
        inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
        return ok & inside

    def to_dict(self):
        return {"K": self.K.tolist(), "dist": self.dist.tolist(), "rvec": self.rvec.tolist(),
                "tvec": self.tvec.tolist(), "size": list(self.size),
                "center_m": self.center().tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["K"], d["dist"], d["rvec"], d["tvec"], tuple(d["size"]))


def save_cameras(path, cams, extra=None):
    doc = {"cameras": {name: cam.to_dict() for name, cam in cams.items()}, **(extra or {})}
    Path(path).write_text(json.dumps(doc, indent=2))


def load_cameras(path):
    doc = json.loads(Path(path).read_text())
    return {name: Camera.from_dict(d) for name, d in doc["cameras"].items()}
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_camera.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add balltrack/camera.py tests/test_camera.py
git commit -m "feat: camera model with factory intrinsics, look_at, visibility"
```

---

### Task 3: Take directory access

**Files:**
- Create: `balltrack/take.py`, `tests/test_take.py`

**Interfaces:**
- Consumes: `balltrack.camera.load_factory_conf`
- Produces:
  - `CAMS = ("cam0", "cam1")`; `REPO: Path` (the repo root)
  - `Take(path)`, which raises `FileNotFoundError` naming the missing file. Members:
    - paths: `.dir`, `.video(cam) -> Path`, `.track_dir`, `.calib_dir` (both created on
      access), `.median_path(cam)`, `.clicks_path`, `.cameras_path`
    - camera data: `.serial(cam) -> str`, `.intrinsics(cam) -> (K, dist)`
    - clicks: `.load_clicks() -> dict[str, dict[str, list[float]]]` (always has both cams),
      `.save_clicks(d)` (atomic)

- [ ] **Step 1: Write the failing tests**

`tests/test_take.py`:
```python
import pytest

from balltrack.take import CAMS, Take


def test_paths_and_serials(fake_take):
    t = Take(fake_take)
    assert t.video("cam1") == fake_take / "cam1_synced.mkv"
    assert t.serial("cam0") == "305972320"
    assert t.calib_dir == fake_take / "track" / "calib" and t.calib_dir.is_dir()
    assert t.cameras_path == fake_take / "track" / "cameras.json"
    K, dist = t.intrinsics("cam1")
    assert K[0, 0] == pytest.approx(369.0121882413) and dist.shape == (8,)


def test_missing_video_names_the_file(fake_take):
    (fake_take / "cam1_synced.mkv").unlink()
    with pytest.raises(FileNotFoundError, match="cam1_synced.mkv"):
        Take(fake_take)


def test_clicks_default_and_roundtrip(fake_take):
    t = Take(fake_take)
    assert t.load_clicks() == {c: {} for c in CAMS}
    t.save_clicks({"cam0": {"T": [100.5, 200.25]}, "cam1": {}})
    assert Take(fake_take).load_clicks()["cam0"]["T"] == [100.5, 200.25]
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_take.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.take'`.

- [ ] **Step 3: Implement `balltrack/take.py`**

```python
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
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_take.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add balltrack/take.py tests/test_take.py
git commit -m "feat: Take directory access with clicks persistence"
```

---

### Task 4: Pose solve and accuracy estimates

**Files:**
- Create: `balltrack/calib/__init__.py` (empty docstring), `balltrack/calib/pose.py`, `tests/test_pose.py`

**Interfaces:**
- Consumes: `balltrack.court.LANDMARKS`, `balltrack.camera.Camera`
- Produces:
  - `MIN_POINTS = 6`
  - `solve_pose(names: list[str], uv: array (N,2), K, dist) -> tuple[Camera, np.ndarray]`,
    returning the camera and per-point residuals in px (N,). Raises `ValueError` if
    `len(names) < MIN_POINTS` or a name is unknown.
  - `rms(residuals) -> float`
  - `baseline(a: Camera, b: Camera) -> float` (metres)
  - `depth_error(range_m, f_px, baseline_m, sigma_px=1.0) -> float` (metres)

- [ ] **Step 1: Write the failing tests**

`tests/test_pose.py`:
```python
import numpy as np
import pytest

from balltrack.calib.pose import MIN_POINTS, baseline, depth_error, rms, solve_pose
from balltrack.court import LANDMARKS


def visible_clicks(cam, noise_px=0.0, seed=0):
    names = [n for n in LANDMARKS if cam.visible(np.array([LANDMARKS[n]]))[0]]
    uv = cam.project(np.array([LANDMARKS[n] for n in names]))
    uv += np.random.default_rng(seed).normal(0, noise_px, uv.shape)
    return names, uv


def test_recovers_pose_from_noisy_clicks(synth_cams):
    cam = synth_cams["cam0"]
    names, uv = visible_clicks(cam, noise_px=0.5)
    assert len(names) >= 8
    got, res = solve_pose(names, uv, cam.K, cam.dist)
    assert np.linalg.norm(got.center() - cam.center()) < 0.05
    assert rms(res) < 1.0


def test_swapped_labels_show_large_residual(synth_cams):
    cam = synth_cams["cam0"]
    names, uv = visible_clicks(cam)
    i, j = names.index("fw_tin_L"), names.index("fw_out_R")
    uv[[i, j]] = uv[[j, i]]
    _, res = solve_pose(names, uv, cam.K, cam.dist)
    assert res.max() > 5.0


def test_too_few_points_raises(synth_cams):
    cam = synth_cams["cam0"]
    names, uv = visible_clicks(cam)
    with pytest.raises(ValueError, match="at least 6"):
        solve_pose(names[: MIN_POINTS - 1], uv[: MIN_POINTS - 1], cam.K, cam.dist)


def test_unknown_landmark_raises(synth_cams):
    cam = synth_cams["cam0"]
    names, uv = visible_clicks(cam)
    names[0] = "nope"
    with pytest.raises(ValueError, match="nope"):
        solve_pose(names, uv, cam.K, cam.dist)


def test_baseline_and_depth_error(synth_cams):
    assert baseline(synth_cams["cam0"], synth_cams["cam1"]) == pytest.approx(0.30)
    assert depth_error(9.0, 367.0, 0.2) == pytest.approx(81 / 73.4)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_pose.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.calib'`.

- [ ] **Step 3: Implement**

`balltrack/calib/__init__.py`:
```python
"""Court calibration: camera poses from clicked court landmarks."""
```

`balltrack/calib/pose.py`:
```python
"""Camera pose in court coordinates from clicked landmarks, plus accuracy estimates."""
import cv2
import numpy as np

from ..camera import Camera
from ..court import LANDMARKS

MIN_POINTS = 6


def solve_pose(names, uv, K, dist):
    """SQPnP + LM refinement. Returns (camera, per-point reprojection residuals in px)."""
    if len(names) < MIN_POINTS:
        raise ValueError(f"need at least {MIN_POINTS} landmarks, got {len(names)}")
    unknown = [n for n in names if n not in LANDMARKS]
    if unknown:
        raise ValueError(f"unknown landmarks: {unknown}")
    X = np.array([LANDMARKS[n] for n in names], float)
    uv = np.asarray(uv, float).reshape(-1, 2)
    ok, rvec, tvec = cv2.solvePnP(X, uv, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(X, uv, K, dist, rvec, tvec)
    cam = Camera(K, dist, rvec, tvec)
    return cam, np.linalg.norm(cam.project(X) - uv, axis=1)


def rms(residuals):
    return float(np.sqrt(np.mean(np.square(residuals))))


def baseline(a, b):
    return float(np.linalg.norm(a.center() - b.center()))


def depth_error(range_m, f_px, baseline_m, sigma_px=1.0):
    """Stereo depth std-dev along the viewing direction: Z² σ / (f b)."""
    return range_m**2 * sigma_px / (f_px * baseline_m)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_pose.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add balltrack/calib/__init__.py balltrack/calib/pose.py tests/test_pose.py
git commit -m "feat: landmark pose solve with residuals and depth-error estimate"
```

---

### Task 5: Frames — reading, median background, stability shift

**Files:**
- Create: `balltrack/calib/frames.py`, `tests/test_frames.py`

**Interfaces:**
- Consumes: `balltrack.camera.SVGA`
- Produces:
  - `video_duration(video) -> float` (seconds)
  - `read_frame_at(video, t_s: float, size=SVGA) -> np.ndarray (H,W,3) uint8 BGR`. `t_s` is
    relative to the video's first frame, whatever its pts offset. Raises `RuntimeError` if no
    frame is returned.
  - `median_stack(frames: list[np.ndarray]) -> np.ndarray uint8`
  - `median_background(video, t0: float, t1: float, n: int) -> np.ndarray`: the median of `n`
    frames evenly spaced over [t0, t1)
  - `image_shift(a, b) -> tuple[float, float]`: (dx, dy) such that `b` ≈ `a` translated by
    (dx, dy) px

- [ ] **Step 1: Write the failing tests**

`tests/test_frames.py`:
```python
import cv2
import numpy as np
import pytest

from balltrack.calib.frames import (image_shift, median_background, median_stack,
                                    read_frame_at, video_duration)
from conftest import make_video


def test_read_frame_with_ts_offset_and_spaces(tmp_path):
    d = tmp_path / "videos @ ca" / "a take"
    d.mkdir(parents=True)
    v = d / "cam0_synced.mkv"
    make_video(v, seconds=2.0, offset=6.8)
    assert video_duration(v) == pytest.approx(2.0, abs=0.1)
    f = read_frame_at(v, 0.5)
    assert f.shape == (600, 960, 3) and f.dtype == np.uint8 and f.std() > 10


def test_read_frame_past_end_raises(tmp_path):
    v = tmp_path / "v.mkv"
    make_video(v, seconds=1.0)
    with pytest.raises(RuntimeError, match="no frame"):
        read_frame_at(v, 5.0)


def test_median_stack_removes_transient_object():
    bg = np.full((20, 30, 3), 100, np.uint8)
    frames = [bg.copy() for _ in range(5)]
    frames[2][5:10, 5:10] = 0          # a "player" in one frame only
    np.testing.assert_array_equal(median_stack(frames), bg)


def test_median_background_shape(tmp_path):
    v = tmp_path / "v.mkv"
    make_video(v, seconds=2.0)
    assert median_background(v, 0.0, 2.0, 5).shape == (600, 960, 3)


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (600, 960)).astype(np.uint8), (0, 0), 3)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_image_shift_detects_translation():
    a = _texture()
    M = np.float32([[1, 0, 3], [0, 1, -2]])
    b = cv2.warpAffine(a, M, (960, 600), borderMode=cv2.BORDER_REFLECT)
    dx, dy = image_shift(a, b)
    assert dx == pytest.approx(3, abs=0.2) and dy == pytest.approx(-2, abs=0.2)


def test_image_shift_zero_for_identical():
    a = _texture(1)
    dx, dy = image_shift(a, a)
    assert abs(dx) < 0.05 and abs(dy) < 0.05
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_frames.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.calib.frames'`.

- [ ] **Step 3: Implement `balltrack/calib/frames.py`**

```python
"""Frame access via ffmpeg, player-free median backgrounds, and rig-stability shifts."""
import subprocess

import cv2
import numpy as np

from ..camera import SVGA


def video_duration(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        check=True, capture_output=True, text=True).stdout
    return float(out.strip())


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
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_frames.py -v`
Expected: 6 passed. If `test_image_shift_detects_translation` fails only because both signs
are flipped, return `-dx, -dy` in `image_shift`. The documented contract is "b ≈ a translated
by (dx, dy)". Don't change the test.

- [ ] **Step 5: Commit**

```bash
git add balltrack/calib/frames.py tests/test_frames.py
git commit -m "feat: frame reads, median backgrounds, stability shift"
```

---

### Task 6: Court overlay drawing

**Files:**
- Create: `balltrack/calib/overlay.py`, `tests/test_overlay.py`

**Interfaces:**
- Consumes:
  - `balltrack.court`: `LINES`, `LANDMARKS`, `segment_points`
  - `balltrack.camera.Camera`
- Produces:
  - `court_polylines(cam, lines=LINES, step=0.02) -> list[np.ndarray (N,2)]`: only visible
    runs, each ≥ 2 points
  - `visible_landmarks(cam) -> dict[str, np.ndarray (2,)]`
  - `draw_court(img, cam, lines=LINES, color=(0, 220, 255)) -> np.ndarray` (a copy)
  - `draw_clicks(img, cam, clicks: dict[str, list[float]]) -> np.ndarray` (a copy): green
    circle at the click, red cross at the projection, a line between them, and the name

- [ ] **Step 1: Write the failing tests**

`tests/test_overlay.py`:
```python
import numpy as np

from balltrack.calib.overlay import court_polylines, draw_clicks, draw_court, visible_landmarks
from balltrack.court import LANDMARKS, LINES


def test_polylines_inside_image(synth_cams):
    cam = synth_cams["cam0"]
    polys = court_polylines(cam)
    assert len(polys) >= 5
    for p in polys:
        assert len(p) >= 2
        assert (p[:, 0] >= 0).all() and (p[:, 0] <= 959).all()
        assert (p[:, 1] >= 0).all() and (p[:, 1] <= 599).all()


def test_lines_behind_camera_are_not_drawn(synth_cams):
    cam = synth_cams["cam0"]            # looking at the front wall
    back = [l for l in LINES if l[0] in ("back_out", "floor_back", "corner_back_right")]
    assert court_polylines(cam, back) == []
    blank = np.zeros((600, 960, 3), np.uint8)
    assert draw_court(blank, cam, back).sum() == 0


def test_draw_court_marks_the_T(synth_cams):
    cam = synth_cams["cam0"]
    out = draw_court(np.zeros((600, 960, 3), np.uint8), cam)
    u, v = np.round(cam.project(np.array([LANDMARKS["T"]]))[0]).astype(int)
    assert out[v - 1: v + 2, u - 1: u + 2].sum() > 0


def test_visible_landmarks_and_draw_clicks(synth_cams):
    cam = synth_cams["cam0"]
    vis = visible_landmarks(cam)
    assert "fw_floor_L" in vis and "bw_out_R" not in vis
    clicks = {n: (uv + 2).tolist() for n, uv in list(vis.items())[:3]}
    blank = np.zeros((600, 960, 3), np.uint8)
    out = draw_clicks(blank, cam, clicks)
    assert out.sum() > 0 and blank.sum() == 0
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_overlay.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.calib.overlay'`.

- [ ] **Step 3: Implement `balltrack/calib/overlay.py`**

```python
"""Draw the court wireframe and clicked landmarks through a camera's lens model."""
import cv2
import numpy as np

from ..court import LANDMARKS, LINES, segment_points

_SHIFT = 4                        # cv2 sub-pixel drawing: coordinates × 2**4


def _fx(pts):
    return np.round(np.asarray(pts) * (1 << _SHIFT)).astype(np.int32)


def court_polylines(cam, lines=LINES, step=0.02):
    """Image polylines for the visible stretches of each court line (curved by distortion)."""
    out = []
    for _, p0, p1 in lines:
        pts = segment_points(p0, p1, step)
        idx = np.flatnonzero(cam.visible(pts))
        if len(idx) < 2:
            continue
        uv = cam.project(pts)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) >= 2:
                out.append(uv[run])
    return out


def visible_landmarks(cam):
    names = list(LANDMARKS)
    X = np.array([LANDMARKS[n] for n in names], float)
    vis, uv = cam.visible(X), cam.project(X)
    return {n: uv[i] for i, n in enumerate(names) if vis[i]}


def draw_court(img, cam, lines=LINES, color=(0, 220, 255)):
    out = img.copy()
    for pl in court_polylines(cam, lines):
        cv2.polylines(out, [_fx(pl)], False, color, 1, cv2.LINE_AA, shift=_SHIFT)
    return out


def draw_clicks(img, cam, clicks):
    out = img.copy()
    names = [n for n in clicks if n in LANDMARKS]
    if not names:
        return out
    proj = cam.project(np.array([LANDMARKS[n] for n in names], float))
    for n, p in zip(names, proj):
        c = np.asarray(clicks[n], float)
        cv2.line(out, tuple(_fx(c)), tuple(_fx(p)), (0, 0, 255), 1, cv2.LINE_AA, shift=_SHIFT)
        cv2.circle(out, tuple(_fx(c)), 5 << _SHIFT, (0, 255, 0), 1, cv2.LINE_AA, shift=_SHIFT)
        px, py = _fx(p)
        s = 4 << _SHIFT
        cv2.line(out, (px - s, py), (px + s, py), (0, 0, 255), 1, cv2.LINE_AA, shift=_SHIFT)
        cv2.line(out, (px, py - s), (px, py + s), (0, 0, 255), 1, cv2.LINE_AA, shift=_SHIFT)
        cv2.putText(out, n, (int(c[0]) + 7, int(c[1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (0, 255, 0), 1, cv2.LINE_AA)
    return out
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_overlay.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add balltrack/calib/overlay.py tests/test_overlay.py
git commit -m "feat: court wireframe and click overlays through the lens model"
```

---

### Task 7: Landmark click tool (server + page)

**Files:**
- Create: `balltrack/calib/server.py`, `balltrack/calib/static/click.html`, `tests/test_server.py`

**Interfaces:**
- Consumes:
  - `balltrack.calib.pose`: `solve_pose`, `rms`, `MIN_POINTS`
  - `balltrack.calib.overlay`: `court_polylines`, `visible_landmarks`
  - `balltrack.take`: `Take`, `CAMS`
  - `balltrack.court.LANDMARKS`
  - `balltrack.camera.SVGA`
- Produces:
  - `solve_view(clicks: dict[str, list[float]], K, dist) -> dict`, which never raises for bad
    geometry. It returns one of:
    - `{"solved": False, "needed": int}`
    - `{"solved": False, "error": str}`
    - `{"solved": True, "rms": float, "residuals": {name: px}, "projected": {name: [u, v]},
      "wireframe": [[[u, v], ...], ...]}`
  - `make_server(take: Take, port: int, host="127.0.0.1") -> ThreadingHTTPServer`
  - `serve(take, port=8765)`
  - HTTP routes:
    - `GET /` serves the page.
    - `GET /img/cam0.png` and `GET /img/cam1.png` serve the median images.
    - `GET /api/state` returns `{landmarks, clicks, image_size}`.
    - `POST /api/clicks` takes `{cam, clicks}`, saves them, and returns `solve_view(...)`. It
      answers 400 for an unknown cam or landmark.

- [ ] **Step 1: Write the failing tests**

`tests/test_server.py`:
```python
import json
import threading
import urllib.request

import cv2
import numpy as np

from balltrack.calib.server import make_server, solve_view
from balltrack.calib.overlay import visible_landmarks
from balltrack.take import Take


def exact_clicks(cam):
    return {n: uv.tolist() for n, uv in visible_landmarks(cam).items()}


def test_solve_view_needs_more_points(synth_cams):
    cam = synth_cams["cam0"]
    clicks = dict(list(exact_clicks(cam).items())[:4])
    assert solve_view(clicks, cam.K, cam.dist) == {"solved": False, "needed": 2}


def test_solve_view_exact(synth_cams):
    cam = synth_cams["cam0"]
    clicks = exact_clicks(cam)
    r = solve_view(clicks, cam.K, cam.dist)
    assert r["solved"] and r["rms"] < 1e-3
    assert set(clicks) <= set(r["projected"]) and len(r["wireframe"]) >= 5
    json.dumps(r)                                   # must be JSON-serialisable


def test_solve_view_degenerate_does_not_raise(synth_cams):
    cam = synth_cams["cam0"]
    clicks = {n: [480.0, 300.0] for n in list(exact_clicks(cam))[:6]}
    r = solve_view(clicks, cam.K, cam.dist)
    assert (not r["solved"]) or r["rms"] > 10


def _req(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_roundtrip(fake_take, synth_cams):
    take = Take(fake_take)
    for cam in ("cam0", "cam1"):
        cv2.imwrite(str(take.median_path(cam)), np.zeros((600, 960, 3), np.uint8))
    srv = make_server(take, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        status, body = _req(base + "/")
        assert status == 200 and b"<canvas" in body
        status, body = _req(base + "/img/cam1.png")
        assert status == 200 and body[:4] == b"\x89PNG"
        state = json.loads(_req(base + "/api/state")[1])
        assert "T" in state["landmarks"] and state["clicks"] == {"cam0": {}, "cam1": {}}
        clicks = exact_clicks(synth_cams["cam0"])
        status, body = _req(base + "/api/clicks", {"cam": "cam0", "clicks": clicks})
        assert status == 200 and json.loads(body)["solved"]
        assert Take(fake_take).load_clicks()["cam0"].keys() == clicks.keys()
        assert _req(base + "/api/clicks", {"cam": "cam9", "clicks": {}})[0] == 400
        assert _req(base + "/api/clicks", {"cam": "cam0", "clicks": {"bogus": [1, 2]}})[0] == 400
    finally:
        srv.shutdown()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_server.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.calib.server'`.

- [ ] **Step 3: Implement `balltrack/calib/server.py`**

```python
"""Local web tool for clicking court landmarks: `python -m balltrack calib-click <take>`."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from ..camera import SVGA
from ..court import LANDMARKS
from ..take import CAMS
from .overlay import court_polylines, visible_landmarks
from .pose import MIN_POINTS, rms, solve_pose

STATIC = Path(__file__).with_name("static")


def solve_view(clicks, K, dist):
    """Pose + diagnostics for one camera's clicks; errors are returned, never raised."""
    if len(clicks) < MIN_POINTS:
        return {"solved": False, "needed": MIN_POINTS - len(clicks)}
    names = sorted(clicks)
    try:
        cam, res = solve_pose(names, [clicks[n] for n in names], K, dist)
    except (ValueError, cv2.error) as e:
        return {"solved": False, "error": str(e)}
    return {
        "solved": True,
        "rms": rms(res),
        "residuals": {n: float(r) for n, r in zip(names, res)},
        "projected": {n: uv.tolist() for n, uv in visible_landmarks(cam).items()},
        "wireframe": [p.tolist() for p in court_polylines(cam)],
    }


def make_server(take, port, host="127.0.0.1"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path == "/":
                self._send(200, (STATIC / "click.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path in (f"/img/{c}.png" for c in CAMS):
                self._send(200, take.median_path(self.path[5:9]).read_bytes(), "image/png")
            elif self.path == "/api/state":
                self._json({"landmarks": {n: list(p) for n, p in LANDMARKS.items()},
                            "clicks": take.load_clicks(), "image_size": list(SVGA)})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/clicks":
                return self._send(404, b"not found", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            cam, new = body.get("cam"), body.get("clicks", {})
            if cam not in CAMS:
                return self._json({"error": f"unknown camera {cam!r}"}, 400)
            unknown = [n for n in new if n not in LANDMARKS]
            if unknown:
                return self._json({"error": f"unknown landmarks {unknown}"}, 400)
            clicks = take.load_clicks()
            clicks[cam] = {n: [float(u), float(v)] for n, (u, v) in new.items()}
            take.save_clicks(clicks)
            K, dist = take.intrinsics(cam)
            self._json(solve_view(clicks[cam], K, dist))

    return ThreadingHTTPServer((host, port), Handler)


def serve(take, port=8765):
    srv = make_server(take, port)
    print(f"Calibration tool: http://127.0.0.1:{srv.server_address[1]}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
```

- [ ] **Step 4: Implement `balltrack/calib/static/click.html`**

```html
<!doctype html>
<html><head><meta charset="utf-8"><title>Court calibration</title>
<style>
  body { margin: 0; font: 13px system-ui, sans-serif; display: flex; height: 100vh; background: #111; color: #ddd; }
  #side { width: 290px; overflow: auto; padding: 8px; border-right: 1px solid #333; flex: none; }
  #main { flex: 1; overflow: auto; }
  canvas#cv { display: block; cursor: crosshair; }
  .lm { padding: 2px 6px; cursor: pointer; border-radius: 3px; display: flex; justify-content: space-between; }
  .lm.sel { background: #235; }
  .lm.done { color: #8e8; }
  .bad { color: #f77; }
  #loupe { position: fixed; right: 12px; bottom: 12px; border: 2px solid #fff; image-rendering: pixelated; }
  button.on { background: #235; color: #fff; }
  p.help { color: #999; line-height: 1.4; }
</style></head>
<body>
<div id="side">
  <div><button data-cam="cam0">cam0</button> <button data-cam="cam1">cam1</button></div>
  <h3 id="status"></h3>
  <div id="list"></div>
  <p class="help">Pick a landmark (or press <b>N</b> for the next unplaced one), then click the
  <b>centre of the line</b> at that spot. Drag markers to adjust; arrow keys nudge the selected
  marker by ¼ px; <b>Delete</b> removes it. With 6+ points the fitted court is drawn in yellow
  and red crosses show where every landmark should be. Aim for 12–20 spread-out points and
  residuals under ~1.5 px.</p>
</div>
<div id="main"><canvas id="cv"></canvas></div>
<canvas id="loupe" width="220" height="220"></canvas>
<script>
const Z = 1.5, LZ = 8;                        // canvas zoom, loupe zoom
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const lp = document.getElementById('loupe'), lctx = lp.getContext('2d');
let state, cam = 'cam0', sel = null, drag = null, last = [0, 0];
const img = {}, fit = {};
// OpenCV pixel centres are integers; canvas pixel i spans [i, i+1).
const toS = u => (u + 0.5) * Z, toU = x => x / Z - 0.5;

async function init() {
  state = await (await fetch('/api/state')).json();
  for (const c of ['cam0', 'cam1']) {
    img[c] = new Image(); img[c].src = '/img/' + c + '.png'; await img[c].decode();
  }
  cv.width = state.image_size[0] * Z; cv.height = state.image_size[1] * Z;
  document.querySelectorAll('button[data-cam]').forEach(b => b.onclick = () => { cam = b.dataset.cam; sel = null; render(); });
  for (const c of ['cam0', 'cam1']) await post(c);
  render();
}
async function post(c) {
  const r = await fetch('/api/clicks', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ cam: c, clicks: state.clicks[c] }) });
  fit[c] = await r.json();
}
const clicks = () => state.clicks[cam];
const names = () => Object.keys(state.landmarks);

function render() {
  document.querySelectorAll('button[data-cam]').forEach(b => b.classList.toggle('on', b.dataset.cam === cam));
  const f = fit[cam], n = Object.keys(clicks()).length;
  document.getElementById('status').textContent =
    f && f.solved ? `${cam}: RMS ${f.rms.toFixed(2)} px · ${n} points`
    : f && f.error ? `${cam}: ${f.error}` : `${cam}: ${n} / 6 points`;
  const list = document.getElementById('list'); list.innerHTML = '';
  for (const name of names()) {
    const d = document.createElement('div');
    d.className = 'lm' + (name === sel ? ' sel' : '') + (name in clicks() ? ' done' : '');
    const r = f && f.solved && f.residuals[name] !== undefined ? f.residuals[name] : null;
    d.innerHTML = `<span>${name}</span><span class="${r > 3 ? 'bad' : ''}">${r === null ? '' : r.toFixed(1) + ' px'}</span>`;
    d.onclick = () => { sel = name; render(); };
    list.appendChild(d);
  }
  ctx.drawImage(img[cam], 0, 0, cv.width, cv.height);
  ctx.font = '12px system-ui';
  if (f && f.solved) {
    ctx.strokeStyle = 'rgba(255,220,0,0.85)'; ctx.lineWidth = 1;
    for (const pl of f.wireframe) {
      ctx.beginPath();
      pl.forEach(([u, v], i) => i ? ctx.lineTo(toS(u), toS(v)) : ctx.moveTo(toS(u), toS(v)));
      ctx.stroke();
    }
    for (const [name, [u, v]] of Object.entries(f.projected)) {
      ctx.strokeStyle = '#f44'; cross(toS(u), toS(v), 5);
      if (!(name in clicks())) { ctx.fillStyle = '#f99'; ctx.fillText(name, toS(u) + 6, toS(v) - 6); }
    }
  }
  for (const [name, [u, v]] of Object.entries(clicks())) {
    ctx.strokeStyle = ctx.fillStyle = name === sel ? '#0ff' : '#0f0';
    ctx.beginPath(); ctx.arc(toS(u), toS(v), 6, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillText(name, toS(u) + 8, toS(v) + 14);
  }
  loupe(last);
}
function cross(x, y, s) { ctx.beginPath(); ctx.moveTo(x - s, y); ctx.lineTo(x + s, y); ctx.moveTo(x, y - s); ctx.lineTo(x, y + s); ctx.stroke(); }
function evUV(e) { const r = cv.getBoundingClientRect(); return [toU(e.clientX - r.left), toU(e.clientY - r.top)]; }
function hit(p) {
  for (const [name, q] of Object.entries(clicks())) if (Math.hypot(q[0] - p[0], q[1] - p[1]) < 8 / Z) return name;
  return null;
}
cv.onmousedown = e => {
  const p = evUV(e), h = hit(p);
  if (h) { sel = drag = h; render(); return; }
  if (sel) { clicks()[sel] = p; drag = sel; render(); }
};
cv.onmousemove = e => { last = evUV(e); if (drag) { clicks()[drag] = last; render(); } else loupe(last); };
window.onmouseup = async () => { if (drag) { drag = null; await post(cam); render(); } };
window.onkeydown = async e => {
  const nudge = { ArrowLeft: [-0.25, 0], ArrowRight: [0.25, 0], ArrowUp: [0, -0.25], ArrowDown: [0, 0.25] }[e.key];
  if (nudge && sel in clicks()) {
    e.preventDefault(); clicks()[sel] = [clicks()[sel][0] + nudge[0], clicks()[sel][1] + nudge[1]];
    last = clicks()[sel]; await post(cam); render();
  } else if ((e.key === 'Delete' || e.key === 'Backspace') && sel in clicks()) {
    delete clicks()[sel]; await post(cam); render();
  } else if (e.key === 'n' || e.key === 'N') {
    sel = names().find(n => !(n in clicks())) || null; render();
  }
};
function loupe([u, v]) {
  const s = lp.width / LZ;
  lctx.imageSmoothingEnabled = false;
  lctx.fillStyle = '#000'; lctx.fillRect(0, 0, lp.width, lp.height);
  lctx.drawImage(img[cam], u + 0.5 - s / 2, v + 0.5 - s / 2, s, s, 0, 0, lp.width, lp.height);
  const c = lp.width / 2; lctx.strokeStyle = '#f0f';
  lctx.beginPath(); lctx.moveTo(c, c - 10); lctx.lineTo(c, c + 10); lctx.moveTo(c - 10, c); lctx.lineTo(c + 10, c); lctx.stroke();
}
init();
</script>
</body></html>
```

- [ ] **Step 5: Run to verify pass**

Run: `uv run pytest tests/test_server.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add balltrack/calib/server.py balltrack/calib/static/click.html tests/test_server.py
git commit -m "feat: landmark click tool with live pose feedback"
```

---

### Task 8: Calibration commands + CLI

**Files:**
- Create: `balltrack/calib/commands.py`, `balltrack/cli.py`, `balltrack/__main__.py`, `tests/test_commands.py`

**Interfaces:**
- Consumes: everything above. `Take`, `CAMS`, `frames.*`, `pose.*`, `overlay.draw_court`,
  `overlay.draw_clicks`, `camera.save_cameras`
- Produces:
  - `class CalibrationError(Exception)`
  - `calib_frames(take, n=60) -> dict`, which writes:
    - `calib/cam{0,1}_median.png`
    - `calib/stability.json`: `{cam: {"mid_vs_start": [dx, dy], "end_vs_start": [dx, dy],
      "max_shift_px": float, "moved": bool}}`
  - `calib_solve(take) -> dict` (the report). It always writes `calib/report.json` and
    `calib/cam{0,1}_overlay.png` once both cams have enough clicks. It writes `cameras.json`
    only if every cam has RMS ≤ 3.0 px. It raises `CalibrationError` for too few clicks or
    RMS over 3.0.
  - CLI: `python -m balltrack {calib-frames,calib-click,calib-solve} TAKE [--n N] [--port P]`.
    It exits 0 on success and 1 on `CalibrationError` or `FileNotFoundError`.
  - `cameras.json` shape:
    - `{"cameras": {"cam0": Camera.to_dict(), "cam1": ...}, "report": {...}}`
    - where the report is `{"cam0": {"rms_px", "n_points", "residuals_px", "center_m"}, "cam1":
      ..., "baseline_m", "depth_err_m_per_px": {"5m", "9m"}}`

- [ ] **Step 1: Write the failing tests**

`tests/test_commands.py`:
```python
import json

import cv2
import numpy as np
import pytest

from balltrack.calib.commands import CalibrationError, calib_frames, calib_solve
from balltrack.calib.overlay import visible_landmarks
from balltrack.cli import main
from balltrack.take import Take
from conftest import make_video


def _prepare(fake_take, synth_cams, noise=0.3, drop_cam1=False):
    take = Take(fake_take)
    rng = np.random.default_rng(0)
    clicks = {}
    for cam, c in synth_cams.items():
        cv2.imwrite(str(take.median_path(cam)), np.full((600, 960, 3), 60, np.uint8))
        vis = visible_landmarks(c)
        clicks[cam] = {n: (uv + rng.normal(0, noise, 2)).tolist() for n, uv in vis.items()}
    if drop_cam1:
        clicks["cam1"] = dict(list(clicks["cam1"].items())[:3])
    take.save_clicks(clicks)
    return take


def test_calib_solve_writes_cameras_and_report(fake_take, synth_cams):
    take = _prepare(fake_take, synth_cams)
    rep = calib_solve(take)
    assert rep["baseline_m"] == pytest.approx(0.30, abs=0.02)
    assert rep["cam0"]["rms_px"] < 1.0
    assert rep["depth_err_m_per_px"]["9m"] > rep["depth_err_m_per_px"]["5m"]
    doc = json.loads(take.cameras_path.read_text())
    assert set(doc["cameras"]) == {"cam0", "cam1"} and "report" in doc
    for cam in ("cam0", "cam1"):
        assert (take.calib_dir / f"{cam}_overlay.png").is_file()


def test_calib_solve_refuses_too_few_clicks(fake_take, synth_cams):
    take = _prepare(fake_take, synth_cams, drop_cam1=True)
    with pytest.raises(CalibrationError, match="cam1: 3 landmarks"):
        calib_solve(take)
    assert not take.cameras_path.exists()


def test_calib_solve_refuses_bad_rms(fake_take, synth_cams):
    take = _prepare(fake_take, synth_cams, noise=8.0)
    with pytest.raises(CalibrationError, match="RMS"):
        calib_solve(take)
    assert not take.cameras_path.exists()
    assert (take.calib_dir / "report.json").is_file()


def test_cli_exit_codes(fake_take, synth_cams, capsys):
    _prepare(fake_take, synth_cams, drop_cam1=True)
    assert main(["calib-solve", str(fake_take)]) == 1
    assert "cam1: 3 landmarks" in capsys.readouterr().err
    assert main(["calib-solve", str(fake_take / "nope")]) == 1


def test_calib_frames_on_static_video(fake_take):
    for cam in ("cam0", "cam1"):
        make_video(fake_take / f"{cam}_synced.mkv", seconds=3.0)
    rep = calib_frames(Take(fake_take), n=6)
    for cam in ("cam0", "cam1"):
        assert rep[cam]["max_shift_px"] < 0.5 and not rep[cam]["moved"]
        assert Take(fake_take).median_path(cam).is_file()
    assert (Take(fake_take).calib_dir / "stability.json").is_file()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_commands.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.calib.commands'`.

- [ ] **Step 3: Implement `balltrack/calib/commands.py`**

```python
"""Calibration stages: median backgrounds + stability check, and pose solve + report."""
import json
import math

import cv2
import numpy as np

from ..camera import save_cameras
from ..take import CAMS
from .frames import image_shift, median_background, video_duration
from .overlay import draw_clicks, draw_court
from .pose import MIN_POINTS, baseline, depth_error, rms, solve_pose

MAX_RMS_PX = 3.0
MOVED_PX = 1.0


class CalibrationError(Exception):
    pass


def calib_frames(take, n=60):
    """Player-free median image per camera, and how far the view drifted over the take."""
    report = {}
    for cam in CAMS:
        video = take.video(cam)
        dur = video_duration(video)
        cv2.imwrite(str(take.median_path(cam)), median_background(video, 0.0, dur, n))
        k = max(3, n // 3)
        segs = [median_background(video, a * dur, b * dur, k)
                for a, b in ((0.0, 0.1), (0.45, 0.55), (0.9, 0.99))]
        mid, end = image_shift(segs[0], segs[1]), image_shift(segs[0], segs[2])
        worst = max(math.hypot(*mid), math.hypot(*end))
        report[cam] = {"mid_vs_start": list(mid), "end_vs_start": list(end),
                       "max_shift_px": worst, "moved": worst > MOVED_PX}
    (take.calib_dir / "stability.json").write_text(json.dumps(report, indent=2))
    return report


def calib_solve(take):
    clicks = take.load_clicks()
    for cam in CAMS:
        if len(clicks[cam]) < MIN_POINTS:
            raise CalibrationError(
                f"{cam}: {len(clicks[cam])} landmarks clicked, need {MIN_POINTS} (run calib-click)")
    cams, report = {}, {}
    for cam in CAMS:
        names = sorted(clicks[cam])
        K, dist = take.intrinsics(cam)
        camera, res = solve_pose(names, [clicks[cam][n] for n in names], K, dist)
        cams[cam] = camera
        report[cam] = {"rms_px": rms(res), "n_points": len(names),
                       "residuals_px": {n: float(r) for n, r in zip(names, res)},
                       "center_m": camera.center().tolist()}
        bg = cv2.imread(str(take.median_path(cam)))
        if bg is not None:
            out = draw_clicks(draw_court(bg, camera), camera, clicks[cam])
            cv2.imwrite(str(take.calib_dir / f"{cam}_overlay.png"), out)
    b = baseline(cams["cam0"], cams["cam1"])
    f = float(np.mean([c.K[0, 0] for c in cams.values()]))
    report["baseline_m"] = b
    report["depth_err_m_per_px"] = {"5m": depth_error(5.0, f, b), "9m": depth_error(9.0, f, b)}
    (take.calib_dir / "report.json").write_text(json.dumps(report, indent=2))
    bad = [f"{c} RMS {report[c]['rms_px']:.2f} px" for c in CAMS if report[c]["rms_px"] > MAX_RMS_PX]
    if bad:
        raise CalibrationError(f"{', '.join(bad)} > {MAX_RMS_PX} px: fix the worst clicks "
                               f"(see {take.calib_dir / 'report.json'})")
    save_cameras(take.cameras_path, cams, extra={"report": report})
    return report
```

- [ ] **Step 4: Implement the CLI**

`balltrack/cli.py`:
```python
"""`python -m balltrack <stage> <take_dir>`."""
import argparse
import json
import sys

from .take import Take


def main(argv=None):
    p = argparse.ArgumentParser(prog="balltrack")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("calib-frames", help="median backgrounds + rig stability check")
    s.add_argument("take")
    s.add_argument("--n", type=int, default=60, help="frames in the median")
    s = sub.add_parser("calib-click", help="open the landmark click tool")
    s.add_argument("take")
    s.add_argument("--port", type=int, default=8765)
    s = sub.add_parser("calib-solve", help="solve camera poses from clicks")
    s.add_argument("take")
    a = p.parse_args(argv)

    from .calib.commands import CalibrationError, calib_frames, calib_solve
    try:
        take = Take(a.take)
        if a.cmd == "calib-frames":
            rep = calib_frames(take, a.n)
            for cam, r in rep.items():
                flag = "  <-- MOVED: calibrate segments separately" if r["moved"] else ""
                print(f"{cam}: max drift {r['max_shift_px']:.2f} px{flag}")
            print(f"median images in {take.calib_dir}")
        elif a.cmd == "calib-click":
            from .calib.server import serve
            serve(take, a.port)
        elif a.cmd == "calib-solve":
            rep = calib_solve(take)
            for cam in ("cam0", "cam1"):
                r = rep[cam]
                print(f"{cam}: RMS {r['rms_px']:.2f} px over {r['n_points']} points, "
                      f"camera at {[round(x, 3) for x in r['center_m']]} m")
            e = rep["depth_err_m_per_px"]
            print(f"baseline {rep['baseline_m'] * 100:.1f} cm -> depth error per px of detection "
                  f"error: {e['5m'] * 100:.0f} cm at 5 m, {e['9m'] * 100:.0f} cm at 9 m")
            print(f"wrote {take.cameras_path}")
    except (CalibrationError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
```

`balltrack/__main__.py`:
```python
import sys

from .cli import main

sys.exit(main())
```

- [ ] **Step 5: Run to verify pass, then the full suite**

Run: `uv run pytest tests/test_commands.py -v`
Expected: 5 passed.
Run: `uv run pytest -q`
Expected: all 35 tests pass.

- [ ] **Step 6: Commit**

```bash
git add balltrack/calib/commands.py balltrack/cli.py balltrack/__main__.py tests/test_commands.py
git commit -m "feat: calib-frames / calib-click / calib-solve commands"
```

---

### Task 9: Calibrate the real take (needs the user)

**Files:** none in git. Outputs go under `videos @ ca/recordings/2026-09-25_17-24-50/track/`.

- [ ] **Step 1: Build median backgrounds and check stability**

Run:
```bash
cd ~/squashrobot/squat
uv run python -m balltrack calib-frames "videos @ ca/recordings/2026-09-25_17-24-50"
```
Expected: two lines with "max drift" under 1 px, and no MOVED flags. Open
`track/calib/cam0_median.png` and `cam1_median.png` and confirm the players are gone and the
court lines are crisp. If a camera is flagged MOVED, stop and report to the user: segmented
calibration is then needed, which is outside this plan.

- [ ] **Step 2: The user clicks landmarks**

Run: `uv run python -m balltrack calib-click "videos @ ca/recordings/2026-09-25_17-24-50"`
Then give the user the URL and the instructions:
1. Do both cameras.
2. Place 12–20 spread-out landmarks on line centres.
3. Fix any landmark whose residual is flagged red.
4. Stop at RMS < 1.5 px.

Wait for the user to say they're done, then Ctrl-C the server.

- [ ] **Step 3: Solve and report**

Run: `uv run python -m balltrack calib-solve "videos @ ca/recordings/2026-09-25_17-24-50"`
Expected: exit 0. RMS under 1.5 px per camera. A baseline consistent with the rig (tens of
cm). Camera centres near the back-left corner and low (X ≈ 0–1, Y ≈ 0–1.5, Z ≈ 0.2–1 m).

- [ ] **Step 4: Visual check**

View `track/calib/cam0_overlay.png` and `cam1_overlay.png`. The yellow wireframe must lie on the
painted lines across the whole image, including near the edges where distortion is strongest.
If it drifts off only near the edges, the factory distortion model is suspect: report that to
the user rather than hacking around it. Show the overlays, baseline and depth-error numbers to
the user. That is the milestone 1 deliverable.

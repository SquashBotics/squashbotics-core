# Milestone 2 — Bootstrap Labels & Labelling Tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For a calibrated take segment:
- sample about 2,000 paired frames as clips
- pre-label them automatically, using motion candidates filtered by stereo consistency
- give the user a fast two-camera web tool to confirm and correct ball labels

The labels are stored in the spec's CSV format, ready for Milestone 3 training.

**Architecture:**
- **`FrameStore`** gives O(1) random access to any frame's JPEG bytes, read straight out of the
  synced `.mkv`. The byte index is cached per camera. The label tool serves these bytes to the
  browser unchanged.
- **`detect.motion`** finds small, dark, moving blobs away from players.
- **`stereo`** triangulates candidate pairs through the Milestone 1 calibration, keeps those
  consistent in both cameras, and computes the distorted epipolar curve for the tool.
- **`detect.bootstrap`** samples clips and writes `frames.json` and `suggestions.json`.
- **`label.store`** owns the label CSVs, including gap interpolation.
- **`label.server`** plus one HTML page make up the tool.

**Tech Stack:** Python 3.12, uv, NumPy, OpenCV 5 (headless), pytest, ffmpeg/ffprobe. The page
is plain HTML and JavaScript, as in Milestone 1.

**Spec:** `docs/superpowers/specs/2026-09-28-ball-3d-tracking-design.md`, Section 2 (2D
detection → Labelling loop, steps 1–2) and the label format. The spec was updated on
2026-09-28: bootstrap uses motion plus stereo consistency instead of pretrained TrackNetV3
(its checkpoint download is blocked for automated fetching).

## Global Constraints

- Frame index = pair index. Frame k of `cam0_synced.mkv` and of `cam1_synced.mkv` is the same
  moment, and a take whose two videos have different frame counts is refused.
- Times are seconds from the video's first frame, the same basis as `segments.json` and
  `calib.frames.read_frame_at`.
- Labels: `labels/cam{0,1}.csv` with columns exactly `pair, visible, u, v, source`, where
  `source` is `human` or `interp`.
  - `u` and `v` are pixel coordinates in OpenCV's convention (pixel centres at integers),
    written to 3 decimals, and empty when `visible` is 0.
  - Gap interpolation covers up to 5 frames, only between two *visible* human labels in the
    same clip.
- Clips: 16 consecutive pairs each, evenly spread over the take or segment. Clips starting in
  the last 15% of the pair range are `split: "val"` (held out), and no clip straddles that
  boundary.
- Stereo consistency: the worst of the two reprojection errors is at most 3.0 px, and the
  triangulated point lies inside the court box with a 0.3 m margin (z up to 6 m) and is visible
  to both cameras.
- Outputs live under `Take.out_dir` (`track/<segment>/` or `track/`):
  - `labels/frames.json`, `labels/suggestions.json`, `labels/cam0.csv`, `labels/cam1.csv`
  - the frame-index cache is per take: `track/cache/cam{0,1}_index.npz`
- Take paths contain spaces and `@`. Every subprocess call uses list arguments.
- Nothing under `videos @ ca/` is committed.

## Review Focus

1. **The ball is hidden in some frames.** The user marks it not-visible, and interpolation must
   never bridge across that frame. Covered by
   `test_fill_gaps_never_bridges_an_invisible_label` (Task 4).
2. **The user corrects a label they already set.** The new label replaces the old one and the
   interpolated frames around it are recomputed, with no stale interpolated points. Covered by
   `test_relabel_recomputes_interpolation` (Task 4).
3. **The tool is restarted mid-session.** All labels reload, and the page resumes at the first
   unlabelled frame. Covered by `test_labels_persist_across_store_reload` (Task 4) and the
   `idx = first !done` logic (Task 6).
4. **Clips at the edge of the take or segment** (the first and last frames have no neighbour
   on one side) must still produce candidates, not crash. Covered by `test_neighbours_at_edges`
   (Task 5).
5. **The two videos have different frame counts, or the epipolar ray leaves the other camera's
   view.** Bootstrap must refuse clearly, and the tool must draw no curve rather than a garbage
   one. Covered by `test_bootstrap_refuses_mismatched_frame_counts` (Task 5) and
   `test_epipolar_polyline_empty_when_out_of_view` (Task 3).

---

## File Structure

```
balltrack/
  framestore.py            FrameStore: JPEG byte index, jpeg(k), frame(k), t(k), index_at(t)
  take.py                  (modify) frames(cam), pair_range(), cameras(), labels_dir
  stereo.py                undistort, triangulate, in_court, match_candidates, epipolar_polyline
  detect/
    __init__.py
    motion.py              valid_mask, motion_candidates
    bootstrap.py           sample_clips, neighbours, bootstrap
  label/
    __init__.py
    store.py               LabelStore (CSV, set/clear, fill_gaps, counts)
    server.py              load_session, make_server, serve
    static/label.html      labelling UI
  cli.py                   (modify) bootstrap, label subcommands
tests/
  conftest.py              (modify) write_frames(), stereo_take fixture
  test_framestore.py  test_motion.py  test_stereo.py  test_label_store.py
  test_bootstrap.py   test_label_server.py
```

---

### Task 1: FrameStore + Take accessors

**Files:**
- Create: `balltrack/framestore.py`, `tests/test_framestore.py`
- Modify: `balltrack/take.py`, `tests/conftest.py` (add `write_frames`), `tests/test_take.py`

**Interfaces:**
- Consumes: `Take.out_dir`, `Take.time_range()`, `Take.cameras_path` (Milestone 1);
  `camera.load_cameras`
- Produces:
  - `FrameStore(video, cache=None)` with:
    - `len()`
    - `.jpeg(k) -> bytes` (raises `IndexError` out of range)
    - `.frame(k) -> np.ndarray (H,W,3) BGR`
    - `.t(k) -> float` (seconds since the first frame)
    - `.index_at(t) -> int` (first frame with `t(k) >= t`, clipped)
  - `Take.frames(cam) -> FrameStore` (memoised; cache at `track/cache/{cam}_index.npz`)
  - `Take.pair_range() -> (k0, k1)` (half-open, from `time_range()` on cam0)
  - `Take.cameras() -> dict[str, Camera]`, which raises `FileNotFoundError` "... run
    calib-solve first"
  - `Take.labels_dir -> Path` (created)
  - conftest: `write_frames(path, frames, fps=30)`

- [ ] **Step 1: Add the `write_frames` helper to `tests/conftest.py`** (append after `make_video`)

```python
def write_frames(path, frames, fps=30):
    """Encode a list of BGR uint8 frames as an MJPEG mkv."""
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "mjpeg", "-q:v", "2", str(path)],
        stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    assert p.wait() == 0
```

- [ ] **Step 2: Write the failing tests**

`tests/test_framestore.py`:
```python
import numpy as np
import pytest

from balltrack import framestore
from balltrack.calib.frames import read_frame_at
from balltrack.framestore import FrameStore
from conftest import make_video


def test_index_and_random_access(tmp_path):
    v = tmp_path / "v.mkv"
    make_video(v, seconds=2.0)
    fs = FrameStore(v)
    assert len(fs) == 60
    assert fs.jpeg(0)[:2] == b"\xff\xd8" and fs.jpeg(59)[-2:] == b"\xff\xd9"
    ref = read_frame_at(v, 10 / 30)
    assert np.mean(np.abs(fs.frame(10).astype(int) - ref)) < 2
    assert fs.t(30) == pytest.approx(1.0, abs=0.02)
    assert fs.index_at(1.0) == 30 and fs.index_at(99.0) == 59 and fs.index_at(-1) == 0


def test_out_of_range_raises(tmp_path):
    v = tmp_path / "v.mkv"
    make_video(v, seconds=1.0)
    fs = FrameStore(v)
    with pytest.raises(IndexError):
        fs.jpeg(len(fs))


def test_cache_reused_then_invalidated(tmp_path, monkeypatch):
    v, cache = tmp_path / "v.mkv", tmp_path / "cache" / "v_index.npz"
    make_video(v, seconds=1.0)
    FrameStore(v, cache)
    assert cache.is_file()

    def boom(_):
        raise AssertionError("index rebuilt")
    monkeypatch.setattr(framestore, "_build_index", boom)
    assert len(FrameStore(v, cache)) == 30              # served from cache
    make_video(v, seconds=2.0)                          # video changed
    monkeypatch.undo()
    assert len(FrameStore(v, cache)) == 60
```

Append to `tests/test_take.py`:
```python
import json as _json

from conftest import make_video


def test_cameras_missing_says_run_calib_solve(fake_take):
    with pytest.raises(FileNotFoundError, match="run calib-solve first"):
        Take(fake_take).cameras()


def test_pair_range_for_segment_and_labels_dir(fake_take):
    for cam in CAMS:
        make_video(fake_take / f"{cam}_synced.mkv", seconds=2.0)
    (fake_take / "track").mkdir(exist_ok=True)
    (fake_take / "track" / "segments.json").write_text(_json.dumps({"S": {"t0": 0.5, "t1": 1.5}}))
    t = Take(fake_take, segment="S")
    assert t.pair_range() == (15, 45)
    assert t.labels_dir == fake_take / "track" / "S" / "labels" and t.labels_dir.is_dir()
    assert t.frames("cam0") is t.frames("cam0")
    assert (fake_take / "track" / "cache" / "cam0_index.npz").is_file()
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_framestore.py tests/test_take.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.framestore'`, plus
`AttributeError` for `cameras` and `pair_range`.

- [ ] **Step 4: Implement `balltrack/framestore.py`**

```python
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
```

- [ ] **Step 5: Add the Take accessors** in `balltrack/take.py`

Add the import `from .camera import load_cameras, load_factory_conf` (replacing the existing
`from .camera import load_factory_conf`). Set `self._frames = {}` at the end of `__init__`. Then
add these methods to `Take`:
```python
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

    def cameras(self):
        if not self.cameras_path.is_file():
            raise FileNotFoundError(f"missing {self.cameras_path}: run calib-solve first")
        return load_cameras(self.cameras_path)

    @property
    def labels_dir(self):
        d = self.out_dir / "labels"
        d.mkdir(exist_ok=True)
        return d
```

- [ ] **Step 6: Run to verify pass**

Run: `uv run pytest tests/test_framestore.py tests/test_take.py -q`
Expected: 8 passed.

- [ ] **Step 7: Commit**

```bash
git add balltrack/framestore.py balltrack/take.py tests/conftest.py tests/test_framestore.py tests/test_take.py
git commit -m "feat: FrameStore random JPEG access and Take frame/label accessors"
```

---

### Task 2: Motion candidates

**Files:**
- Create: `balltrack/detect/__init__.py`, `balltrack/detect/motion.py`, `tests/test_motion.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `valid_mask(background_bgr, thresh=60) -> np.ndarray bool (H,W)`: True inside the lens
    circle
  - `motion_candidates(prev, cur, nxt, background, mask=None, k=3)
    -> list[tuple[float, float, float]]`: `(u, v, score)`, best first, at most k
  - Module constants: `DIFF_THRESH=20`, `MIN_AREA=2`, `MAX_AREA=250`, `PLAYER_AREA=400`,
    `PLAYER_MARGIN=15`, `MIN_DARK=8`

- [ ] **Step 1: Write the failing tests**

`tests/test_motion.py`:
```python
import cv2
import numpy as np

from balltrack.detect.motion import motion_candidates, valid_mask

BG = 180


def _frames(dot_xs, dot_y=300, dot_val=40, player_x=None, extra=None):
    """Three frames on a flat background with a moving dot, optional textured 'player'."""
    rng = np.random.default_rng(0)
    texture = rng.integers(0, 120, (150, 80)).astype(np.uint8)
    out = []
    for i, x in enumerate(dot_xs):
        f = np.full((600, 960), BG, np.uint8)
        cv2.circle(f, (x, dot_y), 2, dot_val, -1)
        if player_x is not None:
            px = player_x + 10 * i
            f[250:400, px:px + 80] = texture
        if extra is not None:
            ex, ey, ev = extra[i]
            cv2.circle(f, (ex, ey), 2, ev, -1)
        out.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    return out


def _bg():
    return np.full((600, 960, 3), BG, np.uint8)


def test_finds_moving_dark_dot():
    p, c, n = _frames([100, 200, 300])
    cands = motion_candidates(p, c, n, _bg())
    assert len(cands) == 1
    u, v, score = cands[0]
    assert abs(u - 200) < 0.5 and abs(v - 300) < 0.5 and score > 0


def test_static_frames_give_nothing():
    p, c, n = _frames([200, 200, 200])
    assert motion_candidates(p, c, n, _bg()) == []


def test_ignores_dot_next_to_player_and_bright_dots():
    # dot 8 px left of the moving player's edge; a bright moving dot elsewhere
    p, c, n = _frames([592, 592 - 1, 592 - 2], player_x=590,
                      extra=[(100, 100, 250), (200, 100, 250), (300, 100, 250)])
    p2, c2, n2 = _frames([150, 250, 350], player_x=590)   # control: far dot still found
    assert motion_candidates(p, c, n, _bg()) == []
    found = motion_candidates(p2, c2, n2, _bg())
    assert len(found) == 1 and abs(found[0][0] - 250) < 0.5


def test_mask_excludes_region():
    p, c, n = _frames([100, 200, 300])
    mask = np.ones((600, 960), bool)
    mask[:, :250] = False
    assert motion_candidates(p, c, n, _bg(), mask=mask) == []
    vign = np.zeros((600, 960, 3), np.uint8)
    cv2.circle(vign, (480, 300), 280, (170, 170, 170), -1)
    vm = valid_mask(vign)
    assert vm[300, 480] and not vm[5, 5]
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_motion.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.detect'`.

- [ ] **Step 3: Implement**

`balltrack/detect/__init__.py`:
```python
"""2D ball detection: bootstrap candidates now, the trained detector in Milestone 3."""
```

`balltrack/detect/motion.py`:
```python
"""Ball candidates from three-frame differencing: small, dark, moving blobs away from players.

A pixel counts as moving in `cur` only if it differs from BOTH neighbours, which removes the
ghost a moving object leaves at its old and new positions. Players move too, and their
differences fragment into many small blobs, so moving regions are first closed into
people-sized components and everything near those is excluded.
"""
import cv2
import numpy as np

DIFF_THRESH = 20      # grey levels
MIN_AREA, MAX_AREA = 2, 250
PLAYER_AREA = 400     # closed moving regions at least this big are people / rackets
PLAYER_MARGIN = 15    # px excluded around them
MIN_DARK = 8          # the ball must be this much darker than the background median


def valid_mask(background, thresh=60):
    """True inside the lens circle (the vignette corners are near-black in the median)."""
    g = cv2.GaussianBlur(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), (0, 0), 5)
    return g > thresh


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)


def motion_candidates(prev, cur, nxt, background, mask=None, k=3):
    """Up to k (u, v, score) ball candidates in `cur`, best (strongest motion) first."""
    gp, gc, gn, gb = _gray(prev), _gray(cur), _gray(nxt), _gray(background)
    d = np.minimum(np.abs(gc - gp), np.abs(gc - gn))
    moving = d > DIFF_THRESH
    if mask is not None:
        moving &= mask
    m = moving.astype(np.uint8)

    ell = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(9))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    big = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= PLAYER_AREA])
    near_player = cv2.dilate(big.astype(np.uint8), ell(2 * PLAYER_MARGIN + 1)) > 0

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not MIN_AREA <= area <= MAX_AREA:
            continue
        sel = lab[y:y + h, x:x + w] == i
        ys, xs = np.nonzero(sel)
        wts = d[y:y + h, x:x + w][sel].astype(float)
        u = x + float((xs * wts).sum() / wts.sum())
        v = y + float((ys * wts).sum() / wts.sum())
        if near_player[int(round(v)), int(round(u))]:
            continue
        dark = float(gb[y:y + h, x:x + w][sel].mean() - gc[y:y + h, x:x + w][sel].mean())
        if dark < MIN_DARK:
            continue
        out.append((u, v, float(wts.mean())))
    out.sort(key=lambda c: -c[2])
    return out[:k]
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_motion.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add balltrack/detect/__init__.py balltrack/detect/motion.py tests/test_motion.py
git commit -m "feat: three-frame motion ball candidates with player exclusion"
```

---

### Task 3: Stereo geometry

**Files:**
- Create: `balltrack/stereo.py`, `tests/test_stereo.py`

**Interfaces:**
- Consumes: `camera.Camera` (`.K`, `.dist`, `.R`, `.tvec`, `.center()`, `.project()`,
  `.visible()`); `court.WIDTH`, `court.LENGTH`
- Produces:
  - `undistort(cam, uv (N,2)) -> (N,2)`: normalised coordinates
  - `triangulate(cam0, cam1, uv0, uv1) -> (X (3,), (e0, e1))`: the 3D point and each camera's
    reprojection error in px
  - `in_court(X, margin=0.3) -> bool`
  - `match_candidates(c0, c1, cam0, cam1, max_err=3.0, margin=0.3) -> list[dict]`: dicts
    `{"i", "j", "X": [x, y, z], "err": float}`, sorted by err
  - `epipolar_polyline(src, dst, uv, near=0.3, far=15.0, n=400) -> np.ndarray (M,2)` (M may
    be 0)

- [ ] **Step 1: Write the failing tests**

`tests/test_stereo.py`:
```python
import numpy as np

from balltrack.camera import Camera, look_at
from balltrack.stereo import epipolar_polyline, in_court, match_candidates, triangulate

P = np.array([2.5, 6.0, 1.3])


def test_triangulate_exact(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    X, (e0, e1) = triangulate(c0, c1, c0.project(P[None])[0], c1.project(P[None])[0])
    assert np.linalg.norm(X - P) < 1e-4 and e0 < 1e-3 and e1 < 1e-3


def test_match_keeps_consistent_pair_and_rejects_others(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    u0, u1 = c0.project(P[None])[0], c1.project(P[None])[0]
    c0_cands = [(*(u0 + [0, 40]), 5.0), (*u0, 9.0)]             # decoy first
    c1_cands = [(*u1, 7.0), (*(u1 + [60, -30]), 8.0)]
    m = match_candidates(c0_cands, c1_cands, c0, c1)
    assert m[0]["i"] == 1 and m[0]["j"] == 0 and m[0]["err"] < 0.01
    assert all(x["err"] <= 3.0 for x in m)
    assert np.allclose(m[0]["X"], P, atol=1e-3)


def test_in_court():
    assert in_court([3.2, 5.0, 1.0])
    assert in_court([-0.2, 9.9, 5.5])
    assert not in_court([-0.5, 5.0, 1.0]) and not in_court([3.0, 5.0, 6.5])


def _seg_dist(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
    return np.linalg.norm(a + t * (b - a) - p)


def test_epipolar_polyline_passes_through_true_point(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    poly = epipolar_polyline(c0, c1, c0.project(P[None])[0])
    target = c1.project(P[None])[0]
    assert len(poly) > 10
    assert min(_seg_dist(target, a, b) for a, b in zip(poly, poly[1:])) < 0.5


def test_epipolar_polyline_empty_when_out_of_view(synth_cams):
    c0 = synth_cams["cam0"]
    c = c0.center()
    away = Camera(c0.K, c0.dist, *look_at(c + [0, 0.3, 0], c + [0, -5.0, 0]))  # faces backwards
    poly = epipolar_polyline(c0, away, c0.project(P[None])[0])
    assert poly.shape == (0, 2)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_stereo.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.stereo'`.

- [ ] **Step 3: Implement `balltrack/stereo.py`**

```python
"""Two-view geometry in court coordinates: triangulation, candidate matching, epipolar curves.

Everything goes through each camera's full lens model, so wide-angle distortion is handled:
pixels are undistorted to normalised coordinates before any linear algebra, and epipolar
"lines" are sampled along the 3D ray and re-projected, which makes them curves in the image.
"""
import cv2
import numpy as np

from .court import LENGTH, WIDTH

_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)


def undistort(cam, uv):
    """Normalised image coordinates (x/z, y/z) for pixels uv (N,2)."""
    uv = np.asarray(uv, float).reshape(-1, 1, 2)
    return cv2.undistortPoints(uv, cam.K, cam.dist, criteria=_CRIT).reshape(-1, 2)


def triangulate(cam0, cam1, uv0, uv1):
    """3D point from one pixel per camera, plus its reprojection error (px) in each camera."""
    n0, n1 = undistort(cam0, uv0), undistort(cam1, uv1)
    P0 = np.hstack([cam0.R, cam0.tvec[:, None]])
    P1 = np.hstack([cam1.R, cam1.tvec[:, None]])
    Xh = cv2.triangulatePoints(P0, P1, n0.T, n1.T).ravel()
    X = Xh[:3] / Xh[3]
    e0 = float(np.linalg.norm(cam0.project(X[None])[0] - np.asarray(uv0, float)))
    e1 = float(np.linalg.norm(cam1.project(X[None])[0] - np.asarray(uv1, float)))
    return X, (e0, e1)


def in_court(X, margin=0.3):
    x, y, z = X
    return (-margin <= x <= WIDTH + margin and -margin <= y <= LENGTH + margin
            and -margin <= z <= 6.0)


def match_candidates(c0, c1, cam0, cam1, max_err=3.0, margin=0.3):
    """Candidate pairs (i from cam0, j from cam1) that are one consistent 3D point in the court.

    c0, c1: sequences whose items start with (u, v). Returns dicts {i, j, X, err}, best first,
    where err is the worse of the two reprojection errors.
    """
    out = []
    for i, a in enumerate(c0):
        for j, b in enumerate(c1):
            X, (e0, e1) = triangulate(cam0, cam1, a[:2], b[:2])
            err = max(e0, e1)
            if (err <= max_err and in_court(X, margin)
                    and cam0.visible(X[None])[0] and cam1.visible(X[None])[0]):
                out.append({"i": i, "j": j, "X": X.tolist(), "err": err})
    return sorted(out, key=lambda m: m["err"])


def epipolar_polyline(src, dst, uv, near=0.3, far=15.0, n=400):
    """Pixels in `dst` where the point seen at `uv` in `src` can appear (a distorted curve)."""
    x, y = undistort(src, uv)[0]
    ray = src.R.T @ np.array([x, y, 1.0])            # scaled so that depth == camera z
    pts = src.center() + np.geomspace(near, far, n)[:, None] * ray
    vis = dst.visible(pts)
    return dst.project(pts[vis]) if vis.any() else np.zeros((0, 2))
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_stereo.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add balltrack/stereo.py tests/test_stereo.py
git commit -m "feat: distortion-aware triangulation, candidate matching, epipolar curves"
```

---

### Task 4: Label store

**Files:**
- Create: `balltrack/label/__init__.py`, `balltrack/label/store.py`, `tests/test_label_store.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `LabelStore(labels_dir)` with:
    - `.data: dict[cam, dict[int pair, {"visible": bool, "u": float|None, "v": float|None,
      "source": "human"|"interp"}]]`
    - `.get(cam, pair)`
    - `.set(cam, pair, visible, u=None, v=None, source="human")`, which raises `ValueError`
      for a visible label without u or v
    - `.clear(cam, pair)`
    - `.fill_gaps(cam, pairs, max_gap=5)`
    - `.save()`
    - `.counts() -> {cam: {"human": int, "interp": int, "invisible": int}}`
  - Files: `labels_dir/cam0.csv` and `labels_dir/cam1.csv`, header `pair,visible,u,v,source`

- [ ] **Step 1: Write the failing tests**

`tests/test_label_store.py`:
```python
import csv

import pytest

from balltrack.label.store import LabelStore

CLIP = list(range(100, 116))


def test_labels_persist_across_store_reload(tmp_path):
    s = LabelStore(tmp_path)
    s.set("cam0", 101, True, 10.5, 20.25)
    s.set("cam1", 101, False)
    s.save()
    r = LabelStore(tmp_path)
    assert r.get("cam0", 101) == {"visible": True, "u": 10.5, "v": 20.25, "source": "human"}
    assert r.get("cam1", 101)["visible"] is False and r.get("cam1", 101)["u"] is None
    with open(tmp_path / "cam1.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [["pair", "visible", "u", "v", "source"], ["101", "0", "", "", "human"]]


def test_visible_needs_coordinates(tmp_path):
    with pytest.raises(ValueError):
        LabelStore(tmp_path).set("cam0", 1, True)


def test_fill_gaps_interpolates_short_gaps_only(tmp_path):
    s = LabelStore(tmp_path)
    s.set("cam0", 100, True, 0.0, 0.0)
    s.set("cam0", 104, True, 40.0, 8.0)           # gap of 3 -> filled
    s.set("cam0", 111, True, 0.0, 0.0)            # gap of 6 -> left alone
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 102) == {"visible": True, "u": 20.0, "v": 4.0, "source": "interp"}
    assert all(s.get("cam0", p) is None for p in range(105, 111))
    assert s.counts()["cam0"] == {"human": 3, "interp": 3, "invisible": 0}


def test_fill_gaps_never_bridges_an_invisible_label(tmp_path):
    s = LabelStore(tmp_path)
    s.set("cam0", 100, True, 0.0, 0.0)
    s.set("cam0", 102, False)
    s.set("cam0", 104, True, 40.0, 8.0)
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 101) is None and s.get("cam0", 103) is None


def test_relabel_recomputes_interpolation(tmp_path):
    s = LabelStore(tmp_path)
    s.set("cam0", 100, True, 0.0, 0.0)
    s.set("cam0", 102, True, 10.0, 0.0)
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 101)["u"] == 5.0
    s.set("cam0", 102, True, 30.0, 0.0)            # user corrects the label
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 101)["u"] == 15.0
    s.clear("cam0", 102)                           # ...then deletes it
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 101) is None
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_label_store.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.label'`.

- [ ] **Step 3: Implement**

`balltrack/label/__init__.py`:
```python
"""Human ball labels and the labelling tool."""
```

`balltrack/label/store.py`:
```python
"""Ball labels per camera, stored as labels/cam{0,1}.csv with pair, visible, u, v, source.

source is "human" for clicked labels and "interp" for frames filled in by linear interpolation
between two visible human labels at most `max_gap` frames apart in the same clip.
"""
import csv
from pathlib import Path

CAMS = ("cam0", "cam1")
FIELDS = ["pair", "visible", "u", "v", "source"]


class LabelStore:
    def __init__(self, labels_dir):
        self.dir = Path(labels_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.data = {c: {} for c in CAMS}
        for c in CAMS:
            if self._path(c).is_file():
                with open(self._path(c), newline="") as f:
                    for r in csv.DictReader(f):
                        vis = r["visible"] == "1"
                        self.data[c][int(r["pair"])] = {
                            "visible": vis, "u": float(r["u"]) if vis else None,
                            "v": float(r["v"]) if vis else None, "source": r["source"]}

    def _path(self, cam):
        return self.dir / f"{cam}.csv"

    def get(self, cam, pair):
        return self.data[cam].get(int(pair))

    def set(self, cam, pair, visible, u=None, v=None, source="human"):
        if visible and (u is None or v is None):
            raise ValueError("a visible label needs u and v")
        self.data[cam][int(pair)] = {"visible": bool(visible),
                                     "u": float(u) if visible else None,
                                     "v": float(v) if visible else None, "source": source}

    def clear(self, cam, pair):
        self.data[cam].pop(int(pair), None)

    def fill_gaps(self, cam, pairs, max_gap=5):
        """Recompute interpolated labels for one clip (`pairs`: its consecutive pair indices)."""
        d = self.data[cam]
        for p in pairs:
            if d.get(p, {}).get("source") == "interp":
                del d[p]
        labelled = [p for p in pairs if p in d]
        for a, b in zip(labelled, labelled[1:]):
            gap = [p for p in pairs if a < p < b]
            if not gap or len(gap) > max_gap or not (d[a]["visible"] and d[b]["visible"]):
                continue
            for p in gap:
                t = (p - a) / (b - a)
                d[p] = {"visible": True, "u": d[a]["u"] + t * (d[b]["u"] - d[a]["u"]),
                        "v": d[a]["v"] + t * (d[b]["v"] - d[a]["v"]), "source": "interp"}

    def save(self):
        for c in CAMS:
            tmp = self._path(c).with_suffix(".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(FIELDS)
                for p in sorted(self.data[c]):
                    r = self.data[c][p]
                    w.writerow([p, int(r["visible"]),
                                "" if r["u"] is None else f"{r['u']:.3f}",
                                "" if r["v"] is None else f"{r['v']:.3f}", r["source"]])
            tmp.replace(self._path(c))

    def counts(self):
        out = {}
        for c in CAMS:
            rs = self.data[c].values()
            out[c] = {"human": sum(r["source"] == "human" and r["visible"] for r in rs),
                      "interp": sum(r["source"] == "interp" for r in rs),
                      "invisible": sum(not r["visible"] for r in rs)}
        return out
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_label_store.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add balltrack/label/__init__.py balltrack/label/store.py tests/test_label_store.py
git commit -m "feat: label store with CSV persistence and gap interpolation"
```

---

### Task 5: Bootstrap (clip sampling + pre-labels) + CLI

**Files:**
- Create: `balltrack/detect/bootstrap.py`, `tests/test_bootstrap.py`
- Modify: `tests/conftest.py` (add the `stereo_take` fixture), `balltrack/cli.py` (add the
  `bootstrap` subcommand)

**Interfaces:**
- Consumes:
  - `Take.frames`, `Take.pair_range`, `Take.cameras`, `Take.median_path`, `Take.labels_dir`
    (Task 1 and Milestone 1)
  - `motion_candidates`, `valid_mask` (Task 2)
  - `match_candidates` (Task 3)
- Produces:
  - `CLIP_LEN = 16`, `VAL_FRAC = 0.15`
  - `sample_clips(k0, k1, n_frames, clip_len=CLIP_LEN, val_frac=VAL_FRAC, seed=0)
    -> list[{"clip": int, "start": int, "pairs": list[int], "split": "train"|"val"}]`
  - `neighbours(k, n, step=2) -> (prev, nxt)`, both ≠ k and inside [0, n)
  - `bootstrap(take, n_frames=2000, seed=0, workers=8) -> {"clips", "frames", "with_stereo",
    "val_clips"}`
  - Files:
    - `labels/frames.json`: `{"clips": [...]}`
    - `labels/suggestions.json`: `{"<pair>": {"cam0": [[u, v, score], ...], "cam1": [...],
      "stereo": null | {"cam0": [u, v], "cam1": [u, v], "X": [x, y, z], "err": float}}}`
  - CLI: `python -m balltrack bootstrap TAKE [--segment S] [--n 2000] [--seed 0]`

- [ ] **Step 1: Add the `stereo_take` fixture to `tests/conftest.py`**

```python
BALL_FROM, BALL_TO = (1.0, 5.0, 0.8), (5.0, 8.5, 2.5)   # straight flight, metres
N_STEREO = 48


@pytest.fixture
def stereo_take(fake_take, synth_cams):
    """fake_take with synthetic videos of a dark ball flying past both synthetic cameras,
    flat grey median images and cameras.json. Returns (take_dir, truth), where truth[cam] is
    the (N_STEREO, 2) true pixel track."""
    import cv2
    from balltrack.camera import save_cameras
    from balltrack.take import Take
    a, b = np.array(BALL_FROM), np.array(BALL_TO)
    X = a + np.linspace(0, 1, N_STEREO)[:, None] * (b - a)
    bg = np.full((600, 960, 3), 170, np.uint8)
    take = Take(fake_take)
    truth = {}
    for cam, c in synth_cams.items():
        truth[cam] = c.project(X)
        frames = []
        for u, v in truth[cam]:
            f = bg.copy()
            cv2.circle(f, (int(round(u * 16)), int(round(v * 16))), 3 * 16, (30, 30, 30), -1,
                       cv2.LINE_AA, shift=4)
            frames.append(f)
        write_frames(fake_take / f"{cam}_synced.mkv", frames)
        cv2.imwrite(str(take.median_path(cam)), bg)
    save_cameras(take.cameras_path, synth_cams)
    return fake_take, truth
```

- [ ] **Step 2: Write the failing tests**

`tests/test_bootstrap.py`:
```python
import json

import numpy as np
import pytest

from balltrack.cli import main
from balltrack.detect.bootstrap import CLIP_LEN, bootstrap, neighbours, sample_clips
from balltrack.take import Take
from conftest import make_video


def test_sample_clips_spread_split_and_deterministic():
    k0, k1 = 1000, 29000
    clips = sample_clips(k0, k1, 2000, seed=3)
    assert len(clips) == 2000 // CLIP_LEN
    val_start = k0 + round((k1 - k0) * 0.85)
    for c in clips:
        assert c["pairs"] == list(range(c["start"], c["start"] + CLIP_LEN))
        assert k0 <= c["start"] and c["pairs"][-1] < k1
        assert c["split"] == ("val" if c["start"] >= val_start else "train")
        assert not (c["start"] < val_start <= c["pairs"][-1])       # no straddling
    starts = [c["start"] for c in clips]
    assert starts == sorted(starts)
    assert 0.10 <= sum(c["split"] == "val" for c in clips) / len(clips) <= 0.20
    assert sample_clips(k0, k1, 2000, seed=3) == clips


def test_sample_clips_rejects_tiny_range():
    with pytest.raises(ValueError, match="shorter than one clip"):
        sample_clips(0, 10, 100)


def test_neighbours_at_edges():
    assert neighbours(50, 100) == (48, 52)
    assert neighbours(0, 100) == (4, 2)
    assert neighbours(99, 100) == (97, 95)
    p, q = neighbours(1, 100)
    assert p != 1 and q != 1


def test_bootstrap_finds_synthetic_ball(stereo_take):
    take_dir, truth = stereo_take
    rep = bootstrap(Take(take_dir), n_frames=16, seed=0, workers=2)
    assert rep["clips"] == 1 and rep["frames"] == 16
    lab = Take(take_dir).labels_dir
    clips = json.loads((lab / "frames.json").read_text())["clips"]
    sugg = json.loads((lab / "suggestions.json").read_text())
    good = 0
    for k in clips[0]["pairs"]:
        s = sugg[str(k)]["stereo"]
        if s and all(np.linalg.norm(np.array(s[c]) - truth[c][k]) < 1.0 for c in ("cam0", "cam1")):
            good += 1
    assert good >= 12, good
    assert rep["with_stereo"] >= good


def test_bootstrap_refuses_mismatched_frame_counts(stereo_take):
    take_dir, _ = stereo_take
    make_video(take_dir / "cam1_synced.mkv", seconds=1.0)          # 30 frames vs 48
    with pytest.raises(ValueError, match="frame counts differ"):
        bootstrap(Take(take_dir), n_frames=16)


def test_cli_bootstrap(stereo_take, capsys):
    take_dir, _ = stereo_take
    assert main(["bootstrap", str(take_dir), "--n", "16"]) == 0
    assert "stereo suggestions" in capsys.readouterr().out
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_bootstrap.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.detect.bootstrap'`.

- [ ] **Step 4: Implement `balltrack/detect/bootstrap.py`**

```python
"""Pick clips for labelling and pre-label them: motion candidates + stereo consistency."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..stereo import match_candidates
from ..take import CAMS
from .motion import motion_candidates, valid_mask

CLIP_LEN = 16
VAL_FRAC = 0.15


def sample_clips(k0, k1, n_frames, clip_len=CLIP_LEN, val_frac=VAL_FRAC, seed=0):
    """Evenly spread clips of consecutive pairs in [k0, k1); the last val_frac is held out."""
    if k1 - k0 < clip_len:
        raise ValueError(f"pair range {k0}..{k1} is shorter than one clip ({clip_len})")
    n_clips = max(1, n_frames // clip_len)
    val_start = k0 + int(round((k1 - k0) * (1 - val_frac)))
    rng = np.random.default_rng(seed)
    edges = np.linspace(k0, k1 - clip_len, n_clips + 1)
    clips = []
    for c in range(n_clips):
        lo = int(edges[c])
        hi = max(lo + 1, int(edges[c + 1]))
        s = int(rng.integers(lo, hi))
        if s < val_start < s + clip_len:           # don't straddle the held-out boundary
            s = val_start if val_start + clip_len <= k1 else val_start - clip_len
        clips.append({"clip": c, "start": s, "pairs": list(range(s, s + clip_len)),
                      "split": "val" if s >= val_start else "train"})
    return clips


def neighbours(k, n, step=2):
    """Frames to difference against: k±step, mirrored to one side at the ends of the video."""
    p, q = k - step, k + step
    if p < 0:
        p = min(k + 2 * step, n - 1)
    if q > n - 1:
        q = max(k - 2 * step, 0)
    return p, q


def bootstrap(take, n_frames=2000, seed=0, workers=8):
    cams = take.cameras()
    stores = {c: take.frames(c) for c in CAMS}
    n = len(stores["cam0"])
    if len(stores["cam1"]) != n:
        raise ValueError(f"frame counts differ: cam0 {n}, cam1 {len(stores['cam1'])}")
    backgrounds = {}
    for c in CAMS:
        bg = cv2.imread(str(take.median_path(c)))
        if bg is None:
            raise FileNotFoundError(f"missing {take.median_path(c)}: run calib-frames first")
        backgrounds[c] = (bg, valid_mask(bg))
    k0, k1 = take.pair_range()
    clips = sample_clips(k0, k1, n_frames, seed=seed)

    def one(k):
        p, q = neighbours(k, n)
        cands = {}
        for c in CAMS:
            fs = stores[c]
            bg, mask = backgrounds[c]
            cands[c] = motion_candidates(fs.frame(p), fs.frame(k), fs.frame(q), bg, mask)
        m = match_candidates(cands["cam0"], cands["cam1"], cams["cam0"], cams["cam1"])
        best = None
        if m:
            b = m[0]
            best = {"cam0": list(cands["cam0"][b["i"]][:2]), "cam1": list(cands["cam1"][b["j"]][:2]),
                    "X": b["X"], "err": b["err"]}
        return k, {"cam0": [list(x) for x in cands["cam0"]],
                   "cam1": [list(x) for x in cands["cam1"]], "stereo": best}

    pairs = [k for cl in clips for k in cl["pairs"]]
    with ThreadPoolExecutor(workers) as ex:
        sugg = dict(ex.map(one, pairs))
    d = take.labels_dir
    (d / "frames.json").write_text(json.dumps({"clips": clips}))
    (d / "suggestions.json").write_text(json.dumps({str(k): v for k, v in sugg.items()}))
    return {"clips": len(clips), "frames": len(pairs),
            "with_stereo": sum(v["stereo"] is not None for v in sugg.values()),
            "val_clips": sum(c["split"] == "val" for c in clips)}
```

- [ ] **Step 5: Add the `bootstrap` subcommand to `balltrack/cli.py`**

Add the parser, next to the other `sub.add_parser` calls and **before** the loop that adds
`--segment` to every subcommand:
```python
    s = sub.add_parser("bootstrap", help="sample clips and pre-label them for the label tool")
    s.add_argument("take")
    s.add_argument("--n", type=int, default=2000, help="frames to sample")
    s.add_argument("--seed", type=int, default=0)
```
Add the branch inside the `try:`, after the `calib-solve` branch:
```python
        elif a.cmd == "bootstrap":
            from .detect.bootstrap import bootstrap
            rep = bootstrap(take, a.n, a.seed)
            print(f"{rep['frames']} frames in {rep['clips']} clips ({rep['val_clips']} held out); "
                  f"{rep['with_stereo']} with stereo suggestions -> {take.labels_dir}")
```

- [ ] **Step 6: Run to verify pass, then the full suite**

Run: `uv run pytest tests/test_bootstrap.py -q`
Expected: 6 passed.
Run: `uv run pytest -q`
Expected: all pass (41 + 5 + 4 + 5 + 5 + 6 = 66).

- [ ] **Step 7: Commit**

```bash
git add balltrack/detect/bootstrap.py balltrack/cli.py tests/conftest.py tests/test_bootstrap.py
git commit -m "feat: bootstrap clip sampling and stereo-consistent pre-labels"
```

---

### Task 6: Labelling tool (server + page) + CLI

**Files:**
- Create: `balltrack/label/server.py`, `balltrack/label/static/label.html`, `tests/test_label_server.py`
- Modify: `balltrack/cli.py` (add the `label` subcommand)

**Interfaces:**
- Consumes:
  - `LabelStore` (Task 4)
  - `epipolar_polyline` (Task 3)
  - `Take.frames`, `Take.cameras`, `Take.labels_dir` (Task 1)
  - `frames.json` and `suggestions.json` (Task 5)
- Produces:
  - `load_session(take) -> (clips, suggestions)`, which raises `FileNotFoundError` "... run
    bootstrap first"
  - `make_server(take, port, host="127.0.0.1") -> ThreadingHTTPServer`; `serve(take,
    port=8766)`
  - HTTP routes:
    - `GET /` serves the page.
    - `GET /api/session` returns `{clips, suggestions, labels, counts, image_size}`.
    - `GET /frame/<cam>/<pair>.jpg` returns the raw JPEG (404 out of range).
    - `POST /api/label` takes `{cam, pair, visible, u?, v?}` or `{cam, pair, clear: true}`,
      and returns `{labels: {cam: {pair: rec}} for that clip, counts}`. It answers 400 for an
      unknown cam or a pair not in the session.
    - `POST /api/epiline` takes `{cam, u, v}` and returns `{cam: other, polyline: [[u, v],
      ...]}`.
  - CLI: `python -m balltrack label TAKE [--segment S] [--port 8766]`

- [ ] **Step 1: Write the failing tests**

`tests/test_label_server.py`:
```python
import json
import threading
import urllib.request

import pytest

from balltrack.camera import save_cameras
from balltrack.cli import main
from balltrack.label.server import make_server
from balltrack.take import Take
from conftest import make_video

CLIP = list(range(0, 16))


def _req(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.fixture
def session_take(fake_take, synth_cams):
    for cam in ("cam0", "cam1"):
        make_video(fake_take / f"{cam}_synced.mkv", seconds=2.0)
    take = Take(fake_take)
    save_cameras(take.cameras_path, synth_cams)
    (take.labels_dir / "frames.json").write_text(json.dumps(
        {"clips": [{"clip": 0, "start": 0, "pairs": CLIP, "split": "train"}]}))
    (take.labels_dir / "suggestions.json").write_text(json.dumps(
        {"3": {"cam0": [[100.0, 200.0, 50.0]], "cam1": [], "stereo": None}}))
    return fake_take


def test_label_server_roundtrip(session_take, synth_cams):
    srv = make_server(Take(session_take), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, body = _req(base + "/")
        assert st == 200 and b"<canvas" in body
        sess = json.loads(_req(base + "/api/session")[1])
        assert sess["clips"][0]["pairs"] == CLIP and "3" in sess["suggestions"]
        st, jpg = _req(base + "/frame/cam1/5.jpg")
        assert st == 200 and jpg[:2] == b"\xff\xd8"
        assert _req(base + "/frame/cam1/999.jpg")[0] == 404

        _req(base + "/api/label", {"cam": "cam0", "pair": 2, "visible": True, "u": 10, "v": 10})
        st, body = _req(base + "/api/label", {"cam": "cam0", "pair": 5, "visible": True, "u": 40, "v": 10})
        labels = json.loads(body)["labels"]["cam0"]
        assert labels["3"]["source"] == "interp" and labels["3"]["u"] == pytest.approx(20)
        _req(base + "/api/label", {"cam": "cam1", "pair": 2, "visible": False})
        st, body = _req(base + "/api/label", {"cam": "cam0", "pair": 5, "clear": True})
        assert "3" not in json.loads(body)["labels"]["cam0"]
        assert Take(session_take).labels_dir.joinpath("cam1.csv").read_text().splitlines()[1] == "2,0,,,human"

        uv = synth_cams["cam0"].project([[2.5, 6.0, 1.3]])[0].tolist()
        st, body = _req(base + "/api/epiline", {"cam": "cam0", "u": uv[0], "v": uv[1]})
        e = json.loads(body)
        assert st == 200 and e["cam"] == "cam1" and len(e["polyline"]) > 10

        assert _req(base + "/api/label", {"cam": "cam7", "pair": 2, "visible": False})[0] == 400
        assert _req(base + "/api/label", {"cam": "cam0", "pair": 500, "visible": False})[0] == 400
    finally:
        srv.shutdown()


def test_cli_label_without_bootstrap(fake_take, capsys):
    assert main(["label", str(fake_take)]) == 1
    assert "run bootstrap first" in capsys.readouterr().err
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_label_server.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'balltrack.label.server'`.

- [ ] **Step 3: Implement `balltrack/label/server.py`**

```python
"""Local ball-labelling tool: `python -m balltrack label <take> [--segment S]`."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..camera import SVGA
from ..stereo import epipolar_polyline
from ..take import CAMS
from .store import LabelStore

STATIC = Path(__file__).with_name("static")
FRAME_RE = re.compile(r"^/frame/(cam[01])/(\d+)\.jpg$")


def load_session(take):
    fp, sp = take.labels_dir / "frames.json", take.labels_dir / "suggestions.json"
    if not fp.is_file():
        raise FileNotFoundError(f"missing {fp}: run bootstrap first")
    clips = json.loads(fp.read_text())["clips"]
    sugg = json.loads(sp.read_text()) if sp.is_file() else {}
    return clips, sugg


def make_server(take, port, host="127.0.0.1"):
    clips, sugg = load_session(take)
    clip_of = {k: cl for cl in clips for k in cl["pairs"]}
    store = LabelStore(take.labels_dir)
    cams = take.cameras()
    frames = {c: take.frames(c) for c in CAMS}
    lock = threading.Lock()

    def labels_json(pairs=None):
        return {c: {str(p): r for p, r in store.data[c].items() if pairs is None or p in pairs}
                for c in CAMS}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype, cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            m = FRAME_RE.match(self.path)
            if self.path == "/":
                self._send(200, (STATIC / "label.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/session":
                with lock:
                    self._json({"clips": clips, "suggestions": sugg, "labels": labels_json(),
                                "counts": store.counts(), "image_size": list(SVGA)})
            elif m:
                cam, k = m.group(1), int(m.group(2))
                if not 0 <= k < len(frames[cam]):
                    return self._send(404, b"no such frame", "text/plain")
                self._send(200, frames[cam].jpeg(k), "image/jpeg", cache=True)
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            cam = body.get("cam")
            if cam not in CAMS:
                return self._json({"error": f"unknown camera {cam!r}"}, 400)
            if self.path == "/api/label":
                pair = body.get("pair")
                if pair not in clip_of:
                    return self._json({"error": f"pair {pair!r} is not in this session"}, 400)
                with lock:
                    if body.get("clear"):
                        store.clear(cam, pair)
                    elif body.get("visible"):
                        store.set(cam, pair, True, body["u"], body["v"])
                    else:
                        store.set(cam, pair, False)
                    clip_pairs = clip_of[pair]["pairs"]
                    store.fill_gaps(cam, clip_pairs)
                    store.save()
                    resp = {"labels": labels_json(set(clip_pairs)), "counts": store.counts()}
                self._json(resp)
            elif self.path == "/api/epiline":
                other = "cam1" if cam == "cam0" else "cam0"
                poly = epipolar_polyline(cams[cam], cams[other], [body["u"], body["v"]])
                self._json({"cam": other, "polyline": poly.tolist()})
            else:
                self._send(404, b"not found", "text/plain")

    return ThreadingHTTPServer((host, port), Handler)


def serve(take, port=8766):
    srv = make_server(take, port)
    print(f"Label tool: http://127.0.0.1:{srv.server_address[1]}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
```

- [ ] **Step 4: Implement `balltrack/label/static/label.html`**

```html
<!doctype html>
<html><head><meta charset="utf-8"><title>Ball labelling</title>
<style>
  body { margin: 0; font: 13px system-ui, sans-serif; background: #111; color: #ddd; }
  #bar { padding: 6px 10px; display: flex; gap: 16px; align-items: center; border-bottom: 1px solid #333; }
  #info { font-weight: 600; }
  #views { display: flex; gap: 6px; padding: 6px; }
  canvas.view { cursor: crosshair; outline: 2px solid transparent; }
  canvas.view.active { outline-color: #0cf; }
  #loupe { position: fixed; right: 12px; bottom: 12px; border: 2px solid #fff; image-rendering: pixelated; }
  #help { color: #999; padding: 0 10px; line-height: 1.5; }
  kbd { background: #333; border-radius: 3px; padding: 0 4px; }
</style></head>
<body>
<div id="bar"><span id="info">loading…</span><span id="counts"></span></div>
<div id="views"><canvas id="cam0" class="view"></canvas><canvas id="cam1" class="view"></canvas></div>
<div id="help">
  <b>Click</b> the ball centre in a view (cam0 then cam1 — the magenta curve in the other view is
  where it must be). Both labelled → next frame. <kbd>Enter</kbd> accept the cyan stereo guess (both
  views) and go on · <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd> accept yellow candidate n in the active view ·
  <kbd>v</kbd> not visible in active view · <kbd>b</kbd> not visible in both · <kbd>c</kbd> clear active
  view · <kbd>Tab</kbd> switch view · <kbd>←</kbd><kbd>→</kbd> frame · <kbd>[</kbd><kbd>]</kbd> clip ·
  <kbd>u</kbd> next unlabelled. Dashed green = interpolated. Everything saves instantly.
</div>
<canvas id="loupe" width="220" height="220"></canvas>
<script>
const CAMS = ['cam0', 'cam1'], LZ = 8;
const cv = { cam0: document.getElementById('cam0'), cam1: document.getElementById('cam1') };
const lp = document.getElementById('loupe'), lx = lp.getContext('2d');
const imgs = new Map();
let sess, order = [], clipOf = new Map(), idx = 0, active = 'cam0', epi = {}, S = 1;
let last = { cam: 'cam0', uv: [480, 300] };
// OpenCV pixel centres are integers; canvas pixel i spans [i, i+1).
const toS = u => (u + 0.5) * S, toU = x => x / S - 0.5;
const other = c => (c === 'cam0' ? 'cam1' : 'cam0');
const lab = (c, p) => sess.labels[c][String(p)];
const done = p => lab('cam0', p) && lab('cam1', p);

function getImg(c, p) {
  const key = c + ':' + p;
  if (!imgs.has(key)) {
    const im = new Image();
    im.onload = () => { if (order[idx] === p) draw(); };
    im.src = `/frame/${c}/${p}.jpg`;
    imgs.set(key, im);
  }
  return imgs.get(key);
}
function preload() {
  for (let i = idx; i < Math.min(order.length, idx + 12); i++) CAMS.forEach(c => getImg(c, order[i]));
  if (imgs.size > 500) [...imgs.keys()].slice(0, imgs.size - 500).forEach(k => imgs.delete(k));
}
function resize() {
  S = Math.min(1.3, (window.innerWidth - 24) / (2 * sess.image_size[0]));
  CAMS.forEach(c => { cv[c].width = sess.image_size[0] * S; cv[c].height = sess.image_size[1] * S; });
}
async function init() {
  sess = await (await fetch('/api/session')).json();
  order = sess.clips.flatMap(c => c.pairs);
  sess.clips.forEach(c => c.pairs.forEach(p => clipOf.set(p, c)));
  resize();
  window.onresize = () => { resize(); draw(); };
  idx = Math.max(0, order.findIndex(p => !done(p)));
  preload(); draw();
}
function cross(x, u, v, s) { x.beginPath(); x.moveTo(u - s, v); x.lineTo(u + s, v); x.moveTo(u, v - s); x.lineTo(u, v + s); x.stroke(); }
function draw() {
  const p = order[idx], cl = clipOf.get(p), sg = sess.suggestions[String(p)] || {};
  const nDone = order.filter(done).length;
  document.getElementById('info').textContent =
    `clip ${cl.clip + 1}/${sess.clips.length} (${cl.split}) · frame ${cl.pairs.indexOf(p) + 1}/${cl.pairs.length} · pair ${p} · ${nDone}/${order.length} frames labelled`;
  const k = sess.counts;
  document.getElementById('counts').textContent = k ? CAMS.map(c => `${c}: ${k[c].human} clicked, ${k[c].interp} interp, ${k[c].invisible} not visible`).join(' · ') : '';
  for (const c of CAMS) {
    const x = cv[c].getContext('2d'), im = getImg(c, p);
    x.clearRect(0, 0, cv[c].width, cv[c].height);
    if (im.complete && im.naturalWidth) x.drawImage(im, 0, 0, cv[c].width, cv[c].height);
    cv[c].classList.toggle('active', c === active);
    x.font = '12px system-ui'; x.lineWidth = 1.5;
    (sg[c] || []).forEach(([u, v], i) => {
      x.strokeStyle = x.fillStyle = '#ff0';
      x.beginPath(); x.arc(toS(u), toS(v), 8, 0, 2 * Math.PI); x.stroke();
      x.fillText(String(i + 1), toS(u) + 9, toS(v) - 9);
    });
    if (sg.stereo) { x.strokeStyle = '#0ff'; cross(x, toS(sg.stereo[c][0]), toS(sg.stereo[c][1]), 11); }
    const e = epi[c];
    if (e && e.pair === p && e.poly.length) {
      x.strokeStyle = 'rgba(255,0,255,0.8)'; x.beginPath();
      e.poly.forEach(([u, v], i) => (i ? x.lineTo(toS(u), toS(v)) : x.moveTo(toS(u), toS(v))));
      x.stroke();
    }
    const L = lab(c, p);
    if (L && L.visible) {
      x.strokeStyle = L.source === 'human' ? '#0f0' : '#9f9';
      x.setLineDash(L.source === 'human' ? [] : [3, 3]);
      x.beginPath(); x.arc(toS(L.u), toS(L.v), 5, 0, 2 * Math.PI); x.stroke(); x.setLineDash([]);
    } else if (L) {
      x.fillStyle = '#f66'; x.font = 'bold 20px system-ui'; x.fillText('not visible', 12, 28);
    }
  }
  loupe();
}
async function post(body) {
  const r = await fetch('/api/label', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json();
  const cl = clipOf.get(body.pair);
  for (const c of CAMS) {
    cl.pairs.forEach(q => delete sess.labels[c][String(q)]);
    Object.assign(sess.labels[c], j.labels[c]);
  }
  sess.counts = j.counts;
}
async function epiFor(c, p, u, v) {
  const r = await fetch('/api/epiline', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ cam: c, u, v }) });
  const j = await r.json();
  epi[j.cam] = { pair: p, poly: j.polyline };
}
async function labelAt(c, p, u, v) {
  await post({ cam: c, pair: p, visible: true, u, v });
  await epiFor(c, p, u, v);
  if (done(p)) return next();
  active = other(c); draw();
}
function next() { idx = Math.min(order.length - 1, idx + 1); active = 'cam0'; preload(); draw(); }
function go(i) { idx = Math.max(0, Math.min(order.length - 1, i)); preload(); draw(); }
function jumpClip(d) {
  const ci = sess.clips.indexOf(clipOf.get(order[idx])) + d;
  if (ci >= 0 && ci < sess.clips.length) go(order.indexOf(sess.clips[ci].pairs[0]));
}
for (const c of CAMS) {
  const evUV = e => { const r = cv[c].getBoundingClientRect(); return [toU(e.clientX - r.left), toU(e.clientY - r.top)]; };
  cv[c].onmousedown = e => { if (e.button === 0) { const [u, v] = evUV(e); active = c; labelAt(c, order[idx], u, v); } };
  cv[c].onmousemove = e => { last = { cam: c, uv: evUV(e) }; loupe(); };
  cv[c].oncontextmenu = e => e.preventDefault();
}
window.onkeydown = async e => {
  const p = order[idx], sg = sess.suggestions[String(p)] || {}, k = e.key;
  if (k === 'Enter') {
    for (const c of CAMS) if (!lab(c, p) && sg.stereo) await post({ cam: c, pair: p, visible: true, u: sg.stereo[c][0], v: sg.stereo[c][1] });
    next();
  } else if (k === 'ArrowRight' || k === 'd') next();
  else if (k === 'ArrowLeft' || k === 'a') go(idx - 1);
  else if (k === ']') jumpClip(1);
  else if (k === '[') jumpClip(-1);
  else if (k === 'u') { const j = order.findIndex((q, i) => i > idx && !done(q)); if (j >= 0) go(j); }
  else if (k === 'v') { await post({ cam: active, pair: p, visible: false }); if (done(p)) next(); else { active = other(active); draw(); } }
  else if (k === 'b') { for (const c of CAMS) await post({ cam: c, pair: p, visible: false }); next(); }
  else if (k === 'c') { await post({ cam: active, pair: p, clear: true }); draw(); }
  else if (k === '1' || k === '2' || k === '3') { const cand = (sg[active] || [])[+k - 1]; if (cand) await labelAt(active, p, cand[0], cand[1]); }
  else if (k === 'Tab') { e.preventDefault(); active = other(active); draw(); }
};
function loupe() {
  const im = getImg(last.cam, order[idx]), L = lp.width, s = L / LZ;
  lx.imageSmoothingEnabled = false; lx.fillStyle = '#000'; lx.fillRect(0, 0, L, L);
  if (im.complete && im.naturalWidth) lx.drawImage(im, last.uv[0] + 0.5 - s / 2, last.uv[1] + 0.5 - s / 2, s, s, 0, 0, L, L);
  const c = L / 2; lx.strokeStyle = '#f0f';
  lx.beginPath(); lx.moveTo(c, c - 12); lx.lineTo(c, c - 4); lx.moveTo(c, c + 4); lx.lineTo(c, c + 12);
  lx.moveTo(c - 12, c); lx.lineTo(c - 4, c); lx.moveTo(c + 4, c); lx.lineTo(c + 12, c); lx.stroke();
}
init();
</script>
</body></html>
```

- [ ] **Step 5: Add the `label` subcommand to `balltrack/cli.py`**

Add the parser, before the `--segment` loop:
```python
    s = sub.add_parser("label", help="open the ball labelling tool")
    s.add_argument("take")
    s.add_argument("--port", type=int, default=8766)
```
Add the branch inside the `try:`:
```python
        elif a.cmd == "label":
            from .label.server import serve
            serve(take, a.port)
```

- [ ] **Step 6: Run to verify pass, then the full suite**

Run: `uv run pytest tests/test_label_server.py -q`
Expected: 2 passed.
Run: `uv run pytest -q`
Expected: 68 passed.

- [ ] **Step 7: Commit**

```bash
git add balltrack/label/server.py balltrack/label/static/label.html balltrack/cli.py tests/test_label_server.py
git commit -m "feat: two-camera ball labelling tool with epipolar guide"
```

---

### Task 7: Bootstrap segment B and start labelling (needs the user)

**Files:** none in git. Outputs go under `videos @ ca/recordings/2026-09-25_17-24-50/track/B/labels/`.

- [ ] **Step 1: Bootstrap**

Run:
```bash
cd ~/squashrobot/squat
uv run python -m balltrack bootstrap "videos @ ca/recordings/2026-09-25_17-24-50" --segment B --n 2000
```
Expected: `2000 frames in 125 clips (about 19 held out); N with stereo suggestions`. N is
data-dependent, so record it. The first run also builds the frame-index caches (a few seconds
per camera).

- [ ] **Step 2: Check the suggestions' precision by eye**

Make a contact sheet of 24 random stereo suggestions: 40×40 px crops centred on the suggested
point in both cameras, scaled 4×. Write it with a throwaway script in the scratchpad, using
`Take.frames(cam).frame(k)` and `labels/suggestions.json`. Look at it: most crops should show
the dark ball at the centre. If fewer than about half do, stop and report the detector as too
noisy before the user's time is spent. The tuning knobs are the constants in
`detect/motion.py`, starting with `MIN_DARK` and `PLAYER_MARGIN`.

- [ ] **Step 3: Launch the tool for the user**

Run in the background:
`uv run python -m balltrack label "videos @ ca/recordings/2026-09-25_17-24-50" --segment B`
Give the user the URL `http://127.0.0.1:8766/` and the key summary from the page's help line.
Labels save on every action. The user can stop at any point, and restarting resumes at the
first unlabelled frame.

- [ ] **Step 4: After the user's session**

Report the per-camera counts from the tool's header (clicked / interp / not visible) and how
many of the held-out clips have labels. That is the Milestone 2 deliverable.

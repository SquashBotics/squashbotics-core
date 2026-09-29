# Causal Ping-Pong Tracker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:**
1. Set the shoe factor to ×0.0001.
2. Add an online tracker that picks each frame's ball using **only past and current frames**. It
   stops guesses ping-ponging between the ball and look-alikes: trust is earned, the output track
   holds its place (hysteresis), and when two tracks keep trading the top score, the less
   ball-like one's ball value is cut.

**Architecture:**
- `pick_suggestion` also returns the top stereo-consistent **pairs** per frame, and
  `detect_range` saves them.
- `balltrack/track/online.py` holds `OnlineTracker.step(k, pairs) -> output | None` and
  `track_range(...)`.
- CLI `track` turns `detections.json` into `tracked.json` (the same format), and prints a
  before/after comparison.
- `render --input tracked` draws the result.

**Spec:** `docs/superpowers/specs/2026-09-28-ball-3d-tracking-design.md` §3b (shoe factor) and §4
Tracking (this is its causal first stage). The user requires that nothing depends on future frames.

## Global Constraints

- Strictly causal: the output for frame k depends only on frames ≤ k. Tested by comparing a
  prefix run with a full run.
- Association and gating happen in **pixels** in both cameras (depth is noisy at 9 m).
- Constants:

  | Constant | Value |
  |---|---|
  | `GATE_PX` | 30 |
  | `GATE_SPEED` | 0.6 |
  | `MAX_GAP` | 8 frames |
  | `CONFIRM` | 4 sightings |
  | `SPAWN_MIN` | 0.1 |
  | `SWITCH_MARGIN` | 2.0 |
  | `OUT_MIN` | 0.05 |
  | `PINGPONG_WINDOW` | 10 |
  | `PINGPONG_SWAPS` | 3 |
  | `PINGPONG_FACTOR` | 0.1 |
  | `KEEP_PAIRS` | 5 |
  | `PAIR_MIN` | 0.01 |

- Ball value = candidate value (P0·P1·player factor) × min(1, hits/CONFIRM) × ping-pong penalty.
- Never `rm -rf`.

## Review Focus

1. **The ball is briefly hidden, then reappears elsewhere.** The output must pause (no guess),
   not jump to junk, and reacquire once the new track is confirmed. Covered by
   `test_reacquires_after_gap`.
2. **A real ball appearing while junk holds the output** must be able to take over. Covered by
   `test_real_ball_takes_over_from_weak_junk`.
3. **Causality.** Covered by `test_is_causal`.
4. **A frame with no candidates** must be handled. Covered by `track_range` stepping empty
   frames in every test.
5. **Old `detections.json` without pairs.** `track` must say "re-run detect". Covered by
   `test_cli_track_needs_pairs`.

---

### Task 1: Shoe factor ×0.0001
- [ ] In `tests/test_bodies.py`, change `assert FOOT_FACTOR == pytest.approx(BODY_FACTOR / 3)` to
  `assert FOOT_FACTOR == pytest.approx(1e-4)`. Run it and expect FAIL.
- [ ] In `balltrack/bodies.py`, set `FOOT_FACTOR = 1e-4`, with the comment "shoes: the commonest
  look-alike (user: x0.0001)". Run the suite and expect all to pass. Update the spec's shoe row
  to ×0.0001, then commit.

### Task 2: Keep the top stereo pairs per frame

#### Test (append to tests/test_rerank.py)
```python
def test_pick_suggestion_returns_top_pairs(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    A, B = np.array([2.0, 6.0, 1.0]), np.array([3.5, 7.0, 1.5])
    cands = {"cam0": [(*c0.project(A[None])[0], 9.0), (*c0.project(B[None])[0], 5.0)],
             "cam1": [(*c1.project(A[None])[0], 9.0), (*c1.project(B[None])[0], 5.0)]}
    probs = {"cam0": np.array([0.9, 0.5]), "cam1": np.array([0.9, 0.5])}
    pairs = pick_suggestion(cands, probs, synth_cams)["pairs"]
    assert [round(p["value"], 2) for p in pairs] == [0.81, 0.25]
    assert set(pairs[0]) >= {"cam0", "cam1", "X", "value", "factor"}
```

#### Change: balltrack/detect/rerank.py
Add the constants `KEEP_PAIRS = 5` and `PAIR_MIN = 0.01`. In `pick_suggestion`, keep `out["pairs"]
= []` when there are no matches. Otherwise build it after computing each match's factor:
```python
        ranked_pairs = sorted(m, key=pp, reverse=True)
        out_pairs = [{"cam0": [float(v) for v in short["cam0"][x["i"]][0][:2]],
                      "cam1": [float(v) for v in short["cam1"][x["j"]][0][:2]],
                      "X": x["X"], "value": pp(x), "factor": x["factor"]}
                     for x in ranked_pairs if pp(x) >= PAIR_MIN][:KEEP_PAIRS]
```
and set `out["pairs"] = out_pairs`.

#### Change: balltrack/detect/run.py `detect_range`
Keep `pairs = {}` alongside `res`. Load it on resume, store `v.get("pairs", [])` per pair, and
write it to the JSON as `"pairs": {str(k): ...}`. Append to `tests/test_run.py`, inside
`test_detect_range_resumes`: `assert set(json.loads(out.read_text())["pairs"]) == {str(k) for k in range(20)}`.

### Task 3: OnlineTracker — `balltrack/track/__init__.py`, `balltrack/track/online.py`, `tests/test_online.py`

#### File: tests/test_online.py
```python
import numpy as np

from balltrack.track.online import (CONFIRM, PINGPONG_FACTOR, OnlineTracker, track_range)


def c(u, v, value):
    return {"cam0": [u, v], "cam1": [u + 5.0, v], "X": [u / 100, v / 100, 1.0], "value": value}


def ball(k):
    return c(100.0 + 10 * k, 300.0, 0.6)


def near(out, cand, tol=1.0):
    return out is not None and abs(out["cam0"][0] - cand["cam0"][0]) < tol and abs(out["cam0"][1] - cand["cam0"][1]) < tol


def test_shoe_ping_pong_never_wins_and_is_penalised():
    shoe = c(600.0, 500.0, 0.9)                       # stationary, scores higher than the ball
    frames = {k: [ball(k)] + ([shoe] if k % 2 else []) for k in range(40)}
    tr = OnlineTracker()
    outs = {k: tr.step(k, frames[k]) for k in range(40)}
    assert all(outs[k] is None for k in range(CONFIRM - 1))      # trust has to be earned
    assert all(near(outs[k], ball(k)) for k in range(CONFIRM - 1, 40))
    shoe_track = min(tr.tracks, key=lambda t: np.linalg.norm(t.uv["cam0"] - np.array([600.0, 500.0])))
    assert shoe_track.penalty == PINGPONG_FACTOR


def test_single_far_blip_never_output():
    frames = {k: [ball(k)] for k in range(20)}
    frames[10] = [ball(10), c(700.0, 100.0, 0.99)]
    outs = track_range(frames, 0, 20)
    assert all(near(outs[k], ball(k)) for k in range(CONFIRM - 1, 20))


def test_reacquires_after_gap():
    new = lambda k: c(800.0 - 12 * k, 200.0, 0.7)
    frames = {k: [ball(k)] if k < 15 else [] if k < 25 else [new(k)] for k in range(40)}
    outs = track_range(frames, 0, 40)
    assert all(outs[k] is None for k in range(15, 25 + CONFIRM - 1))
    assert all(near(outs[k], new(k)) for k in range(25 + CONFIRM - 1, 40))


def test_real_ball_takes_over_from_weak_junk():
    junk = lambda k: c(500.0 + 0.5 * k, 450.0, 0.2)
    frames = {k: [junk(k)] + ([ball(k)] if k >= 10 else []) for k in range(40)}
    outs = track_range(frames, 0, 40)
    assert near(outs[5], junk(5))
    assert all(near(outs[k], ball(k)) for k in range(10 + CONFIRM - 1, 40))


def test_is_causal():
    rng = np.random.default_rng(0)
    frames = {k: [c(float(rng.uniform(0, 900)), float(rng.uniform(0, 600)), float(rng.uniform(0, 1)))
                  for _ in range(int(rng.integers(0, 4)))] + [ball(k)] for k in range(60)}
    full = track_range(frames, 0, 60)
    prefix = track_range({k: v for k, v in frames.items() if k < 30}, 0, 30)
    assert all(prefix[k] == full[k] for k in range(30))
```

#### File: balltrack/track/__init__.py
```python
"""Linking per-frame ball guesses over time."""
```

#### File: balltrack/track/online.py
```python
"""Causal ("online") ball tracker: picks each frame's ball from that frame's stereo candidates
using only the past and present, so it can run live on the robot.

It stops guesses ping-ponging between the ball and look-alikes (shoes, rackets, clutter):

* Tracks: candidates are linked frame to frame by predicted position in pixels in both cameras.
  Pixels, not metres: depth is noisy at 9 m, image positions are not.
* Trust is earned: a new track's ball value is scaled by hits / CONFIRM, and only a track seen
  CONFIRM times can take the output. The output then stays with its track while that track is
  still seen, unless a confirmed challenger is SWITCH_MARGIN times better (hysteresis).
* Ping-pong: when the top-scoring track keeps swapping (PINGPONG_SWAPS times within
  PINGPONG_WINDOW frames), the least ball-like track involved has its ball value cut by
  PINGPONG_FACTOR. Ball-like means a high value and fast image motion; shoes and clutter move
  little.

ball value = candidate value (P0 * P1 * player factor) x min(1, hits / CONFIRM) x penalty
"""
from dataclasses import dataclass, field

import numpy as np

CAMS = ("cam0", "cam1")
GATE_PX, GATE_SPEED = 30.0, 0.6
MAX_GAP = 8
CONFIRM = 4
SPAWN_MIN = 0.1
SWITCH_MARGIN = 2.0
OUT_MIN = 0.05
PINGPONG_WINDOW, PINGPONG_SWAPS, PINGPONG_FACTOR = 10, 3, 0.1


@dataclass
class Track:
    id: int
    k: int
    uv: dict                       # cam -> np.array([u, v]) at the last sighting
    vel: dict                      # cam -> px per frame
    hits: int = 1
    values: list = field(default_factory=list)
    penalty: float = 1.0

    def predict(self, k):
        return {c: self.uv[c] + self.vel[c] * (k - self.k) for c in CAMS}

    def gate(self, k):
        dt = k - self.k
        return {c: GATE_PX * np.sqrt(dt) + GATE_SPEED * float(np.linalg.norm(self.vel[c])) * dt for c in CAMS}

    def ballness(self):
        """Recent mean value x an image-speed term: balls fly, shoes and clutter barely move."""
        speed = max(float(np.linalg.norm(self.vel[c])) for c in CAMS)
        return float(np.mean(self.values[-PINGPONG_WINDOW:])) * float(np.clip(speed / 6.0, 0.2, 1.0))


class OnlineTracker:
    def __init__(self):
        self.tracks, self.next_id, self.out_id, self.top = [], 0, None, []

    def _ball_value(self, t, cand):
        return cand["value"] * min(1.0, t.hits / CONFIRM) * t.penalty

    def step(self, k, pairs):
        """pairs: this frame's stereo candidates [{cam0, cam1, X, value}]. Returns the ball for
        frame k ({cam0, cam1, X, p, ball_value, value, track}) or None, using frames <= k only."""
        self.tracks = [t for t in self.tracks if k - t.k <= MAX_GAP]
        cands = [dict(p, uv={c: np.asarray(p[c], float) for c in CAMS}) for p in pairs]
        links = []
        for ti, t in enumerate(self.tracks):
            pred, g = t.predict(k), t.gate(k)
            for ci, cd in enumerate(cands):
                d = max(float(np.linalg.norm(cd["uv"][c] - pred[c])) / g[c] for c in CAMS)
                if d <= 1.0:
                    links.append((d, ti, ci))
        live, used = {}, set()
        for _, ti, ci in sorted(links):
            if ti in live or ci in used:
                continue
            t, cd = self.tracks[ti], cands[ci]
            dt = k - t.k
            for c in CAMS:
                v = (cd["uv"][c] - t.uv[c]) / dt
                t.vel[c] = v if t.hits == 1 else 0.5 * t.vel[c] + 0.5 * v
            t.uv, t.k = cd["uv"], k
            t.hits += 1
            t.values.append(cd["value"])
            live[ti] = ci
            used.add(ci)
        for ci, cd in enumerate(cands):
            if ci not in used and cd["value"] >= SPAWN_MIN:
                self.tracks.append(Track(self.next_id, k, cd["uv"], {c: np.zeros(2) for c in CAMS},
                                         values=[cd["value"]]))
                self.next_id += 1
                live[len(self.tracks) - 1] = ci
        self._pingpong(k, live, cands)
        return self._choose(live, cands)

    def _pingpong(self, k, live, cands):
        if not live:
            return
        top = max(live, key=lambda ti: cands[live[ti]]["value"])
        self.top.append((k, self.tracks[top].id))
        self.top = [(kk, i) for kk, i in self.top if k - kk < PINGPONG_WINDOW]
        ids = [i for _, i in self.top]
        if sum(a != b for a, b in zip(ids, ids[1:])) >= PINGPONG_SWAPS:
            involved = [t for t in self.tracks if t.id in set(ids)]
            if len(involved) >= 2:
                min(involved, key=Track.ballness).penalty = PINGPONG_FACTOR

    def _choose(self, live, cands):
        if not live:
            return None
        bv = {ti: self._ball_value(self.tracks[ti], cands[ci]) for ti, ci in live.items()}
        confirmed = [ti for ti in live if self.tracks[ti].hits >= CONFIRM]
        best = max(confirmed, key=bv.get, default=None)
        cur = next((ti for ti in live if self.tracks[ti].id == self.out_id), None)
        if cur is not None and (best is None or best == cur or bv[best] < SWITCH_MARGIN * bv[cur]):
            choice = cur
        else:
            choice = best
        if choice is None or bv[choice] < OUT_MIN:
            return None
        t, cd = self.tracks[choice], cands[live[choice]]
        self.out_id = t.id
        return {"cam0": [float(v) for v in cd["cam0"]], "cam1": [float(v) for v in cd["cam1"]],
                "X": [float(v) for v in cd["X"]], "p": bv[choice], "ball_value": bv[choice],
                "value": cd["value"], "track": t.id}


def track_range(frames, k0, k1):
    """Run the tracker over pairs k0..k1-1 in order; frames maps pair -> candidate list."""
    tr = OnlineTracker()
    return {k: tr.step(k, frames.get(k, [])) for k in range(k0, k1)}
```

### Task 4: CLI `track` + `render --input` — `balltrack/cli.py`, `balltrack/detect/run.py`

- `run.image_jumps(stereo, px=80) -> int`: consecutive pairs whose guesses moved more than `px`
  in either camera.
- CLI `track TAKE`:
  - Reads `detections.json` and raises `FileNotFoundError` "... run detect first" if it's
    missing, or `ValueError` "... has no candidate pairs: re-run detect" if it has no `pairs`.
  - Runs `track_range` and writes `tracked.json` as `{k0, k1, stereo}`.
  - Prints, for raw versus tracked, the guesses and jumps over 80 px. For frames in range with
    human labels in both cameras, it also prints how often the guess is on the ball and how
    often there's no guess when there's no ball.
- CLI `render`: replace `--no-players` with `--input NAME` (default `detections`). It reads
  `NAME.json` and writes `NAME.mp4`.

#### Tests (append to tests/test_run.py)
```python
def test_image_jumps():
    from balltrack.detect.run import image_jumps
    s = {0: {"cam0": [0, 0], "cam1": [0, 0]}, 1: {"cam0": [10, 0], "cam1": [0, 0]},
         2: {"cam0": [200, 0], "cam1": [0, 0]}, 3: None, 4: {"cam0": [0, 0], "cam1": [0, 0]}}
    assert image_jumps(s) == 1


def test_cli_track_needs_pairs(stereo_take, capsys):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    (t.out_dir / "detections.json").write_text(json.dumps({"k0": 0, "k1": 2, "stereo": {"0": None, "1": None}}))
    assert main(["track", str(take_dir)]) == 1
    assert "re-run detect" in capsys.readouterr().err
```

### Task 5: Real run
- Move the old `detections.json` aside, then run `detect --first 6850` so it saves pairs.
- Run `track`, then `render --input tracked`. Send the video with the numbers.

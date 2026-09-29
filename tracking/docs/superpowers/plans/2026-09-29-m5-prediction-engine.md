# Prediction Engine (M5) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **This run:** inline (superpowers:executing-plans); the user set a goal to design and implement it fully.

**Goal:** Causal prediction of a ball's remaining path once it comes off the front wall.

**Architecture:** `balltrack/predict/`: parameters learned from M4's fits, a batched bounce-aware propagator, a `Predictor` that detects the front-wall hit from the incoming flight and refits wall + rebound against the pixels every frame (reusing M4's chain model), an evaluation against the offline fit, CLI commands and a video overlay.

**Tech Stack:** Python, NumPy, OpenCV, pytest; no new dependencies.

**Spec:** `docs/superpowers/specs/2026-09-29-prediction-engine-design.md`

## Global Constraints

- Causal: a prediction at frame k uses tracked frames ≤ k only.
- No new dependencies, no network, never `rm -rf`. Videos ≤ 60 fps (render's default 57).
- Run from `~/squashrobot/squat/tracking` with `uv run --offline`.
- Court frame: +X right wall (6.40), +Y front wall (9.75), +Z up; ball radius 0.02 m.

## Review Focus

- A tracked file with no front-wall hits: `predict` prints an empty table and writes no predictions (Task 5 test).
- Frames arriving with gaps (tracker dropouts) during the rebound: the engine keeps predicting from what it has, ends after 8 missing frames (Task 3 test).
- A ball that never reaches the wall (hit mid-court and caught): no false wall detection (Task 3 test).
- Missing `physics_params.json`: textbook defaults with a printed note (Task 1 test).
- A prediction whose fit fails: no Prediction for that frame, no exception (Task 3 test).

---

### Task 1: Physics parameters `predict/params.py`
**Produces:** `DEFAULTS`, `load_params(path) -> dict`, `bounce_params(impacts) -> dict` (surface groups floor/side/back -> {"e", "grip", "n"}), `offwall_g(fitted, tracked, detections, cams, times) -> (g, k, n)`, `physics_params(take_dirs...)`. CLI `physics-params`.
- [ ] Tests: medians per group; fallback below 3 impacts; load_params with no file returns defaults.
- [ ] Implement, commit.

### Task 2: Propagator `predict/propagate.py`
**Produces:** `propagate(p, v, t0, params, horizon=2.0, dt=0.005) -> {"t": (N,), "X": (B, N, 3), "events": [[{surface, t, X, v_in, v_out}], ...per draw]}` with p, v (B, 3).
- [ ] Tests from the spec (parabola, floor bounce, side wall, stop after second floor bounce, batch).
- [ ] Implement, commit.

### Task 3: Predictor `predict/engine.py`
**Produces:** `Frame(k, t_mid, t_cam {cam: t}, uv {cam: (u, v)}, X)`, `Prediction`, `Predictor(cams, params).update(frame_or_None_at_k) -> Prediction | None`.
- [ ] Tests from the spec on the synthetic rally (feeding frames causally).
- [ ] Implement, commit.

### Task 4: Evaluation `predict/evaluate.py`
**Produces:** `run(take, tracked_path, params) -> list[Prediction dicts]`, `score(predictions, fitted, times) -> table rows`.
- [ ] Tests: on a synthetic take (tests/test_fit.py's fixture approach) the table has rows for 2..30 outgoing frames and the 20-frame landing error is < 0.2 m.
- [ ] Implement, commit.

### Task 5: CLI `predict` and `render --predict`
- [ ] Tests: CLI writes predictions_net.json and prints the table; empty tracked file prints an empty table; render draws the predicted path.
- [ ] Implement, commit.

### Task 6: Real footage
- [ ] physics-params from B and C; predict on B and C; render; check; fix; report.

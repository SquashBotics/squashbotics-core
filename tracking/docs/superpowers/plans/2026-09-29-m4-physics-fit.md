# Physics Fit (M4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **This run:** the user chose inline execution, no subagents (superpowers:executing-plans).

**Goal:** Fit gravity+drag flights between impacts to the tracker's ball, classify impacts, refine against pixels, and render the fitted arcs.

**Architecture:** A new `balltrack/physics/` package: a batched RK4 flight model, a small Levenberg–Marquardt solver (no SciPy offline), pass 1 (3D whitened fits, recursive splitting), pass 2 (joint per-rally pixel fit with continuity and surface penalties), and an orchestrator that writes `fitted_<name>.json`. `render --fit` draws from it.

**Tech Stack:** Python 3, NumPy, OpenCV (projection), pytest. No new dependencies (no network).

**Spec:** `docs/superpowers/specs/2026-09-29-physics-fit-design.md`

## Global Constraints

- No new dependencies; nothing downloaded. Never `rm -rf`.
- Court frame: origin at back-left floor corner; +X to the right wall (6.40 m), +Y to the front wall (9.75 m), +Z up.
- g = 9.81 m/s² start, k = 0.016 m⁻¹ start; ball radius 0.02 m; RK4 step ≤ 2 ms.
- Videos for the user: ≤ 60 fps (57 fps default, as `render` already does).
- Run commands from `~/squashrobot/squat/tracking` with `uv run --offline`.

## Spec refinements made while planning

- Split point: the pair minimising the summed weighted cost of the two sides' gravity-parabola fits (closed-form linear LS), instead of the "largest velocity change from local fits" rule. It is the same idea (the best place for the arc to break) but less noisy.
- Per-camera peaks: `detect` stores the top 3 per camera that `pick_suggestion` already returns (spec said 5; 3 is what is computed, and the tracker's pick is among them).
- Times: seconds on the take clock from `synced_frames.csv` (`cam*_ns`, `mid_ns`), falling back to the video pts when the file is absent (test fixtures).
- Shared g and k: each rally is fitted with g and k free, g and k are pooled by inverse variance, then all rallies are refitted with the pooled values fixed. A weak prior on k (0.016 ± 0.008) keeps short rallies sane.
- A flight whose inlier fit stays poor after splitting as far as allowed (RMS > 3) is dropped (junk the tracker stuck to, e.g. a stationary shoe).

## Review Focus

- Tracked file with no guesses, or only runs shorter than 5 pairs: `fit` writes an empty result and prints zeros, with no exception (Task 7 test).
- A run where the tracker sat on a stationary object: it produces no flights, not a string of fake racket impacts (Task 5 test).
- A take without `synced_frames.csv`: times fall back to video pts (Task 1 test).
- Pass 2 that fails to converge or gets worse: the rally keeps pass 1 and is counted (Task 6 test).
- Detections files from before this change (no `cams`): pass 2 simply has no single-camera extras (Task 7 test).

---

### Task 1: Pair timestamps and per-camera peaks

**Files:** Modify `balltrack/take.py`, `balltrack/detect/run.py`. Test `tests/test_take.py`, `tests/test_run.py`.

**Produces:** `Take.pair_times() -> {"cam0": np.ndarray, "cam1": np.ndarray, "mid": np.ndarray}` (seconds, indexed by pair). `detections_*.json` gains `"cams": {k: {"cam0": [[u, v, p], ...], "cam1": [...]}}`.

- [ ] Test: with a `synced_frames.csv` written into a fake take, `pair_times()` returns `cam*_ns/1e9` and `mid_ns/1e9`; without it, all three equal the cam0 video pts.
- [ ] Test: `detect_range` output has `cams` for every pair with at most 3 peaks per camera.
- [ ] Implement, run the suite, commit.

### Task 2: Least-squares solver `physics/lsq.py`

**Produces:** `solve(fun, x0, f_scale=1.0, loss="soft_l1", max_iter=100, prior=None) -> Result(x, cost, cov, ok, n_iter)`. `fun(X)` takes `(B, P)` parameter sets and returns `(B, R)` residuals (batched, so one call evaluates the forward-difference Jacobian). Soft-L1 via IRLS weights `1/sqrt(1 + (r/f)^2)`; LM damping; `cov = s² (JᵀWJ)⁻¹` with `s²` the weighted residual variance.

- [ ] Tests: recovers a linear model exactly; recovers an exponential's parameters from noisy data within 3σ of `cov`; one gross outlier barely moves the soft-L1 fit while plain least squares is dragged; `ok` is False for a non-finite residual.
- [ ] Implement, commit.

### Task 3: Flight model `physics/flight.py`

**Produces:** `G = 9.81`, `K_DRAG = 0.016`, `simulate(p0, v0, ts, g=G, k=K_DRAG, dt=0.002) -> (pos, vel)`. `p0`/`v0` are `(..., 3)` and `ts` is `(N,)` seconds relative to the start (negative allowed), giving `(..., N, 3)`. RK4 on a grid in both directions from 0, then cubic Hermite interpolation to `ts`.

- [ ] Tests: k = 0 matches `p0 + v0 t + ½ g t²` to 1e-9 m at t ∈ [−0.05, 1.5]; batched input equals separate calls; a horizontal 40 m/s shot's speed after 0.5 s matches the analytic drag-only 1D solution `v/(1 + k v t)` to 1% (with g off).
- [ ] Implement, commit.

### Task 4: Impacts `physics/impacts.py`

**Produces:** `SURFACES = ("floor", "front", "left", "right", "back", "racket")`, `classify(X, v_in, v_out) -> str`, `NORMALS`, `PLANES` (surface -> (axis, value) with the ball-radius offset), `bounce(surface, v_in, v_out) -> (restitution, grip)` (None, None for racket).

- [ ] Tests: each rule from the spec table (including floor requiring vz − → +, and z < 0.15 without the flip is not a floor); the ordering (a floor-corner point is floor); restitution and grip on hand-made vectors.
- [ ] Implement, commit.

### Task 5: Pass 1 `physics/segment.py` and the synthetic rally

**Files:** Create `balltrack/physics/segment.py`, `tests/rally.py` (synthetic rally generator, imported by tests), `tests/test_segment.py`.

**Produces:** `runs(pairs, max_gap=8) -> list[list[int]]`; `whitener(X, cams) -> (3,3)`; `Obs` arrays `k, t, X, W`; `pass1(obs, cams, g=G, k=K_DRAG) -> {"flights": [...], "impacts": [...]}` where a flight is `{"t0", "p0", "v0", "pairs", "outliers", "rms"}` and an impact is `{"t", "X", "v_in", "v_out", "surface", "restitution", "grip", "flight_before", "flight_after"}`.

`tests/rally.py`: `make_rally(cams, seed) -> dict(times, cam_times, X, uv, impacts)` simulating serve → front wall → floor → right wall → racket hit (restitution 0.4, grip 0.7) with `simulate` at 114 fps, camera time offsets of ±2 ms, 1 px pixel noise, 3 junk frames, and tracker-like triangulated X.

- [ ] Tests: `runs` bridges gaps ≤ 8 and splits longer ones; on the synthetic rally every true impact is found within ±2 pairs with the right surface, the junk frames are outliers, and the median 3D error is below half the raw triangulation's; a stationary junk run gives no flights.
- [ ] Implement, commit.

### Task 6: Pass 2 `physics/refine.py`

**Produces:** `refine_rally(rally, obs2d, cams, g, k, free_gk) -> {"flights", "impacts", "g", "k", "cov_gk", "px_median", "ok"}` and `refine(rallies, obs2d, cams) -> (rallies, g, k, fallbacks)`. Parameters: p0 and v0 of the first flight, then per impact its time and outgoing velocity; the impact position is the incoming arc's position at that time (continuity by construction); surface impacts get a penalty residual `(X·axis − plane)/0.005`. Residuals are pixel errors at each camera's own time (soft-L1, 1 px), plus the k prior.

- [ ] Tests: on the synthetic rally, pooled g is within 3% of 9.81 with k free; the 3D error is ≤ pass 1's; it still works with 20% of pairs single-camera; floor impacts end with |z − 0.02| < 1 mm; consecutive flights meet at the impact; a noise rally falls back to pass 1 with `ok=False` and no exception.
- [ ] Implement, commit.

### Task 7: Orchestrator `physics/fit.py` and the `fit` command

**Produces:** `fit_take(take, tracked_path, detections_path=None, progress=print) -> dict` (the spec's `fitted_*.json` schema, including `frames` with `source` stereo|mono|arc) and a printout line. CLI `fit <take> [--input tracked_net]` writes `fitted_net.json`.

- [ ] Tests: on a stereo_take-style fixture with a synthetic rally written as `tracked_net.json` plus detections, `main(["fit", ...])` writes the schema, frames carry sources, and the printout has g; an empty tracked file writes empty lists and prints zeros; detections without `cams` work.
- [ ] Implement, commit.

### Task 8: `render --fit`

**Files:** `balltrack/viz/render.py`, `balltrack/cli.py`, `tests/test_render.py`.

**Produces:** `render(..., fit=None)` draws: 3D panel with the fitted arc (last 0.5 s), faint raw points, the ball dot, impact crosses coloured by surface (kept 1 s), and a speed/height readout; camera views with the projected arc and a ring at the fitted position (dimmer for `source: arc`). CLI `render --fit` reads `fitted_<suffix>.json`, default output `neural-fitted`.

- [ ] Tests: `draw_fit` pieces change the panel pixels; `render(fit=...)` writes a 3-panel 57 fps video.
- [ ] Implement, commit.

### Task 9: Real footage

- [ ] Re-detect the first minute of segment B (keeps `cams`), `track`, `fit`, `render --fit`.
- [ ] Check the printout against the spec's real-footage expectations; look at frames of the video; fix what's found (systematic debugging).
- [ ] Commit; report to the user with numbers and the video.

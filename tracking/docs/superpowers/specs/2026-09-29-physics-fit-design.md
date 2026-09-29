# Physics fit: ball flights and impacts (offline)

Turns the tracker's per-frame ball guesses into physically consistent flights (gravity + drag)
between impacts, for analysing recordings. Live prediction for the robot is a later project that
will reuse the flight model and the measured bounce behaviour.

## Goals

- Smooth, accurate 3D: a single frame's depth is noisy (about ±0.13 m at 5 m and ±0.4 m at 9 m
  per px of detection error with the 51 cm baseline); an arc fitted over many frames is not.
- Impacts found and classified (floor, front, left, right, back wall, racket), with the speed in
  and out, restitution (normal) and tangential speed ratio (grip) for wall and floor impacts.
- A scale check: fitted gravity should be ~9.81 m/s²; a baseline error scales it by the same
  factor. The user will tape-measure the baseline later to confirm.
- Outputs the user asked for: a video with fitted arcs (3D panel) and the arcs overlaid on both
  camera views. `fitted.json` holds the data the video is drawn from.

## Pipeline

```
detect -> track -> fit -> render --fit
```

- **Input:** `tracked_<name>.json` (the tracker's ball per pair: pixels in both cameras, X),
  `detections_<name>.json` (per-camera peaks, see below), `cameras.json`, and per-camera frame
  timestamps (`synced_frames.csv`: `cam0_ns`, `cam1_ns`; the cameras differ by about ±2 ms).
- **Output:** `fitted_<name>.json`:
  - `flights`: `[{id, t0, t1, p0 [x,y,z], v0 [vx,vy,vz], pairs [k...], outliers [k...]}]`
    (times in seconds on the take clock from `synced_frames.csv`, or the video pts when that
    file is absent; the arc at any t comes from integrating from `t0`).
  - `impacts`: `[{t, X, surface, flight_before, flight_after, speed_in, speed_out,
    restitution, grip}]` (`restitution` and `grip` are null for racket impacts).
  - `frames`: `{k: {X, v, speed_kmh, source: stereo|mono|arc, flight}}` for every pair inside
    a flight.
  - `params`: `{g, k_drag, pass: 1|2}` per segment, and the fit report.
- **Printout (one line per run):** fitted g, flights, impacts by surface, median pixel error,
  coverage (share of tracked frames inside a flight), rallies that fell back to pass 1.

### Detection change

`detect` saves each camera's top peaks per pair (`cams: {cam0: [[u, v, p], ...], cam1: ...}`,
top 3), which `suggest` already computes but `detect_range` does not store. The first minute of
segment B is re-detected (~22 min) to get them.

## Code

`balltrack/physics/`, each file small and tested on its own:

- `flight.py`: motion model `a = g - k|v|v` (g = [0, 0, -9.81] m/s², k = 0.016 m⁻¹ to start:
  ½ρC_dA/m for a 24 g, 40 mm ball), RK4 integration at 1 ms steps, `position(p0, v0, t, g, k)`.
- `segment.py`: pass 1.
- `refine.py`: pass 2.
- `impacts.py`: surface classification, restitution and grip.

CLI: `fit <take> [--input tracked_net]` writes `fitted_net.json`. `render --fit` draws from it.

## Pass 1: flights and impacts from 3D points

1. **Runs:** consecutive tracked pairs, bridging gaps up to 8 pairs. A longer gap starts a
   new run.
2. **Weighting:** each triangulated point's residual is whitened by its covariance. Lateral σ is
   σ_px·Z/f; along the line of sight from the camera midpoint it is σ_px·Z²/(f·b), with
   σ_px = 1 px, f = 367 px and b from `cameras.json`.
3. **Fit:** `p0, v0` per flight by robust least squares (soft-L1 loss) on the whitened
   residuals, with g = 9.81 and k = 0.016 fixed.
4. **Split:** if a flight's inlier RMS whitened residual is > 2 (the expected noise is 1), or
   more than 20% of its points are outliers, split at the pair that minimises the summed
   weighted cost of the two sides' gravity-parabola fits (closed-form linear least squares).
   Recurse. A flight has at least 5 pairs. A piece that cannot split further keeps its fit,
   unless its inlier RMS is still > 3, in which case it is dropped (junk such as a stationary
   shoe the tracker sat on).
5. **Outliers:** points with whitened residual > 4 after the final fit go to `outliers` and are
   excluded from that flight.
6. **Impacts:** each split point, placed where the two flights' arcs pass closest, is classified
   by position (then snapped as described in pass 2):

   | Surface | Rule |
   |---|---|
   | floor | z < 0.15 m and vz changes from negative to positive |
   | front | y > 9.75 − 0.25 m |
   | left / right | x < 0.25 m / x > 6.40 − 0.25 m |
   | back | y < 0.25 m |
   | racket | none of the above |

   Checked in this order. Restitution is `|v_out·n| / |v_in·n|` for the surface normal n, and
   grip is `|v_out,t| / |v_in,t|`.

## Pass 2: refine against pixels

- **Residuals:** for every observation, the arc at that camera's own timestamp is projected
  through the full lens model, then compared with the detected pixel (soft-L1, 1 px scale).
- **Observations:** the tracker's pixels in both cameras. Also single-camera peaks within
  10 px of the pass-1 arc's projection in pairs where the tracker had nothing, or had the ball
  in only one camera.
- **Joint fit per rally** (the chain of flights inside a run):
  - Consecutive flights share the impact time and position (continuity is built into the
    parameterisation: each flight after the first starts at the previous flight's impact
    point).
  - A wall or floor impact's position is constrained to its plane: floor z = 0.02 (the ball's
    radius), front y = 9.75 − 0.02, back y = 0.02, left x = 0.02, right x = 6.40 − 0.02.
    Racket impacts are free.
  - g's magnitude and k are fitted per segment, shared by all its rallies: each rally is fitted
    with g and k free, the values are pooled by inverse variance, then every rally is refitted
    with the pooled values fixed. A weak prior (0.016 ± 0.008 m⁻¹) keeps k sane on short
    rallies. g's direction stays vertical.
- **Fallback:** if a rally's pass-2 fit does not converge, or ends with a larger median pixel
  error than pass 1's arc projected, keep pass 1 for that rally and count it in the printout.

## Visualisation (`render --fit`)

- **3D panel:** the fitted arc as a smooth line over the last 0.5 s; the ball as a dot on it;
  the raw triangulated points as faint small dots; impact markers (a cross, coloured by surface,
  kept 1 s); a readout of speed in km/h and height.
- **Camera views:** the fitted arc projected as a thin line; the tracker's green circle as
  now; a ring at the fitted position, solid when the pair was seen and dimmer when the arc
  filled it (`source: arc`).
- Writes `<output>.mp4` (default `neural-fitted.mp4`), three panels at 57 fps as now. The
  existing videos are untouched.

## Testing

Synthetic, using the real calibrated cameras from a fixture shaped like `cameras.json`:

- `flight`: with k = 0 it matches the closed-form parabola to 1e-9 m; with drag, speed decays
  as expected for a horizontal shot.
- Pass 1: a synthetic rally (serve -> front wall -> floor -> side wall -> racket) projected
  into both cameras with 1 px noise and 3 junk frames. Every impact is found within ±2 pairs
  and classified correctly; the junk frames are outliers; the median 3D error is below half of
  the raw triangulation's.
- Pass 2: on the same rally, g is recovered within 3%; the 3D error is ≤ pass 1's; it works with
  20% of frames single-camera and with the ±2 ms camera timing offset.
- Constraints: floor impacts have |z − 0.02| < 1 mm; consecutive flights meet at their impact.
- Fallback: a rally made of noise keeps pass 1 without an exception.

Real footage (first minute of segment B), reported by the printout, not asserted in tests: g
≈ 9.8; median pixel error ~1–2 px; floor impacts within ~5 cm of z = 0 before snapping, front
wall within ~10 cm; restitution 0.3–0.5. Acceptance is the user watching the video.

## Out of scope

Live (causal) prediction, calibration refinement, segments A and C, and speed.

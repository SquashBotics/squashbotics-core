# Prediction engine: where a ball coming off the front wall will go

Causal (live) prediction of the ball's remaining path once it has come off the front wall, for the
robot to act on. It uses only the past: frames up to the current one. Evaluated offline on the
recordings, against the offline physics fit (M4) that sees every frame.

## Decisions (from the user)

- **Only balls coming off the front wall.** The wall contact largely resets the racket's spin
  (reducing the suspected lift) and pins the start of the flight to a known plane. It is also
  the shot the robot has to return.
- **Output: the full remaining path**, from now until after the ball's floor bounce, including
  a side- or back-wall hit on the way.
- **Timing: continuously, as soon as possible**, from the first frames after the wall, refined
  every frame. Accuracy against time since the wall is measured, so the robot's trigger point can
  be chosen later.

## Decisions made while designing (for the user to review)

- **Interface for the robot:** `Predictor(cams, params).update(k, frame)`, one call per tracked
  frame (the tracker's causal output: pixels in both cameras, each camera's capture time). It
  returns a `Prediction` or None. The evaluation, the CLI and the video all drive this same
  object frame by frame, so nothing can use the future by accident.
- **Wall detection:** from the ball's recent flight *toward* the front wall. A gravity arc fitted
  to the last frames moving toward the wall (y increasing) predicts when it reaches the wall's
  plane. Once a frame after that moment is seen, the ball is off the wall. This needs no frames
  after the wall to trigger, only one to confirm.
- **Estimation:** each frame, a joint pixel fit of two flights: the incoming flight (last
  ≤ 0.3 s before the wall) and the outgoing one, meeting at the wall and held on its plane:
  M4's pass-2 model, reused. The incoming flight has many frames, so it pins down where and when
  the ball hit the wall, and the first few outgoing frames only need to fix the rebound velocity.
- **Propagation:** gravity + drag from the rebound state, with bounces off the floor, side
  walls and back wall: the velocity into the surface is reversed and scaled by that surface's
  restitution, and the velocity along it by its grip. The path ends after the second floor
  bounce or at a 2.0 s horizon.
- **Uncertainty:** the fit's parameter covariance is sampled (64 draws) and each draw
  propagated; the prediction carries the spread (1σ, metres) of the first floor bounce point
  and of its time.
- **Physics parameters** (`physics_params.json`), learned from the offline fits:
  - restitution and grip per surface (floor, side, back): medians over fitted impacts, with
    textbook fallbacks (floor e 0.55 / grip 0.6; walls 0.5 / 0.8) when a surface has fewer
    than 3 impacts;
  - g and drag k for balls **off the front wall**: each such fitted flight is refitted against
    its pixels with g free, and the values pooled by inverse variance. This is also the spin
    test from M4: off-wall g near 9.81 would confirm lift from spin as the cause of the low
    all-flight g (9.35). If there are fewer than 3 usable flights, g = 9.81.
- **Bounces during the prediction:** once the ball is clearly past a predicted bounce (side wall,
  floor), that bounce joins the fit as another impact held on its plane, so the prediction keeps
  refining through it (up to 3 bounces, then it is held). Every rebound in the fit, the front
  wall's included, has a physical prior from that surface's measured bounces (restitution into
  it ±15% + 0.5 m/s, grip along it ±30% + 1 m/s): right after a bounce the ball moves mostly
  along the cameras' line of sight, which the pixels can't measure yet.
- **Ending a prediction:** when the path's horizon passes, the tracker loses the ball for more
  than 8 frames, or new frames disagree with the prediction by more than 30 px in either camera
  (a racket hit, or the wall detection was wrong). The engine then waits for the next front-wall
  hit.

## Outputs

- `Prediction`: `t_made` (the current frame's time), `k`, `wall` (impact time and point),
  `path` (times and positions every 5 ms; velocities at events), `events` (predicted impacts:
  surface, time, point), `landing` (the first floor bounce: point, time, 1σ spread), `n_post`
  (outgoing frames used).
- `predict <take> [--input tracked_net]`: runs the engine over the take, writes
  `predictions_net.json` (one entry per frame with an active prediction), and prints an accuracy
  table against the offline fit: for 2, 3, 5, 8, 12, 20 and 30 outgoing frames, the median error
  of the floor-bounce point (cm) and time (ms), and of the position 200 ms ahead.
- `physics-params <take> [--segments B C]`: writes `physics_params.json` and prints the
  off-wall g and the bounce values.
- `render --predict`: the 3D panel draws the live predicted path (magenta), the predicted
  landing point with its 1σ circle, and the camera views show the path projected.

## Code

`balltrack/predict/`:
- `params.py`: `physics_params(...)`, loading and defaults.
- `propagate.py`: `propagate(p, v, t0, params, horizon)`, batched over draws.
- `engine.py`: `Predictor`, `Prediction`, wall detection, the per-frame fit.
- `evaluate.py`: runs a Predictor over a tracked file and scores it against a fitted file.

## Testing

Synthetic, with the real segment-B calibration (tests/rally.py: front wall, right wall, floor,
racket):
- `propagate`: matches `simulate` with no bounce; a floor bounce reverses vz times restitution
  and scales vx, vy by grip; a side wall likewise; stops after the second floor bounce; batched
  draws match single runs.
- `Predictor`: no prediction before the wall; one within 3 frames after it; the first rebound
  is physical; from 10 outgoing frames the landing time is within 35 ms (~3 frames) and the stated
  1σ spreads cover the landing point and time errors (≤ 2.5σ in ≥ 90% of frames); once the side-wall bounce is seen
  the landing point is within 0.15–0.2 m; the racket hit afterwards ends the prediction; junk
  frames don't crash it. (Revised while building: 0.15 m after 20 frames was not achievable
  before the side-wall bounce is seen, because the rebound heads back along the cameras' line of
  sight, where depth is weakest.)
- `params`: medians per surface from fitted impacts; fallbacks with too few impacts.
- `evaluate` / CLI: the table is printed and `predictions_net.json` written on a synthetic take.

Real footage (segments B and C, first minute each): the printed table. Acceptance is the user
watching the video.

## Out of scope

Balls not coming off the front wall, real-time speed (the per-frame fit is not yet fast
enough for 114 fps live), and deciding what the robot does with the prediction.

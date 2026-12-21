# localize: SRB-1 court-line localizer

Finds the robot's pose on a squash court from the painted lines, every frame pair from the
ZED X One GS Wide stereo pair, and says when it can't.

**World frame:** origin at the floor corner where the front wall meets the left wall (left when
facing the front wall). +X left to right, +Y up, +Z from the front wall toward the back.
Yaw 0 faces the front wall and grows turning right (toward +X). `court.to_balltrack` /
`from_balltrack` convert to the ball tracker's frame (origin back-left corner, Z up).

## Running it

```
cd other/localize
uv sync
uv run python -m courtloc calib-rig <still take>            # stereo extrinsics, camera height/tilt
uv run python -m courtloc track <take>                      # poses.csv, summary.json, trajectory.png
uv run python -m courtloc survey <take> <take> --rig R --out court.json
uv run python -m courtloc track <take> --court court.json --video
uv run pytest
```

A take is a recording directory as the Jetson writes it: `cam0.mkv`, `cam1.mkv`,
`cam{0,1}_timestamps.csv`, `info.json` (camera serials). Intrinsics come from
`tracking/calib/SN<serial>.conf`. Outputs go to `<take>/localize/` unless `--out` says otherwise.

On a new court:

1. **`calib-rig`** on a take where the robot stands still with floor lines near it in view (the
   service box, the half-court line). It tracks each camera on its own and averages
   camera 0 -> camera 1, so no calibration target is needed. It also records the cameras' height,
   pitch and roll on the floor. It warns if the baseline is far from the built 52.5 cm, which
   happens when the cameras see only front-wall lines (see "Weak views" below).
2. **`track`** the takes with regulation lines.
3. **`survey`** those takes: it measures where this court's lines are really painted (next section).
   Then survey the wall corners against that: `survey ... --base court.json --free corners`.
4. **`calib-rig --court`** and **`track --court`** again. Keep the court's `rig.json` and
   `court.json` under `config/<date or court>/`, as in `config/2026-10-16/`.

From robot code, use the same tracker the CLI uses:

```python
from courtloc.track import Tracker
from courtloc.cli import load_rig, load_court
from courtloc import evidence
from courtloc.camera import Lens, load_factory_conf

lens0 = Lens(*load_factory_conf("tracking/calib/SN307897933.conf"))   # cam0 on the Oct 16 rig
lens1 = Lens(*load_factory_conf("tracking/calib/SN305972320.conf"))
rig, nominal = load_rig("rig.json")
masks = [evidence.vignette_mask(first_frames_cam0), evidence.vignette_mask(first_frames_cam1)]
trk = Tracker([lens0, lens1], rig, masks, nominal, court=load_court("court.json"))
rec = trk.step(pair_index, t_seconds, [img0, img1])   # BGR 960x600 from each camera
if rec.ok:
    x, y, z = rec.xyz; heading = rec.yaw                # else rec.flags says why
```

`--video` writes `overlay.mp4`, which plays in real time (30 fps sampled by timestamp):

- **Left, both cameras:** the fitted court lines over each image, green when the frame passed and
  red with the reasons when it didn't.
- **Right, a top-down court (front wall at the top, metre ticks on the edges):**
  - Current position and heading, with the cameras' field of view.
  - The last 3 s of trail.
  - The readout: X and Z in metres, heading, camera height and uncertainty.
- **While flagged:** the last good position is shown in grey with how long ago it was, the
  rejected estimate as a red ring, and the reason.

### Robot and ball together, with SquashBot's ball tracker: `squashbot-track` + `compose`

The ball comes from [SquashBot](https://github.com/srbteam/squashbot), the team's ball tracker,
used as it is, and the robot's position from this package, in one video:

```
uv run python -m courtloc squashbot-track <take> --repo /path/to/squashbot --start-s 20 --end-s 80
uv run python -m courtloc compose <take> --squashbot <take>/squashbot/cam0.pkl <take>/squashbot/cam1.pkl \
    --start-s 20 --end-s 80 --rig config/2026-10-16/rig.json --court config/2026-10-16/court.json
```

1. **`squashbot-track`** runs SquashBot's per-camera ball tracking (`final_tracker.per_view_track`)
   on both cameras, in parallel. That's its CNN detector (`wasb_squash_v3.pt` by default;
   `--ckpt` for another), with the player-body veto, the trajectory linker, and the Kalman/RTS
   smoothing. It writes `cam0.pkl` and `cam1.pkl`: one pixel track per camera.
   - **Dependencies:** SquashBot's own (torch, scipy, pyyaml, and MediaPipe 0.10.x; newer
     MediaPipe has dropped the pose API its veto uses).
   - **Speed:** about 0.27 s per frame per camera on a 4-core CPU, so about an hour for 60 s of
     footage. `--device cuda` on the Jetson.
2. **`compose`** runs the localizer over the same frames. It looks up SquashBot's ball in each
   camera at that camera's own frame timestamp, then triangulates the two with that frame's
   camera poses, rejecting pairs that disagree by over 10 px or land outside the court. It
   writes `compose.mp4` (the `--video` view plus the ball, in the cameras and on the court
   panel) and `ball3d.csv`.

SquashBot's own 3D stage isn't used. It assumes its old fixed 295 mm rig and court poses clicked
per clip. Triangulating with the localizer's poses gives the right 3D on this rig, and keeps it
right while the robot moves.

### Robot and ball together, without a trained model: `play`

```
uv run python -m courtloc play <take> --rig config/2026-10-16/rig.json \
    --court config/2026-10-16/court.json --start 2300 --stop 9220 [--detector detector.pt]
```

`play` writes `play.mp4`, the same view as `--video` plus the ball:

- **In both cameras:** the ball circled, with its recent path.
- **On the court panel:** the ball's position and a short trail, both coloured by height (yellow
  low, red high), and the ball's X, Z and height.

It also writes `ball.csv`, with the ball per frame pair: world position, pixel position in each
camera, and track id.

The ball comes from the ball tracker in `tracking/balltrack`, with its code used as it is:
motion-blob detection, stereo matching and triangulation, and the online tracker. The tracker was
built for cameras that stand still, which the robot's don't. So `courtloc/ball.py` first warps
the neighbouring frames into the current view, using the localizer's camera poses and the
court's walls and floor:

- Every pixel's ray is followed to the surface it lands on, then into the other frame.
- What's left in the frame differences is what really moves (ball, players).
- Things seen through the glass back wall aren't on any surface and don't warp right. The robot
  isn't meant to face it.

Detection runs without a trained model by default. It finds the ball against the front wall well,
but sometimes takes a shoe or a hip for it. `--detector` swaps in the ball tracker's trained
heatmap network (`detector.pt` from `train-detector`; needs torch, so install the tracking
package), on the same warped frames.

The ball finder works 40 frames (a third of a second) behind the localizer: it needs frames on
both sides for its background. So the first 40 frames of a run have no ball.

### Live (real time), and a detector trained on moving footage

`live` is `play`'s ball at real-time cost: the network looks only at small crops (around the ball
and a few scan tiles) and the background is a cached keyframe median warped per crop.

```
uv run python -m courtloc live <take> --rig config/2026-10-16/rig.json \
    --court config/2026-10-16/court.json --start 56307 --stop 64351 --detector detector.pt --out out/
uv run python -m courtloc fit-ball <take> --played out/     # physics fit with each pair's cameras
```

A detector trained only on parked cameras has never seen the warped inputs a moving robot gives
it. Labels for moving footage come from the physics fit, with nobody clicking:

```
courtloc label-take <take> --from-s 396 --to-s 470 --out lt/ --detector detector.pt --no-videos
courtloc fit-labels <take> --labels lt/ [--split val]        # ball labels + look-alikes
courtloc build-training <take> --labels lt/ --out stored/ --fit-labels
python -m balltrack train-multi <take> --also <other takes> --stored stored/ --init detector.pt
```

`fit-labels` keeps the fit's ball only where it is trustworthy: an accepted flight, away from
impacts, and either seen by the tracker there or in a short gap. A strong peak far from a
confirmed ball is saved as a no-ball example. `build-training` replays the stretch through the live
code and saves the warped inputs around each label.

On the Oct 16 take, held-out 490-560 s (the robot moving throughout), fine-tuning on 396-470 s
plus the parked labels:

| detector | tracked frames on an accepted flight | accepted flights | tracked frames explained by a flight |
|---|---|---|---|
| parked-only | 1847 | 68 | 55% |
| + moving ball labels | 2173 | 73 | 51% |
| + moving look-alikes (no-ball) | 2552 | 82 | 76% |

That last measure moves a lot between near-identical runs (one borderline flight accepted or not
changes it by up to 0.2), so detectors are compared frame by frame too. A width-16 network
distilled from the width-24 one (`train-multi --width 16 --teacher detector.pt --keep-epochs`)
tracks as well (2624 vs 2552 tracked in flight; its positions within 7 mm of the width-24's) at
half the CPU time.

**The Nov 6 footage** (`config/2026-11-06/`: the rig re-measured with `calib-rig` on that day's
take, baseline 0.526 m). The width-16 detector (v6s) fine-tuned for 2 epochs (lr 1e-4) on
physics labels from three rally sessions (Milo's 400–835 s, 14-02-59, 14-13-37; ball labels on
every 3rd pair, all look-alikes kept) plus the parked Oct labels. Session 13-43-16 was held out
whole, as was the Oct 490–560 s stretch. The network size is unchanged, so the cost per frame is too.

| held out | detector | tracked frames on an accepted flight | tracked frames explained by a flight | fit px median |
|---|---|---|---|---|
| Nov 6, 13-43-16 (414 s) | v6s | 25,593 | 79.7% | 0.55 |
| | + Nov labels, epoch 1 | 27,888 | 87.7% | 0.54 |
| | + Nov labels, epoch 2 | **29,659** | **93.1%** | 0.53 |
| Oct 16, 490–560 s | v6s | 3,304 | 94.3% | 0.69 |
| | + Nov labels, epoch 1 | 3,071 | 88.9% | 0.77 |
| | + Nov labels, epoch 2 | **3,343** | **96.2%** | 0.74 |

#### Speed (real time is ~8.8 ms per frame pair at 114 fps)

On a MacBook (network on the GPU), the 490-560 s stretch, `ms_per_frame_ball`:

| change | ms per frame |
|---|---|
| first live version | 29.6 |
| grey crops, coarser crop warps, BatchNorm folded, localizer on its own thread | 28.0 |
| peak finding only over pixels above the threshold (was a max filter over every heatmap) | 14.2 |

Then (not yet measured on the Mac): an exact min/max-network keyframe median (~6x faster), the
network input built on the GPU from uploaded bytes, and the player detector and keyframe
background on a helper thread (`LIVE_ASYNC=0` for the old inline way). `--batch N` searches N
frames per network call; it cuts calls ~3x but the network itself is now ~2 ms a frame, so it
isn't worth the ~9% fewer balls at batch 4.

#### Hand labels without the repo

```
courtloc label-packet <take> --labels lt/ --out labeller.html --n 400   # one self-contained .html
courtloc import-packet <take> --labels lt/ results_*.json                # its results into lt's labels
```

The labeller opens the .html in a browser, clicks the ball in both cameras (or marks it not
visible) and downloads results_<name>.json. The frames are the ones pick-frames would choose:
where the detector misses, fires on look-alikes, or is unsure.

#### Predicting the ball's path

```
uv run python -m courtloc predict-ball <take> --played out/     # after live + fit-ball
uv run python -m courtloc compose <take> --played out/ --start-s 490 --end-s 560 ...   # draws them
```

The ball tracker's prediction engine (once the ball comes off the front wall: a joint pixel fit of
the incoming flight and the rebound, then gravity, drag and bounces) run causally on the live
output with each frame's camera poses, scored against `fit-ball`. Two changes for the moving
robot: restitution as a law of the incoming speed (off the front wall it falls from ~0.5 at
10 m/s to ~0.3 at 30; one median value made rebounds ~0.9 m/s too slow), and mid-flight the path
restarted from a gravity arc through the newest frames (each frame's pose has its own error, so
the fit reaching back to the wall drifts). Bounce values: `config/2026-10-16/physics_params.json`.

200-300 s, with bounce values from the other stretches only; the error at the player's racket
contact (31 contacts after a front-wall hit), by how long before it the prediction was made:

| made before contact | 500 ms | 300 ms | 200 ms | 100 ms |
|---|---|---|---|---|
| position error (median) | 18 cm | 7 cm | 7 cm | 5 cm |
| height error (median) | 4 cm | 2 cm | 2 cm | 1 cm |

`compose` draws the predicted path (dashed magenta), the landing spot with its 1-sigma ring and
where the intercept planner (`balltrack/predict/intercept.py`; the robot's speed, acceleration
and reach there are placeholders) would send the robot. The first 30-50 ms after the wall are the
weak spot (half a second ahead, 50-70 cm): the rebound moves along the cameras' line of sight.

The mid-flight restart is skipped when its arc misses the newest measured ball by more than 30 cm
or turns the ball around with no impact (stray frames: a racket rim, a hand); on the held-out
490-560 s that took the worst 10% at the racket contact, 300 ms before, from 178 cm to 16 cm.

##### On the robot: the predictor beside the tracker

A fit takes ~12 ms on one core here (`cd tracking && python bench_predict.py` times it on any
machine, no footage needed; install numba, `uv sync --extra fast`, for the compiled integrator:
~5x). So live it runs in a process of its own: the loop sends it every frame (ball + both
cameras' poses) and never waits; it refits on the newest frame whenever it is free and
publishes that prediction.

```
LIVE_PREDICT=<other runs' fitted.json,...> courtloc live ...   # live_predictions.json, as delivered
PREDICT_REPLAY=1 courtloc predict-ball <take> --played out/     # a recorded run fed at the cameras' pace
PREDICT_EVERY=N courtloc predict-ball ...                       # emulate a fit taking N frames
PREDICT_EVERY=1 PREDICT_DELAY=D courtloc predict-ball ...       # every frame fitted, D frames late
```

The earliest warning is the one delay costs: for many shots 500 ms before the contact is only
30-60 ms after the wall, where each frame changes the fit a lot. 200-300 s, median error 500 ms
before the contact: fitted every frame and used at once 18 cm, 1 frame late 32 cm, 2 late 35 cm,
every 2nd frame 2 late 40 cm (one worker at ~12 ms a fit). So a second worker would buy ~5 cm
there; the rest is the latency itself.

A fit up to ~8 frames (~70 ms) late costs no measurable accuracy at the racket contact. Held out
(bounce values from the other stretches), worst 10% at the racket contact:

| | 300 ms before | 200 ms | 100 ms |
|---|---|---|---|
| 200-300 s, fit every frame | 23 cm | 17 cm | 27 cm |
| 200-300 s, real-time replay (fits ~1.5 frames late; two runs) | 34-36 cm | 30-31 cm | 16-18 cm |
| ...and 500 ms before (median / p90) | 35-42 / 63-76 cm (fit every frame: 18 / 50 cm) | | |
| 490-560 s, live run with `LIVE_PREDICT` (before the early cap) | 19 cm | 13 cm | 4 cm |

(p90 over ~23 shots is the 2nd-3rd worst shot: identical replays move it by +-20 cm.) In the
first 20 frames after the wall the fit is ill-posed and is capped at 8 iterations
(`PREDICT_FIT_ITER_EARLY`): left to run it took ~24 and often ran off to a solution the checks
reject, so no prediction; with the cap the replay predicts 82-85 of the 85 shots (was 62-67).

The live output also drops the ball from the 6th weak sighting in a row on one track (value
< 0.03, a peak kept only for lying in the ball's gate: mostly the racket rim or a hand;
`LIVE_WEAK_RUN`, 0 to turn it off). The search itself is unchanged. 490-560 s: 3274 -> 3304
frames explained by the ball fit, 92.2% -> 94.3% of those tracked, all 24 front-wall hits kept
(from the 3rd sighting it lost one: the ball is faint coming into the wall, 9 m away).

`poses.csv` has one row per frame pair:

- `x y z`: rig midpoint between the two cameras, in metres.
- `yaw pitch roll`: camera 0, in degrees.
- `sx sy sz`: 1-sigma of the position from the fit.
- `ok`: 1 if the frame passed every check.
- `flags`: why it failed, if it did.
- `mode`: track / retry / recover / search / lost.
- Fit quality: `rms_px`, `inliers`/`samples`, `support`, and per-line inlier counts.

## How it works

1. **Line evidence (`evidence.py`).** For each pixel, how much darker it is than its neighbourhood
   in its darkest colour channel (a per-channel black top-hat, taking the maximum). Red, blue
   and black lines all score the same way. The lens's dark rim is masked out.
2. **Fit (`fit.py`).** Project the court's lines with the current pose. At points about 9 px
   apart along each projected line (at least 16 per visible line), look across the line for a stripe of evidence that runs
   *parallel to it* (the profile is averaged along the line, so blobs and wood grain don't
   count). The stripe's centre is the midpoint of its half-maximum crossings, so wide nearby
   lines aren't biased toward one edge. Then a robust Gauss-Newton step on the 6-DoF rig pose
   shrinks the gaps between the projected lines and the stripes, using both cameras in one fit
   through the calibrated rig. The search window narrows from 24 px to 3 px over the iterations.
3. **Wall corners, as a fallback.** The four vertical creases where two walls meet can be fitted
   too, as brightness steps rather than stripes. At the glass back wall that's the white side
   wall's edge against the view through the glass. Facing a wall, the lines painted on it all
   run across the court, so they leave the robot's position along that wall free; the corners pin
   it.
   - **Only as a fallback.** Every frame is fitted with lines first, and corners are added only
     when the matched lines leave X or Z free. Used all the time, they did harm on the Oct 16
     footage: people sitting by the glass corners got taken for the corner and pulled good poses
     off.
   - **How a corner is measured.** The brightness change across the corner (either way round),
     taking the strongest step in a narrow window.
   - **Where.** Corners skip 8 cm either side of where a painted line ends at them (a stripe
     ending is a much stronger step than the crease). They join a fit only once its search window
     is 6 px or narrower.

   `--no-corners` turns them off.
4. **Floor prior.** The robot drives on a flat floor, so the cameras keep their height and tilt.
   A soft prior (1.5 cm, 1°) holds them there. Without it, a view of only the front wall can't
   tell a pitch error from a height error: 0.5° of pitch moves the front-wall lines as much as
   5 cm of height at 6 m.
5. **Tracking (`track.py`).** Each frame is seeded from the last trusted pose, moved on at constant
   velocity. If the quick fit fails a check, the frame is retried with the full cold-start schedule.
6. **Global search (`search.py`).** Used for the first frame, and after the track is lost. Every
   floor position (30 cm grid) × yaw (6°) at the rig's height and pitch is scored with an
   orientation-aware chamfer test: does each projected line land on evidence that runs the same
   way? The ten best distinct hypotheses are refined with the full fit, and the one that
   explains the most court wins (inliers minus twice the misses; a mean cost would favour poses
   that see almost nothing).
7. **Survey (`survey.py`).** Solves one joint least-squares problem over about 80 well-tracked
   frames: every frame's pose, plus one offset per line within its own wall or floor, with a
   weak prior toward regulation. Lines with fewer than 500 measurements stay at regulation. The
   wall corners get an offset too: the back corners along the side wall, the front corners
   sideways.

   By default `survey` measures the painted lines only. Then survey the corners on their own:
   `survey ... --base court.json --free corners`. With line offsets and corner positions all
   free at once, they drift off together (by up to 10 cm) instead of settling.

### The two lessons from the prototype

- **Identify lines by geometry, not colour.** The evidence has no colour in it at all (above). A
  measurement belongs to whichever model line it was searched from, and only near where that
  line projects and only along its direction. Tests cover this: painting every line red, or only
  the half-court line red, gives the same pose to within 3 mm. With the half-court line hidden, the
  red box line beside it is *not* taken for it (`tests/test_fit.py`).
- **Mirror check.** The court is left-right symmetric, so `mirror_check` refits from the
  mirror-image pose (reflected across X = 3.2 m). If that fits within 1.5× the cost and lands
  somewhere else, the frame is flagged `mirror_ambiguous`. It runs on every acquisition (search
  or recovery) and every 60 tracked frames. On the Oct 16 footage the mirror never came close:
  it was always clearly worse, as in the prototype.

### Checks and flags

Any flag makes `ok` 0. *Hard* flags also stop the pose from seeding the next frame.

| flag | meaning | hard |
|---|---|---|
| `no_fit` | nothing to fit (no lines in view) | yes |
| `few_inliers` | fewer than 60 samples on a line, both cameras together | yes |
| `very_low_support` | under 35% of the visible model found its line | yes |
| `low_support` | under 55% (often a player hiding lines) | no |
| `few_lines` | fewer than 3 lines with 8 or more inliers | yes |
| `weak_geometry` | the matched lines don't pin both X and Z, or the position sigma is over 5 cm | yes |
| `jump` | moved faster than 4 m/s or turned faster than 360°/s since the last trusted pose | yes |
| `mirror_ambiguous` | the mirror pose fits nearly as well | yes |
| `high_rms` | inlier rms over 1.6 px | no |
| `height` / `tilt` | camera more than 6 cm / 4° from its calibrated height / tilt | no |

`weak_geometry` matters most when the robot faces the front wall. The service, tin, out and
short lines all run across the court, so they say nothing about sideways position. Only the
side-out, half and box lines do. A fit whose inliers are all cross-court lines has a free X,
however small its covariance looks. (Lens distortion curves the lines in the image, and the
linearised covariance mistakes that curvature for information.)

While tracking, a pose with only soft flags still seeds the next frame. When acquiring (search or
recovery) there's no benefit of the doubt: any flag rejects the pose. After 15 hard failures in a
row the pose is dropped. The tracker then refits from where it last was on every frame, and runs
a full search right away if lines are in view, otherwise every 12th frame.

## Results on the Oct 16 footage

There is no ground truth for these takes. The figures below are precision and consistency
checks, not absolute accuracy. Calibration for this court is in `config/2026-10-16/`.

**Still take `2026-10-16_17-56-57`** (robot parked behind the right service box, 1,354 pairs):

- **Pass rate:** all 1,354 pairs pass. One global search, then tracking.
- **Jitter:** 0.23 / 0.16 / 0.30 mm frame to frame (X / height / Z). Jitter here is the
  frame-to-frame second difference ÷ √6.
- **Rig calibration from the lines:**
  - Baseline 0.521 m (as built: 0.525 m), consistent across frames to 0.6 mm.
  - Relative rotation stable to 0.012°.
  - Camera height 0.621 m (about 2 ft, as built).

**Moving take `2026-10-16_17-59-02`** (2 min, 14,225 pairs; the robot shuttles across the court
behind the short line and turns through 360°):

| | |
|---|---|
| passed | **14,051 (98.8%)** with wall corners as a fallback; lines only: 14,031; corners used all the time: 14,008; regulation lines, no survey: 12,078 (84.9%) |
| flagged | 174, all between 11.3 s and 12.9 s, while the robot faces the right side wall from about 1 m with one floor line in view; reacquired the moment the back wall came into view. No flagged frame outside that stretch |
| jitter, facing the front wall | 1.1 / 0.9 / 1.3 mm (7,567 frames) |
| jitter, facing the glass back wall | 1.5 / 1.3 / 1.6 mm (6,173 frames) |
| parked at the start, player moving in view | 0.7 / 0.4 / 0.3 mm frame to frame; a slow wander of ±4 mm |
| camera height, all passing frames | 0.605–0.629 m (5–95%) |
| fastest turn (110°/s, 12.9–13.2 s) | noise rises to about 2 cm about the trend, probably motion blur on the lines running toward the camera; a shorter exposure would help |
| mirror check | 235 runs; the mirror was clearly worse every time |
| speed | **25.8 ms per pair median (39 Hz)**, p95 39 ms, video decode excluded; a cold global search takes about 5 s |

**This court's survey** (`config/2026-10-16/court.json`). The wall corners: front corners
within 1 cm of regulation (the court is about 1.1 cm narrow), both back corners 2.9 cm toward
the front (the side walls meet the glass slightly inside the back-wall plane). Offsets from regulation, in cm, each
along the line's own surface (up for wall lines; +X or +Z for floor lines):

| line | service | tin | front out | side out L / R | back out (glass) | short | half | box R inner | box R back |
|---|---|---|---|---|---|---|---|---|---|
| offset | +2.4 | −2.1 | +0.3 | +2.2 / +1.1 | +5.6 | +1.3 | +0.1 | −3.6 | +5.1 |

The right service box looks as if it was measured to the *inside* edges of its lines, which
moves both line centres by about 5 cm. The left box was barely seen, so it borrows the right
box's offsets, mirrored.

Before the survey, the court's errors went into the pose instead. Facing the front wall, the
camera read about 4 cm low. The rig baseline came out 0.508 m instead of 0.521 m. Before the left
box borrowed its offsets, one stretch facing the back-left corner sat 14 cm off at 62% support
while still passing.

## Weak views and what's left

- **Facing a side wall from about a metre away**, only one floor line is in view and the pose
  can't be determined. Those frames are flagged until a second line direction appears; on the
  Oct 16 take that was 1.6 s.
- **Facing a wall**, the position along that wall rests on its corners and on the side-out and
  box lines. If none is matched (a player in front of both corners, say), the frame is flagged
  `weak_geometry` rather than reported with a made-up X. Height and pitch lean on the floor
  prior.
- **Silent errors are still possible when the court model is wrong.** The worst seen was 14 cm at
  62% support, on lines that weren't surveyed. Survey from footage that covers both service
  boxes and the back wall. A periodic multi-seed check would catch the rest; it isn't built yet.
- **Fast turns** (over about 100°/s) blur the lines and add about 2 cm of noise. Pairs are also up to
  4 ms apart (the cameras aren't frame-locked), which matters at those rates too.
- **Absolute accuracy** hasn't been measured. Park the robot on a few tape-measured marks (the T,
  the box corners) for ground truth. Measuring the camera height with a tape would also remove an
  assumption from the floor prior.
- **Speed** was measured on a 4-core 2.1 GHz Xeon container in Python with OpenCV, decode
  excluded, so the Jetson figure still needs measuring. A cold global search takes about 5 s;
  on the robot it should run off the control loop, with the robot holding still or
  dead-reckoning meanwhile.

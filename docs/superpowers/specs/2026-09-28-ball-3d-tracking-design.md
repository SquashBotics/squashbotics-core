# 3D Ball Tracking — Design

Date: 2026-09-28
Status: draft, awaiting review

## Goal

Recover the squash ball's position (X, Y, Z in metres, court coordinates) for every paired
frame of take `2026-09-25_17-24-50` (9:31, 61,557 paired frames per camera), recorded with two
synchronised cameras.

- **Now:** offline, on recorded video. It has to work; speed is secondary.
- **Later:** a real-time system on the Jetson (the "squashrobot"). Choices that could never run
  live are avoided, but nothing is optimised for real time yet.
- **Acceptance:** the user judges it visually. The tracks must look right in the overlay videos
  and the 3D viewer. Numeric checks (below) are internal diagnostics, not the bar.

## Inputs

- `videos @ ca/recordings/<take>/cam{0,1}_synced.mkv`: MJPEG, 960×600 (sensor binning), variable
  frame rate around 114 fps. Frame k in cam0 and frame k in cam1 are the same moment (pair k).
- `synced_frames.csv`: per pair, the original frame indices, per-camera timestamps and the midpoint
  `mid_ns`. Pair timing comes from `mid_ns`, and the per-camera offset between frames in a pair
  is at most 4.2 ms.
- **Cameras:** Stereolabs ZED X One GS with the wide lens (2.2 mm, 110° horizontal field of view,
  global shutter). They are two separate monocular cameras on a custom rig, low in the back-left
  corner, looking toward the front wall. Serials: cam0 = 305972320, cam1 = 307897933.
- **Factory intrinsics** from `https://calib.stereolabs.com/?SN=<serial>`, stored in
  `calib/SN<serial>.conf`. Use the `[CAM_SVGA]` section (960×600) with `[DISTO]` k1–k6 and
  p1, p2 (OpenCV rational model).
- **Court:** regulation singles court. Floor 9.75 × 6.40 m. Front-wall out line 4.57 m, service
  line 1.78 m, tin top 0.48 m. Back-wall out line 2.13 m. Short line 5.44 m from the front wall.
  Service boxes 1.60 m square. Side-wall out line runs diagonally from 4.57 m (front) to 2.13 m
  (back).

## Coordinate frame

- Origin: the floor corner where the back wall meets the left wall ("left" when facing the
  front wall).
- +X runs across the court toward the right wall (0 to 6.40).
- +Y runs toward the front wall (0 at the back wall, 9.75 at the front wall).
- +Z is up (0 at the floor).
- Units: metres and seconds, with times as `t_ns` from the take start.

## Architecture

The pipeline is a set of stages. Each stage is a module that reads and writes files, so any
stage can be rerun or replaced independently (for example, the detector later ported to
TensorRT).

```
calibrate ──► cameras.json        (intrinsics + court-frame pose per camera)
detect    ──► detections_cam{0,1}.parquet   (per pair: ≤3 candidates u,v,score)
   ▲  label tool ◄──► labels/     (human-corrected labels feed training)
stereo    ──► points3d.parquet    (epipolar-consistent pairs, triangulated)
track     ──► ball_track.csv, events.csv
viz       ──► overlay videos, 3D viewer
```

### Layout

```
squat/
  pyproject.toml            uv project, Python 3.12
  balltrack/
    court.py                court geometry: landmarks, lines, wireframe
    camera.py               camera model: load .conf, project/unproject, undistort
    calibrate.py            landmark click tool + pose solve + refinement
    detect/
      model.py              TrackNetV4-style network (PyTorch)
      dataset.py            clip sampling, crops, augmentation
      train.py, infer.py
      bootstrap.py          initial pseudo-labels (pretrained TrackNetV3 + motion)
    label/                  local web labelling tool (server + static page)
    stereo.py               candidate pairing + triangulation
    track.py                linking, impact segmentation, physics fit
    viz/                    overlays + 3D viewer
    cli.py                  `python -m balltrack <stage> <take_dir>`
  calib/SN*.conf
  tests/
  docs/superpowers/specs/
```

Outputs go in `<take>/track/`. Videos, model weights and large intermediate files are not
committed to git.

## 1. Calibration

- **Intrinsics:** factory SVGA values, held fixed at first.
- **Landmark clicking:** a local web tool shows each camera's player-free background image: the
  per-pixel median of about 60 frames sampled across the take. The image is shown raw (still
  distorted). The wireframe and ghost markers are drawn through the lens model, so court lines
  curve with the lens rather than the image being straightened. The user clicks landmarks,
  aiming for 12–20 per camera, on the *centre* of each 50 mm line. Once 6 or more are placed,
  the tool solves the pose and shows the fitted wireframe, per-point residuals and ghost
  markers for the rest. The landmarks are:
  - front-wall/floor corners
  - where the tin, service line and front out line meet each side wall
  - short line and half-court line endpoints, and service-box corners
  - back-wall/floor corners and back out-line ends (if visible)

  Landmark coordinates are line centres, derived from the regulation edge dimensions.
- **Pose solve:** per camera, SQPnP on the clicked points using the factory intrinsics, then
  Levenberg–Marquardt refinement. There are too few points for RANSAC to help, so per-point
  residuals flag bad clicks for the user to fix instead.
- **Stability check:** court-line alignment is measured by edge correlation at the start, middle
  and end of the take. If a camera moved by more than 1 px, calibrate each segment separately.
- **Refinement (milestone 5):** a joint adjustment of both poses, with an optional small
  intrinsics adjustment, using the landmark clicks plus stereo ball correspondences from
  confident tracks.
- **Reported:**
  - landmark reprojection RMS per camera (target < 1.5 px)
  - camera separation (baseline) and the depth error it implies at 9 m, per pixel of
    detection error
  - court-wireframe overlay images for both views

## 2. 2D detection

- **Model:** TrackNetV4-style, rewritten in PyTorch on top of TrackNetV3's PyTorch
  implementation.
  - Input: 3 consecutive frames from one camera plus their motion-attention maps (frame
    differences).
  - Output: one ball-likelihood heatmap per frame.
  - One model is shared by both cameras.
- **Resolution:** no downscaling. Train on full-resolution crops (for example 288×512 taken
  from 600×960) and run the fully convolutional network on the full 960×600 frame, so a
  2–4 px ball is not shrunk further.
- **Mask:** pixels outside the lens's vignette circle are masked out, both in training and at
  inference.
- **Decoding:** up to 3 heatmap peaks per frame, with non-maximum suppression, sub-pixel
  position refinement and a score each. The best-scoring peak is not forced to be the ball; the
  3D stage chooses between candidates.
- **Initialisation:** pretrained TrackNetV3 weights where the layers match (if the user
  downloads the checkpoint manually), with the new motion-attention layers initialised
  fresh. Otherwise train from scratch.

### Labelling loop

1. **Bootstrap:** sample about 2,000 paired frames across the take (or segment), as
   evenly spread clips of 16 consecutive pairs.
   - **Held-out clips:** clips in the last 15% of the time range are held out for evaluation.
   - **Pre-labelling:**
     - A three-frame motion detector finds small, dark blobs away from large moving regions,
       which are the players.
     - A **stereo-consistency filter** keeps only candidate pairs whose triangulated point
       reprojects within 3 px in both cameras and lies inside the court.

   This replaces the originally planned pretrained-TrackNetV3 pre-labels: the checkpoint's
   Google Drive download is blocked for automated fetching, and its badminton training
   domain fits poorly.
2. **Label tool:** a local web page showing both cameras side by side with the current guess
   marked.
   - Keys:
     - **Enter** accepts the guess.
     - **Click** moves it.
     - **V** toggles "not visible".
     - **← →** step through frames.
   - After a cam0 label, the tool draws the epipolar line in cam1.
   - Gaps of up to 5 frames between confirmed labels are filled by interpolation.
   - Labels are stored as `labels/cam{0,1}.csv` with columns
     `pair, visible, u, v, source(human/interp)`.
3. **Train, then infer on the whole take.** The next batch of frames for review is the
   highest-uncertainty ones (low peak score, or several near-equal peaks). Repeat steps 2–3,
   aiming for 2–3 rounds.
- **Held-out set:** about 300 labelled frames per camera, from time ranges excluded from
  training. Report the percentage of frames where the ball is found within 3 px, plus precision
  and recall on visibility.

## 3. Stereo

- For each pair, test all cam0 × cam1 candidate combinations (at most 9).
- Accept a combination if the symmetric epipolar distance is under 2 px (tunable).
- Triangulate it: undistort the points, then use the midpoint method refined by minimising
  reprojection error. Keep the combination if the 3D point lies inside the court box with a
  0.3 m margin.
- Unmatched candidates are kept as single-camera observations for the tracker.

## 3b. Player-aware rejection (added 2026-09-28)

Most wrong guesses are on a player: shoes, clothing, limbs or the racket. So players are
detected explicitly, and candidates on them are strongly down-weighted.

- **Player detection** (`balltrack/players.py`, the only file tied to a model). Per frame and
  camera it produces:
  - people: 17 COCO keypoints, a box, and a body outline polygon
  - rackets: a box and an outline polygon

  It is currently Ultralytics YOLO11 pose + segmentation. **That is AGPL-licensed: swap it for a
  permissive model (e.g. RTMPose/RTMDet) before any commercial release.** Results are cached per
  take in `track/players/cam{0,1}.json`.
- **3D bodies** (`balltrack/bodies.py`):
  - People are paired across cameras by keypoint consistency, meaning a median reprojection
    error under 10 px over at least 4 joints.
  - Their joints are triangulated and the body is modelled as capsules:
    - limbs 0.10–0.14 m in radius, torso 0.20–0.22 m, head 0.15 m
    - each ankle to the floor, 0.15 m (covers shoes)
  - A racket seen in both cameras becomes a capsule (0.22 m) from the nearest wrist to just
    past the racket's centre.
- **Down-weighting.** Each stereo candidate's P0·P1 is multiplied by a factor based on its 3D
  distance to the nearest capsule surface:

  | Near | Within 0.15 m | 0.15–0.40 m | Beyond 0.40 m |
  |---|---|---|---|
  | A body | ×0.02 | linear ramp to ×1 | ×1 |
  | A shoe (ankle-to-floor capsule) | ×0.0067 (a third of the body factor) | linear ramp to ×1 | ×1 |

  Shoes are also caught **in 2D**. With side-by-side cameras, a heel in one view and a toe in
  the other can pass the stereo check yet triangulate 0.4–1.3 m off. So a candidate within a
  shoe-sized radius of an ankle keypoint **in both images** gets ×0.0067. The radius is 0.6 ×
  that player's shin length in px, and at least 12 px. The rule doesn't apply if the candidate
  is more than 1.5 m from the feet in 3D (a ball rolling in front).
  | A racket | ×0.3 | linear ramp to ×1 | ×1 |

  The racket factor is softer because the ball really is on the racket at a hit. A ball passing
  in front of a player keeps its score, because it isn't near them in 3D. People seen in only
  one camera fall back to 2D: a candidate inside or within 4 px of that outline gets ×0.05.
- **Measurement.**
  - Held-out labelled clips: accuracy with and without the player factor (the same reranker
    trained per split, several splits).
  - Teleport count: consecutive frames whose guesses are more than 0.8 m apart, over the first
    minute of segment B.
  - A re-rendered video with outlines and skeletons drawn.

## 4. Tracking

- **Motion model:** gravity plus quadratic drag, `a = g − k|v|v`. k starts at ½ρC_dA/m ≈ 0.016 m⁻¹ (a standard 40 mm, 24 g
  ball) and is fitted globally later.
- **Linking:** a gated nearest-neighbour tracker with a constant-acceleration Kalman filter
  over the stereo points. Single-camera candidates can continue a track if they fall near the
  predicted projection. Tracks end after 15 frames with no support.
- **Impact segmentation:** find sharp velocity changes with a sliding-window residual test, then
  classify each impact by where it happened:

  | Surface | Condition |
  |---|---|
  | Floor | Z < 0.15 m, with vz flipping sign |
  | Front wall | Y > 9.5 m |
  | Side walls | X < 0.25 m or X > 6.15 m |
  | Back wall | Y < 0.25 m |
  | Racket | mid-air (none of the above) |

- **Segment fit:** for each segment between impacts, fit the initial position and velocity (and
  k, globally) by nonlinear least squares directly against the 2D detections in both cameras,
  including single-camera frames. Each observation is timed at its camera's own timestamp,
  not the pair midpoint.
  - The impact point is constrained to lie on its surface, and adjacent segments must meet at
    the impact.
  - Outlier detections are down-weighted with a robust (Huber) loss.
- **Output:**
  - `ball_track.csv`: per pair,
    `pair, t_ns, x, y, z, vx, vy, vz, source(stereo|mono|interp), confidence, segment_id`.
  - `events.csv`: `t_ns, x, y, z, surface, segment_before, segment_after`.

## 5. Visualisation

- **Overlay videos** `cam{0,1}_overlay.mp4`, showing:
  - the court wireframe
  - a fading trail of the projected 3D track
  - markers at impacts
  - a different colour for stereo, single-camera and interpolated points
- **3D viewer:** a self-contained HTML page (three.js) with a wireframe court and the ball's
  path. It has a timeline scrubber, rally stepping and orbit controls. Selecting a point shows
  that pair's two camera frames, using JPEG thumbnails exported at a reduced rate.

## Error handling

- Stages validate their inputs (file present, frame counts consistent with
  `synced_frames.csv`) and fail loudly with the take path in the message.
- Frames outside the lens circle and detections outside the court margin are dropped
  silently, and the counts are recorded in each stage's summary JSON.
- If calibration RMS exceeds 3 px, or the stability check fails, the calibration stage stops
  and asks for re-clicking rather than continuing with a bad calibration.

## Testing

- **Unit tests:**
  - Projection and triangulation round-trip with synthetic cameras: < 1e-6 m error without
    noise, and expected error with noise.
  - The physics fit recovers a synthetic flight with 0.5 px detection noise, using the real
    calibrated camera geometry.
  - Impact classification is correct on synthetic bounces and wall hits.
  - Candidate pairing rejects points that break the stereo geometry.
- **Pipeline diagnostics**, written to `track/summary.json`:
  - calibration RMS and baseline
  - detection accuracy on the held-out set
  - per-camera reprojection residuals of the fitted track
  - how far impacts sit from their surfaces (floor |Z| < 5 cm, front wall |Y − 9.75| < 10 cm
    typical)
  - coverage: the share of rally frames with a track

## Milestones

Each milestone ends with something the user can look at.

1. **Calibration:** the click tool, pose solve and stability check. Deliverable: court overlay
   images, baseline and the expected depth accuracy.
2. **Label tool and bootstrap labels:** the first labelling session.
3. **Detector trained:** 2D-only overlay videos, then 1–2 more labelling rounds.
4. **Stereo and tracking:** `ball_track.csv`, `events.csv` and 3D overlay videos.
5. **3D viewer and joint calibration refinement**, then a final rerun.

## Risks

- **Short baseline:** depth error along the camera's viewing direction (mostly Y) is about
  Z²·σ/(f·b). With f = 367 px and σ = 1 px, that is about ±1 m at b = 0.2 m and 9 m range. This
  is mitigated by fitting whole segments and constraining impacts to their surfaces. The real
  value of b is known after milestone 1.
- **Occlusion by players:** handled by single-camera observations and physics-based bridging
  across short gaps. Long gaps end the track.
- **Frame drops (5–6%):** pair timing comes from real timestamps, and single-camera frames still
  feed the fit.
- **Domain gap for pretrained weights:** expected. Fine-tuning on our own labels is what makes
  the detector work.

## Out of scope

- Real-time or Jetson deployment.
- Player tracking.
- Other takes. The code takes a take directory as a parameter, so running it on other takes
  needs no changes.

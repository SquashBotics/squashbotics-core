# Ball-distance tracker (follow project, part 1)

The first piece of the "follow the ball" side project: find a squash ball held up by a person in
both robot cameras, follow it, and measure how far away it is. Built and validated on the Mac
against a recording first; later parts stream it live, move it to the Jetson, and drive the robot.

## The whole project (for context)

A person holds a squash ball up; the robot keeps a fixed distance to it (default 1.0 m), backing
off when it comes closer and following when it moves away, and turns (with some sideways sliding)
to keep facing it. Cameras (on the Jetson) find the ball and measure its distance; the Jetson
sends drive commands wirelessly to the ESP32 ("SRB-1" access point), which passes them to the
Teensy and the motors. Speed capped at 30% at first. Planned later: the Jetson joins SRB-1; the
ESP32 may be reflashed with a compact UDP protocol and an arm/disarm switch. **Nothing moves until
the user says so.**

## Decisions

- Ball: a squash ball, held up by a person and moved slowly.
- Method: basic OpenCV (no neural network): dark round blobs, stereo distance.
- Cameras: the same rigid two-camera mount as on the court. Its camera-to-camera geometry is
  taken from the segment C court calibration (B and C agree: 1.69 deg vs 1.83 deg between the
  cameras, same spacing direction), scaled to the measured spacing, **52.5 cm** (tape; C's
  calibration said 52.3 cm). Camera 1 is the left camera, camera 0 the right; both face the
  robot's forward (the Teensy's `y`).
- Expected precision: at 1 m the ball shifts ~190 px between the views, so 1 px of detection
  error is ~0.5 cm at 1 m and ~4 cm at 2 m.

## Inputs

- Development: a recorder take (cam0.mkv, cam1.mkv, per-camera timestamps) of the test below.
- Later: the Jetson's live stream (not in this part).

**Test footage (the user, ~2 min):** tape marks on the floor at 0.5, 1.0, 1.5 and 2.0 m from the
cameras; the ball held at chest height over each mark for ~5 s (ground truth), then waved around
slowly for ~20 s.

## Detection (per camera, OpenCV)

- **Acquire:** threshold dark regions (adaptive, so lighting changes don't matter), keep blobs
  that are round (circularity) and filled, then keep the camera pair whose two blobs agree in
  stereo (vertical mismatch after undistortion within a few px) and whose apparent size fits a
  40 mm ball at the distance they triangulate to.
- **Follow:** each frame, search only a window around the last position in each camera (sized
  from the ball's speed); a candidate must pass the same size and stereo checks.
- **Lost:** no valid pair for 10 frames: back to acquisition over the whole frame.

## Distance

Undistort both detections with the real lens models and triangulate with the fixed camera-pair
geometry: the tracking project's `balltrack.camera` and `balltrack.stereo` code, used as a library
(not copied). Report: distance from the midpoint between the cameras (m), the ball's horizontal
and vertical angle from the cameras' forward direction (deg; the steering in later parts uses
these), and a size-based distance as a cross-check.

## Outputs

- A viewer: both images with the ball circled and the distance printed; runs on a take (and later
  live).
- A per-frame log (`distance.csv`: frame, time, found, distance, angles, size-based distance).
- A scorecard against the tape marks: for each mark, the median measured distance and its error;
  the share of frames where the ball was found.

## Code

`other/follow/` in the squashbotics-core repo, its own small Python project (uv), with the
tracking project as a path dependency:
- `follow/geometry.py`: the camera pair (from cameras.json + measured spacing), triangulation to
  distance and angles.
- `follow/detect.py`: blob candidates and the acquire/follow tracker.
- `follow/run.py`: runs over a take, writes `distance.csv`, draws the viewer, scores the marks.

## Testing

- Synthetic: a dark ball rendered into both views of the real calibration at known distances
  (0.5–2.5 m) on a cluttered background: found within 1 px, distance within 1% at 1 m and 3% at
  2 m; a dark distractor of the wrong size or failing the stereo check is not chosen; tracking
  recovers after the ball is hidden for 20 frames.
- Geometry: triangulation round trip with the real cameras; scaling to 52.5 cm.
- Real: the scorecard on the test take; acceptance is the user watching the viewer.

## Out of scope (later parts)

Live streaming, running on the Jetson, the wireless link, the ESP32/Teensy changes, and any
motor commands.

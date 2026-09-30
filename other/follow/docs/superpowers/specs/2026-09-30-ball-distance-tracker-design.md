# Ball follower, part 1: see the ball, decide the move (Mac webcam)

The "follow the ball" side project: a person holds up a squash ball and the robot keeps its
distance and keeps facing it. Part 1 runs on the Mac with its own webcam: it finds the ball,
decides the drive command the robot *would* get, and shows it. **Nothing is sent and nothing
moves.** Later parts move this onto the Jetson's camera and send the command to the ESP32
("SRB-1" Wi-Fi) -> Teensy -> motors, only when the user says so.

## Decisions (from the user)

- A squash ball, held up by a person and moved slowly.
- Basic OpenCV, one camera, no stereo and no metres: **if the ball looks small, go toward it;
  if it looks big, back off; if it is off to one side, turn toward it.** (Apparent size is
  inversely proportional to distance, so this holds a distance without computing it.)
- Moves allowed: forward/back, turning, and some sideways sliding: whatever keeps it facing the
  ball best. Cameras face the robot's forward (the Teensy's `y`).
- Speed capped at 30% at first.

## Detection (OpenCV)

- Frames from the Mac webcam (`cv2.VideoCapture(0)`).
- **Acquire:** threshold dark regions (adaptive, so lighting changes matter less), clean up with a
  small morphological open, keep contours that are round (circularity >= 0.7), filled (solidity
  >= 0.85) and within a plausible size range (6 px up to 1/3 of the frame height). The best
  candidate is the roundest with the strongest dark contrast to its surroundings.
- **Follow:** once found, search only a window around the last position (3x the ball's size, at
  least 80 px), preferring the candidate nearest the prediction and of similar size (within
  ±35%). If nothing is found for 10 frames, go back to acquiring over the whole frame.
- Output per frame: found, centre (x, y), apparent diameter (px, from the enclosing circle),
  smoothed over the last 5 detections (median of the diameter, mean of the centre).

## Control (what it would send)

- **Target size:** hold the ball at the distance to keep and press `t`: its smoothed diameter
  becomes the target. Until then, no command is produced.
- **Forward/back (`y`):** error = log(target / diameter) (symmetric for too close / too far);
  within a dead zone of ±8% of the target: 0; otherwise `y = clamp(K_Y * error)`.
- **Turning (`r`) and sliding (`x`):** horizontal offset of the ball from the image centre, as a
  fraction of half the width; dead zone ±5%; `r = clamp(K_R * offset)` and `x = clamp(K_X *
  offset)` with K_X = 0.3 K_R (turning does most of it, sliding helps).
- Each of x, y, r is clamped to the speed cap (30 of the Teensy's -100..100) and sent as the
  existing firmware command `V x y r`.
- **Stop:** ball lost for more than 0.3 s (the Teensy's own watchdog time) -> `V 0 0 0`.
- Gains K_Y, K_R, cap and dead zones are settings (constants at the top of the file, and keys to
  nudge them live: `+`/`-` for the speed cap).

## Viewer

Live window: the frame with the ball circled, the search window, the size vs target (a bar), the
command `V x y r` it would send, and a large STOP when the ball is lost or no target is set.
Keys: `t` set target, `c` clear target, `+`/`-` speed cap, `q` quit.

## Code

`other/follow/`, its own small uv project (opencv-python, numpy; both already in the local uv
cache):
- `follow/detect.py`: candidates and the acquire/follow tracker, with smoothing.
- `follow/control.py`: target size and offset -> `V x y r` (a pure function plus a small state
  for the target and the lost timer).
- `follow/app.py`: webcam loop, viewer and keys (`python -m follow`).

## Testing

- `detect`: a dark ball drawn on a cluttered synthetic frame at several sizes is found with its
  diameter within 10%; a dark square and a dark ellipse of the same size are not chosen; after the
  ball is hidden for 20 frames it is re-acquired; in follow mode a second, distant ball is ignored.
- `control`: at the target size and centred -> `V 0 0 0`; smaller -> positive y (toward), bigger
  -> negative y; ball right of centre -> positive r and x; everything clamped to the cap; lost for
  > 0.3 s -> zeros; no target -> zeros.
- Real: the user holds the ball in front of the Mac and checks the command's sign and size by eye.

## Out of scope (later parts)

The Jetson camera, the wireless link, ESP32/Teensy changes, and any motor movement.

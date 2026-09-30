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

- Frames from the Mac webcam (`cv2.VideoCapture(0)`, 1280x720).
- **Brightness** is the brightest colour channel (HSV value), not grey: a black ball is dark in
  every channel, while a red court line, skin or a coloured object is bright in one. (In grey, a
  red line was nearly as dark as the ball and merged with it.)
- **Where to look:** regions much darker than their neighbourhood (adaptive threshold, 40 levels),
  cleaned at several sizes (5, 9, 15, 25 px) so thin dark things touching the ball (a cable, a
  line) are cut off.
- **Is it a ball, exactly where and how big:** OpenCV's circle finder (HoughCircles, ALT mode) on
  each blob's brightness edges, requiring a near-perfect circle (0.9). The ball's outline gives a
  clean arc even where a contact shadow blurs its bottom; squares and elongated blobs fail.
  Balls under 16 px are too small for it and are judged on the blob (round, filling >= 75% of
  its enclosing circle; a square fills 64%), minus ~1 px of blur halo. A ball must be >= 20
  levels darker than the ring around it; that contrast is its score. (Blob-shape thresholds
  alone could not separate a square once cleaning had rounded its corners, nor a ball merged
  with its shadow: measured while building.)
- **Follow:** once found (the best candidate on 2 consecutive frames at the same place), search
  only a window around the last position (3x the ball's size, at least 80 px), taking the
  candidate nearest it within +-35% of the current size. 10 frames without one: back to searching
  the whole frame.
- Smoothing: diameter = median of the last 5 detections (fingers over the ball make one-frame
  glitches), centre = mean of the last 3.
- Speed (Mac, 720p): ~6 ms per frame while following, ~24 ms searching the whole frame.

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

- `detect`: a dark ball drawn on a cluttered synthetic frame at 12-90 px is found with its
  diameter within 10%; a dark square and a 2:1 ellipse are not chosen; a dark cable across the
  ball doesn't hide it; a real photo (ball on a red court line, with its shadow) is found at the
  right place and size; after the ball is hidden for 20 frames it is re-acquired; in follow mode
  a second, distant ball is ignored; a one-frame size glitch is smoothed out.
- `control`: at the target size and centred -> `V 0 0 0`; smaller -> positive y (toward), bigger
  -> negative y; ball right of centre -> positive r and x; everything clamped to the cap; lost for
  > 0.3 s -> zeros; no target -> zeros.
- Real: the user holds the ball in front of the Mac and checks the command's sign and size by eye.

## Out of scope (later parts)

The Jetson camera, the wireless link, ESP32/Teensy changes, and any motor movement.

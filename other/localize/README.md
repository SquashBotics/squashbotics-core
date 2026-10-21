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
uv run python -m courtloc track <take>                      # poses.csv + summary.json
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
4. **`calib-rig --court`** and **`track --court`** again.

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
2. **Fit (`fit.py`).** Project the court's lines with the current pose. At points about 7 px
   apart along each projected line, look across the line for a stripe of evidence that runs
   *parallel to it* (the profile is averaged along the line, so blobs and wood grain don't
   count). The stripe's centre is the midpoint of its half-maximum crossings, so wide nearby
   lines aren't biased toward one edge. Then a robust Gauss-Newton step on the 6-DoF rig pose
   shrinks the gaps between the projected lines and the stripes, using both cameras in one fit
   through the calibrated rig. The search window narrows from 24 px to 3 px over the iterations.
3. **Floor prior.** The robot drives on a flat floor, so the cameras keep their height and tilt.
   A soft prior (1.5 cm, 1°) holds them there. Without it, a view of only the front wall can't
   tell a pitch error from a height error: 0.5° of pitch moves the front-wall lines as much as
   5 cm of height at 6 m.
4. **Tracking (`track.py`).** Each frame is seeded from the last trusted pose, moved on at constant
   velocity. If the quick fit fails a check, the frame is retried with the full cold-start schedule.
5. **Global search (`search.py`).** Used for the first frame, and after the track is lost. Every
   floor position (30 cm grid) × yaw (6°) at the rig's height and pitch is scored with an
   orientation-aware chamfer test: does each projected line land on evidence that runs the same
   way? The ten best distinct hypotheses are refined with the full fit, and the one that
   explains the most court wins (inliers minus twice the misses; a mean cost would favour poses
   that see almost nothing).
6. **Survey (`survey.py`).** Solves one joint least-squares problem over about 80 well-tracked
   frames: every frame's pose, plus one offset per line within its own wall or floor, with a
   weak prior toward regulation. Lines with fewer than 500 measurements stay at regulation.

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

RESULTS_PLACEHOLDER

## Weak views and what's left

- **Facing a side wall from about a metre away**, only one floor line is visible and the pose can't
  be determined. Those frames are flagged until a second line direction comes into view.
- **Facing the front wall** with no floor lines near the robot, X depends on one side-out line,
  and accuracy drops to the 1–2 cm level. Height and pitch then lean on the floor prior.
- **The rig's nominal height** comes from `calib-rig` on the still take (about 0.62 m). Measuring it
  with a tape would remove one assumption.
- **The survey** solved the front-wall lines' spacing exactly in the synthetic test, but their
  common height only to about 4 mm (it trades against camera height). With footage from more
  places on the court, `back_out` and the left service box would get surveyed too (they had too
  few measurements here).
- **Speed:** about 28 ms per stereo pair on this 4-core Xeon container, in one Python thread
  (line evidence about 3 ms per camera; the rest is the fit). A cold global search takes about
  4–5 s. On the robot it should run off the control loop, with the robot holding still or
  dead-reckoning meanwhile.

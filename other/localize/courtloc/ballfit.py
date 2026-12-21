"""The ball tracker's physics fit on the ball `play` found from the moving robot
(`python -m courtloc fit-ball`).

The fit (tracking/balltrack/physics: flights under gravity and drag, bounces, single-camera
sightings) is the ball tracker's own; here every observation is projected with the cameras of
its own frame pair, where the localizer put the robot then, instead of one fixed rig.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.camera import MovingCameras        # noqa: E402
from balltrack.physics.fit import fit_tracked     # noqa: E402


def fit_ball(take, play_dir, log=print):
    """Reads play_dir/balltrack.json and balltrack_cams.npz, writes play_dir/fitted.json."""
    d = json.loads((play_dir / "balltrack.json").read_text())
    z = np.load(play_dir / "balltrack_cams.npz")
    lenses = {f"cam{c}": (take.lens(c).K, take.lens(c).dist) for c in (0, 1)}
    cams = MovingCameras(lenses, {"cam0": z["rvec0"], "cam1": z["rvec1"]},
                         {"cam0": z["tvec0"], "cam1": z["tvec1"]}, tuple(take.lens(0).size))
    tracked = {int(k): v for k, v in d["stereo"].items() if v}
    times = {"cam0": z["t0"], "cam1": z["t1"], "mid": z["tmid"]}
    res = fit_tracked(tracked, d["cams"], times, cams, progress=log)
    (play_dir / "fitted.json").write_text(json.dumps(res))
    return res["report"]

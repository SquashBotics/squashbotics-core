"""SRB-1 on the drop-drive drill, simulated closed loop: how many drives it would catch.

    cd tracking && python drill_sim.py                      # 100 club drives, fits every 3 frames
    python drill_sim.py --n 200 --every 1 --baseline 0.6 --v-max 2.0 --a-max 4.0

The drill as the browser simulator has it (srbteam/squashdemo, drill_engine_v1.js): a human in
the front-right court drives the ball down the right wall (club: 18 +- 3 m/s, 1.30 +- 0.30 m up
the front wall, a lane 0.75 +- 0.35 m from the side wall); SRB-1 waits at home (its base's
corner at the short line, 1.60 m from the right wall) and catches with its net. Ball: the
predictor's own physics with the measured bounce values (config physics_params.json).

The cameras ride on the robot (the calibrated test lenses, side by side at --baseline, 0.6 m
up, facing the front wall); each frame the true ball is projected with 1 px noise and +-2 ms
camera timing, triangulated and fed to the real predictor, which refits every --every frames and
is used --every frames late (the delay of a fit taking that long beside the tracker). The
planner (predict/intercept.py, SRB-1's numbers) re-plans every 50 ms; the robot drives with its
speed and acceleration limits. A catch: the true ball inside the net window (height and reach)
at the robot. Compared with the same robot planning on the true path, from the human's contact
and from the front-wall hit (the predictor can't know the path before the wall).
Not modelled: pose error of the moving rig, missed detections, look-alikes, the human's own motion.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "tests"))
from rally import real_cams                                         # noqa: E402

from balltrack.camera import Camera, LiveCameras                     # noqa: E402
from balltrack.court import LENGTH, WIDTH                            # noqa: E402
from balltrack.predict.engine import Frame, Prediction, Predictor    # noqa: E402
from balltrack.predict.intercept import Robot, plan                  # noqa: E402
from balltrack.predict.propagate import propagate                    # noqa: E402
from balltrack.predict.params import DEFAULTS                        # noqa: E402
from balltrack.stereo import triangulate                             # noqa: E402

FPS = 114.0
PARAMS = Path(__file__).parents[1] / "other/localize/config/2026-10-16/physics_params.json"
HOME = np.array([WIDTH - 1.60 + 0.203, LENGTH - 5.44 - 0.203])   # base 16 in: centre 0.2 m in from its corner
CAM_Z, TILT = 0.6, np.deg2rad(8)


def load_params():
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    p.update(json.loads(PARAMS.read_text()))
    return p


class Rig:
    def __init__(self, baseline):
        base = real_cams()
        self.lenses = {c: (base[c].K, base[c].dist) for c in base}
        self.size, self.baseline = base["cam0"].size, baseline
        R = np.array([[1, 0, 0], [0, -np.sin(TILT), -np.cos(TILT)], [0, np.cos(TILT), -np.sin(TILT)]])
        self.R, self.rvec = R, cv2.Rodrigues(R)[0].ravel()

    def at(self, xy):
        out = {}
        for c, dx in (("cam0", -self.baseline / 2), ("cam1", self.baseline / 2)):
            C = np.array([xy[0] + dx, xy[1], CAM_Z])
            out[c] = Camera(*self.lenses[c], self.rvec, -self.R @ C, self.size)
        return out


def drive(rng, params):
    """A club drive down the right wall from the front-right court: the true path (propagate)."""
    C = np.array([rng.uniform(5.2, 5.8), LENGTH - rng.uniform(1.5, 3.0), max(0.15, rng.normal(0.45, 0.1))])
    v = max(8.0, rng.normal(18.0, 3.0))
    tgt = np.array([WIDTH - np.clip(rng.normal(0.75, 0.35), 0.15, 1.8), LENGTH, max(0.55, rng.normal(1.30, 0.30))])
    aim = tgt.copy()
    for _ in range(4):                       # aim so the ball meets the front wall at the target
        d = aim - C
        out = propagate(C[None], (v * d / np.linalg.norm(d))[None], 0.0, params, horizon=1.0)
        fw = next((e for e in out["events"][0] if e["surface"] == "front"), None)
        if fw is None:
            break
        aim[[0, 2]] += tgt[[0, 2]] - np.array(fw["X"])[[0, 2]]
    d = aim - C
    out = propagate(C[None], (v * d / np.linalg.norm(d))[None], 0.0, params, horizon=3.0, dt=0.0025)
    ok = np.isfinite(out["X"][0][:, 0])
    return out["t"][ok], out["X"][0][ok], out["events"][0]


def episode(path, params, rig, robot, every, rng, oracle=None):
    """True if caught. oracle: None (the predictor), "contact" or "wall" (plans on the true path)."""
    ts, Xs, events = path
    at = lambda t: None if not ts[0] <= t <= ts[-1] else np.array([np.interp(t, ts, Xs[:, i]) for i in range(3)])
    t_wall = next((e["t"] for e in events if e["surface"] == "front"), 0.0)
    truth = Prediction(0, 0.0, 0, {"t": t_wall, "X": [0, 0, 0]}, {"t": ts, "X": Xs}, events, None)
    floors = [e["t"] for e in events if e["surface"] == "floor"]
    end = min(ts[-1], floors[1]) if len(floors) > 1 else ts[-1]
    cams_live = LiveCameras(rig.lenses, rig.size)
    pr = Predictor(cams_live, params, local=True)
    pos, vel, go, t_move, last, pending, cur = HOME.copy(), np.zeros(2), None, None, -1.0, [], None
    dt = 1 / FPS
    for k, t in enumerate(np.arange(0.0, end, dt)):
        cams = rig.at(pos)
        if oracle is None:
            for c in cams:
                cams_live.set(k, c, cams[c].rvec, cams[c].tvec)
            off = rng.uniform(-0.002, 0.002)
            tc = {"cam0": t + off / 2, "cam1": t - off / 2}
            Xc = {c: at(tc[c]) for c in cams}
            f = None
            if all(x is not None and cams[c].visible(x[None])[0] for c, x in Xc.items()):
                uv = {c: cams[c].project(Xc[c][None])[0] + rng.normal(0, 1.0, 2) for c in cams}
                f = Frame(k, t, tc, {c: list(uv[c]) for c in cams}, triangulate(cams["cam0"], cams["cam1"], uv["cam0"], uv["cam1"])[0])
            while pending and pending[0][0] <= k:
                cur = pending.pop(0)[1]
            p = pr.update(k, f, fit=k % every == 0)
            if p is not None and p.k == k:
                pending.append((k + every, p))
            if not pr.active:
                cur = None
            use = cur
        else:
            use = truth if oracle == "contact" or t >= t_wall else None
        if use is not None and t - last >= 0.05 - 1e-9:
            pl, last = plan(use, t, pos, robot), t
            if pl is not None:
                go = np.array(pl["go"])
                t_move = t + robot.reaction if t_move is None else t_move
        if go is not None and t_move is not None and t >= t_move:
            to = go - pos
            dist = np.linalg.norm(to)
            vdes = to / dist * min(robot.v_max, np.sqrt(2 * robot.a_max * dist)) if dist > 1e-6 else np.zeros(2)
            dv = vdes - vel
            n = np.linalg.norm(dv)
            vel = vel + (dv if n <= robot.a_max * dt else dv / n * robot.a_max * dt)
            pos = pos + vel * dt
        X = at(t)
        if X is not None and robot.z_lo <= X[2] <= robot.z_hi and np.linalg.norm(X[:2] - pos) <= robot.reach:
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100, help="drives")
    ap.add_argument("--every", type=int, default=3, help="frames per fit (= frames late)")
    ap.add_argument("--baseline", type=float, default=0.521, help="m between the cameras (SRB-1: 0.521, config rig.json)")
    ap.add_argument("--v-max", type=float, default=Robot.v_max)
    ap.add_argument("--a-max", type=float, default=Robot.a_max)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    params, rig = load_params(), Rig(a.baseline)
    robot = Robot(v_max=a.v_max, a_max=a.a_max)
    rng = np.random.default_rng(a.seed)
    res = []
    for i in range(a.n):
        path = drive(rng, params)
        res.append([episode(path, params, rig, robot, a.every, None, "contact"),
                    episode(path, params, rig, robot, a.every, None, "wall"),
                    episode(path, params, rig, robot, a.every, np.random.default_rng(a.seed * 10007 + i))])
    res = np.array(res)
    print(f"{a.n} club drives; robot {a.v_max} m/s, {a.a_max} m/s^2; baseline {a.baseline} m; a fit every {a.every} frame(s)")
    print(f"  caught knowing the true path from the human's contact: {100 * res[:, 0].mean():.0f}%")
    print(f"  ...from the front-wall hit:                           {100 * res[:, 1].mean():.0f}%")
    print(f"  with the predictor:                                   {100 * res[:, 2].mean():.0f}%")


if __name__ == "__main__":
    main()

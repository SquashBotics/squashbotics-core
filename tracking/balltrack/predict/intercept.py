"""Where the robot should go to meet the ball: the earliest point of a predicted path it can reach
in time, at a height it can hit.

The robot is a point on the floor with a top speed and acceleration (a straight-line move from
rest, accelerate then cruise), plus a reaction delay before it starts and a reach (how far from
its centre it can still hit). A path point is hittable while the ball's height is inside HIT_Z
and before its second floor bounce (the rally is over then). The target is the earliest
hittable point the robot can get within reach of by the time the ball is there; if there is
none, the hittable point it misses by the least time (so it still heads the right way).

Robot's numbers are SRB-1's as the drill simulator has them (srbteam/squashdemo,
src/drill_engine_v1.js defaultRobotSpec and its config): holonomic, 1.4 m/s, 2.75 m/s^2, 0.10 s
reaction (re-plans every 0.05 s), catching with a net 25-61 in high (0.635-1.549 m) and +-8 in
(0.203 m) wide. Home: its base's corner at (court width - 1.60, short line), so its centre ~0.2 m
further in; that is ~(5.0, 4.1) in this court's frame (front wall at y = 9.75) on that side.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Robot:
    v_max: float = 1.4            # m/s
    a_max: float = 2.75           # m/s^2
    reaction: float = 0.10        # s before it starts moving (compute, comms)
    reach: float = 0.203          # m from its centre to where it can catch (the net's half-width)
    z_lo: float = 0.635           # m: lowest ball centre it can catch (net bottom)
    z_hi: float = 1.549           # m: highest (net top)


def travel_time(d, robot):
    """Seconds to cover d metres from rest (accelerate, cruise), after the reaction delay."""
    d = np.maximum(np.asarray(d, float), 0.0)
    d_acc = robot.v_max ** 2 / robot.a_max                      # distance to reach top speed
    t = np.where(d < d_acc, 2 * np.sqrt(d / robot.a_max), d / robot.v_max + robot.v_max / robot.a_max)
    return robot.reaction + t


def hittable(path_t, path_X, events, robot):
    """Mask of path samples the robot could hit: in the height band, before the 2nd floor bounce."""
    floors = [e["t"] for e in events if e["surface"] == "floor"]
    end = floors[1] if len(floors) > 1 else np.inf
    z = path_X[:, 2]
    return np.isfinite(z) & (z >= robot.z_lo) & (z <= robot.z_hi) & (path_t < end)


def plan(pred, t_now, robot_xy, robot=Robot()):
    """{t, X (ball at the target), go (floor point for the robot's centre), slack (s to spare:
    negative = can't make it), reachable} or None if no part of the path is hittable."""
    ts, X = pred.path["t"], pred.path["X"]
    m = hittable(ts, X, pred.events, robot) & (ts > t_now)
    if not m.any():
        return None
    ts, X = ts[m], X[m]
    d = np.linalg.norm(X[:, :2] - np.asarray(robot_xy, float)[None], axis=1)
    slack = (ts - t_now) - travel_time(np.maximum(d - robot.reach, 0.0), robot)
    ok = slack >= 0
    i = int(np.argmax(ok)) if ok.any() else int(np.argmax(slack))
    to = X[i, :2] - np.asarray(robot_xy, float)
    dist = float(np.linalg.norm(to))
    go = X[i, :2] - (to / dist * robot.reach if dist > robot.reach else to)   # stop within reach
    return {"t": float(ts[i]), "X": X[i].tolist(), "go": go.tolist(), "slack": float(slack[i]),
            "reachable": bool(ok.any())}

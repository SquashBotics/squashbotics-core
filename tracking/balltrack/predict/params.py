"""Physics parameters for prediction, learned from the offline fits (fitted_*.json).

- Bounces: restitution (share of the speed into the surface kept) and grip (share of the speed
  along it kept), the median over fitted impacts per surface group: floor, side (left and right
  walls), back, front (the engine's prior on the rebound). A group with fewer than MIN_IMPACTS
  falls back to textbook values.
- g and drag k for balls off the front wall: each fitted flight that starts at a front-wall
  impact is refitted against its pixels with g (and k, under a weak prior) free, and g is pooled
  by inverse variance. Over all flights g comes out ~9.35; if spin lift is the reason, flights
  off the wall (spin largely reset) should come out nearer 9.81.
"""
import json

import numpy as np

from ..physics.flight import G, K_DRAG
from ..physics.lsq import solve
from ..physics.refine import Obs, _Chain

DEFAULTS = {"g": G, "k": K_DRAG, "floor": {"e": 0.55, "grip": 0.6, "n": 0},
            "side": {"e": 0.5, "grip": 0.8, "n": 0}, "back": {"e": 0.5, "grip": 0.8, "n": 0},
            "front": {"e": 0.35, "grip": 0.8, "n": 0}}
GROUPS = {"floor": "floor", "left": "side", "right": "side", "back": "back", "front": "front"}
MIN_IMPACTS = 3
MIN_FLIGHTS_G = 3
CAMS = ("cam0", "cam1")


LAW_MIN = 8          # impacts needed to fit restitution against speed
LAW_CORR = 0.5       # ...and |correlation| of log restitution with log speed to use it


def bounce_params(impacts):
    """Per surface group: median restitution and grip; and where restitution clearly falls with
    the incoming speed (squash balls lose more in harder hits: off the front wall, 0.5 at 10 m/s,
    0.3 at 30), the law e = e_a * speed^-e_b, which restitution() then uses."""
    out = {}
    for group in ("floor", "side", "back", "front"):
        v = [(i["restitution"], i["grip"], i.get("speed_in")) for i in impacts
             if GROUPS.get(i["surface"]) == group and i["restitution"] is not None and i["grip"] is not None]
        if len(v) < MIN_IMPACTS:
            out[group] = dict(DEFAULTS[group])
            continue
        out[group] = {"e": float(np.median([a for a, _, _ in v])), "grip": float(np.median([b for _, b, _ in v])),
                      "n": len(v)}
        sv = np.array([(s, a) for a, _, s in v if s is not None and s > 2.0 and 0.05 < a < 1.2], float).reshape(-1, 2)
        if len(sv) >= LAW_MIN:
            ls, le = np.log(sv[:, 0]), np.log(sv[:, 1])
            if abs(np.corrcoef(ls, le)[0, 1]) >= LAW_CORR:
                slope, icpt = np.polyfit(ls, le, 1)
                out[group].update(e_a=float(np.exp(icpt)), e_b=float(-slope))
    return out


def restitution(b, speed):
    """A surface group's restitution for a ball arriving at `speed` m/s (array ok): its law if
    it has one, else its median."""
    if "e_a" not in b:
        return b["e"] if np.ndim(speed) == 0 else np.full(np.shape(speed), b["e"])
    return np.clip(b["e_a"] * np.maximum(speed, 1.0) ** -b["e_b"], 0.05, 0.95)


def load_params(path):
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    if path is not None and path.is_file():
        p.update(json.loads(path.read_text()))
        p["source"] = "file"
    else:
        p["source"] = "defaults"
    return p


def flight_g(flight, obs, cams, kd=K_DRAG):
    """(g, 1-sigma) for one flight, fitted to its pixels with g and k free."""
    with np.errstate(all="ignore"):
        model = _Chain({"flights": [flight], "impacts": []}, obs, cams, G, kd, True, [])
        if len(model.obs.t) < 3 * len(model.x0):
            return None, None
        r = solve(model.residuals, model.x0, f_scale=1.0)
    sd = float(np.sqrt(r.cov[-2, -2])) if r.ok and np.isfinite(r.cov[-2, -2]) and r.cov[-2, -2] > 0 else None
    return (float(r.x[-2]), sd) if sd is not None else (None, None)


def _obs(tracked, pairs, times):
    rows = [(ci, times[c][k], *tracked[k][c], k) for k in pairs if k in tracked for ci, c in enumerate(CAMS)]
    a = np.array(rows, float).reshape(-1, 5)
    return Obs(a[:, 0].astype(int), a[:, 1], a[:, 2:4], a[:, 4].astype(int))


def offwall_g(fitted, tracked, cams, times):
    """(pooled g, 1-sigma, number of flights) over flights starting at a front-wall impact."""
    after_front = {i["flight_after"] for i in fitted["impacts"] if i["surface"] == "front"}
    gs, ws = [], []
    for f in fitted["flights"]:
        if f["id"] not in after_front or len(f["pairs"]) < 10:
            continue
        g, sd = flight_g(f, _obs(tracked, f["pairs"], times), cams)
        if g is not None and 5.0 < g < 15.0:
            gs.append(g), ws.append(1 / sd ** 2)
    if not gs:
        return None, None, 0
    return float(np.average(gs, weights=ws)), float(1 / np.sqrt(np.sum(ws))), len(gs)


def physics_params(takes, name="net", progress=print):
    """Parameters from the fits of several takes/segments (each needs fitted_ and tracked_ files)."""
    impacts, gs, ws, n = [], [], [], 0
    for take in takes:
        fitted = json.loads((take.out_dir / f"fitted_{name}.json").read_text())
        tracked = {int(k): v for k, v in json.loads((take.out_dir / f"tracked_{name}.json").read_text())["stereo"].items() if v}
        impacts += fitted["impacts"]
        g, sd, m = offwall_g(fitted, tracked, take.cameras(), take.pair_times())
        progress(f"{take.segment or take.dir.name}: off-wall g = {g if g is None else round(g, 2)} "
                 f"(+-{sd if sd is None else round(sd, 2)}) from {m} flights; all-flight g = {fitted['params']['g']:.2f}")
        if g is not None:
            gs.append(g), ws.append(1 / sd ** 2)
            n += m
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    p.update(bounce_params(impacts))
    if n >= MIN_FLIGHTS_G:
        p["g"] = float(np.average(gs, weights=ws))
    p["g_flights"] = n
    return p

"""Physics prediction of the ball's path from the moving robot (`python -m courtloc predict-ball`).

The ball tracker's prediction engine (tracking/balltrack/predict: once the ball comes off the front
wall, a joint pixel fit of the incoming flight and the rebound, propagated with gravity, drag and
bounces off the floor and walls) is fed the live pipeline's output one frame at a time, causally,
with each frame pair's own camera poses. It is scored against the offline physics fit of the same
run (fitted.json, which saw every frame): the error of the predicted position HORIZONS ahead, by
time since the wall hit, which is what an intercept needs (where the ball will be when the robot
gets there), plus the engine's own landing table.

Bounce restitution and grip come from other stretches' fits (--params-from), so a held-out
stretch is not scored with values measured on itself.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.camera import MovingCameras                 # noqa: E402
from balltrack.predict.engine import Prediction             # noqa: E402
from balltrack.predict.evaluate import run, score, table    # noqa: E402
from balltrack.predict.params import DEFAULTS, bounce_params  # noqa: E402

BEFORE_CONTACT = (1.0, 0.75, 0.5, 0.3, 0.2, 0.1)   # s before the player's racket contact
HORIZONS = (0.1, 0.25, 0.5, 1.0)       # s ahead of the moment a prediction is made
SINCE_WALL = (0.03, 0.05, 0.1, 0.2)    # s after the wall hit: report the prediction made by then
MAX_DT = 0.006                         # a fitted frame this close to the target time is the truth
LOCAL = __import__("os").environ.get("PREDICT_LOCAL", "1") == "1"   # the local restart from the newest frames (gated: within 30 cm of the newest ball, not reversing the joint fit); held out, contact p90 300/200/100 ms before: 200-300 s 43/40/42 cm (off 116/74/43), 490-560 s 16/10/6 (off 18/12/14)
EVERY = int(__import__("os").environ.get("PREDICT_EVERY", "1"))   # >1: emulate a fit taking that many frames of compute beside the tracker (refit every N, delivered N late); held out, contact p90 300/200/100 ms before, 200-300 s: N=1 43/40/42, 4 24/37/19, 8 15/38/28 cm; 490-560 s: 16/10/6, 28/18/4, 39/19/19
DELAY = int(__import__("os").environ["PREDICT_DELAY"]) if __import__("os").environ.get("PREDICT_DELAY") else None   # frames late (default: EVERY)
REPLAY = __import__("os").environ.get("PREDICT_REPLAY", "0") == "1"   # 1: the predictor in its own process, fed in real time (predict/worker.py); scored as delivered


def load_run(take, played):
    d = json.loads((played / "balltrack.json").read_text())
    z = np.load(played / "balltrack_cams.npz")
    lenses = {f"cam{c}": (take.lens(c).K, take.lens(c).dist) for c in (0, 1)}
    cams = MovingCameras(lenses, {"cam0": z["rvec0"], "cam1": z["rvec1"]},
                         {"cam0": z["tvec0"], "cam1": z["tvec1"]}, tuple(take.lens(0).size))
    stereo = {k: v for k, v in d["stereo"].items() if v}
    ks = [int(k) for k in stereo]
    tracked = {"k0": min(ks), "k1": max(ks) + 1, "stereo": stereo}
    times = {"cam0": z["t0"], "cam1": z["t1"], "mid": z["tmid"]}
    return tracked, times, cams


def params_file(path, g):
    """Saved parameters (a physics_params.json written from params_from), with this run's g."""
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    p.update(json.loads(Path(path).read_text()))
    p["g"] = g
    return p


def params_from(fitted_paths, g):
    """Bounce values pooled over other runs' fitted impacts; g from the run's own fit (it is
    fitted over every flight, not over the predictions being scored)."""
    impacts = [i for p in fitted_paths for i in json.loads(Path(p).read_text())["impacts"]]
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    p.update(bounce_params(impacts))
    p["g"], p["n_impacts"] = g, len(impacts)
    return p


def _truth_at(fitted, times, t, flights):
    """The fitted position at time t, if the ball is then on one of `flights` (the shot's)."""
    k = int(np.searchsorted(times["mid"], t))
    for kk in (k - 1, k):
        if 0 <= kk < len(times["mid"]) and abs(times["mid"][kk] - t) < MAX_DT and str(kk) in fitted["frames"]:
            fr = fitted["frames"][str(kk)]
            return np.array(fr["X"]) if fr["flight"] in flights else None
    return None


def _shot(fitted, wall_t):
    """The flights of the fitted shot off a front-wall hit near wall_t: from the hit, linked
    impact to impact, up to a racket hit or the end of the fitted chain (where the fit lost the
    ball, or a hit it didn't label: the shot predicted is over either way). None: no such hit."""
    fronts = [i for i in fitted["impacts"] if i["surface"] == "front" and abs(i["t"] - wall_t) < 0.03]
    if not fronts:
        return None
    by_before = {i["flight_before"]: i for i in fitted["impacts"]}
    fl, cur = {fronts[0]["flight_after"]}, by_before.get(fronts[0]["flight_after"])
    while cur is not None and cur["surface"] not in ("racket", "front"):
        fl.add(cur["flight_after"])
        cur = by_before.get(cur["flight_after"])
    return fl


def horizon_table(preds, fitted, times):
    """For each SINCE_WALL: the last prediction made by then on each shot; its position error
    HORIZONS ahead (median and 90th percentile, cm) and how many shots had a truth there."""
    shots = {}
    for p in sorted(preds.values(), key=lambda p: p.k):
        shots.setdefault(round(p.wall["t"], 2), []).append(p)
    rows = []
    for s in SINCE_WALL:
        errs = {h: [] for h in HORIZONS}
        n = 0
        for ps in shots.values():
            shot = _shot(fitted, ps[0].wall["t"])
            if shot is None:
                continue                                  # no fitted wall hit there: not a real shot
            made = [p for p in ps if p.t_made - p.wall["t"] <= s]
            if not made:
                continue
            p, n = made[-1], n + 1
            for h in HORIZONS:
                X = _truth_at(fitted, times, p.t_made + h, shot)
                Y = p.at(p.t_made + h)
                if X is not None and np.isfinite(Y).all():
                    errs[h].append(100 * float(np.linalg.norm(Y - X)))
        rows.append({"since_wall_ms": round(1000 * s), "shots": n,
                     **{f"{int(1000 * h)}ms": ({"median_cm": round(float(np.median(e)), 1),
                                                "p90_cm": round(float(np.percentile(e, 90)), 1), "n": len(e)}
                                               if e else None) for h, e in errs.items()}})
    return rows


def contact_table(preds, fitted, cams):
    """The player's racket contact is a real interception, at a known time and place: for each
    shot (a front-wall hit followed in the fitted rally by a racket hit), the last prediction made
    at least L s before the contact, its error there (cm; and of height alone), and where a
    robot standing where ours was then would be sent (intercept.plan; its slack, s to spare)."""
    from balltrack.predict.intercept import Robot, plan
    by_before = {i["flight_before"]: i for i in fitted["impacts"]}
    contacts = {}
    for f in (i for i in fitted["impacts"] if i["surface"] == "front"):
        cur = by_before.get(f["flight_after"])
        while cur is not None and cur["surface"] != "racket":
            cur = by_before.get(cur["flight_after"])
        if cur is not None:
            contacts[round(f["t"], 2)] = cur
    shots = {}
    for p in sorted(preds.values(), key=lambda p: p.k):
        key = next((w for w in contacts if abs(w - p.wall["t"]) < 0.03), None)
        if key is not None:
            shots.setdefault(key, []).append(p)
    rows, robot = [], Robot()
    for L in BEFORE_CONTACT:
        err, dz, slack, n = [], [], [], 0
        for key, ps in shots.items():
            c = contacts[key]
            made = [p for p in ps if p.t_made <= c["t"] - L]
            if not made:
                continue
            p, n = made[-1], n + 1
            Y = p.at(c["t"])
            if not np.isfinite(Y).all():
                continue
            err.append(100 * float(np.linalg.norm(Y - np.array(c["X"]))))
            dz.append(100 * abs(float(Y[2] - c["X"][2])))
            at = cams.at(p.k)["cam0"]
            if np.isfinite(at.tvec).all():
                pl = plan(p, p.t_made, at.center()[:2], robot)
                if pl is not None:
                    slack.append(pl["slack"])
        q = lambda v, f: round(float(f(v)), 1) if v else None
        rows.append({"before_ms": round(1000 * L), "shots": n, "with_path": len(err),
                     "median_cm": q(err, np.median), "p90_cm": q(err, lambda v: np.percentile(v, 90)),
                     "height_median_cm": q(dz, np.median),
                     "reachable_share": round(float(np.mean(np.array(slack) >= 0)), 2) if slack else None})
    return rows, len(contacts)


def contact_lines(rows, n_contacts):
    out = [f"position at the player's racket contact ({n_contacts} contacts after a front-wall hit)",
           "predicted before | shots | with a path then | error med / p90 | height err med | placeholder robot can reach"]
    for r in rows:
        f = lambda v, u: "-" if v is None else f"{v:.0f} {u}"
        reach = "-" if r["reachable_share"] is None else f"{100 * r['reachable_share']:.0f}%"
        out.append(f"{r['before_ms']:>13} ms | {r['shots']:>5} | {r['with_path']:>15} | "
                   f"{f(r['median_cm'], 'cm')} / {f(r['p90_cm'], 'cm')} | {f(r['height_median_cm'], 'cm'):>14} | {reach}")
    return "\n".join(out)


def horizon_lines(rows):
    head = "after wall | shots | " + " | ".join(f"{int(1000 * h)} ms ahead (med / p90, n)" for h in HORIZONS)
    out = [head]
    for r in rows:
        cells = []
        for h in HORIZONS:
            c = r[f"{int(1000 * h)}ms"]
            cells.append("-" if c is None else f"{c['median_cm']:.0f} / {c['p90_cm']:.0f} cm ({c['n']})")
        out.append(f"{r['since_wall_ms']:>7} ms | {r['shots']:>5} | " + " | ".join(cells))
    return "\n".join(out)


def predict_ball(take, played, params_from_paths, log=print, rescore=False, params_path=None):
    """Writes played/predictions.json and played/prediction_score.json; returns the score."""
    fitted = json.loads((played / "fitted.json").read_text())
    tracked, times, cams = load_run(take, played)
    params = (params_file(params_path, fitted["params"]["g"]) if params_path and not params_from_paths
              else params_from(params_from_paths, fitted["params"]["g"]))
    log(f"params: g {params['g']:.2f}, floor e {params['floor']['e']:.2f} grip {params['floor']['grip']:.2f}, "
        f"front e {params['front']['e']:.2f}, side e {params['side']['e']:.2f} "
        f"(from {params['n_impacts']} impacts in other runs)")
    pp = played / "predictions.json"
    if rescore and pp.is_file():
        preds = load_predictions(played)
    else:
        if REPLAY:
            preds = replay(tracked, times, cams, params, log=log)
        else:
            preds = run(tracked, times, cams, params, progress=log, local=LOCAL, every=EVERY, delay=DELAY)
        pp.write_text(json.dumps({str(k): p.to_json() for k, p in preds.items()}))
    n_early = sum(p.n_post == 0 for p in preds.values())
    preds = {k: p for k, p in preds.items() if p.n_post > 0}   # the scores are of predictions off the wall (n_post 0: the engine's early, incoming-shot paths, drawn only)
    log(f"{n_early} frames with an early (pre-wall) prediction")
    contact, n_contacts = contact_table(preds, fitted, cams)
    rows = horizon_table(preds, fitted, times)
    landing = score(preds, fitted, times)
    log(f"{len(preds)} frames with a prediction, {len({round(p.wall['t'], 2) for p in preds.values()})} shots")
    log(horizon_lines(rows))
    log(table(landing))
    log(contact_lines(contact, n_contacts))
    res = {"params": params, "horizons": rows, "landing": landing, "contact": contact}
    (played / "prediction_score.json").write_text(json.dumps(res, indent=1))
    return res


def replay(tracked, times, cams, params, log=print):
    """Feed the run's frames to the predictor process at the cameras' own pace (pair times) and
    keep what it publishes as it arrives: {k: Prediction (k, t_made: the frame it arrived at)}."""
    import time as _time
    from balltrack.predict.worker import PredictorProcess
    pp = PredictorProcess(cams.lenses, cams.size, params, local=LOCAL)
    out, k0 = {}, tracked["k0"]
    w0 = _time.perf_counter()
    for k in range(k0, tracked["k1"]):
        wait = w0 + (times["mid"][k] - times["mid"][k0]) - _time.perf_counter()
        if wait > 0:
            _time.sleep(wait)
        s = tracked["stereo"].get(str(k))
        ball = {"cam0": s["cam0"], "cam1": s["cam1"], "X": s["X"], "value": s.get("value", 1.0)} if s else None
        pp.send(k, ball, {c: (cams.rvecs[c][k], cams.tvecs[c][k]) for c in ("cam0", "cam1")},
                float(times["mid"][k]), {c: float(times[c][k]) for c in ("cam0", "cam1")})
        for _, d in pp.poll():
            out[k] = Prediction.from_json({**d, "k": k, "t_made": float(times["mid"][k])})
        if (k - k0) % 2000 == 0:
            log(f"{k - k0}/{tracked['k1'] - k0} frames, {len(out)} predictions, "
                f"{_time.perf_counter() - w0 - (times['mid'][k] - times['mid'][k0]):+.2f} s behind real time")
    pp.close()
    log(f"predictor process: {pp.report()}")
    return out


def load_predictions(played):
    d = json.loads((played / "predictions.json").read_text())
    return {int(k): Prediction.from_json(v) for k, v in d.items()}

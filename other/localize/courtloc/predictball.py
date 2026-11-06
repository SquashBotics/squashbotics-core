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


LOCAL_S = 0.15        # s of the newest tracked points for the local refit
LOCAL_MIN = 8         # ...at least this many, all after the last impact


def refresh(preds, tracked, times, cams, params):
    """{k: Prediction}: each prediction restarted, where the flight since its last impact has
    LOCAL_MIN points in the last LOCAL_S, from a gravity arc fitted to just those points (the
    engine's fit reaches back to the wall hit; mid-flight a fresh local state predicts better),
    then propagated with the same bounce physics."""
    from balltrack.physics.fit import _cams_at
    from balltrack.predict.engine import Prediction, robust_arc
    from balltrack.predict.propagate import propagate
    st = tracked["stereo"]
    out = {}
    for k, p in preds.items():
        last = max([p.wall["t"]] + [e["t"] for e in p.events if e.get("seen") or e["t"] <= p.t_made])
        ks = [q for q in range(k - 60, k + 1) if st.get(str(q)) and
              times["mid"][q] > last + 0.01 and times["mid"][q] >= p.t_made - LOCAL_S]
        if len(ks) < LOCAL_MIN:
            out[k] = p
            continue
        t = times["mid"][ks]
        X = np.array([st[str(q)]["X"] for q in ks], float)
        p0, v0, keep = robust_arc(t, X, _cams_at(cams, k), params["g"])
        tau = p.t_made - t[0]
        a = np.array([0.0, 0.0, -params["g"]])
        pn, vn = p0 + v0 * tau + 0.5 * a * tau ** 2, v0 + a * tau
        end = p.path["t"][np.isfinite(p.path["X"][:, 0])][-1]
        pr = propagate(pn[None], vn[None], p.t_made, params, horizon=max(end - p.t_made, 0.05))
        before = p.path["t"] < p.t_made
        path = {"t": np.concatenate([p.path["t"][before], pr["t"]]),
                "X": np.concatenate([p.path["X"][before], pr["X"][0]])}
        events = [e for e in p.events if e["t"] < p.t_made] + pr["events"][0]
        floor = next((e for e in events if e["surface"] == "floor"), None)
        landing = None if floor is None else {**(p.landing or {}), "X": floor["X"], "t": floor["t"]}
        out[k] = Prediction(p.k, p.t_made, p.n_post, p.wall, path, events, landing, p.held, {"local": True})
    return out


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


def predict_ball(take, played, params_from_paths, log=print, rescore=False, local=False):
    """Writes played/predictions.json and played/prediction_score.json; returns the score."""
    fitted = json.loads((played / "fitted.json").read_text())
    tracked, times, cams = load_run(take, played)
    params = params_from(params_from_paths, fitted["params"]["g"])
    log(f"params: g {params['g']:.2f}, floor e {params['floor']['e']:.2f} grip {params['floor']['grip']:.2f}, "
        f"front e {params['front']['e']:.2f}, side e {params['side']['e']:.2f} "
        f"(from {params['n_impacts']} impacts in other runs)")
    pp = played / "predictions.json"
    if rescore and pp.is_file():
        preds = load_predictions(played)
    else:
        preds = run(tracked, times, cams, params, progress=log)
        pp.write_text(json.dumps({str(k): p.to_json() for k, p in preds.items()}))
    if local:
        preds = refresh(preds, tracked, times, cams, params)
        log(f"local refit: {sum(p.extra.get('local', False) for p in preds.values())}/{len(preds)} predictions restarted")
    contact, n_contacts = contact_table(preds, fitted, cams)
    rows = horizon_table(preds, fitted, times)
    landing = score(preds, fitted, times)
    log(f"{len(preds)} frames with a prediction, {len({round(p.wall['t'], 2) for p in preds.values()})} shots")
    log(horizon_lines(rows))
    log(table(landing))
    log(contact_lines(contact, n_contacts))
    res = {"params": params, "horizons": rows, "landing": landing, "contact": contact}
    (played / ("prediction_score_local.json" if local else "prediction_score.json")).write_text(json.dumps(res, indent=1))
    return res


def load_predictions(played):
    d = json.loads((played / "predictions.json").read_text())
    return {int(k): Prediction.from_json(v) for k, v in d.items()}

"""Run the prediction engine over a recording, causally, and score it against the offline fit.

The offline physics fit (fitted_*.json) saw every frame, so it is the reference: the true wall
hit, the true first floor bounce after it, and the ball's position 200 ms after each prediction.
It is a model-based reference, not independent ground truth, but it is far better constrained
than any live prediction.
"""
from dataclasses import replace

import numpy as np

from .engine import Frame, Predictor

CAMS = ("cam0", "cam1")
N_POST = (2, 3, 5, 8, 12, 20, 30)   # frames after the wall at which the table reports
MATCH_S = 0.03                      # a prediction's wall hit vs the fit's
AHEAD_S = 0.2


def frames(tracked, times):
    for k in range(tracked["k0"], tracked["k1"]):
        s = tracked["stereo"].get(str(k))
        yield k, (Frame(k, float(times["mid"][k]), {c: float(times[c][k]) for c in CAMS},
                        {c: s[c] for c in CAMS}, np.asarray(s["X"], float)) if s else None)


def run(tracked, times, cams, params, progress=None, local=False, every=1, delay=None):
    """{k: Prediction made at frame k}, feeding the tracker's frames one at a time. every=N:
    emulate a fit that takes N frames of compute (run beside the tracker): refit every N
    frames, each fit delivered N frames after its last frame (k, t_made: when delivered),
    unless the prediction ended in between. delay: frames late instead of N (e.g. several fits
    side by side: every=1, delay=2)."""
    delay = (every if every > 1 else 0) if delay is None else delay
    pr, out, pending = Predictor(cams, params, local=local), {}, []
    for i, (k, f) in enumerate(frames(tracked, times)):
        while pending and k >= pending[0][0]:
            due, q = pending.pop(0)
            if pr.active and pr.pred is not None and abs(pr.pred.wall["t"] - q.wall["t"]) < 0.05:   # same shot
                out[k] = replace(q, k=k, t_made=float(times["mid"][k]))
        p = pr.update(k, f, fit=every == 1 or k % every == 0)
        if p is not None and p.k == k:
            if delay == 0:
                out[k] = p
            else:
                pending.append((k + delay, p))
        if progress and i % 1000 == 0:
            progress(f"{i}/{tracked['k1'] - tracked['k0']} frames, {len(out)} predictions")
    return out


def _truth(fitted, times, p):
    """(first floor bounce after the matched wall hit, in the same fitted rally, or None; truth
    position 200 ms ahead or None; whether the wall hit matched)."""
    fronts = [i for i in fitted["impacts"] if i["surface"] == "front" and abs(i["t"] - p.wall["t"]) < MATCH_S]
    if not fronts:
        return None, None, False
    front = fronts[0]
    # follow the same fitted rally: impacts linked flight to flight, up to a racket hit
    by_before = {i["flight_before"]: i for i in fitted["impacts"]}
    floor, racket, cur = None, np.inf, by_before.get(front["flight_after"])
    while cur is not None:
        if cur["surface"] == "racket":
            racket = cur["t"]
            break
        if cur["surface"] == "floor":
            floor = cur
            break
        cur = by_before.get(cur["flight_after"])
    t = p.t_made + AHEAD_S
    ahead = None
    if t < racket:
        k = int(np.searchsorted(times["mid"], t))
        for kk in (k - 1, k):
            if 0 <= kk < len(times["mid"]) and abs(times["mid"][kk] - t) < 0.006 and str(kk) in fitted["frames"]:
                ahead = (float(times["mid"][kk]), np.array(fitted["frames"][str(kk)]["X"]))
    return floor, ahead, True


def score(preds, fitted, times):
    """Rows per N_POST: medians of landing error (cm, ms), error 200 ms ahead (cm), stated 1σ."""
    acc = {n: {"landing_cm": [], "landing_ms": [], "ahead200_cm": [], "sd_cm": [], "count": 0} for n in N_POST}
    for p in preds.values():
        if p.n_post not in acc:
            continue
        floor, ahead, matched = _truth(fitted, times, p)
        if not matched:
            continue
        a = acc[p.n_post]
        a["count"] += 1
        if floor is not None and p.landing is not None:
            a["landing_cm"].append(100 * np.linalg.norm(np.array(p.landing["X"][:2]) - np.array(floor["X"][:2])))
            a["landing_ms"].append(1000 * abs(p.landing["t"] - floor["t"]))
            if p.landing["sd_m"] is not None:
                a["sd_cm"].append(100 * p.landing["sd_m"])
        if ahead is not None and np.isfinite(p.at(ahead[0])).all():
            a["ahead200_cm"].append(100 * np.linalg.norm(p.at(ahead[0]) - ahead[1]))
    med = lambda v: float(np.median(v)) if v else None
    return [{"n_post": n, "count": a["count"], **{m: med(a[m]) for m in ("landing_cm", "landing_ms", "ahead200_cm", "sd_cm")}}
            for n, a in acc.items() if a["count"]]


def table(rows):
    fmt = lambda v, u: "-" if v is None else f"{v:.0f} {u}"
    lines = ["frames after wall | shots | landing point | landing time | 200 ms ahead | stated 1σ"]
    for r in rows:
        lines.append(f"{r['n_post']:>17} | {r['count']:>5} | {fmt(r['landing_cm'], 'cm'):>13} | "
                     f"{fmt(r['landing_ms'], 'ms'):>12} | {fmt(r['ahead200_cm'], 'cm'):>12} | {fmt(r['sd_cm'], 'cm'):>9}")
    return "\n".join(lines)

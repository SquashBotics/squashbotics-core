"""The `fit` stage: tracker output -> flights, impacts and per-frame fitted ball (fitted_*.json).

Runs of tracked pairs go through pass 1 (3D arcs, impacts), then pass 2 refines each chain of
flights against the pixels. Pass 2 also uses single-camera sightings: in pairs the tracker didn't
keep, a camera's peak within MONO_PX of where the pass-1 arc projects.

The cameras are fixed ({cam: Camera}) or move (camera.MovingCameras, a pose per pair: a robot's
cameras); then every observation is projected with the cameras of its own pair.
"""
import json
from collections import Counter

import numpy as np

from .flight import simulate
from .refine import SLACK, Obs, chains, refine
from .segment import pass1, runs

CAMS = ("cam0", "cam1")
MONO_PX = 10.0


def _load(path):
    return json.loads(path.read_text()) if path is not None and path.is_file() else {}


def _arc_at(flights, t):
    """(position, velocity, flight index) of the chain's arc at time t, or None."""
    for i, f in enumerate(flights):
        last = i == len(flights) - 1
        if f["t0"] - (SLACK if i == 0 else 0) <= t < (f["t1"] + SLACK if last else flights[i + 1]["t0"]):
            p, v = simulate(np.array(f["p0"]), np.array(f["v0"]), [t - f["t0"]], *_gk(f))
            return p[0], v[0], i
    return None


def _gk(f):
    return f.get("_g", 9.81), f.get("_k", 0.016)


def _cams_at(cams, k):
    return cams.at(k) if hasattr(cams, "at") else cams


def _observations(tracked, used, times, peaks, p1_chains, cams):
    """Both cameras for the pairs pass 1 kept, plus single-camera peaks near the pass-1 arcs."""
    rows = []
    for k in sorted(used):
        s = tracked[k]
        for ci, c in enumerate(CAMS):
            rows.append((ci, times[c][k], *s[c], k))
    for ch in p1_chains:
        fl = ch["flights"]
        k_lo = int(np.searchsorted(times["mid"], fl[0]["t0"] - SLACK))
        k_hi = int(np.searchsorted(times["mid"], fl[-1]["t1"] + SLACK))
        for k in range(k_lo, k_hi):
            if k in used or str(k) not in peaks:
                continue
            for ci, c in enumerate(CAMS):
                at = _arc_at(fl, times[c][k])
                if at is None or not peaks[str(k)].get(c):
                    continue
                uv = _cams_at(cams, k)[c].project(at[0][None])[0]
                best = min(peaks[str(k)][c], key=lambda p: np.hypot(p[0] - uv[0], p[1] - uv[1]))
                if np.hypot(best[0] - uv[0], best[1] - uv[1]) <= MONO_PX:
                    rows.append((ci, times[c][k], best[0], best[1], k))
    if not rows:
        return Obs(np.zeros(0, int), np.zeros(0), np.zeros((0, 2)), np.zeros(0, int))
    a = np.array(rows, float)
    return Obs(a[:, 0].astype(int), a[:, 1], a[:, 2:4], a[:, 4].astype(int))


def fit_take(take, tracked_path, detections_path=None, progress=print):
    d = json.loads(tracked_path.read_text())
    tracked = {int(k): v for k, v in d["stereo"].items() if v}
    peaks = _load(detections_path).get("cams", {})
    times = take.pair_times() if tracked else None      # nothing tracked: don't touch the videos
    return fit_tracked(tracked, peaks, times, take.cameras(), progress)


def fit_tracked(tracked, peaks, times, cams, progress=print):
    """tracked: {pair: tracker output}; peaks: {str(pair): {cam: [[u, v, score], ...]}};
    times: {cam0, cam1, mid: arrays of s by pair}; cams: {cam: Camera} or MovingCameras."""
    p1_chains = []
    for run in runs(tracked):
        run = np.array(run)
        p1 = pass1(run, times["mid"][run], np.array([tracked[k]["X"] for k in run]),
                   _cams_at(cams, int(run[len(run) // 2])))        # (pass 1 only weighs by them)
        p1_chains += chains(p1)
    used = {k for ch in p1_chains for f in ch["flights"] for k in f["pairs"]}
    obs = _observations(tracked, used, times, peaks, p1_chains, cams)
    refined, g, kd, fallbacks = refine(p1_chains, obs, cams) if p1_chains else ([], 9.81, 0.016, 0)
    mono = {int(k) for k, c in zip(obs.k, obs.cam)} - used

    flights, impacts, frames = [], [], {}
    for ch in refined:                               # (empty when nothing was tracked)
        base = len(flights)
        cg, ck = ch["g"], ch["k"]
        for i, f in enumerate(ch["flights"]):
            flights.append({"id": base + i, "t0": f["t0"], "t1": f["t1"], "p0": f["p0"], "v0": f["v0"],
                            "pairs": f["pairs"], "outliers": f["outliers"], "chain_ok": ch["ok"],
                            **({"chain_why": ch["why"]} if "why" in ch else {})})
        for imp in ch["impacts"]:
            impacts.append({k: imp[k] for k in ("t", "X", "surface", "speed_in", "speed_out",
                                                 "restitution", "grip")}
                           | {"flight_before": base + imp["flight_before"] - ch["impacts"][0]["flight_before"],
                              "flight_after": base + imp["flight_after"] - ch["impacts"][0]["flight_before"]})
        fl = [dict(f, _g=cg, _k=ck) for f in ch["flights"]]
        k_lo = int(np.searchsorted(times["mid"], fl[0]["t0"]))
        k_hi = int(np.searchsorted(times["mid"], fl[-1]["t1"], side="right"))
        stereo = {k for f in fl for k in f["pairs"]}
        for k in range(k_lo, k_hi):
            at = _arc_at(fl, times["mid"][k])
            if at is None:
                continue
            X, v, i = at
            frames[str(k)] = {"X": X.tolist(), "v": v.tolist(), "speed_kmh": float(np.linalg.norm(v) * 3.6),
                              "source": "stereo" if k in stereo else "mono" if k in mono else "arc",
                              "flight": base + i}
    ok = [c for c in refined if c["ok"]]
    px = float(np.median([c["px_median"] for c in ok])) if ok else None
    coverage = len({int(k) for k in frames} & set(tracked)) / max(len(tracked), 1)
    report = {"flights": len(flights), "impacts": dict(Counter(i["surface"] for i in impacts)),
              "px_median": px, "coverage": coverage, "chains": len(refined), "fallbacks": fallbacks}
    progress(f"g = {g:.2f} m/s^2 (drag k = {kd:.4f}/m), {len(flights)} flights, impacts "
             f"{report['impacts'] or 'none'}, median pixel error {px if px is None else round(px, 2)}, "
             f"{coverage:.0%} of tracked frames in a flight, {fallbacks}/{len(refined)} rallies kept pass 1")
    return {"flights": flights, "impacts": impacts, "frames": frames,
            "params": {"g": g, "k": kd, "pass": 2 if ok else 1}, "report": report}

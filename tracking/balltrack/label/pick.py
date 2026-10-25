"""Frames worth labelling: where the current detector goes wrong (`python -m balltrack pick-frames`).

Random frames are mostly ones the detector already gets right. After detect, track and fit, a take
says where it goes wrong:

* missed: inside a fitted flight (the ball is there) but nothing tracked, or one camera has no peak
  near where the flight projects (racket contact, blur, one camera's view);
* look-alike: a strong peak away from the ball (shoes, heads, rackets, marks);
* unsure: no ball tracked, outside any flight, but something ball-like in view (a ball held or
  bounced before a serve, or junk);
* random: a few anyway, so the labels still describe the take as a whole.

Each pick becomes a short clip of consecutive pairs (the labelling tool works clip by clip and
interpolates between clicks); about VAL_FRAC of the clips are held out ("val") as the test set.
Writes labels/frames.json and labels/suggestions.json, as bootstrap does.
"""
import json

import numpy as np

from ..take import CAMS

QUOTA = {"missed": 0.4, "look-alike": 0.3, "unsure": 0.15, "random": 0.15}
CLIP_LEN = 6
VAL_FRAC = 0.15
NEAR_PX = 8.0           # a peak this close to where the fitted flight projects is the ball
STRONG = 0.3            # a peak this strong away from the ball is a look-alike
UNSURE = 0.15           # ...and this strong with no ball anywhere is worth a look


def _load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def events(take):
    """{kind: [pair, ...]} from the take's detections_net, tracked_net and fitted_net."""
    out = take.out_dir
    det = _load(out / "detections_net.json")
    if not det:
        raise FileNotFoundError(f"missing {out / 'detections_net.json'}: run detect first")
    peaks = det.get("cams", {})
    tracked = {int(k): v for k, v in _load(out / "tracked_net.json").get("stereo", {}).items()}
    fitted = _load(out / "fitted_net.json").get("frames", {})
    moving = out / "cams_per_pair.npz"          # a robot's take (courtloc label-take): cameras per pair
    if moving.is_file():
        from ..camera import MovingCameras
        z, fixed = np.load(moving), take.cameras()
        mc = MovingCameras({c: (fixed[c].K, fixed[c].dist) for c in CAMS},
                           {c: z[f"rvec{i}"] for i, c in enumerate(CAMS)}, {c: z[f"tvec{i}"] for i, c in enumerate(CAMS)})
        cams_at = mc.at
    else:
        fixed = take.cameras()
        cams_at = lambda k: fixed
    ev = {k: [] for k in QUOTA}
    for key, p in peaks.items():
        k = int(key)
        f, t = fitted.get(key), tracked.get(k)
        if f is not None:
            X = np.asarray(f["X"], float)[None]
            cams = cams_at(k)
            near = {c: any(np.hypot(q[0] - u, q[1] - v) <= NEAR_PX for q in p.get(c, []))
                    for c in CAMS for u, v in [cams[c].project(X)[0]]}
            if t is None or not all(near.values()):
                ev["missed"].append(k)
                continue
        ball = None if t is None else t
        far = [q for c in CAMS for q in p.get(c, []) if q[2] >= STRONG and
               (ball is None or np.hypot(q[0] - ball[c][0], q[1] - ball[c][1]) > 3 * NEAR_PX)]
        if far and (f is not None or ball is not None):
            ev["look-alike"].append(k)
        elif f is None and ball is None and any(q[2] >= UNSURE for c in CAMS for q in p.get(c, [])):
            ev["unsure"].append(k)
    ev["random"] = sorted(int(k) for k in peaks)
    return ev


def pick(take, n=400, clip_len=CLIP_LEN, seed=0):
    """Clips (frames.json format) covering about n pairs, by QUOTA of each kind of event."""
    rng = np.random.default_rng(seed)
    k0, k1 = take.pair_range()
    ev = events(take)
    taken, clips = set(), []
    for kind, share in QUOTA.items():
        pool = list(ev[kind])
        rng.shuffle(pool)
        want = int(round(n * share / clip_len))
        for k in pool:
            if sum(c["kind"] == kind for c in clips) >= want:
                break
            s = int(np.clip(k - clip_len // 2, k0, k1 - clip_len))
            pairs = list(range(s, s + clip_len))
            if taken & set(pairs):
                continue
            taken |= set(pairs)
            clips.append({"start": s, "pairs": pairs, "kind": kind})
    rng.shuffle(clips)
    n_val = max(1, int(round(VAL_FRAC * len(clips))))
    for i, c in enumerate(sorted(clips, key=lambda c: c["start"])):
        c["clip"] = i
    for i, c in enumerate(clips):
        c["split"] = "val" if i < n_val else "train"
    return sorted(clips, key=lambda c: c["clip"]), {k: len(v) for k, v in ev.items()}


def write(take, clips):
    """labels/frames.json and labels/suggestions.json (the detector's guesses, for the tool)."""
    d = take.labels_dir
    fp = d / "frames.json"
    if fp.is_file() and any(take.labels_dir.glob("cam*.csv")):
        raise FileExistsError(f"{fp} already has labels against it: move labels/ aside first")
    det = _load(take.out_dir / "detections_net.json")
    want = {k for c in clips for k in c["pairs"]}
    sugg = {}
    for k in want:
        key = str(k)
        if key in det.get("cams", {}):
            sugg[key] = {**{c: det["cams"][key].get(c, []) for c in CAMS},
                         "stereo": det.get("stereo", {}).get(key), "pairs": det.get("pairs", {}).get(key, [])}
    fp.write_text(json.dumps({"clips": clips}))
    (d / "suggestions.json").write_text(json.dumps(sugg))
    return fp

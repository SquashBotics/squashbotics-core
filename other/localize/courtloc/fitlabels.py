"""Labels from the physics fit, for training on footage nobody labelled (`python -m courtloc
fit-labels`).

Where the ball tracker's fit has a ball flight, it says where the ball is in every frame of it,
to a fraction of a pixel, from gravity, drag and the frames around: also in frames the detector
missed (blur, the racket). Those positions are labels, kept only where they're trustworthy:

* the flight is in a chain the fit accepted (chain_ok), and the frame is more than IMPACT_S from
  any impact (bounce and hit times are where the fit is least sure);
* the ball was really there to see: the tracker had it within SUPPORT_PX of the arc in this
  frame, or the frame is in a gap of at most MAX_GAP frames between such frames (a short miss:
  blur, contact; a longer one may be the ball behind a player);
* it projects inside the image and its valid area, in each camera (each with its own pair's
  cameras: the robot moves).

Supported frames are thinned to every STRIDE-th (neighbours look alike); gap frames are all kept:
they are the ones the detector gets wrong.

The fit also says where the ball is NOT: in a fitted frame, a strong peak far from it is a
look-alike (a shoe, a line, a racket) where the tracker saw the ball on the fit there too
(unsupported fitted frames, around hits, can be wrong: the real ball then looks like a look-alike); up to NEG_PER_POS of them per label, strongest first, are
written to labels/negatives.json for build-training (a no-ball region around each, the ball
outside it). Writes the label take's labels/cam{0,1}.csv (source
"fit") and labels/frames.json (clips of consecutive pairs, all `split`), for build-training.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .calib import masks_for
from .labelling import CAMS, SEGMENT, _pair_map

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.camera import MovingCameras   # noqa: E402

IMPACT_S = 0.025
SUPPORT_PX = 4.0
MAX_GAP = 3
STRIDE = 2
EDGE_PX = 12
CLIP = 6
LOOKALIKE = 0.15        # a peak this strong, LOOKALIKE_PX from where the ball is, is a false alarm
LOOKALIKE_PX = 40.0
NEG_PER_POS = 0.5       # look-alikes kept per ball label (strongest first)


def fit_labels(take, label_dir, split="train", log=print):
    label_dir = Path(label_dir)
    live = label_dir / "track" / SEGMENT / "live"
    fit = json.loads((live / "fitted.json").read_text())
    tracked = {int(k): v for k, v in json.loads((live / "balltrack.json").read_text())["stereo"].items() if v}
    z = np.load(live / "balltrack_cams.npz")
    cams = MovingCameras({f"cam{c}": (take.lens(c).K, take.lens(c).dist) for c in (0, 1)},
                         {f"cam{c}": z[f"rvec{c}"] for c in (0, 1)}, {f"cam{c}": z[f"tvec{c}"] for c in (0, 1)},
                         tuple(take.lens(0).size))
    masks = [m > 0 for m in masks_for(take)]
    W, H = take.lens(0).size
    ok_flight = {f["id"] for f in fit["flights"] if f.get("chain_ok", True)}
    impacts = np.array([i["t"] for i in fit["impacts"]]) if fit["impacts"] else np.zeros(0)
    to_sub = _pair_map(take, label_dir)

    def project(p, X):
        cs = cams.at(p)
        out = {}
        for c in CAMS:
            if not np.isfinite(cs[c].tvec).all():
                return None
            u, v = cs[c].project(np.asarray(X, float)[None])[0]
            ci = int(c[-1])
            if not (EDGE_PX <= u < W - EDGE_PX and EDGE_PX <= v < H - EDGE_PX) or not masks[ci][int(v), int(u)]:
                return None
            out[c] = (float(u), float(v))
        return out

    cand = {}
    for key, f in fit["frames"].items():
        p = int(key)
        if f["flight"] not in ok_flight or p not in to_sub:
            continue
        if len(impacts) and np.min(np.abs(impacts - take.pair_time(p))) <= IMPACT_S:
            continue
        uv = project(p, f["X"])
        if uv is None:
            continue
        t = tracked.get(p)
        support = t is not None and all(np.hypot(t[c][0] - uv[c][0], t[c][1] - uv[c][1]) <= SUPPORT_PX for c in CAMS)
        cand[p] = (uv, support, f["flight"])
    keep = {}
    ps = sorted(cand)
    sup = [p for p in ps if cand[p][1]]
    for i, p in enumerate(sup):
        if i % STRIDE == 0:
            keep[p] = cand[p][0]
    for a, b in zip(sup, sup[1:]):                    # short gaps between supported frames
        if 1 < b - a <= MAX_GAP + 1 and cand[a][2] == cand[b][2]:
            for p in range(a + 1, b):
                if p in cand:
                    keep[p] = cand[p][0]
    gaps = sum(1 for p in keep if not cand[p][1])
    peaks = json.loads((live / "balltrack.json").read_text()).get("cams", {})
    negs = []
    for p, (uv, supported, _) in cand.items():
        if not supported:        # (near a hit the fit can be off while the real ball is the "look-alike")
            continue
        for c in CAMS:
            for q in peaks.get(str(p), {}).get(c, []):
                if q[2] >= LOOKALIKE and np.hypot(q[0] - uv[c][0], q[1] - uv[c][1]) >= LOOKALIKE_PX:
                    negs.append({"pair": to_sub[p], "cam": c, "u": q[0], "v": q[1], "score": q[2],
                                 "ball_u": uv[c][0], "ball_v": uv[c][1]})
    negs.sort(key=lambda n: -n["score"])
    seen, kept_negs = set(), []
    for n in negs:                                   # (one per camera image)
        if (n["pair"], n["cam"]) not in seen and len(kept_negs) < NEG_PER_POS * 2 * len(keep):
            seen.add((n["pair"], n["cam"]))
            kept_negs.append(n)
    lab = label_dir / "track" / SEGMENT / "labels"
    lab.mkdir(parents=True, exist_ok=True)
    rows = sorted((to_sub[p], uv) for p, uv in keep.items())
    for c in CAMS:
        with open(lab / f"{c}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pair", "visible", "u", "v", "source"])
            for k, uv in rows:
                w.writerow([k, 1, f"{uv[c][0]:.3f}", f"{uv[c][1]:.3f}", "fit"])
    (lab / "negatives.json").write_text(json.dumps({"split": split, "negatives": kept_negs}))
    ks = [k for k, _ in rows]
    clips, cur = [], []
    for k in ks:
        if cur and (k - cur[-1] > 1 or len(cur) == CLIP):
            clips.append(cur)
            cur = []
        cur.append(k)
    if cur:
        clips.append(cur)
    (lab / "frames.json").write_text(json.dumps({"clips": [
        {"clip": i, "start": c[0], "pairs": c, "kind": "fit", "split": split} for i, c in enumerate(clips)]}))
    rep = {"labels": len(rows), "from_gaps": gaps, "supported_frames": len(sup), "negatives": len(kept_negs), "lookalikes": len(negs), "fitted_frames": len(fit["frames"]),
           "flights_ok": len(ok_flight), "flights": len(fit["flights"])}
    log(json.dumps(rep))
    return rep

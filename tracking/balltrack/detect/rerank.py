"""Learned re-ranking of motion candidates, trained on the user's labels.

Each candidate becomes a small patch with three channels: the current frame, its three-frame
motion, and its difference from the background median. A tiny CNN (rerank_model.py) scores
how ball-like each patch is. Suggestions then use the most ball-like stereo-consistent pair
instead of the geometrically tightest one, and are withheld when nothing looks like a ball.
"""
import cv2
import numpy as np

from ..stereo import match_candidates
from ..take import CAMS
from .motion import motion_candidates, neighbours, valid_mask

PATCH = 24
K_ALL = 150         # candidates considered per camera when a scorer is available (busy frames have 90-140)
# Candidate settings for the re-ranker path, shared by training and detection. Recall first:
# the re-ranker, player factor and tracker reject the extra junk these let through.
CAND_KW = dict(k=K_ALL, exclude_players=False, max_elongation=8.0, refine=False, split_big=True)
# refine=False: measured on 141 labelled frames, darkness re-centring moved candidates away from
# the ball more often (16%) than closer (10%).
SHORTLIST = 15      # most ball-like per camera that are tried as stereo pairs
MIN_PAIR = 0.25     # p0 * p1 below this -> no stereo suggestion
RADIUS = 3.0        # px: a candidate this close to a label is "the ball"
KEEP_PAIRS = 5      # stereo pairs kept per frame for the tracker
PAIR_MIN = 0.01     # ...if their value is at least this


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def patch_stack(prev, cur, nxt, background, points, size=PATCH):
    """(N, 3, size, size) float32 patches centred on each (u, v, ...) point."""
    gp, gc, gn, gb = _gray(prev), _gray(cur), _gray(nxt), _gray(background)
    chans = np.stack([gc, np.minimum(np.abs(gc - gp), np.abs(gc - gn)), gc - gb]) / 255.0
    h = size // 2
    padded = np.pad(chans, ((0, 0), (h, h), (h, h)), mode="edge")
    H, W = gc.shape
    out = np.empty((len(points), 3, size, size), np.float32)
    for i, pt in enumerate(points):
        x = int(np.clip(round(pt[0]), 0, W - 1))
        y = int(np.clip(round(pt[1]), 0, H - 1))
        out[i] = padded[:, y:y + size, x:x + size]
    return out


def pick_suggestion(cands, probs, cams, min_pair=MIN_PAIR, keep=3, shortlist=SHORTLIST, adjust=None, max_err=3.0):
    """Suggestion dict for one pair: per-camera candidates ranked by P(ball), plus the stereo
    pair with the highest P0*P1*adjust(X, uv) among consistent ones (None if below min_pair).
    `adjust` (e.g. bodies.ball_factor) down-weights pairs on players."""
    ranked = {c: sorted(zip(cands[c], probs[c]), key=lambda t: -t[1]) for c in CAMS}
    short = {c: ranked[c][:shortlist] for c in CAMS}
    m = match_candidates([t[0] for t in short["cam0"]], [t[0] for t in short["cam1"]],
                         cams["cam0"], cams["cam1"], max_err=max_err)
    best, out_pairs = None, []
    if m:
        def factor(x):
            if adjust is None:
                return 1.0
            uv = {"cam0": short["cam0"][x["i"]][0][:2], "cam1": short["cam1"][x["j"]][0][:2]}
            return float(adjust(np.asarray(x["X"]), uv))
        for x in m:
            x["factor"] = factor(x)
        pp = lambda x: float(short["cam0"][x["i"]][1] * short["cam1"][x["j"]][1]) * x["factor"]
        out_pairs = [{"cam0": [float(v) for v in short["cam0"][x["i"]][0][:2]],
                      "cam1": [float(v) for v in short["cam1"][x["j"]][0][:2]],
                      "X": x["X"], "value": pp(x), "factor": x["factor"]}
                     for x in sorted(m, key=pp, reverse=True) if pp(x) >= PAIR_MIN][:KEEP_PAIRS]
        b = max(m, key=pp)
        if pp(b) >= min_pair:
            best = {"cam0": [float(v) for v in short["cam0"][b["i"]][0][:2]],
                    "cam1": [float(v) for v in short["cam1"][b["j"]][0][:2]],
                    "X": b["X"], "err": b["err"], "p": pp(b), "factor": b["factor"]}
    out = {c: [[float(t[0][0]), float(t[0][1]), float(t[1])] for t in ranked[c][:keep]] for c in CAMS}
    out["stereo"] = best
    out["pairs"] = out_pairs
    return out


def training_set(take, store, clip_of, k=K_ALL, radius=RADIUS):
    """Patches for every motion candidate in human-labelled frames.

    y = 1 for the candidate at the label (the label itself if no candidate is that close);
    every other candidate, and all candidates in frames marked not visible, is y = 0.
    g = the clip id of each example, for splitting by clip. Interpolated labels are skipped.
    """
    X, y, g = [], [], []
    for c in CAMS:
        fs = take.frames(c)
        n = len(fs)
        bg = cv2.imread(str(take.median_path(c)))
        if bg is None:
            raise FileNotFoundError(f"missing {take.median_path(c)}: run calib-frames first")
        mask = valid_mask(bg)
        for p, lab in sorted(store.data[c].items()):
            if lab["source"] != "human" or p not in clip_of:
                continue
            a, b = neighbours(p, n)
            fr = (fs.frame(a), fs.frame(p), fs.frame(b))
            pts = [cand[:2] for cand in motion_candidates(*fr, bg, mask, **dict(CAND_KW, k=k))]
            ys = [bool(lab["visible"] and np.hypot(u - lab["u"], v - lab["v"]) <= radius)
                  for u, v in pts]
            if lab["visible"] and not any(ys):
                pts.append((lab["u"], lab["v"]))
                ys.append(True)
            if pts:
                X.append(patch_stack(*fr, bg, pts))
                y += ys
                g += [clip_of[p]] * len(pts)
    X = np.concatenate(X) if X else np.zeros((0, 3, PATCH, PATCH), np.float32)
    return X, np.array(y, np.float32), np.array(g, np.int64)


def suggestion_accuracy(sugg, store, pairs, radius=RADIUS):
    """How often the cyan guess is right, on frames human-labelled in both cameras."""
    out = {"visible": 0, "hit": 0, "invisible": 0, "quiet": 0}
    for p in pairs:
        l0, l1 = store.get("cam0", p), store.get("cam1", p)
        if not l0 or not l1 or l0["source"] != "human" or l1["source"] != "human":
            continue
        s = (sugg.get(str(p)) or sugg.get(p) or {}).get("stereo")
        if l0["visible"] and l1["visible"]:
            out["visible"] += 1
            if s and all(np.hypot(s[c][0] - L["u"], s[c][1] - L["v"]) <= radius
                         for c, L in (("cam0", l0), ("cam1", l1))):
                out["hit"] += 1
        elif not l0["visible"] and not l1["visible"]:
            out["invisible"] += 1
            out["quiet"] += s is None
    return out

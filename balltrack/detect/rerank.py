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
# Pinpointing: candidates can sit 3-8 px off the ball's centre, and at 9 m a few px is 1-2 m of
# depth. The re-ranker is trained on patches centred exactly on the ball (with 5 px-off
# patches as negatives), so searching around a candidate for its peak score finds the centre.
PIN_TOP = 15
COARSE = [(du, dv) for du in range(-4, 5, 2) for dv in range(-4, 5, 2)]
FINE = [(du, dv) for du in (-1, 0, 1) for dv in (-1, 0, 1)]
SHIFT_NEG = 5.0     # px: training patches this far off the ball count as "not ball"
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


def _parabola(a, b, c):
    """Sub-pixel offset of the peak of three samples at -1, 0, +1 (0 if not a peak)."""
    den = a - 2 * b + c
    return 0.0 if den >= -1e-9 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def pinpoint(fr, background, cands, probs, scorer, top=PIN_TOP):
    """Move each of the `top` most ball-like candidates to where the scorer peaks within ±5 px
    (coarse grid, then ±1 px, then a parabola for sub-pixel). Returns (cands, probs)."""
    cands, probs = [tuple(c) for c in cands], np.asarray(probs, float).copy()
    idx = [int(i) for i in np.argsort(-probs)[:top]]
    if not idx:
        return cands, probs
    base = [(round(cands[i][0]), round(cands[i][1])) for i in idx]
    pc = scorer(patch_stack(*fr, background, [(u + du, v + dv) for u, v in base for du, dv in COARSE]))
    pc = np.asarray(pc).reshape(len(idx), len(COARSE))
    mid = [(u + COARSE[int(np.argmax(pc[n]))][0], v + COARSE[int(np.argmax(pc[n]))][1]) for n, (u, v) in enumerate(base)]
    pf = scorer(patch_stack(*fr, background, [(u + du, v + dv) for u, v in mid for du, dv in FINE]))
    pf = np.asarray(pf).reshape(len(idx), len(FINE))
    for n, i in enumerate(idx):
        j = int(np.argmax(pf[n]))
        u, v = mid[n][0] + FINE[j][0], mid[n][1] + FINE[j][1]
        if j == 4:
            g = pf[n].reshape(3, 3)            # [du index, dv index]
            u, v = u + _parabola(g[0, 1], g[1, 1], g[2, 1]), v + _parabola(g[1, 0], g[1, 1], g[1, 2])
        if pf[n, j] >= probs[i]:
            cands[i] = (float(u), float(v)) + tuple(cands[i][2:])
            probs[i] = float(pf[n, j])
    return cands, probs


def pick_suggestion(cands, probs, cams, min_pair=MIN_PAIR, keep=3, shortlist=SHORTLIST, adjust=None):
    """Suggestion dict for one pair: per-camera candidates ranked by P(ball), plus the stereo
    pair with the highest P0*P1*adjust(X, uv) among consistent ones (None if below min_pair).
    `adjust` (e.g. bodies.ball_factor) down-weights pairs on players."""
    ranked = {c: sorted(zip(cands[c], probs[c]), key=lambda t: -t[1]) for c in CAMS}
    short = {c: ranked[c][:shortlist] for c in CAMS}
    m = match_candidates([t[0] for t in short["cam0"]], [t[0] for t in short["cam1"]],
                         cams["cam0"], cams["cam1"])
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

    y = 1 for a patch centred exactly on the label, plus four "not centred" negatives SHIFT_NEG
    px off it (so the model learns to peak on the ball's centre, which pinpoint relies on).
    Candidates within `radius` of the label are left out; every other candidate, and all
    candidates in frames marked not visible, is y = 0.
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
            if lab["visible"]:
                pts = [(u, v) for u, v in pts if np.hypot(u - lab["u"], v - lab["v"]) > radius]
            ys = [False] * len(pts)
            if lab["visible"]:
                lu, lv = lab["u"], lab["v"]
                pts += [(lu, lv)] + [(lu + du, lv + dv) for du, dv in
                                     ((SHIFT_NEG, 0), (-SHIFT_NEG, 0), (0, SHIFT_NEG), (0, -SHIFT_NEG))]
                ys += [True, False, False, False, False]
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

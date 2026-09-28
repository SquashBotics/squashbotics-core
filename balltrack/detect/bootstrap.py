"""Pick clips for labelling and pre-label them: motion candidates + stereo consistency."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..stereo import match_candidates
from ..take import CAMS
from .motion import motion_candidates, valid_mask

CLIP_LEN = 16
VAL_FRAC = 0.15


def sample_clips(k0, k1, n_frames, clip_len=CLIP_LEN, val_frac=VAL_FRAC, seed=0):
    """Evenly spread clips of consecutive pairs in [k0, k1); the last val_frac is held out."""
    if k1 - k0 < clip_len:
        raise ValueError(f"pair range {k0}..{k1} is shorter than one clip ({clip_len})")
    n_clips = max(1, n_frames // clip_len)
    val_start = k0 + int(round((k1 - k0) * (1 - val_frac)))
    rng = np.random.default_rng(seed)
    edges = np.linspace(k0, k1 - clip_len, n_clips + 1)
    clips = []
    for c in range(n_clips):
        lo = int(edges[c])
        hi = max(lo + 1, int(edges[c + 1]))
        s = int(rng.integers(lo, hi))
        if s < val_start < s + clip_len:           # don't straddle the held-out boundary
            s = val_start if val_start + clip_len <= k1 else val_start - clip_len
        clips.append({"clip": c, "start": s, "pairs": list(range(s, s + clip_len)),
                      "split": "val" if s >= val_start else "train"})
    return clips


def neighbours(k, n, step=2):
    """Frames to difference against: k±step, mirrored to one side at the ends of the video."""
    p, q = k - step, k + step
    if p < 0:
        p = min(k + 2 * step, n - 1)
    if q > n - 1:
        q = max(k - 2 * step, 0)
    return p, q


def bootstrap(take, n_frames=2000, seed=0, workers=8):
    cams = take.cameras()
    stores = {c: take.frames(c) for c in CAMS}
    n = len(stores["cam0"])
    if len(stores["cam1"]) != n:
        raise ValueError(f"frame counts differ: cam0 {n}, cam1 {len(stores['cam1'])}")
    backgrounds = {}
    for c in CAMS:
        bg = cv2.imread(str(take.median_path(c)))
        if bg is None:
            raise FileNotFoundError(f"missing {take.median_path(c)}: run calib-frames first")
        backgrounds[c] = (bg, valid_mask(bg))
    k0, k1 = take.pair_range()
    clips = sample_clips(k0, k1, n_frames, seed=seed)

    def one(k):
        p, q = neighbours(k, n)
        cands = {}
        for c in CAMS:
            fs = stores[c]
            bg, mask = backgrounds[c]
            cands[c] = motion_candidates(fs.frame(p), fs.frame(k), fs.frame(q), bg, mask)
        m = match_candidates(cands["cam0"], cands["cam1"], cams["cam0"], cams["cam1"])
        best = None
        if m:
            b = m[0]
            best = {"cam0": list(cands["cam0"][b["i"]][:2]), "cam1": list(cands["cam1"][b["j"]][:2]),
                    "X": b["X"], "err": b["err"]}
        return k, {"cam0": [list(x) for x in cands["cam0"]],
                   "cam1": [list(x) for x in cands["cam1"]], "stereo": best}

    pairs = [k for cl in clips for k in cl["pairs"]]
    with ThreadPoolExecutor(workers) as ex:
        sugg = dict(ex.map(one, pairs))
    d = take.labels_dir
    (d / "frames.json").write_text(json.dumps({"clips": clips}))
    (d / "suggestions.json").write_text(json.dumps({str(k): v for k, v in sugg.items()}))
    return {"clips": len(clips), "frames": len(pairs),
            "with_stereo": sum(v["stereo"] is not None for v in sugg.values()),
            "val_clips": sum(c["split"] == "val" for c in clips)}

"""Pick clips for labelling and pre-label them: motion candidates + stereo consistency."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..bodies import ball_factor, build_scene
from ..stereo import match_candidates
from ..take import CAMS
from .motion import motion_candidates, neighbours, valid_mask
from .rerank import CAND_KW, KEEP_PAIRS, patch_stack, pick_suggestion

CLIP_LEN = 16
# The heatmap network's scores are on their own scale: correct ball peaks median ~0.34, junk on
# no-ball images median 0.06 (90% <= 0.10). So its candidate pairs need P0*P1 >= ~0.02 (about
# 0.14 per camera), not the re-ranker's 0.25.
NET_MIN_PAIR = 0.02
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


def suggest(take, pairs, scorer=None, workers=8, players=None, net=None):
    """Candidates and a stereo guess for each pair. With a `scorer` (patches -> P(ball)),
    candidates are ranked by it and the guess is the most ball-like consistent pair; with
    `players` ({cam: {pair: FramePlayers}}) too, pairs on players are down-weighted. With `net` (the trained heatmap network,
    net/infer.NetDetector), its peaks and scores replace motion candidates and the scorer."""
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

    net_lock = threading.Lock()

    def one(k):
        p, q = neighbours(k, n)
        cands, probs = {}, {}
        for c in CAMS:
            fs = stores[c]
            bg, mask = backgrounds[c]
            fr = (fs.frame(p), fs.frame(k), fs.frame(q))
            if net is not None:
                with net_lock:                     # one GPU model: don't call it from threads at once
                    cands[c] = net.detect(*fr, bg, mask, k=KEEP_PAIRS)
                probs[c] = np.array([x[2] for x in cands[c]], np.float32)
            elif scorer is None:
                cands[c] = motion_candidates(*fr, bg, mask)
            else:
                cands[c] = motion_candidates(*fr, bg, mask, **CAND_KW)
                probs[c] = scorer(patch_stack(*fr, bg, cands[c]))
        if scorer is not None or net is not None:
            adjust = None
            if players is not None:
                scene = build_scene(players["cam0"][k], players["cam1"][k], cams["cam0"], cams["cam1"])
                adjust = lambda X, uv: ball_factor(scene, X, uv)
            return k, pick_suggestion(cands, probs, cams, adjust=adjust,
                                      **({"min_pair": NET_MIN_PAIR} if net is not None else {}))
        m = match_candidates(cands["cam0"], cands["cam1"], cams["cam0"], cams["cam1"])
        best = None
        if m:
            b = m[0]
            best = {"cam0": list(cands["cam0"][b["i"]][:2]), "cam1": list(cands["cam1"][b["j"]][:2]),
                    "X": b["X"], "err": b["err"]}
        return k, {"cam0": [list(x) for x in cands["cam0"]],
                   "cam1": [list(x) for x in cands["cam1"]], "stereo": best}

    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, pairs))


def bootstrap(take, n_frames=2000, seed=0, workers=8, scorer=None):
    """Write labels/frames.json (clips) and labels/suggestions.json.

    An existing frames.json is reused, never re-sampled: the user's labels refer to its clips.
    """
    d = take.labels_dir
    fp = d / "frames.json"
    if fp.is_file():
        clips = json.loads(fp.read_text())["clips"]
    else:
        k0, k1 = take.pair_range()
        clips = sample_clips(k0, k1, n_frames, seed=seed)
    pairs = [k for cl in clips for k in cl["pairs"]]
    sugg = suggest(take, pairs, scorer, workers)
    if not fp.is_file():
        fp.write_text(json.dumps({"clips": clips}))
    (d / "suggestions.json").write_text(json.dumps({str(k): v for k, v in sugg.items()}))
    return {"clips": len(clips), "frames": len(pairs),
            "with_stereo": sum(v["stereo"] is not None for v in sugg.values()),
            "val_clips": sum(c["split"] == "val" for c in clips)}

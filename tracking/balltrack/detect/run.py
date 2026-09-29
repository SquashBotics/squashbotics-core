"""Detection over a whole take/segment range, teleport counting, and the held-out comparison of
suggestions with vs without player-aware down-weighting."""
import json

import numpy as np

from ..label.store import LabelStore
from ..players import players_for
from ..take import CAMS
from .bootstrap import suggest
from .rerank import suggestion_accuracy, training_set

TELEPORT_STEP = 0.8     # metres in one frame: faster than any squash ball at ~114 fps


def _load_scorer(take):
    from .rerank_model import load_scorer
    path = take.out_dir / "models" / "reranker.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}: run rerank first")
    return load_scorer(path)


def detect_range(take, first=None, use_players=True, scorer=None, detector=None, workers=8,
                 step=1000, out=None, progress=print, net=None):
    """Stereo guess for every pair of the take/segment (or its first `first` pairs).
    Saves after every batch and resumes from an earlier partial run of the same range."""
    k0, k1 = take.pair_range()
    if first:
        k1 = min(k1, k0 + first)
    if net is None:
        scorer = scorer or _load_scorer(take)
    out = out or take.out_dir / ("detections_net.json" if net is not None else
                                 "detections.json" if use_players else "detections_noplayers.json")
    res, cand_pairs, peaks, start = {}, {}, {}, k0
    if out.is_file():
        d = json.loads(out.read_text())
        if d["k0"] == k0:
            res = {int(k): v for k, v in d["stereo"].items()}
            cand_pairs = {int(k): v for k, v in d.get("pairs", {}).items()}
            peaks = {int(k): v for k, v in d.get("cams", {}).items()}
            start = d["k1"]
    for a in range(start, k1, step):
        pairs = list(range(a, min(a + step, k1)))
        pl = {c: players_for(take, c, pairs, detector) for c in CAMS} if use_players else None
        for k, v in suggest(take, pairs, scorer, workers, players=pl, net=net).items():
            res[k] = v["stereo"]
            cand_pairs[k] = v.get("pairs", [])
            peaks[k] = {c: v[c] for c in CAMS}          # each camera's top peaks [u, v, score]
        out.write_text(json.dumps({"k0": k0, "k1": pairs[-1] + 1, "detector": "net" if net is not None else "rules",
                                   "stereo": {str(k): v for k, v in sorted(res.items())},
                                   "pairs": {str(k): v for k, v in sorted(cand_pairs.items())},
                                   "cams": {str(k): v for k, v in sorted(peaks.items())}}))
        progress(f"{pairs[-1] + 1 - k0}/{k1 - k0} pairs")
    return {k: v for k, v in res.items() if k < k1}


def teleports(stereo, max_step=TELEPORT_STEP):
    """Consecutive pairs whose guesses are further apart than any ball moves in one frame."""
    ks = sorted(k for k, v in stereo.items() if v)
    return sum(1 for a, b in zip(ks, ks[1:])
               if b == a + 1 and np.linalg.norm(np.subtract(stereo[b]["X"], stereo[a]["X"])) > max_step)


def image_jumps(stereo, px=80.0):
    """Consecutive pairs whose guesses moved more than `px` pixels in either camera: a switch to
    another object (a ball moves at most a few tens of px per frame here)."""
    ks = sorted(k for k, v in stereo.items() if v)
    return sum(1 for a, b in zip(ks, ks[1:]) if b == a + 1 and
               max(np.hypot(*np.subtract(stereo[b][c], stereo[a][c])) for c in CAMS) > px)


def _px(a, b):
    return max(np.hypot(*np.subtract(a[c], b[c])) for c in CAMS)


def stability(stereo, fps=114, px=80.0, back=40.0):
    """What you see in the video: jumps between consecutive guesses (> px in either camera, per
    minute), one-frame excursions (a guess far from both neighbours, which are close to each
    other: a hop onto a shoe or racket and back) and the median confidence on those excursions
    against every other guess. A detector the tracker can clean up is much less sure of its
    excursions."""
    s = {int(k): v for k, v in stereo.items()}
    ks = sorted(k for k, v in s.items() if v)
    jumps = sum(1 for a, b in zip(ks, ks[1:]) if b == a + 1 and _px(s[a], s[b]) > px)
    exc = {k for k in ks if s.get(k - 1) and s.get(k + 1) and _px(s[k], s[k - 1]) > px
           and _px(s[k], s[k + 1]) > px and _px(s[k - 1], s[k + 1]) <= back}
    med = lambda ps: float(np.median(ps)) if ps else None
    n = max(len(s), 1)
    return {"jumps": jumps, "jumps_per_min": jumps * 60.0 * fps / n, "excursions": len(exc),
            "p_excursion": med([s[k]["p"] for k in exc if "p" in s[k]]),
            "p_normal": med([s[k]["p"] for k in ks if k not in exc and "p" in s[k]])}


def evaluate_players(take, n_splits=4, n_hold=4, epochs=40, workers=8, detector=None):
    """Held-out accuracy of the re-ranked guess with and without the player factor."""
    from .rerank_model import make_scorer, train
    clips = json.loads((take.labels_dir / "frames.json").read_text())["clips"]
    store = LabelStore(take.labels_dir)
    X, y, g = training_set(take, store, {k: c["clip"] for c in clips for k in c["pairs"]})
    labelled = sorted(set(g.tolist()))
    if len(labelled) < n_hold + 1:
        raise ValueError(f"need at least {n_hold + 1} labelled clips, have {len(labelled)}")
    tot = {name: {"visible": 0, "hit": 0, "invisible": 0, "quiet": 0} for name in ("without", "with")}
    for s in range(n_splits):
        hold = set(np.random.default_rng(100 + s).choice(labelled, n_hold, replace=False).tolist())
        keep = ~np.isin(g, list(hold))
        score = make_scorer(train(X[keep], y[keep], epochs, s))
        pairs = [k for c in clips if c["clip"] in hold for k in c["pairs"]]
        pl = {c: players_for(take, c, pairs, detector) for c in CAMS}
        for name, players in (("without", None), ("with", pl)):
            acc = suggestion_accuracy(suggest(take, pairs, score, workers, players=players), store, pairs)
            for key in acc:
                tot[name][key] += acc[key]
    return tot

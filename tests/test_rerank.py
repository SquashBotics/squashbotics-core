import cv2
import numpy as np

from balltrack.detect.bootstrap import bootstrap
from balltrack.detect.rerank import (PATCH, patch_stack, pick_suggestion, pinpoint,
                                     suggestion_accuracy, training_set)
from balltrack.label.store import LabelStore
from balltrack.take import Take


def _flat(v=180):
    return np.full((600, 960, 3), v, np.uint8)


def test_patch_stack_centres_on_point():
    cur = _flat()
    cv2.circle(cur, (300, 200), 2, (40, 40, 40), -1)
    P = patch_stack(_flat(), cur, _flat(), _flat(), [(300.0, 200.0, 1.0), (5.0, 5.0, 1.0)])
    assert P.shape == (2, 3, PATCH, PATCH) and P.dtype == np.float32
    c = PATCH // 2
    assert P[0, 1, c, c] > 0.5 and P[0, 1, 0, 0] == 0      # motion channel peaks at the centre
    assert patch_stack(_flat(), cur, _flat(), _flat(), []).shape == (0, 3, PATCH, PATCH)


def test_pick_suggestion_prefers_ball_like_pair(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    A, B = np.array([2.0, 6.0, 1.0]), np.array([3.5, 7.0, 1.5])
    cands = {"cam0": [(*c0.project(A[None])[0], 9.0), (*c0.project(B[None])[0], 5.0)],
             "cam1": [(*c1.project(A[None])[0], 9.0), (*c1.project(B[None])[0], 5.0)]}
    s = pick_suggestion(cands, {"cam0": np.array([0.1, 0.9]), "cam1": np.array([0.2, 0.8])}, synth_cams)
    assert np.allclose(s["stereo"]["cam0"], cands["cam0"][1][:2])
    assert [round(x[2], 1) for x in s["cam0"]] == [0.9, 0.1]            # ranked by probability
    quiet = pick_suggestion(cands, {"cam0": np.array([0.1, 0.2]), "cam1": np.array([0.1, 0.2])}, synth_cams)
    assert quiet["stereo"] is None


def test_training_set_positives_and_negatives(stereo_take):
    take_dir, truth = stereo_take
    t = Take(take_dir)
    st = LabelStore(t.labels_dir)
    for k in (10, 11, 12):
        for c in ("cam0", "cam1"):
            st.set(c, k, True, *truth[c][k])
    for c in ("cam0", "cam1"):
        st.set(c, 30, False)
        st.set(c, 20, True, *truth[c][20], source="interp")          # interp labels are ignored
    X, y, g = training_set(t, st, {k: 0 for k in range(48)})
    assert X.shape[1:] == (3, PATCH, PATCH) and len(X) == len(y) == len(g)
    assert y.sum() == 6                     # one positive per human-labelled camera-frame
    assert (y == 0).sum() >= 2              # frame 30 was marked not visible -> its blobs are negatives
    assert (y == 0).sum() >= 6 * 4 + 2       # plus 4 'not centred' shifted patches per ball example
    c = PATCH // 2
    assert all(X[i, 0, c - 1:c + 2, c - 1:c + 2].min() < X[i, 0].mean() - 0.1 for i in np.flatnonzero(y == 1))  # ball at the centre


def test_suggestion_accuracy(tmp_path):
    st = LabelStore(tmp_path)
    for c in ("cam0", "cam1"):
        st.set(c, 1, True, 10, 10)
        st.set(c, 2, False)
        st.set(c, 3, True, 50, 50)
    sugg = {"1": {"stereo": {"cam0": [11, 10], "cam1": [10, 12]}},
            "2": {"stereo": None},
            "3": {"stereo": {"cam0": [90, 90], "cam1": [50, 50]}}}
    assert suggestion_accuracy(sugg, st, [1, 2, 3]) == {"visible": 2, "hit": 1, "invisible": 1, "quiet": 1}


def test_bootstrap_reuses_clips_and_uses_scorer(stereo_take):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    bootstrap(t, n_frames=16, seed=0, workers=2)
    before = (t.labels_dir / "frames.json").read_text()
    rep = bootstrap(Take(take_dir), n_frames=32, seed=5, workers=2,
                    scorer=lambda P: np.full(len(P), 0.01, np.float32))
    assert (t.labels_dir / "frames.json").read_text() == before     # labels stay valid
    assert rep["with_stereo"] == 0                                    # nothing ball-like -> no guess


def test_suggestion_accuracy_accepts_int_keys(tmp_path):
    """suggest() returns int-keyed dicts; suggestions.json has str keys. Both must score."""
    st = LabelStore(tmp_path)
    for c in ("cam0", "cam1"):
        st.set(c, 1, True, 10, 10)
    fresh = {1: {"stereo": {"cam0": [10, 10], "cam1": [10, 10]}}}
    assert suggestion_accuracy(fresh, st, [1])["hit"] == 1


def test_pick_suggestion_adjust_demotes_pair_on_player(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    A, B = np.array([2.0, 6.0, 1.0]), np.array([3.5, 7.0, 1.5])
    cands = {"cam0": [(*c0.project(A[None])[0], 9.0), (*c0.project(B[None])[0], 5.0)],
             "cam1": [(*c1.project(A[None])[0], 9.0), (*c1.project(B[None])[0], 5.0)]}
    probs = {"cam0": np.array([0.95, 0.7]), "cam1": np.array([0.95, 0.7])}
    on_player = lambda X, uv: 0.02 if np.linalg.norm(np.asarray(X) - A) < 0.1 else 1.0
    s = pick_suggestion(cands, probs, synth_cams, adjust=on_player)
    assert np.allclose(s["stereo"]["cam0"], cands["cam0"][1][:2]) and s["stereo"]["factor"] == 1.0
    assert np.allclose(pick_suggestion(cands, probs, synth_cams)["stereo"]["cam0"], cands["cam0"][0][:2])


def test_pick_suggestion_returns_top_pairs(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    A, B = np.array([2.0, 6.0, 1.0]), np.array([3.5, 7.0, 1.5])
    cands = {"cam0": [(*c0.project(A[None])[0], 9.0), (*c0.project(B[None])[0], 5.0)],
             "cam1": [(*c1.project(A[None])[0], 9.0), (*c1.project(B[None])[0], 5.0)]}
    probs = {"cam0": np.array([0.9, 0.5]), "cam1": np.array([0.9, 0.5])}
    pairs = pick_suggestion(cands, probs, synth_cams)["pairs"]
    assert [round(p["value"], 2) for p in pairs] == [0.81, 0.25]
    assert set(pairs[0]) >= {"cam0", "cam1", "X", "value", "factor"}


def test_pinpoint_moves_candidate_onto_the_scorer_peak():
    cur = _flat()
    cur[200, 300] = 40                  # a single dark pixel: an unambiguous peak
    def scorer(P):                      # likes patches whose darkest pixel is at the centre
        c = PATCH // 2
        out = []
        for p in P:
            y, x = np.unravel_index(np.argmin(p[0]), p[0].shape)
            out.append(np.exp(-((x - c) ** 2 + (y - c) ** 2) / 4.0))
        return np.array(out, np.float32)
    fr = (_flat(), cur, _flat())
    cands, probs = pinpoint(fr, _flat(), [(303.0, 198.0, 5.0), (600.0, 400.0, 1.0)], [0.2, 0.1], scorer, top=1)
    assert abs(cands[0][0] - 300) < 0.5 and abs(cands[0][1] - 200) < 0.5 and probs[0] > 0.9
    assert cands[1] == (600.0, 400.0, 1.0) and probs[1] == 0.1          # outside `top`: untouched

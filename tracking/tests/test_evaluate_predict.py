import numpy as np
import pytest

from balltrack.predict.evaluate import N_POST, run, score
from rally import FPS, make_rally, real_cams
from test_engine import PARAMS


@pytest.fixture(scope="module")
def setup():
    cams = real_cams()
    r = make_rally(cams)
    n = int(r["k"][-1]) + 1
    times = {"mid": r["t"], **r["cam_t"]}
    tracked = {"k0": 0, "k1": n, "stereo": {str(int(k)): {"cam0": r["uv"]["cam0"][i].tolist(), "cam1": r["uv"]["cam1"][i].tolist(),
                                                          "X": r["X"][i].tolist()} for i, k in enumerate(r["k"])}}
    fitted = {"frames": {str(int(k)): {"X": r["X_true"][i].tolist()} for i, k in enumerate(r["k"])},
              "impacts": [{"t": t, "X": list(X), "surface": s, "flight_before": i, "flight_after": i + 1}
                          for i, (t, X, s) in enumerate(r["impacts"])]}
    preds = run(tracked, times, cams, PARAMS)
    return r, preds, score(preds, fitted, times)


def test_run_is_causal_and_one_entry_per_predicting_frame(setup):
    r, preds, _ = setup
    assert preds and all(p.k == k and p.t_made <= r["t"][k] + 1e-9 for k, p in preds.items())
    assert min(k for k, p in preds.items() if p.n_post > 0) > 46   # nothing scored before the front wall
    assert not any(46 < k < 170 for k, p in preds.items() if p.n_post == 0)   # early (incoming-shot) paths: not during the rebound


def test_score_table_rows_and_accuracy(setup):
    _, _, rows = setup
    by_n = {row["n_post"]: row for row in rows}
    assert set(by_n) <= set(N_POST) and 30 in by_n and 5 in by_n
    assert by_n[30]["landing_cm"] < 60 and by_n[30]["landing_ms"] < 35
    assert by_n[5]["ahead200_cm"] > by_n[30]["ahead200_cm"] * 0.5    # early is not suspiciously better
    assert all(row["count"] >= 1 for row in rows)


def test_nothing_to_score_gives_an_empty_table():
    assert score({}, {"frames": {}, "impacts": []}, {"mid": np.zeros(1)}) == []


def test_truth_landing_must_come_from_the_same_fitted_rally():
    from balltrack.predict.engine import Prediction
    p = Prediction(10, 1.0, 30, {"t": 0.9, "X": [3, 9.73, 2]}, {"t": np.array([0.9, 3.0]), "X": np.zeros((2, 3))},
                   [], {"X": [3.0, 6.0, 0.02], "t": 1.5, "sd_m": 0.1, "sd_t": 0.01})
    imp = lambda t, s, a, b, x=3.0: {"t": t, "X": [x, 6.0, 0.02], "surface": s, "flight_before": a, "flight_after": b}
    linked = {"frames": {}, "impacts": [imp(0.9, "front", 4, 5), imp(1.5, "floor", 5, 6)]}
    broken = {"frames": {}, "impacts": [imp(0.9, "front", 4, 5), imp(3.5, "floor", 9, 10, x=0.5)]}  # a later rally
    assert score({10: p}, linked, {"mid": np.zeros(1)})[0]["landing_cm"] == 0.0
    assert score({10: p}, broken, {"mid": np.zeros(1)})[0]["landing_cm"] is None

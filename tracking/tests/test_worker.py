import time

import numpy as np

from balltrack.camera import LiveCameras
from balltrack.predict.worker import PredictorProcess
from rally import make_rally, real_cams
from test_engine import PARAMS, _truth_floor


def _msgs(cams, r):
    poses = {c: (cams[c].rvec, cams[c].tvec) for c in ("cam0", "cam1")}
    for i, k in enumerate(r["k"]):
        ball = {"cam0": list(r["uv"]["cam0"][i]), "cam1": list(r["uv"]["cam1"][i]), "X": list(r["X"][i]), "value": 0.4}
        yield int(k), ball, poses, float(r["t"][i]), {c: float(r["cam_t"][c][i]) for c in ("cam0", "cam1")}


def test_live_cameras_match_moving_cameras():
    cams = real_cams()
    live = LiveCameras({c: (cams[c].K, cams[c].dist) for c in cams}, cams["cam0"].size, cap=16)
    for k in (3, 19, 40):                                     # 19 and 3 share a slot: the newest wins
        for c in cams:
            live.set(k, c, cams[c].rvec, cams[c].tvec)
    X = np.array([[[3.0, 5.0, 1.0], [2.0, 7.0, 2.0]]])
    for c in cams:
        want = cams[c].project(X[0])
        assert np.allclose(live.project_obs(c, X, [19, 40])[0], want)
        assert np.allclose(live.at(40)[c].project(X[0]), want)


def test_the_process_publishes_the_landing():
    cams = real_cams()
    r = make_rally(cams)
    pp = PredictorProcess({c: (cams[c].K, cams[c].dist) for c in cams}, cams["cam0"].size, PARAMS, local=False)
    for m in _msgs(cams, r):                  # at the cameras' pace: the worker keeps up by skipping fits
        pp.send(*m)
        time.sleep(1 / 114)
    got = pp.poll() + pp.close(timeout=120)
    assert got, "nothing published"
    t_floor, X_floor = _truth_floor(r)
    late = [d for k, d in got if d["landing"] is not None and k > 100 and d["n_post"] > 0]   # (n_post 0: early, the next shot's incoming path)
    assert late
    assert np.linalg.norm(np.array(late[-1]["landing"]["X"]) - X_floor) < 0.15
    assert pp.report()["fits"] == len(got)


def test_a_bad_frame_is_reported_and_the_process_carries_on():
    cams = real_cams()
    r = make_rally(cams)
    pp = PredictorProcess({c: (cams[c].K, cams[c].dist) for c in cams}, cams["cam0"].size, PARAMS, local=False)
    msgs = list(_msgs(cams, r))
    k, ball, poses, t, t_cam = msgs[5]
    pp.send(k, {"cam0": ball["cam0"], "X": ball["X"]}, poses, t, t_cam)     # no cam1: raises in the worker
    time.sleep(0.05)
    for m in msgs[6:]:
        pp.send(*m)
        time.sleep(1 / 114)
    got = pp.poll() + pp.close(timeout=120)
    assert pp.report()["errors"] == 1
    assert any(d["landing"] is not None for _, d in got)

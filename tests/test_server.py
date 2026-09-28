import json
import threading
import urllib.request

import cv2
import numpy as np

from balltrack.calib.server import make_server, solve_view
from balltrack.calib.overlay import visible_landmarks
from balltrack.take import Take


def exact_clicks(cam):
    return {n: uv.tolist() for n, uv in visible_landmarks(cam).items()}


def test_solve_view_needs_more_points(synth_cams):
    cam = synth_cams["cam0"]
    clicks = dict(list(exact_clicks(cam).items())[:4])
    assert solve_view(clicks, cam.K, cam.dist) == {"solved": False, "needed": 2}


def test_solve_view_exact(synth_cams):
    cam = synth_cams["cam0"]
    clicks = exact_clicks(cam)
    r = solve_view(clicks, cam.K, cam.dist)
    assert r["solved"] and r["rms"] < 1e-3
    assert set(clicks) <= set(r["projected"]) and len(r["wireframe"]) >= 5
    json.dumps(r)                                   # must be JSON-serialisable


def test_solve_view_degenerate_does_not_raise(synth_cams):
    cam = synth_cams["cam0"]
    clicks = {n: [480.0, 300.0] for n in list(exact_clicks(cam))[:6]}
    r = solve_view(clicks, cam.K, cam.dist)
    assert (not r["solved"]) or r["rms"] > 10


def _req(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_roundtrip(fake_take, synth_cams):
    take = Take(fake_take)
    for cam in ("cam0", "cam1"):
        cv2.imwrite(str(take.median_path(cam)), np.zeros((600, 960, 3), np.uint8))
    srv = make_server(take, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        status, body = _req(base + "/")
        assert status == 200 and b"<canvas" in body
        status, body = _req(base + "/img/cam1.png")
        assert status == 200 and body[:4] == b"\x89PNG"
        state = json.loads(_req(base + "/api/state")[1])
        assert "T" in state["landmarks"] and state["clicks"] == {"cam0": {}, "cam1": {}}
        clicks = exact_clicks(synth_cams["cam0"])
        status, body = _req(base + "/api/clicks", {"cam": "cam0", "clicks": clicks})
        assert status == 200 and json.loads(body)["solved"]
        assert Take(fake_take).load_clicks()["cam0"].keys() == clicks.keys()
        assert _req(base + "/api/clicks", {"cam": "cam9", "clicks": {}})[0] == 400
        assert _req(base + "/api/clicks", {"cam": "cam0", "clicks": {"bogus": [1, 2]}})[0] == 400
    finally:
        srv.shutdown()

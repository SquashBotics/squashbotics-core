import json
import threading
import urllib.request

import pytest

from balltrack.camera import save_cameras
from balltrack.cli import main
from balltrack.label.server import make_server
from balltrack.take import Take
from conftest import make_video

CLIP = list(range(0, 16))


def _req(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.fixture
def session_take(fake_take, synth_cams):
    for cam in ("cam0", "cam1"):
        make_video(fake_take / f"{cam}_synced.mkv", seconds=2.0)
    take = Take(fake_take)
    save_cameras(take.cameras_path, synth_cams)
    (take.labels_dir / "frames.json").write_text(json.dumps(
        {"clips": [{"clip": 0, "start": 0, "pairs": CLIP, "split": "train"}]}))
    (take.labels_dir / "suggestions.json").write_text(json.dumps(
        {"3": {"cam0": [[100.0, 200.0, 50.0]], "cam1": [], "stereo": None}}))
    return fake_take


def test_label_server_roundtrip(session_take, synth_cams):
    srv = make_server(Take(session_take), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, body = _req(base + "/")
        assert st == 200 and b"<canvas" in body
        sess = json.loads(_req(base + "/api/session")[1])
        assert sess["clips"][0]["pairs"] == CLIP and "3" in sess["suggestions"]
        st, jpg = _req(base + "/frame/cam1/5.jpg")
        assert st == 200 and jpg[:2] == b"\xff\xd8"
        assert _req(base + "/frame/cam1/999.jpg")[0] == 404

        _req(base + "/api/label", {"cam": "cam0", "pair": 2, "visible": True, "u": 10, "v": 10})
        st, body = _req(base + "/api/label", {"cam": "cam0", "pair": 5, "visible": True, "u": 40, "v": 10})
        labels = json.loads(body)["labels"]["cam0"]
        assert labels["3"]["source"] == "interp" and labels["3"]["u"] == pytest.approx(20)
        _req(base + "/api/label", {"cam": "cam1", "pair": 2, "visible": False})
        st, body = _req(base + "/api/label", {"cam": "cam0", "pair": 5, "clear": True})
        assert "3" not in json.loads(body)["labels"]["cam0"]
        assert Take(session_take).labels_dir.joinpath("cam1.csv").read_text().splitlines()[1] == "2,0,,,human"

        uv = synth_cams["cam0"].project([[2.5, 6.0, 1.3]])[0].tolist()
        st, body = _req(base + "/api/epiline", {"cam": "cam0", "u": uv[0], "v": uv[1]})
        e = json.loads(body)
        assert st == 200 and e["cam"] == "cam1" and len(e["polyline"]) > 10

        assert _req(base + "/api/label", {"cam": "cam7", "pair": 2, "visible": False})[0] == 400
        assert _req(base + "/api/label", {"cam": "cam0", "pair": 500, "visible": False})[0] == 400
    finally:
        srv.shutdown()


def test_cli_label_without_bootstrap(fake_take, capsys):
    assert main(["label", str(fake_take)]) == 1
    assert "run bootstrap first" in capsys.readouterr().err


def test_quick_page_is_default_and_pair_page_kept(session_take):
    srv = make_server(Take(session_take), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, body = _req(base + "/")
        assert st == 200 and b'id="quick"' in body
        st, body = _req(base + "/pair")
        assert st == 200 and b'id="cam1"' in body
        # a single-camera label (no label in the other camera) is accepted and saved
        st, body = _req(base + "/api/label", {"cam": "cam1", "pair": 7, "visible": True, "u": 12.5, "v": 30})
        assert st == 200 and json.loads(body)["labels"]["cam1"]["7"]["u"] == 12.5
        assert "7" not in json.loads(body)["labels"]["cam0"]
    finally:
        srv.shutdown()

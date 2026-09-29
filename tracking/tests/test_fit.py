import json

import numpy as np
import pytest

from balltrack.camera import save_cameras
from balltrack.cli import main
from balltrack.take import Take
from rally import make_rally, real_cams

MISSING = set(range(100, 106))           # the tracker lost the ball here; one camera still saw it


def _placeholder_take(d):
    (d / "info.json").write_text(json.dumps({"cameras": {"0": {"serial": "1"}, "1": {"serial": "2"}}}))
    for cam in ("cam0", "cam1"):
        (d / f"{cam}_synced.mkv").touch()


@pytest.fixture(scope="module")
def rally_take(tmp_path_factory):
    d = tmp_path_factory.mktemp("take")
    _placeholder_take(d)
    cams = real_cams()
    r = make_rally(cams)
    t = Take(d)
    save_cameras(t.cameras_path, cams)
    n = int(r["k"][-1]) + 1
    rows = ["pair,cam0_frame,cam1_frame,cam0_ns,cam1_ns,dt_ms,mid_ns"]
    idx = {int(k): i for i, k in enumerate(r["k"])}
    for k in range(n):
        i = idx[k]
        c0, c1, m = (int(round(x * 1e9)) for x in (r["cam_t"]["cam0"][i], r["cam_t"]["cam1"][i], r["t"][i]))
        rows.append(f"{k},{k},{k},{c0},{c1},0,{m}")
    (d / "synced_frames.csv").write_text("\n".join(rows) + "\n")
    stereo, cams_peaks = {}, {}
    for k in range(n):
        i = idx[k]
        uv = {c: r["uv"][c][i].tolist() for c in ("cam0", "cam1")}
        stereo[str(k)] = None if k in MISSING else {**uv, "X": r["X"][i].tolist(), "p": 0.3}
        cams_peaks[str(k)] = {"cam0": [uv["cam0"] + [0.3]], "cam1": [[5.0, 5.0, 0.2]] if k in MISSING else [uv["cam1"] + [0.3]]}
    (t.out_dir / "tracked_net.json").write_text(json.dumps({"k0": 0, "k1": n, "stereo": stereo}))
    (t.out_dir / "detections_net.json").write_text(json.dumps({"k0": 0, "k1": n, "stereo": {}, "cams": cams_peaks}))
    return d, r


def test_fit_command_writes_flights_impacts_and_frames(rally_take, capsys):
    d, r = rally_take
    assert main(["fit", str(d)]) == 0
    out = json.loads((Take(d).out_dir / "fitted_net.json").read_text())
    assert sorted(i["surface"] for i in out["impacts"]) == sorted(s for _, _, s in r["impacts"])
    assert out["params"]["g"] == pytest.approx(9.81, rel=0.03)
    src = {int(k): v["source"] for k, v in out["frames"].items()}
    assert all(src[k] in ("mono", "arc") for k in range(101, 105))    # inside a flight, no stereo
    assert "mono" in {src[k] for k in MISSING}                        # the one camera's peak was used
    assert src[20] == "stereo" and src[40] != "stereo"                 # 40 is a junk frame
    f = out["frames"]["20"]
    assert set(f) >= {"X", "v", "speed_kmh", "source", "flight"}
    assert "g =" in capsys.readouterr().out


def test_fit_with_no_guesses_writes_an_empty_result(tmp_path, capsys):
    _placeholder_take(tmp_path)
    t = Take(tmp_path)
    save_cameras(t.cameras_path, real_cams())
    (t.out_dir / "tracked_net.json").write_text(json.dumps({"k0": 0, "k1": 3, "stereo": {"0": None, "1": None, "2": None}}))
    assert main(["fit", str(tmp_path)]) == 0
    out = json.loads((t.out_dir / "fitted_net.json").read_text())
    assert out["flights"] == [] and out["impacts"] == [] and out["frames"] == {}
    assert "0 flights" in capsys.readouterr().out


def test_fit_without_per_camera_peaks(rally_take):
    d, _ = rally_take
    t = Take(d)
    det = t.out_dir / "detections_net.json"
    saved = det.read_text()
    det.write_text(json.dumps({"k0": 0, "k1": 3, "stereo": {}}))          # an older file: no "cams"
    try:
        assert main(["fit", str(d)]) == 0
        src = {v["source"] for v in json.loads((t.out_dir / "fitted_net.json").read_text())["frames"].values()}
        assert "mono" not in src
    finally:
        det.write_text(saved)

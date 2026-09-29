import json

import numpy as np

from balltrack.cli import main
from balltrack.take import Take
from balltrack.viz.render import PANEL, draw_prediction_camera, draw_prediction_court
from test_fit import rally_take  # noqa: F401  (fixture: a take holding the synthetic rally)


def test_physics_params_then_predict_prints_the_table(rally_take, capsys):
    d, _ = rally_take
    assert main(["fit", str(d)]) == 0
    assert main(["physics-params", str(d)]) == 0
    t = Take(d)
    p = json.loads((t.track_dir / "physics_params.json").read_text())
    assert {"g", "k", "floor", "side", "back", "front"} <= set(p)
    capsys.readouterr()
    assert main(["predict", str(d)]) == 0
    out = capsys.readouterr().out
    assert "landing point" in out and "wrote" in out
    preds = json.loads((t.out_dir / "predictions_net.json").read_text())
    assert preds and {"k", "path", "landing", "wall"} <= set(preds[0])


def test_predict_without_params_or_front_wall_hits(tmp_path, capsys):
    from test_fit import _placeholder_take
    from rally import real_cams
    from balltrack.camera import save_cameras
    _placeholder_take(tmp_path)
    t = Take(tmp_path)
    save_cameras(t.cameras_path, real_cams())
    (t.out_dir / "tracked_net.json").write_text(json.dumps({"k0": 0, "k1": 2, "stereo": {"0": None, "1": None}}))
    assert main(["predict", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "textbook defaults" in out and "0 predictions" in out
    assert json.loads((t.out_dir / "predictions_net.json").read_text()) == []


def _pred():
    X = [[5.0, 9.0 - 0.06 * i, 2.0 - 0.01 * i * i / 10] for i in range(60)]
    return {"k": 10, "t_made": 1.0, "n_post": 5, "held": False, "wall": {"t": 0.9, "X": [5.0, 9.73, 2.0]},
            "path": {"t0": 0.9, "dt": 0.01, "X": X}, "events": [{"surface": "floor", "t": 1.4, "X": [4.0, 6.0, 0.02]}],
            "landing": {"X": [4.0, 6.0, 0.02], "t": 1.4, "sd_m": 0.3, "sd_t": 0.02}}


def test_draw_prediction_marks_path_and_landing():
    m = np.zeros((PANEL[1], PANEL[0], 3), np.uint8)
    draw_prediction_court(m, _pred(), t_now=1.0)
    assert m.any(axis=2).sum() > 200


def test_draw_prediction_camera_projects_the_future_path(stereo_take):
    take_dir, _ = stereo_take
    cam = Take(take_dir).cameras()["cam0"]
    f = np.zeros((600, 960, 3), np.uint8)
    draw_prediction_camera(f, cam, _pred(), t_now=1.0)
    assert f.any()

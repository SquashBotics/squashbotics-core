import json

import cv2
import numpy as np
import pytest

from balltrack.calib.commands import CalibrationError, calib_frames, calib_solve
from balltrack.calib.overlay import visible_landmarks
from balltrack.cli import main
from balltrack.take import Take
from conftest import make_video


def _prepare(fake_take, synth_cams, noise=0.3, drop_cam1=False):
    take = Take(fake_take)
    rng = np.random.default_rng(0)
    clicks = {}
    for cam, c in synth_cams.items():
        cv2.imwrite(str(take.median_path(cam)), np.full((600, 960, 3), 60, np.uint8))
        vis = visible_landmarks(c)
        clicks[cam] = {n: (uv + rng.normal(0, noise, 2)).tolist() for n, uv in vis.items()}
    if drop_cam1:
        clicks["cam1"] = dict(list(clicks["cam1"].items())[:3])
    take.save_clicks(clicks)
    return take


def test_calib_solve_writes_cameras_and_report(fake_take, synth_cams):
    take = _prepare(fake_take, synth_cams)
    rep = calib_solve(take)
    assert rep["baseline_m"] == pytest.approx(0.30, abs=0.02)
    assert rep["cam0"]["rms_px"] < 1.0
    assert rep["depth_err_m_per_px"]["9m"] > rep["depth_err_m_per_px"]["5m"]
    doc = json.loads(take.cameras_path.read_text())
    assert set(doc["cameras"]) == {"cam0", "cam1"} and "report" in doc
    for cam in ("cam0", "cam1"):
        assert (take.calib_dir / f"{cam}_overlay.png").is_file()


def test_calib_solve_refuses_too_few_clicks(fake_take, synth_cams):
    take = _prepare(fake_take, synth_cams, drop_cam1=True)
    with pytest.raises(CalibrationError, match="cam1: 3 landmarks"):
        calib_solve(take)
    assert not take.cameras_path.exists()


def test_calib_solve_refuses_bad_rms(fake_take, synth_cams):
    take = _prepare(fake_take, synth_cams, noise=8.0)
    with pytest.raises(CalibrationError, match="RMS"):
        calib_solve(take)
    assert not take.cameras_path.exists()
    assert (take.calib_dir / "report.json").is_file()


def test_cli_exit_codes(fake_take, synth_cams, capsys):
    _prepare(fake_take, synth_cams, drop_cam1=True)
    assert main(["calib-solve", str(fake_take)]) == 1
    assert "cam1: 3 landmarks" in capsys.readouterr().err
    assert main(["calib-solve", str(fake_take / "nope")]) == 1


def test_calib_frames_on_static_video(fake_take):
    for cam in ("cam0", "cam1"):
        make_video(fake_take / f"{cam}_synced.mkv", seconds=3.0, static=True)
    rep = calib_frames(Take(fake_take), n=6)
    for cam in ("cam0", "cam1"):
        assert rep[cam]["max_shift_px"] < 0.5 and not rep[cam]["moved"]
        assert Take(fake_take).median_path(cam).is_file()
    assert (Take(fake_take).calib_dir / "stability.json").is_file()


def test_calib_click_without_medians_says_run_calib_frames(fake_take, capsys):
    assert main(["calib-click", str(fake_take)]) == 1
    assert "run calib-frames first" in capsys.readouterr().err

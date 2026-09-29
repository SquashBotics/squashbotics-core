import numpy as np
import pytest

from balltrack.calib.pose import MIN_POINTS, baseline, depth_error, rms, solve_pose
from balltrack.court import LANDMARKS


def visible_clicks(cam, noise_px=0.0, seed=0):
    names = [n for n in LANDMARKS if cam.visible(np.array([LANDMARKS[n]]))[0]]
    uv = cam.project(np.array([LANDMARKS[n] for n in names]))
    uv += np.random.default_rng(seed).normal(0, noise_px, uv.shape)
    return names, uv


def test_recovers_pose_from_noisy_clicks(synth_cams):
    cam = synth_cams["cam0"]
    names, uv = visible_clicks(cam, noise_px=0.5)
    assert len(names) >= 8
    got, res = solve_pose(names, uv, cam.K, cam.dist)
    assert np.linalg.norm(got.center() - cam.center()) < 0.05
    assert rms(res) < 1.0


def test_swapped_labels_show_large_residual(synth_cams):
    cam = synth_cams["cam0"]
    names, uv = visible_clicks(cam)
    i, j = names.index("fw_tin_L"), names.index("fw_out_R")
    uv[[i, j]] = uv[[j, i]]
    _, res = solve_pose(names, uv, cam.K, cam.dist)
    assert res.max() > 5.0


def test_too_few_points_raises(synth_cams):
    cam = synth_cams["cam0"]
    names, uv = visible_clicks(cam)
    with pytest.raises(ValueError, match="at least 6"):
        solve_pose(names[: MIN_POINTS - 1], uv[: MIN_POINTS - 1], cam.K, cam.dist)


def test_unknown_landmark_raises(synth_cams):
    cam = synth_cams["cam0"]
    names, uv = visible_clicks(cam)
    names[0] = "nope"
    with pytest.raises(ValueError, match="nope"):
        solve_pose(names, uv, cam.K, cam.dist)


def test_baseline_and_depth_error(synth_cams):
    assert baseline(synth_cams["cam0"], synth_cams["cam1"]) == pytest.approx(0.30)
    assert depth_error(9.0, 367.0, 0.2) == pytest.approx(81 / 73.4)

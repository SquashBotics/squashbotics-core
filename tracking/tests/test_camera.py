import numpy as np
import pytest

from balltrack.camera import Camera, load_cameras, load_factory_conf, look_at, save_cameras
from conftest import REPO


def test_load_factory_conf_svga():
    K, dist = load_factory_conf(REPO / "calib" / "SN305972320.conf")
    assert K[0, 0] == pytest.approx(367.02040602857)
    assert K[1, 1] == pytest.approx(367.00144323286)
    assert K[0, 2] == pytest.approx(480.84732362444)
    assert K[1, 2] == pytest.approx(285.78468116956)
    # OpenCV rational order: k1, k2, p1, p2, k3, k4, k5, k6
    np.testing.assert_allclose(dist[[0, 2, 4, 7]],
                               [0.01724949031625782, 3.3655580870237275e-05,
                                -0.006510183371656776, -0.013960800399760526])


def test_look_at_orientation(intrinsics):
    K, dist = intrinsics["cam0"]
    c, t = np.array([0.4, 0.3, 0.5]), np.array([4.0, 9.75, 1.2])
    cam = Camera(K, dist, *look_at(c, t))
    np.testing.assert_allclose(cam.center(), c, atol=1e-9)
    u, v = cam.project(t[None])[0]
    assert u == pytest.approx(K[0, 2], abs=1e-6) and v == pytest.approx(K[1, 2], abs=1e-6)
    fwd = (t - c) / np.linalg.norm(t - c)
    right = np.cross(fwd, [0, 0, 1])
    ur, _ = cam.project((t + 0.5 * right)[None])[0]
    _, vu = cam.project((t + [0, 0, 0.5])[None])[0]
    assert ur > K[0, 2]      # world-right appears image-right
    assert vu < K[1, 2]      # world-up appears image-up


def test_visible(synth_cams):
    cam = synth_cams["cam0"]
    c = cam.center()
    ahead = np.array([[4.0, 9.75, 1.2]])
    behind = (c - (ahead[0] - c))[None]
    beside = (c + np.array([-5.0, 0.0, 0.0]))[None]   # ~90° off-axis
    assert cam.visible(ahead)[0]
    assert not cam.visible(behind)[0]
    assert not cam.visible(beside)[0]


def test_save_load_roundtrip(tmp_path, synth_cams):
    p = tmp_path / "cameras.json"
    save_cameras(p, synth_cams, extra={"note": "x"})
    back = load_cameras(p)
    X = np.array([[1.0, 5.0, 0.0], [3.2, 9.75, 1.78]])
    for name, cam in synth_cams.items():
        np.testing.assert_allclose(back[name].project(X), cam.project(X), atol=1e-9)


def test_moving_cameras_project_like_opencv():
    from balltrack.camera import Camera, MovingCameras
    rng = np.random.default_rng(0)
    K = np.array([[367.0, 0, 480.8], [0, 367.0, 285.8], [0, 0, 1]])
    dist = np.array([0.017, 0.0096, 3e-5, -3e-4, -0.0065, 0.036, 0.041, -0.014])
    rv = rng.normal(0, 0.1, (5, 3)) + [1.5, 0, 0]
    tv = rng.normal(0, 0.2, (5, 3)) + [-3, 1, 8]
    mc = MovingCameras({"cam0": (K, dist)}, {"cam0": rv}, {"cam0": tv})
    ks = np.array([0, 3, 3, 1, 4])
    pos = rng.normal(0, 1, (2, 5, 3)) + [3, 4, 1]
    got = mc.project_obs("cam0", pos, ks)
    for b in range(2):
        for i, k in enumerate(ks):
            want = Camera(K, dist, rv[k], tv[k]).project(pos[b, i])[0]
            assert np.abs(got[b, i] - want).max() < 1e-6
    assert np.allclose(mc.at(3)["cam0"].project(pos[0, 1]), got[0, 1])

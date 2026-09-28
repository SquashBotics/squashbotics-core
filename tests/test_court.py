import numpy as np
import pytest

from balltrack import court


def test_line_centre_dimensions():
    assert court.SHORT_Y == pytest.approx(4.335)
    assert court.BOX_BACK_Y == pytest.approx(2.735)
    assert court.BOX_INNER_X_L == pytest.approx(1.575)
    assert court.BOX_INNER_X_R == pytest.approx(4.825)
    assert court.FRONT_OUT_Z == pytest.approx(4.545)
    assert court.SERVICE_Z == pytest.approx(1.755)
    assert court.TIN_Z == pytest.approx(0.455)
    assert court.BACK_OUT_Z == pytest.approx(2.105)


def test_every_landmark_lies_on_a_line():
    for name, p in court.LANDMARKS.items():
        p = np.array(p)
        dists = []
        for _, a, b in court.LINES:
            t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
            dists.append(np.linalg.norm(a + t * (b - a) - p))
        assert min(dists) < 1e-9, name


def test_landmarks_inside_court_box():
    for name, (x, y, z) in court.LANDMARKS.items():
        assert 0 <= x <= court.WIDTH and 0 <= y <= court.LENGTH and 0 <= z <= 5, name


def test_segment_points_inclusive_and_spaced():
    a, b = np.array([0.0, 0, 0]), np.array([1.0, 0, 0])
    pts = court.segment_points(a, b, step=0.25)
    assert pts.shape == (5, 3)
    np.testing.assert_allclose(pts[0], a)
    np.testing.assert_allclose(pts[-1], b)
    assert court.segment_points(a, a + 1e-4, step=0.25).shape[0] == 2

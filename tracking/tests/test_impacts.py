import numpy as np
import pytest

from balltrack.physics.impacts import PLANES, bounce, classify

DOWN, UP = np.array([1.0, 2.0, -5.0]), np.array([1.0, 2.0, 3.0])


def test_floor_needs_low_and_vz_down_then_up():
    assert classify([3.0, 5.0, 0.05], DOWN, UP) == "floor"
    assert classify([3.0, 5.0, 0.10], UP, UP * [1, 1, 2]) == "racket"      # low but no flip


@pytest.mark.parametrize("X,surface", [([3.0, 9.6, 1.5], "front"), ([0.1, 5.0, 1.5], "left"),
                                       ([6.3, 5.0, 1.5], "right"), ([3.0, 0.1, 1.0], "back"),
                                       ([3.0, 5.0, 1.0], "racket")])
def test_walls_and_racket(X, surface):
    assert classify(X, UP, -UP) == surface


def test_floor_wins_in_a_corner():
    assert classify([0.1, 9.7, 0.03], DOWN, UP) == "floor"


def test_restitution_and_grip():
    e, grip = bounce("floor", np.array([4.0, 0.0, -10.0]), np.array([2.0, 0.0, 4.0]))
    assert e == pytest.approx(0.4) and grip == pytest.approx(0.5)
    e, grip = bounce("front", np.array([1.0, 20.0, 0.0]), np.array([1.0, -8.0, 0.0]))
    assert e == pytest.approx(0.4) and grip == pytest.approx(1.0)
    assert bounce("racket", UP, DOWN) == (None, None)


def test_planes_sit_one_ball_radius_off_the_surface():
    assert PLANES["floor"] == (2, 0.02) and PLANES["front"] == (1, 9.75 - 0.02)
    assert PLANES["left"] == (0, 0.02) and PLANES["right"] == (0, 6.40 - 0.02) and PLANES["back"] == (1, 0.02)
    assert "racket" not in PLANES

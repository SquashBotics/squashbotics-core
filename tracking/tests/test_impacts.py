import numpy as np
import pytest

from balltrack.physics.impacts import PLANES, bounce, classify

DOWN, UP = np.array([1.0, 2.0, -5.0]), np.array([1.0, 2.0, 3.0])


def test_floor_needs_low_and_falling_then_rising():
    assert classify([3.0, 5.0, 0.05], DOWN, UP) == "floor"
    assert classify([3.0, 5.0, 0.10], UP, UP * [1, 1, 2]) == "racket"      # low but no flip
    assert classify([3.0, 5.0, 0.37], DOWN, UP) == "racket"                 # a low volley


@pytest.mark.parametrize("X,v_in,v_out,surface", [
    ([3.0, 9.0, 1.5], [0.5, 15.0, 1.0], [0.4, -6.0, 1.0], "front"),   # forward -> back, near the front
    ([3.0, 0.8, 1.0], [0.5, -6.0, 1.0], [0.4, 3.0, 1.0], "back"),
    ([0.6, 5.0, 1.5], [-4.0, 3.0, 1.0], [2.0, 2.0, 1.0], "left"),
    ([5.8, 5.0, 1.5], [4.0, 3.0, 1.0], [-2.0, 2.0, 1.0], "right"),
    ([3.0, 5.0, 1.0], [0.5, -6.0, 1.0], [1.0, 14.0, 4.0], "racket"),  # sent forward mid-court
    ([3.0, 9.0, 1.5], [0.5, -6.0, 1.0], [0.5, 12.0, 3.0], "racket"),  # near the front, but hit forward
])
def test_walls_by_velocity_reversal_near_them(X, v_in, v_out, surface):
    assert classify(X, np.array(v_in), np.array(v_out)) == surface


def test_corner_goes_to_the_surface_with_the_bigger_reversal():
    # front-right corner: vy flips hard, vx only a little
    assert classify([5.9, 9.3, 1.5], np.array([1.0, 15.0, 0.0]), np.array([-0.5, -6.0, 0.0])) == "front"
    assert classify([5.9, 9.3, 1.5], np.array([6.0, 1.0, 0.0]), np.array([-3.0, -0.5, 0.0])) == "right"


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


def test_a_surface_cannot_add_speed_so_that_is_a_racket():
    # near the left wall and the sideways velocity reverses, but it leaves 3x faster: a racket
    assert classify([0.8, 5.0, 0.9], np.array([-3.0, 2.0, 0.0]), np.array([9.0, 25.0, 3.0])) == "racket"
    # the floor can't add upward speed either
    assert classify([3.0, 5.0, 0.05], np.array([1.0, 2.0, -2.0]), np.array([1.0, 2.0, 8.0])) == "racket"

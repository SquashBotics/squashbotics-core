import math

import pytest

from follow.control import Controller, Settings, command

S = Settings()
W = 1280


def test_at_target_size_and_centred_is_stop():
    assert command(40.0, W / 2, W, 40.0, S) == (0, 0, 0)


def test_small_means_toward_big_means_back():
    assert command(30.0, W / 2, W, 40.0, S)[1] > 0
    assert command(55.0, W / 2, W, 40.0, S)[1] < 0


def test_too_near_and_too_far_by_the_same_factor_are_symmetric():
    assert command(40.0 / 1.2, W / 2, W, 40.0, S)[1] == -command(40.0 * 1.2, W / 2, W, 40.0, S)[1]


def test_dead_zone_on_size():
    assert command(40.0 * 1.05, W / 2, W, 40.0, S)[1] == 0


def test_right_of_centre_turns_and_slides_right():
    x, _, r = command(40.0, W * 0.75, W, 40.0, S)
    assert r > 0 and x > 0 and abs(x) < abs(r)
    x, _, r = command(40.0, W * 0.25, W, 40.0, S)
    assert r < 0 and x < 0


def test_everything_is_capped():
    x, y, r = command(5.0, W, W, 200.0, S)
    assert max(abs(x), abs(y), abs(r)) <= S.cap and abs(y) == S.cap


def test_controller_needs_a_target_and_stops_when_lost():
    c = Controller(S)
    assert c.update((W * 0.75, 30.0, W), 0.0) == (0, 0, 0)          # no target yet
    c.set_target(40.0)
    assert c.update((W * 0.75, 30.0, W), 1.0) != (0, 0, 0)
    assert c.update(None, 1.0 + 0.9 * S.lost_s) != (0, 0, 0)         # brief dropout: keep going
    assert c.update(None, 1.0 + 1.1 * S.lost_s) == (0, 0, 0)         # lost: stop
    c.clear()
    assert c.update((W * 0.75, 30.0, W), 2.0) == (0, 0, 0)


def test_format_is_the_firmware_command():
    from follow.control import format_cmd
    assert format_cmd((3, -12, 7)) == "V 3 -12 7"

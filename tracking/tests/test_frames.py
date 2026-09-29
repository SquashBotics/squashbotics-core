import cv2
import numpy as np
import pytest

from balltrack.calib.frames import (image_shift, median_background, median_stack,
                                    read_frame_at, video_duration)
from conftest import make_video


def test_read_frame_with_ts_offset_and_spaces(tmp_path):
    d = tmp_path / "videos @ ca" / "a take"
    d.mkdir(parents=True)
    v = d / "cam0_synced.mkv"
    make_video(v, seconds=2.0, offset=6.8)
    assert video_duration(v) == pytest.approx(2.0, abs=0.1)
    f = read_frame_at(v, 0.5)
    assert f.shape == (600, 960, 3) and f.dtype == np.uint8 and f.std() > 10


def test_read_frame_past_end_raises(tmp_path):
    v = tmp_path / "v.mkv"
    make_video(v, seconds=1.0)
    with pytest.raises(RuntimeError, match="no frame"):
        read_frame_at(v, 5.0)


def test_median_stack_removes_transient_object():
    bg = np.full((20, 30, 3), 100, np.uint8)
    frames = [bg.copy() for _ in range(5)]
    frames[2][5:10, 5:10] = 0          # a "player" in one frame only
    np.testing.assert_array_equal(median_stack(frames), bg)


def test_median_background_shape(tmp_path):
    v = tmp_path / "v.mkv"
    make_video(v, seconds=2.0)
    assert median_background(v, 0.0, 2.0, 5).shape == (600, 960, 3)


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (600, 960)).astype(np.uint8), (0, 0), 3)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_image_shift_detects_translation():
    a = _texture()
    M = np.float32([[1, 0, 3], [0, 1, -2]])
    b = cv2.warpAffine(a, M, (960, 600), borderMode=cv2.BORDER_REFLECT)
    dx, dy = image_shift(a, b)
    assert dx == pytest.approx(3, abs=0.2) and dy == pytest.approx(-2, abs=0.2)


def test_image_shift_zero_for_identical():
    a = _texture(1)
    dx, dy = image_shift(a, a)
    assert abs(dx) < 0.05 and abs(dy) < 0.05

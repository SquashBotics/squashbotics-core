import cv2
import numpy as np
import pytest

from follow.marker import DICT, MARKER_ID, MarkerTracker, find_marker
from test_detect import scene

H, W = 720, 1280


def with_marker(size, cx=640, cy=360, angle=0.0, marker_id=MARKER_ID, seed=0):
    """A printed marker (with its white border) pasted into a cluttered scene, maybe rotated."""
    f = scene(seed)
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), marker_id, size)
    page = cv2.copyMakeBorder(m, size // 6, size // 6, size // 6, size // 6, cv2.BORDER_CONSTANT, value=255)
    page = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    s = page.shape[0]
    M = cv2.getRotationMatrix2D((s / 2, s / 2), angle, 1.0)
    M[:, 2] += (cx - s / 2, cy - s / 2)
    warped = cv2.warpAffine(page, M, (W, H), borderValue=(0, 0, 0))
    mask = cv2.warpAffine(np.full((s, s), 255, np.uint8), M, (W, H))
    f[mask > 0] = warped[mask > 0]
    return f


@pytest.mark.parametrize("size", [40, 80, 200])
def test_found_with_its_centre_and_size(size):
    d = find_marker(with_marker(size, 700, 380))
    assert d is not None
    assert abs(d.cx - 700) < 3 and abs(d.cy - 380) < 3
    assert abs(d.d - size) / size < 0.05                 # d = the marker's side, px


def test_rotated_marker_keeps_its_size():
    d = find_marker(with_marker(120, angle=35))
    assert d is not None and abs(d.d - 120) / 120 < 0.05


def test_other_ids_and_no_marker_are_ignored():
    assert find_marker(with_marker(120, marker_id=7)) is None
    assert find_marker(scene(3)) is None


def test_tracker_smooths_and_reports_lost():
    tr = MarkerTracker()
    out = [tr.update(with_marker(s)) for s in (100, 101, 99, 100)] + [tr.update(scene(0))]
    assert abs(out[3].d - 100) < 2 and out[-1] is None and tr.window is None

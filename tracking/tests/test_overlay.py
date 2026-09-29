import numpy as np

from balltrack.calib.overlay import court_polylines, draw_clicks, draw_court, visible_landmarks
from balltrack.court import LANDMARKS, LINES


def test_polylines_inside_image(synth_cams):
    cam = synth_cams["cam0"]
    polys = court_polylines(cam)
    assert len(polys) >= 5
    for p in polys:
        assert len(p) >= 2
        assert (p[:, 0] >= 0).all() and (p[:, 0] <= 959).all()
        assert (p[:, 1] >= 0).all() and (p[:, 1] <= 599).all()


def test_lines_behind_camera_are_not_drawn(synth_cams):
    cam = synth_cams["cam0"]            # looking at the front wall
    back = [l for l in LINES if l[0] in ("back_out", "floor_back", "corner_back_right")]
    assert court_polylines(cam, back) == []
    blank = np.zeros((600, 960, 3), np.uint8)
    assert draw_court(blank, cam, back).sum() == 0


def test_draw_court_marks_the_T(synth_cams):
    cam = synth_cams["cam0"]
    out = draw_court(np.zeros((600, 960, 3), np.uint8), cam)
    u, v = np.round(cam.project(np.array([LANDMARKS["T"]]))[0]).astype(int)
    assert out[v - 1: v + 2, u - 1: u + 2].sum() > 0


def test_visible_landmarks_and_draw_clicks(synth_cams):
    cam = synth_cams["cam0"]
    vis = visible_landmarks(cam)
    assert "fw_floor_L" in vis and "bw_out_R" not in vis
    clicks = {n: (uv + 2).tolist() for n, uv in list(vis.items())[:3]}
    blank = np.zeros((600, 960, 3), np.uint8)
    out = draw_clicks(blank, cam, clicks)
    assert out.sum() > 0 and blank.sum() == 0

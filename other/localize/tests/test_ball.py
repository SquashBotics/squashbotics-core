import cv2
import numpy as np

from courtloc import court, evidence
from courtloc.ball import BallFinder, Warper, from_ball_frame, surface_points, to_ball_camera
from courtloc.pose import from_center_ypr
from synth import RIG, lenses, render

FPS = 120.0


def test_ball_tracker_camera_sees_what_ours_sees():
    lens = lenses()[0]
    R, t = from_center_ypr((4.0, 0.62, 7.5), 10.0, -1.0, 0.5)
    X = np.array([[3.0, 1.2, 2.0], [3.5, 0.1, 5.5], [5.5, 3.0, 0.5]])
    ours, ok = lens.project_cam(X @ R.T + t)
    theirs = to_ball_camera(lens, R, t).project(court.to_balltrack(X))
    assert ok.all() and np.abs(ours - theirs).max() < 1e-6
    assert np.allclose(from_ball_frame(court.to_balltrack(X[0])), X[0])


def test_rays_end_on_the_right_surface():
    C = np.array([3.2, 0.6, 7.0])
    d = np.array([[0, 0, -1.0], [0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
    P = surface_points(C, d)
    assert np.allclose(P, [[3.2, 0.6, 0], [3.2, 0, 7.0], [court.WIDTH, 0.6, 7.0],
                           [3.2, 0.6, court.LENGTH], [3.2, 6.0, 7.0]])


def test_warping_a_moving_view_cancels_the_background():
    lens = lenses()[0]
    a = from_center_ypr((4.0, 0.62, 7.0), 5.0, -1.0, 0.5)
    b = from_center_ypr((4.05, 0.62, 6.97), 6.5, -1.0, 0.5)     # 6 cm and 1.5 deg later
    ia, ib = render(lens, *a), render(lens, *b)
    mask = evidence.vignette_mask([ia]) > 0
    warped, valid = Warper(lens).warp(ib, a, b, mask)
    diff = lambda x: np.abs(ia.astype(int) - x.astype(int)).max(2)
    m = mask & valid
    before, after = np.mean(diff(ib)[m] > 20), np.mean(diff(warped)[m] > 20)
    assert before > 0.03                               # unwarped: lines and wall edges differ
    assert after < before / 10                         # warped: almost nothing left


def test_finds_and_places_a_ball_flying_past_a_moving_robot():
    """A dark 4 cm ball crossing in front of the robot while the robot drives and turns."""
    ls = lenses()
    frames = []
    for k in range(40):
        pose = from_center_ypr((4.0 + 0.004 * k, 0.62, 7.0 - 0.002 * k), 5.0 + 0.15 * k, -1.0, 0.5)
        ball = np.array([1.5 + 0.06 * k, 1.0 + 0.02 * k, 3.0 + 0.01 * k])
        imgs = []
        for c in (0, 1):
            Rc, tc = RIG.cam(c, *pose)
            img = render(ls[c], Rc, tc)
            uv, ok = ls[c].project_cam(ball[None] @ Rc.T + tc)
            r = max(2, int(round(ls[c].K[0, 0] * 0.02 / np.linalg.norm(ball - (-Rc.T @ tc)))))
            cv2.circle(img, tuple(np.round(uv[0]).astype(int)), r, (25, 25, 25), -1, cv2.LINE_AA)
            imgs.append(img)
        frames.append((imgs, pose, ball))
    finder = BallFinder(ls, RIG, [evidence.vignette_mask([frames[0][0][c]]) for c in (0, 1)])
    errs = []
    for k in range(6, 34):
        window = {o: (frames[k + o][0], frames[k + o][1]) for o in (0, *finder.offsets())
                  if 0 <= k + o < len(frames)}
        out, _ = finder.step(k, window)
        if out is not None:
            errs.append(np.linalg.norm(np.array(out["X"]) - frames[k][2]))
    assert len(errs) >= 20                              # found nearly every frame once confirmed
    assert np.median(errs) < 0.05

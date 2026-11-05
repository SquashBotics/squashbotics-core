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


def test_a_ball_held_still_stays_out_of_the_background():
    """The robot drives for 5 s; the last half second a ball is held still in front of it. The
    nearby frames all show the ball, the keyframes from 1-4 s ago don't."""
    from courtloc import ball as B
    ls = lenses()
    ball = np.array([2.5, 1.0, 3.5])
    pose_at = lambda k: from_center_ypr((4.0 + 0.0004 * k, 0.62, 7.0 - 0.0003 * k), 5.0 + 0.003 * k, -1.0, 0.5)
    k_now, k_ball = int(5 * B.FPS), int(4.5 * B.FPS)

    def frame(k):
        imgs = []
        for c in (0, 1):
            Rc, tc = RIG.cam(c, *pose_at(k))
            img = render(ls[c], Rc, tc)
            if k >= k_ball:
                uv, _ = ls[c].project_cam(ball[None] @ Rc.T + tc)
                cv2.circle(img, tuple(np.round(uv[0]).astype(int)), 5, (25, 25, 25), -1, cv2.LINE_AA)
            imgs.append(img)
        return imgs

    finder = BallFinder(ls, RIG, [evidence.vignette_mask([frame(0)[c]]) for c in (0, 1)])
    for k in range(0, k_now, B.KEY_EVERY):             # only keyframe pairs need to be seen
        finder.step(k, {0: (frame(k), pose_at(k))})
    cur = RIG.cam(0, *pose_at(k_now))
    bg, ok = finder._key_background(0, k_now, cur)
    uv, _ = ls[0].project_cam(ball[None] @ cur[0].T + cur[1])
    u, v = np.round(uv[0]).astype(int)
    empty = render(ls[0], *cur)
    assert ok[v, u]
    assert np.abs(bg[v, u].astype(int) - empty[v, u].astype(int)).max() < 20     # court, not ball
    near = [Warper(ls[0]).warp(frame(k_now + o)[0], cur, RIG.cam(0, *pose_at(k_now + o)))[0]
            for o in B.BG if o]
    assert np.median(np.stack(near), axis=0)[v, u].max() < 60                       # the ball


def test_warping_a_box_is_the_same_as_cutting_the_warped_frame():
    lens = lenses()[0]
    a = from_center_ypr((4.0, 0.62, 7.0), 5.0, -1.0, 0.5)
    b = from_center_ypr((4.05, 0.62, 6.97), 6.5, -1.0, 0.5)
    ib = render(lens, *b)
    mask = evidence.vignette_mask([ib]) > 0
    w = Warper(lens)
    full, fvalid = w.warp(ib, a, b, mask)
    for box in [(208, 120, 336, 248), (3, 0, 131, 128), (704, 344, 960, 600)]:
        x0, y0, x1, y1 = box
        crop, valid = w.warp_box(ib, a, b, box, mask)
        assert crop.shape[:2] == (y1 - y0, x1 - x0)
        assert np.abs(crop.astype(int) - full[y0:y1, x0:x1].astype(int)).max() <= 1
        assert (valid == fvalid[y0:y1, x0:x1]).mean() > 0.999


def test_a_coarser_grid_warps_a_box_almost_the_same():
    """Live mode warps crops on an 8 px grid (the court is planes, so the warp is smooth); it
    differs only within a grid cell of the lens circle's edge, which the valid mask drops."""
    lens = lenses()[0]
    a = from_center_ypr((4.0, 0.62, 7.0), 5.0, -1.0, 0.5)
    b = from_center_ypr((4.05, 0.62, 6.97), 6.5, -1.0, 0.5)
    ib = render(lens, *b)
    mask = evidence.vignette_mask([ib]) > 0
    ib = cv2.cvtColor(ib, cv2.COLOR_BGR2GRAY)
    fine, coarse = Warper(lens), Warper(lens, grid=8)
    for box in [(208, 120, 336, 248), (3, 0, 131, 128), (704, 344, 960, 600)]:
        f, fv = fine.warp_box(ib, a, b, box, mask)
        c, cv = coarse.warp_box(ib, a, b, box, mask)
        inner = cv2.erode((fv & cv).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        d = np.abs(f.astype(int) - c.astype(int))[inner]
        assert d.size == 0 or d.max() <= 2              # (the corner box is nearly all off the lens)

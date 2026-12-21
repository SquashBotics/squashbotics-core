import cv2
import numpy as np

from courtloc import court
from courtloc.camera import rodrigues, rotvec
from courtloc.pose import center, from_center_ypr, mirror, perturb, ypr
from courtloc.survey import fill_from_mirror
from courtloc.take import pair_frames
from synth import lenses


def test_frame_is_front_left_corner_x_right_y_up_z_back():
    a, b = court.LINES["short"]
    assert np.allclose(a, [0, 0, 5.415]) and np.allclose(b, [6.4, 0, 5.415])
    a, b = court.LINES["service"]
    assert a[2] == 0 and b[2] == 0 and np.isclose(a[1], 1.755)       # on the front wall
    a, b = court.LINES["half"]
    assert np.allclose(a[[0, 1]], [3.2, 0]) and b[2] == court.LENGTH  # runs to the back wall
    assert np.isclose(court.LINES["box_right_inner"][0][0], 4.825)


def test_court_is_mirror_symmetric():
    segs = {tuple(sorted(map(tuple, np.round(v, 6)))) for v in court.LINES.values()}
    mirrored = {tuple(sorted(map(tuple, np.round(court.mirror_x(np.array(v)), 6))))
                for v in court.LINES.values()}
    assert segs == mirrored


def test_balltrack_frame_round_trip():
    X = np.array([[1.0, 2.0, 3.0], [6.4, 0, 9.75]])
    assert np.allclose(court.from_balltrack(court.to_balltrack(X)), X)
    # Front-left floor corner here is (0, LENGTH, 0) in balltrack's back-left origin frame.
    assert np.allclose(court.to_balltrack([0, 0, 0]), [0, court.LENGTH, 0])


def test_lens_matches_opencv():
    lens = lenses()[0]
    rng = np.random.default_rng(1)
    Xc = rng.uniform([-3, -2, 1], [3, 2, 8], (200, 3))
    uv, ok = lens.project_cam(Xc)
    ref, _ = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), lens.K, lens.dist)
    assert np.abs(uv[ok] - ref.reshape(-1, 2)[ok]).max() < 1e-6


def test_pose_helpers_round_trip():
    R, t = from_center_ypr((2.0, 0.6, 7.0), 33.0, -4.0, 2.0)
    assert np.allclose(center(R, t), [2.0, 0.6, 7.0])
    assert np.allclose(ypr(R), (33.0, -4.0, 2.0))
    assert np.allclose(rodrigues(rotvec(R)), R)
    Rm, tm = mirror(*mirror(R, t))
    assert np.allclose(Rm, R) and np.allclose(tm, t)
    y, p, r = ypr(mirror(R, t)[0])
    assert np.allclose((y, p, r), (-33.0, -4.0, -2.0))
    assert np.allclose(center(*mirror(R, t)), [court.WIDTH - 2.0, 0.6, 7.0])
    R2, t2 = perturb(R, t, np.zeros(6))
    assert np.allclose(R2, R) and np.allclose(t2, t)


def test_yaw_zero_faces_front_wall():
    R, t = from_center_ypr((3.2, 0.6, 8.0), 0.0)
    assert np.allclose(R[2], [0, 0, -1])                       # optical axis toward -Z
    R, t = from_center_ypr((3.2, 0.6, 8.0), 90.0)
    assert np.allclose(R[2], [1, 0, 0], atol=1e-12)            # +90 turns toward the right wall


def test_frames_pair_by_timestamp_with_drops():
    t0 = np.arange(0, 100) * 8_333_333
    t1 = np.delete(t0 + 400_000, [5, 6, 50])                   # cam1 dropped three frames
    pairs = pair_frames(t0, t1, 8_333_333 // 2)
    assert len(pairs) == 97
    assert all(abs(t1[j] - t0[i]) < 1e6 for i, j in pairs)
    assert 5 not in pairs[:, 0] and 50 not in pairs[:, 0]


def test_unsurveyed_lines_borrow_their_mirror_partners_offset():
    crt = fill_from_mirror(court.Court({"box_right_inner": -0.036, "box_right_back": 0.051,
                                        "service": 0.024}))
    # The left box inner line moves toward the half line too: +X where the right one went -X.
    assert crt.offsets["box_left_inner"] == 0.036
    assert crt.offsets["box_left_back"] == 0.051
    assert crt.mirrored == {"box_left_inner": "box_right_inner", "box_left_back": "box_right_back"}
    assert "side_out_left" not in crt.offsets          # neither side surveyed: stays regulation
    a, _ = crt.lines["box_left_inner"]
    b, _ = crt.lines["box_right_inner"]
    assert np.isclose(a[0] + b[0], court.WIDTH)          # still mirror images of each other
    assert court.Court.from_dict(crt.to_dict()).mirrored == crt.mirrored

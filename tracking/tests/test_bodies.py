import numpy as np
import pytest

from balltrack.bodies import (BODY_FACTOR, FOOT_FACTOR, LOOSE_FACTOR, RACKET_FACTOR, Scene, ball_factor,
                              body_capsules, build_scene, capsule_distance, figures, match_people)
from balltrack.players import FramePlayers, Person, Racket

JOINTS = {0: (0, 0, 1.70), 1: (-0.04, 0, 1.73), 2: (0.04, 0, 1.73), 3: (-0.08, 0, 1.70),
          4: (0.08, 0, 1.70), 5: (-0.2, 0, 1.45), 6: (0.2, 0, 1.45), 7: (-0.25, 0, 1.15),
          8: (0.25, 0, 1.15), 9: (-0.25, 0.1, 0.90), 10: (0.3, 0.2, 0.95), 11: (-0.12, 0, 0.95),
          12: (0.12, 0, 0.95), 13: (-0.12, 0, 0.50), 14: (0.12, 0, 0.50), 15: (-0.12, 0, 0.08),
          16: (0.12, 0, 0.08)}


def standing(x, y):
    return np.array([np.add(JOINTS[i], (x, y, 0.0)) for i in range(17)])


def seen(cam, X, conf=0.9):
    uv = cam.project(X)
    return Person([*uv.min(0).tolist(), *uv.max(0).tolist()], [[u, v, conf] for u, v in uv])


def _uv(cams, X):
    return {c: cams[c].project(np.asarray(X)[None])[0] for c in ("cam0", "cam1")}


def test_match_people_pairs_same_person_and_rejects_other(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    A, B = standing(2.0, 6.0), standing(4.5, 7.5)
    m = match_people([seen(c0, A), seen(c0, B)], [seen(c1, B), seen(c1, A)], c0, c1)
    assert sorted((i, j) for i, j, _ in m) == [(0, 1), (1, 0)]
    joints = {i: X for i, _, X in m}
    assert np.nanmax(np.abs(joints[0] - A)) < 1e-3


def test_body_capsules_cover_shoe_not_distant_point():
    caps = body_capsules(standing(3.0, 6.0))
    assert capsule_distance(np.array([2.88, 6.05, 0.03]), caps) < 0          # on the shoe
    assert capsule_distance(np.array([3.0, 7.6, 1.0]), caps) > 1.0            # 1.6 m away
    assert capsule_distance(np.array([0.0, 0.0, 0.0]), []) == np.inf


def _scene_with_player(cams, rackets=()):
    c0, c1 = cams["cam0"], cams["cam1"]
    P = standing(3.0, 6.0)
    fp0 = FramePlayers([seen(c0, P)], [r[0] for r in rackets])
    fp1 = FramePlayers([seen(c1, P)], [r[1] for r in rackets])
    return build_scene(fp0, fp1, c0, c1), P


def test_ball_factor_levels(synth_cams):
    scene, P = _scene_with_player(synth_cams)
    knee = P[13]
    assert ball_factor(scene, knee, _uv(synth_cams, knee)) == pytest.approx(BODY_FACTOR)
    far = np.array([5.5, 8.0, 1.5])
    assert ball_factor(scene, far, _uv(synth_cams, far)) == 1.0
    mid = P[14] + np.array([0.12 + 0.27, 0, 0])          # 0.27 m from the shin's surface
    f = ball_factor(scene, mid, _uv(synth_cams, mid))
    assert BODY_FACTOR < f < 1.0


def test_ball_in_front_of_player_is_not_penalised(synth_cams):
    """Between the cameras and the player: overlaps them in 2D, but 1.5 m away in 3D."""
    scene, P = _scene_with_player(synth_cams)
    c0 = synth_cams["cam0"]
    X = c0.center() + 0.7 * (P[11] - c0.center())       # on the ray to the hip, well in front
    assert np.linalg.norm(X - P[11]) > 1.0
    assert ball_factor(scene, X, _uv(synth_cams, X)) == 1.0


def test_racket_near_wrist_gets_racket_factor(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    P = standing(3.0, 6.0)
    R = P[10] + np.array([0.35, 0.25, 0.25])            # racket head beyond the right wrist
    box = lambda cam: [*(cam.project(R[None])[0] - 8).tolist(), *(cam.project(R[None])[0] + 8).tolist()]
    scene = build_scene(FramePlayers([seen(c0, P)], [Racket(box(c0), 0.6)]),
                        FramePlayers([seen(c1, P)], [Racket(box(c1), 0.6)]), c0, c1)
    assert len(scene.rackets) == 1
    tip = R + 0.1 * (R - P[10]) / np.linalg.norm(R - P[10])
    assert ball_factor(scene, tip, _uv(synth_cams, tip)) == pytest.approx(RACKET_FACTOR)


def test_loose_person_2d_fallback(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    X = np.array([2.5, 6.0, 1.3])
    u, v = c0.project(X[None])[0]
    square = [[u - 30, v - 30], [u + 30, v - 30], [u + 30, v + 30], [u - 30, v + 30]]
    loose = Person([u - 30, v - 30, u + 30, v + 30], [[0.0, 0.0, 0.0]] * 17, square)
    scene = build_scene(FramePlayers([loose], []), FramePlayers([], []), c0, c1)
    assert ball_factor(scene, X, _uv(synth_cams, X)) == LOOSE_FACTOR
    Y = np.array([5.0, 8.5, 2.5])
    assert ball_factor(scene, Y, _uv(synth_cams, Y)) == 1.0


def test_empty_scene_is_neutral(synth_cams):
    scene = build_scene(FramePlayers(), FramePlayers(), synth_cams["cam0"], synth_cams["cam1"])
    X = np.array([3.0, 6.0, 1.0])
    assert scene == Scene([], [], {"cam0": [], "cam1": []})
    assert ball_factor(scene, X, _uv(synth_cams, X)) == 1.0


def test_shoes_get_a_third_of_the_body_factor(synth_cams):
    scene, P = _scene_with_player(synth_cams)
    shoe = P[15] + np.array([0.0, 0.06, -0.05])          # just in front of the ankle, near the floor
    assert FOOT_FACTOR == pytest.approx(1e-4)
    assert ball_factor(scene, shoe, _uv(synth_cams, shoe)) == pytest.approx(FOOT_FACTOR)
    knee = P[13]                                            # the rest of the body is unchanged
    assert ball_factor(scene, knee, _uv(synth_cams, knee)) == pytest.approx(BODY_FACTOR)


def test_shoe_caught_in_2d_even_when_stereo_depth_is_wrong(synth_cams):
    """Heel in one view + toe in the other passes stereo but lands ~0.7 m off in depth.
    Being next to an ankle in BOTH images must still mark it as a shoe."""
    scene, P = _scene_with_player(synth_cams)
    shoe = P[15] + np.array([0.0, 0.06, -0.05])
    c0 = synth_cams["cam0"]
    ray = (shoe - c0.center()) / np.linalg.norm(shoe - c0.center())
    wrong = shoe + 0.7 * ray                                    # mis-triangulated along the view ray
    assert ball_factor(scene, wrong, _uv(synth_cams, shoe)) == pytest.approx(FOOT_FACTOR)


def test_2d_shoe_rule_ignores_ball_far_in_front(synth_cams):
    """Overlapping the shoe in both images but 2 m nearer the cameras: a real ball, not a shoe."""
    scene, P = _scene_with_player(synth_cams)
    shoe = P[15] + np.array([0.0, 0.06, -0.05])
    c0 = synth_cams["cam0"]
    near = c0.center() + 0.55 * (shoe - c0.center())          # ~2.7 m in front of the foot
    assert ball_factor(scene, near, _uv(synth_cams, shoe)) == 1.0


def test_figures_give_3d_joints_and_racket_from_wrist(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    P = standing(3.0, 6.0)
    R = P[10] + np.array([0.35, 0.25, 0.25])
    box = lambda cam: [*(cam.project(R[None])[0] - 8).tolist(), *(cam.project(R[None])[0] + 8).tolist()]
    people, rackets = figures(FramePlayers([seen(c0, P)], [Racket(box(c0), 0.6)]),
                              FramePlayers([seen(c1, P)], [Racket(box(c1), 0.6)]), c0, c1)
    assert len(people) == 1 and np.nanmax(np.abs(people[0] - P)) < 1e-3
    (a, b), = rackets
    assert np.allclose(a, P[10], atol=1e-3) and np.linalg.norm(b - R) < 0.2

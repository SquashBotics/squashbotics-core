import numpy as np
import pytest

from courtloc import evidence
from courtloc.court import Court
from courtloc.fit import View, fit_pose
from courtloc.pose import angle_deg, center, from_center_ypr
from courtloc.search import global_search, mirror_check
from courtloc.survey import survey
from synth import RED, RIG, lenses, render, stereo

POSE = dict(C=(5.14, 0.62, 8.48), yaw=2.8)       # where the robot sat on 2026-10-16
NOMINAL = dict(height=0.62, pitch=-1.0, roll=0.5)


def views(imgs, corners=True):
    return [View(l, evidence.line_evidence(im), evidence.vignette_mask([im]),
                 evidence.grey(im) if corners else None)
            for l, im in zip(lenses(), imgs)]


def err(f, R, t):
    return np.linalg.norm(center(f.R, f.t) - center(R, t)), angle_deg(f.R, R)


def test_recovers_a_known_pose_from_a_rough_seed():
    R, t, imgs = stereo(**POSE)
    seed = from_center_ypr((5.4, 0.55, 8.2), 7.0, 1.0)
    f = fit_pose(views(imgs), RIG, *seed)
    d, a = err(f, R, t)
    assert f.ok and d < 0.01 and a < 0.2
    assert f.rms_px < 0.6 and f.support > 0.9


def test_line_colour_plays_no_part():
    """Lesson 1: lines are told apart by geometry. Painting every line red, or only the half
    line red, gives the same pose as painting only the box lines red."""
    R, t, base = stereo(**POSE)
    seed = from_center_ypr((5.3, 0.6, 8.3), 5.0)
    ref = fit_pose(views(base), RIG, *seed)
    for colors in ({n: RED for n in ("half", "short", "service", "tin", "front_out")},
                   {"half": RED, "box_right_inner": (60, 60, 60), "box_right_back": (60, 60, 60)}):
        _, _, imgs = stereo(**POSE, colors=colors)
        f = fit_pose(views(imgs), RIG, *seed)
        assert np.linalg.norm(center(f.R, f.t) - center(ref.R, ref.t)) < 0.003


def test_red_box_line_is_never_taken_for_a_missing_half_line():
    """Lesson 1, the failure that happened: with the half-court line not visible, the red box
    line beside it must not be fitted as the half line (that puts the robot 1.6 m out)."""
    R, t, imgs = stereo(**POSE, hide=("half",))
    fits = global_search(views(imgs), RIG, height=0.62, pitches=(-1.0,))
    d, a = err(fits[0], R, t)
    assert d < 0.02 and a < 0.3
    assert fits[0].lines.get("half", 0) <= 3        # only at the T, where it meets the short line
    assert fits[0].lines.get("box_right_inner", 0) > 10


def test_global_search_finds_the_pose_and_the_mirror_fits_clearly_worse():
    """Lesson 2: mirrored fits are clearly worse; the check stays in anyway."""
    R, t, imgs = stereo(**POSE)
    vs = views(imgs)
    fits = global_search(vs, RIG, height=0.62, pitches=(-1.0,))
    d, a = err(fits[0], R, t)
    assert d < 0.02 and a < 0.3
    m, ratio, same = mirror_check(vs, RIG, fits[0])
    assert not same and ratio > 1.5
    assert center(m.R, m.t)[0] < 3.2 < center(fits[0].R, fits[0].t)[0]   # it tried the other side


@pytest.mark.parametrize("floor", [None, dict(NOMINAL, sigma_h=0.015, sigma_deg=1.0)])
def test_floor_prior_does_not_bias_a_well_constrained_fit(floor):
    R, t, imgs = stereo(**POSE, pitch=-1.0, roll=0.5)
    f = fit_pose(views(imgs), RIG, *from_center_ypr((5.3, 0.6, 8.3), 5.0), floor=floor)
    d, a = err(f, R, t)
    assert d < 0.01 and a < 0.2


def test_survey_recovers_where_a_court_was_actually_painted():
    """The court is painted off regulation; fitting the regulation court biases the pose,
    the survey finds the offsets, and with them the pose is right again."""
    true = Court({"service": 0.03, "tin": -0.02, "half": 0.025, "short": -0.015})
    poses = [((5.14, 0.62, 8.48), 2.8), ((4.75, 0.62, 6.1), -13.6), ((3.9, 0.62, 6.7), -60.0),
             ((2.0, 0.62, 7.5), 20.0), ((4.5, 0.62, 7.1), 30.0)]
    frames = []
    ls = lenses()
    for C, yaw in poses:
        R, t = from_center_ypr(C, yaw, -1.0, 0.5)
        imgs = [render(ls[k], *RIG.cam(k, R, t), court=true) for k in (0, 1)]
        frames.append((views(imgs), R, t))
    crt, counts, _ = survey([(v, *from_center_ypr(np.add(C, (0.05, 0, -0.05)), y + 1.0, -1.0, 0.5))
                             for (v, _, _), (C, y) in zip(frames, poses)], RIG, log=lambda s: None,
                             min_samples=50)
    for name, off in true.offsets.items():
        assert crt.offsets[name] == pytest.approx(off, abs=0.006), name
    for name in ("front_out", "box_right_back"):
        assert abs(crt.offsets.get(name, 0.0)) < 0.006, name

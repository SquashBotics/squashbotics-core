import numpy as np
import pytest

from courtloc import court, evidence
from courtloc.track import Gates, Tracker
from synth import RIG, lenses, stereo

NOMINAL = dict(height=0.62, pitch=-1.0, roll=0.5)
FPS = 120.0
ALL = tuple(court.NAMES)


def path(k):
    """Robot drives right and turns right at 60 deg/s from where it sat on 2026-10-16."""
    return (4.75 + 0.01 * k, 0.62, 6.1 + 0.004 * k), -13.6 + 0.5 * k


@pytest.fixture(scope="module")
def drive():
    """60 frames of the drive; frames 20-39 have no lines in view (e.g. facing a bare wall)."""
    out = []
    for k in range(60):
        C, yaw = path(k)
        R, t, imgs = stereo(C, yaw, pitch=-1.0, roll=0.5, hide=ALL if 20 <= k < 40 else ())
        out.append((k, R, t, imgs))
    return out


def tracker(first_imgs, corners=True):
    masks = [evidence.vignette_mask([im]) for im in first_imgs]
    return Tracker(lenses(), RIG, masks, NOMINAL, Gates(lost_after=15), corners=corners)


def test_tracks_a_moving_turning_robot_frame_to_frame(drive):
    trk = tracker(drive[0][3])
    recs = [trk.step(k, k / FPS, imgs) for k, _, _, imgs in drive[:20]]
    assert recs[0].mode == "search" and all(r.mode == "track" for r in recs[1:])
    assert all(r.ok for r in recs), [r.flags for r in recs if not r.ok]
    # Facing the front wall only the right side-out line pins X, so X is the loosest axis.
    e = [np.linalg.norm(np.array(r.xyz) - RIG.midpoint(R, t)) for r, (_, R, t, _) in zip(recs, drive)]
    assert np.median(e) < 0.008 and max(e) < 0.02
    assert recs[-1].yaw == pytest.approx(-13.6 + 0.5 * 19, abs=0.2)


def test_flags_frames_without_lines_and_recovers_when_they_return(drive):
    trk = tracker(drive[0][3])
    recs = [trk.step(k, k / FPS, imgs) for k, _, _, imgs in drive]
    blind = recs[20:40]
    assert not any(r.ok for r in blind)                       # every blind frame is flagged
    assert all(r.flags for r in blind)
    # A blind frame never becomes the seed; after lost_after hard failures the pose is dropped.
    assert [r.mode for r in blind].count("lost") == 1
    assert blind[14].mode == "lost"
    assert all(r.mode in ("recover", "search") for r in blind[15:])
    # Lines back in view: tracking resumes at the right place within a couple of frames.
    back = recs[40:]
    first_ok = next(i for i, r in enumerate(back) if r.ok)
    assert first_ok <= 2
    # The frame found by a cold search is a little looser; tracking tightens it at once.
    for i, (r, (_, R, t, _)) in enumerate(zip(back[first_ok:], drive[40 + first_ok:])):
        tol = 0.03 if i == 0 else 0.01
        assert r.ok and np.linalg.norm(np.array(r.xyz) - RIG.midpoint(R, t)) < tol


X_PINNING = ("side_out_left", "side_out_right", "half", "box_left_inner", "box_right_inner")


def _after_five(drive, corners=True, **render):
    trk = tracker(drive[0][3], corners)
    for k, _, _, imgs in drive[:5]:
        trk.step(k, k / FPS, imgs)
    C, yaw = path(5)
    R, t, imgs = stereo(C, yaw, pitch=-1.0, roll=0.5, hide=X_PINNING, **render)
    return trk.step(5, 5 / FPS, imgs), RIG.midpoint(R, t)


def test_lines_all_parallel_to_one_axis_never_pass(drive):
    """Facing the front wall with the side-out lines hidden (say a player stands there) and no
    wall corners to use, every feature left runs across the court: sideways position is free.
    That frame must be flagged, not reported with a made-up X."""
    r, _ = _after_five(drive, corners=False)
    assert not r.ok and "weak_geometry" in r.flags


def test_wall_corners_pin_sideways_position(drive):
    """The same view with the walls visible: the front corners (vertical brightness steps) pin
    X, so the frame passes with the right position."""
    r, truth = _after_five(drive)
    assert r.ok, r.flags
    assert r.lines.get("corner_front_left", 0) + r.lines.get("corner_front_right", 0) >= 8
    assert np.linalg.norm(np.array(r.xyz) - truth) < 0.02

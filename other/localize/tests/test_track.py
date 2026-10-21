import numpy as np
import pytest

from courtloc import court, evidence
from courtloc.pose import center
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


def tracker(first_imgs):
    masks = [evidence.vignette_mask([im]) for im in first_imgs]
    return Tracker(lenses(), RIG, masks, NOMINAL, Gates(lost_after=15))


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


def test_lines_all_parallel_to_one_axis_never_pass(drive):
    """Facing the front wall with the side-out lines hidden (say a player stands there), every
    line left runs across the court: sideways position is free. That frame must be flagged,
    not reported with a made-up X."""
    trk = tracker(drive[0][3])
    for k, _, _, imgs in drive[:5]:
        trk.step(k, k / FPS, imgs)
    C, yaw = path(5)
    _, _, imgs = stereo(C, yaw, pitch=-1.0, roll=0.5,
                        hide=("side_out_left", "side_out_right", "half", "box_left_inner",
                              "box_right_inner"))
    r = trk.step(5, 5 / FPS, imgs)
    assert not r.ok and "weak_geometry" in r.flags


def test_a_pose_that_teleports_is_never_accepted(drive):
    """Frame 10 swapped for a view from 1.5 m away: a fit there either fails or jumps; either
    way it's flagged and the next real frame tracks on from the old pose."""
    trk = tracker(drive[0][3])
    for k, _, _, imgs in drive[:10]:
        trk.step(k, k / FPS, imgs)
    C, yaw = path(10)
    _, _, far = stereo((C[0] - 1.5, C[1], C[2] + 1.0), yaw - 25, pitch=-1.0, roll=0.5)
    r = trk.step(10, 10 / FPS, far)
    assert not r.ok and r.flags
    k, R, t, imgs = drive[11]
    r = trk.step(11, 11 / FPS, imgs)
    assert r.ok and np.linalg.norm(np.array(r.xyz) - RIG.midpoint(R, t)) < 0.01

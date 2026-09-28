import json
import subprocess

import cv2
import numpy as np
import pytest

from balltrack.calib.commands import calib_frames
from balltrack.calib.frames import read_frame_at
from balltrack.cli import main
from balltrack.take import Take
from conftest import make_video


def _define(take_dir, **segs):
    (take_dir / "track").mkdir(exist_ok=True)
    (take_dir / "track" / "segments.json").write_text(
        json.dumps({k: {"t0": a, "t1": b} for k, (a, b) in segs.items()}))


def test_segment_outputs_live_under_segment_dir(fake_take):
    _define(fake_take, B=(63.0, 307.0))
    t = Take(fake_take, segment="B")
    assert t.calib_dir == fake_take / "track" / "B" / "calib" and t.calib_dir.is_dir()
    assert t.cameras_path == fake_take / "track" / "B" / "cameras.json"
    assert t.time_range() == (63.0, 307.0)


def test_unknown_segment_lists_defined_ones(fake_take):
    _define(fake_take, B=(63.0, 307.0))
    with pytest.raises(ValueError, match=r"unknown segment 'Q'.*\['B'\]"):
        Take(fake_take, segment="Q")


def test_no_segment_keeps_whole_take_layout(fake_take):
    make_video(fake_take / "cam0_synced.mkv", seconds=2.0)
    make_video(fake_take / "cam1_synced.mkv", seconds=3.0)
    t = Take(fake_take)
    assert t.calib_dir == fake_take / "track" / "calib"
    t0, t1 = t.time_range()
    assert t0 == 0.0 and t1 == pytest.approx(2.0, abs=0.1)     # shorter of the two


def _two_view_video(path, tmp):
    """3 s of one still, then 3 s of a visibly different (flipped) still."""
    a, b = tmp / "a.png", tmp / "b.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=960x600",
                    "-frames:v", "1", str(a)], check=True)
    cv2.imwrite(str(b), cv2.flip(cv2.imread(str(a)), 1))
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-loop", "1", "-framerate", "30", "-t", "3", "-i", str(a),
                    "-loop", "1", "-framerate", "30", "-t", "3", "-i", str(b),
                    "-filter_complex", "[0][1]concat=n=2:v=1", "-c:v", "mjpeg", "-q:v", "3",
                    str(path)], check=True)


def test_calib_frames_uses_only_the_segment(fake_take, tmp_path):
    for cam in ("cam0", "cam1"):
        _two_view_video(fake_take / f"{cam}_synced.mkv", tmp_path)
    _define(fake_take, late=(3.5, 5.9))
    rep = calib_frames(Take(fake_take, segment="late"), n=6)
    for cam in ("cam0", "cam1"):
        assert not rep[cam]["moved"]
        med = cv2.imread(str(Take(fake_take, segment="late").median_path(cam)))
        late = read_frame_at(fake_take / f"{cam}_synced.mkv", 4.5)
        assert np.mean(np.abs(med.astype(int) - late)) < 5


def test_cli_segment_flag(fake_take, capsys):
    _define(fake_take, B=(63.0, 307.0))
    assert main(["calib-solve", str(fake_take), "--segment", "B"]) == 1
    assert "cam0: 0 landmarks" in capsys.readouterr().err
    assert (fake_take / "track" / "B" / "calib").is_dir()
    assert main(["calib-solve", str(fake_take), "--segment", "Q"]) == 1
    assert "unknown segment" in capsys.readouterr().err

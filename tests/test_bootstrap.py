import json

import numpy as np
import pytest

from balltrack.cli import main
from balltrack.detect.bootstrap import CLIP_LEN, bootstrap, neighbours, sample_clips
from balltrack.take import Take
from conftest import make_video


def test_sample_clips_spread_split_and_deterministic():
    k0, k1 = 1000, 29000
    clips = sample_clips(k0, k1, 2000, seed=3)
    assert len(clips) == 2000 // CLIP_LEN
    val_start = k0 + round((k1 - k0) * 0.85)
    for c in clips:
        assert c["pairs"] == list(range(c["start"], c["start"] + CLIP_LEN))
        assert k0 <= c["start"] and c["pairs"][-1] < k1
        assert c["split"] == ("val" if c["start"] >= val_start else "train")
        assert not (c["start"] < val_start <= c["pairs"][-1])       # no straddling
    starts = [c["start"] for c in clips]
    assert starts == sorted(starts)
    assert 0.10 <= sum(c["split"] == "val" for c in clips) / len(clips) <= 0.20
    assert sample_clips(k0, k1, 2000, seed=3) == clips


def test_sample_clips_rejects_tiny_range():
    with pytest.raises(ValueError, match="shorter than one clip"):
        sample_clips(0, 10, 100)


def test_neighbours_at_edges():
    assert neighbours(50, 100) == (48, 52)
    assert neighbours(0, 100) == (4, 2)
    assert neighbours(99, 100) == (97, 95)
    p, q = neighbours(1, 100)
    assert p != 1 and q != 1


def test_bootstrap_finds_synthetic_ball(stereo_take):
    take_dir, truth = stereo_take
    rep = bootstrap(Take(take_dir), n_frames=16, seed=0, workers=2)
    assert rep["clips"] == 1 and rep["frames"] == 16
    lab = Take(take_dir).labels_dir
    clips = json.loads((lab / "frames.json").read_text())["clips"]
    sugg = json.loads((lab / "suggestions.json").read_text())
    good = 0
    for k in clips[0]["pairs"]:
        s = sugg[str(k)]["stereo"]
        if s and all(np.linalg.norm(np.array(s[c]) - truth[c][k]) < 1.0 for c in ("cam0", "cam1")):
            good += 1
    assert good >= 12, good
    assert rep["with_stereo"] >= good


def test_bootstrap_refuses_mismatched_frame_counts(stereo_take):
    take_dir, _ = stereo_take
    make_video(take_dir / "cam1_synced.mkv", seconds=1.0)          # 30 frames vs 48
    with pytest.raises(ValueError, match="frame counts differ"):
        bootstrap(Take(take_dir), n_frames=16)


def test_cli_bootstrap(stereo_take, capsys):
    take_dir, _ = stereo_take
    assert main(["bootstrap", str(take_dir), "--n", "16"]) == 0
    assert "stereo suggestions" in capsys.readouterr().out

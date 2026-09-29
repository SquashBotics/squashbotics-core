import json

import numpy as np
import pytest

from balltrack.cli import main
from balltrack.detect.run import detect_range, evaluate_players, teleports
from balltrack.players import FramePlayers
from balltrack.take import Take


def test_teleports_counts_only_big_consecutive_jumps():
    s = {0: {"X": [1, 1, 1]}, 1: {"X": [1.2, 1, 1]}, 2: {"X": [4, 1, 1]}, 3: None,
         4: {"X": [9, 9, 9]}, 5: {"X": [9, 9, 9.5]}}
    assert teleports(s) == 1          # 1->2 only; 2->4 isn't consecutive, 4->5 is small


class NoPlayers:
    def detect(self, frame):
        return FramePlayers()


def test_detect_range_resumes(stereo_take):
    take_dir, _ = stereo_take
    calls = []
    scorer = lambda P: (calls.append(len(P)), np.full(len(P), 0.9, np.float32))[1]
    out = Take(take_dir).out_dir / "det.json"
    r1 = detect_range(Take(take_dir), first=10, scorer=scorer, detector=NoPlayers(), step=5,
                      out=out, progress=lambda *a: None)
    assert sorted(r1) == list(range(10)) and json.loads(out.read_text())["k1"] == 10
    n = len(calls)
    r2 = detect_range(Take(take_dir), first=20, scorer=scorer, detector=NoPlayers(), step=5,
                      out=out, progress=lambda *a: None)
    assert sorted(r2) == list(range(20))
    assert len(calls) - n == n                    # the 10 new pairs cost what the first 10 did: nothing redone
    assert sum(v is not None for v in r2.values()) >= 10
    assert set(json.loads(out.read_text())["pairs"]) == {str(k) for k in range(20)}


def test_evaluate_players_needs_labelled_clips(stereo_take):
    take_dir, _ = stereo_take
    from balltrack.detect.bootstrap import bootstrap
    bootstrap(Take(take_dir), n_frames=16, workers=2)
    with pytest.raises(ValueError, match="need at least"):
        evaluate_players(Take(take_dir), detector=NoPlayers())


def test_cli_detect_without_reranker(stereo_take, capsys):
    take_dir, _ = stereo_take
    assert main(["detect", str(take_dir), "--first", "5"]) == 1
    assert "run rerank first" in capsys.readouterr().err


def test_image_jumps():
    from balltrack.detect.run import image_jumps
    s = {0: {"cam0": [0, 0], "cam1": [0, 0]}, 1: {"cam0": [10, 0], "cam1": [0, 0]},
         2: {"cam0": [200, 0], "cam1": [0, 0]}, 3: None, 4: {"cam0": [0, 0], "cam1": [0, 0]}}
    assert image_jumps(s) == 1


def test_cli_track_needs_pairs(stereo_take, capsys):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    (t.out_dir / "detections.json").write_text(json.dumps({"k0": 0, "k1": 2, "stereo": {"0": None, "1": None}}))
    assert main(["track", str(take_dir)]) == 1
    assert "re-run detect" in capsys.readouterr().err

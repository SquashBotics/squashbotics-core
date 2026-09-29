import numpy as np
import pytest

from balltrack.players import POSE_WEIGHTS, FramePlayers, Person, Racket, players_for
from balltrack.take import Take
from conftest import make_video


def _fp():
    return FramePlayers([Person([1.0, 2.0, 30.0, 90.0], [[5.0, 6.0, 0.9]] * 17,
                                [[1.0, 2.0], [30.0, 2.0], [30.0, 90.0]])],
                        [Racket([40.0, 10.0, 60.0, 30.0], 0.6, None)])


def test_frameplayers_json_roundtrip():
    fp = _fp()
    assert FramePlayers.from_json(fp.to_json()) == fp
    assert FramePlayers.from_json(FramePlayers().to_json()) == FramePlayers()


class CountingDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        assert frame.shape == (600, 960, 3)
        self.calls += 1
        return _fp()


def test_players_for_caches_and_only_runs_missing(fake_take):
    for cam in ("cam0", "cam1"):
        make_video(fake_take / f"{cam}_synced.mkv", seconds=1.0)
    t = Take(fake_take)
    det = CountingDetector()
    got = players_for(t, "cam0", [0, 1, 2], det)
    assert det.calls == 3 and got[2] == _fp()
    assert (fake_take / "track" / "players" / "cam0.json").is_file()
    players_for(Take(fake_take), "cam0", [1, 2, 3, 4], det)
    assert det.calls == 5                      # only 3 and 4 were new


@pytest.mark.skipif(not POSE_WEIGHTS.is_file(), reason="YOLO weights not downloaded")
def test_ultralytics_adapter_runs_on_blank_frame():
    pytest.importorskip("ultralytics")
    from balltrack.players import UltralyticsPlayers
    fp = UltralyticsPlayers(device="cpu").detect(np.full((600, 960, 3), 170, np.uint8))
    assert isinstance(fp, FramePlayers) and fp.people == []

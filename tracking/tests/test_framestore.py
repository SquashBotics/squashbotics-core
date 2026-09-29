import numpy as np
import pytest

from balltrack import framestore
from balltrack.calib.frames import read_frame_at
from balltrack.framestore import FrameStore
from conftest import make_video


def test_index_and_random_access(tmp_path):
    v = tmp_path / "v.mkv"
    make_video(v, seconds=2.0)
    fs = FrameStore(v)
    assert len(fs) == 60
    assert fs.jpeg(0)[:2] == b"\xff\xd8" and fs.jpeg(59)[-2:] == b"\xff\xd9"
    ref = read_frame_at(v, 10 / 30)
    assert np.mean(np.abs(fs.frame(10).astype(int) - ref)) < 2
    assert fs.t(30) == pytest.approx(1.0, abs=0.02)
    assert fs.index_at(1.0) == 30 and fs.index_at(99.0) == 59 and fs.index_at(-1) == 0


def test_out_of_range_raises(tmp_path):
    v = tmp_path / "v.mkv"
    make_video(v, seconds=1.0)
    fs = FrameStore(v)
    with pytest.raises(IndexError):
        fs.jpeg(len(fs))


def test_cache_reused_then_invalidated(tmp_path, monkeypatch):
    v, cache = tmp_path / "v.mkv", tmp_path / "cache" / "v_index.npz"
    make_video(v, seconds=1.0)
    FrameStore(v, cache)
    assert cache.is_file()

    def boom(_):
        raise AssertionError("index rebuilt")
    monkeypatch.setattr(framestore, "_build_index", boom)
    assert len(FrameStore(v, cache)) == 30              # served from cache
    make_video(v, seconds=2.0)                          # video changed
    monkeypatch.undo()
    assert len(FrameStore(v, cache)) == 60

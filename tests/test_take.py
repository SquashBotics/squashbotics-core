import pytest

from balltrack.take import CAMS, Take


def test_paths_and_serials(fake_take):
    t = Take(fake_take)
    assert t.video("cam1") == fake_take / "cam1_synced.mkv"
    assert t.serial("cam0") == "305972320"
    assert t.calib_dir == fake_take / "track" / "calib" and t.calib_dir.is_dir()
    assert t.cameras_path == fake_take / "track" / "cameras.json"
    K, dist = t.intrinsics("cam1")
    assert K[0, 0] == pytest.approx(369.0121882413) and dist.shape == (8,)


def test_missing_video_names_the_file(fake_take):
    (fake_take / "cam1_synced.mkv").unlink()
    with pytest.raises(FileNotFoundError, match="cam1_synced.mkv"):
        Take(fake_take)


def test_clicks_default_and_roundtrip(fake_take):
    t = Take(fake_take)
    assert t.load_clicks() == {c: {} for c in CAMS}
    t.save_clicks({"cam0": {"T": [100.5, 200.25]}, "cam1": {}})
    assert Take(fake_take).load_clicks()["cam0"]["T"] == [100.5, 200.25]

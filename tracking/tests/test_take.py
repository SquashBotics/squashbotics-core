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


import json as _json

from conftest import make_video


def test_cameras_missing_says_run_calib_solve(fake_take):
    with pytest.raises(FileNotFoundError, match="run calib-solve first"):
        Take(fake_take).cameras()


def test_pair_range_for_segment_and_labels_dir(fake_take):
    for cam in CAMS:
        make_video(fake_take / f"{cam}_synced.mkv", seconds=2.0)
    (fake_take / "track").mkdir(exist_ok=True)
    (fake_take / "track" / "segments.json").write_text(_json.dumps({"S": {"t0": 0.5, "t1": 1.5}}))
    t = Take(fake_take, segment="S")
    assert t.pair_range() == (15, 45)
    assert t.labels_dir == fake_take / "track" / "S" / "labels" and t.labels_dir.is_dir()
    assert t.frames("cam0") is t.frames("cam0")
    assert (fake_take / "track" / "cache" / "cam0_index.npz").is_file()


def test_pair_times_from_synced_frames_csv(fake_take):
    import numpy as np
    rows = ["pair,cam0_frame,cam1_frame,cam0_ns,cam1_ns,dt_ms,mid_ns",
            "0,1,0,1000000000,1002000000,2.0,1001000000",
            "1,2,1,1008772000,1006772000,-2.0,1007772000"]
    (fake_take / "synced_frames.csv").write_text("\n".join(rows) + "\n")
    t = Take(fake_take).pair_times()
    assert np.allclose(t["cam0"], [1.0, 1.008772]) and np.allclose(t["cam1"], [1.002, 1.006772])
    assert np.allclose(t["mid"], [1.001, 1.007772])


def test_pair_times_fall_back_to_video_pts(fake_take):
    import numpy as np
    for cam in CAMS:
        make_video(fake_take / f"{cam}_synced.mkv", seconds=0.5)
    take = Take(fake_take)
    t = take.pair_times()
    fs = take.frames("cam0")
    expect = np.array([fs.t(k) for k in range(len(fs))])
    for c in ("cam0", "cam1", "mid"):
        assert np.allclose(t[c], expect)

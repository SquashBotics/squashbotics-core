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
    assert len(calls) - n == 2 * 10               # only the 10 new pairs x 2 cameras were scored
    assert sum(v is not None for v in r2.values()) >= 10
    assert set(json.loads(out.read_text())["pairs"]) == {str(k) for k in range(20)}


def test_evaluate_players_needs_labelled_clips(stereo_take):
    take_dir, _ = stereo_take
    from balltrack.detect.bootstrap import bootstrap
    bootstrap(Take(take_dir), n_frames=16, workers=2)
    with pytest.raises(ValueError, match="need at least"):
        evaluate_players(Take(take_dir), detector=NoPlayers())


def test_cli_detect_uses_the_network_by_default(stereo_take, capsys):
    take_dir, _ = stereo_take
    assert main(["detect", str(take_dir), "--first", "5"]) == 1
    assert "run train-detector first" in capsys.readouterr().err


def test_cli_detect_rules_without_reranker(stereo_take, capsys):
    take_dir, _ = stereo_take
    assert main(["detect", str(take_dir), "--first", "5", "--rules"]) == 1
    assert "run rerank first" in capsys.readouterr().err


def test_image_jumps():
    from balltrack.detect.run import image_jumps
    s = {0: {"cam0": [0, 0], "cam1": [0, 0]}, 1: {"cam0": [10, 0], "cam1": [0, 0]},
         2: {"cam0": [200, 0], "cam1": [0, 0]}, 3: None, 4: {"cam0": [0, 0], "cam1": [0, 0]}}
    assert image_jumps(s) == 1


def test_cli_track_needs_pairs(stereo_take, capsys):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    (t.out_dir / "detections_net.json").write_text(json.dumps({"k0": 0, "k1": 2, "stereo": {"0": None, "1": None}}))
    assert main(["track", str(take_dir)]) == 1
    assert "re-run detect" in capsys.readouterr().err


def test_suggest_with_net(stereo_take):
    """With a network in place of motion candidates, pairing + output still work."""
    take_dir, truth = stereo_take
    from balltrack.detect.bootstrap import suggest

    def net_for(k):                     # stands in for the trained network: called cam0 then cam1
        cams = iter(["cam0", "cam1"])
        class Net:
            def detect(self, *args, **kw):
                u, v = truth[next(cams)][k]
                return [(float(u), float(v), 0.95), (5.0, 5.0, 0.2)]
        return Net()

    t = Take(take_dir)
    for k in (10, 20, 30):
        s = suggest(t, [k], net=net_for(k), workers=1)[k]["stereo"]
        assert s and all(np.hypot(*(np.array(s[c]) - truth[c][k])) < 1e-6 for c in ("cam0", "cam1"))


def test_suggest_with_net_uses_its_own_threshold(stereo_take):
    """The network's correct peaks score ~0.2-0.5 (its junk ~0.06); a product threshold sized for
    re-ranker probabilities (0.25) would throw most of them away."""
    take_dir, truth = stereo_take
    from balltrack.detect.bootstrap import suggest

    def net_for(k):
        cams = iter(["cam0", "cam1"])
        class Net:
            def detect(self, *args, **kw):
                u, v = truth[next(cams)][k]
                return [(float(u), float(v), 0.3)]
        return Net()

    s = suggest(Take(take_dir), [12], net=net_for(12), workers=1)[12]["stereo"]
    assert s is not None


def test_cli_track_reports_the_file_it_wrote(stereo_take, capsys):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    (t.out_dir / "detections_net.json").write_text(json.dumps(
        {"k0": 0, "k1": 3, "stereo": {"0": None, "1": None, "2": None}, "pairs": {"0": [], "1": [], "2": []}}))
    assert main(["track", str(take_dir), "--input", "detections_net"]) == 0
    assert (t.out_dir / "tracked_net.json").is_file()
    assert capsys.readouterr().out.strip().endswith("tracked_net.json")


def test_cli_track_defaults_to_the_network_and_reports_stability(stereo_take, capsys):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    (t.out_dir / "detections_net.json").write_text(json.dumps(
        {"k0": 0, "k1": 3, "stereo": {"0": None, "1": None, "2": None}, "pairs": {"0": [], "1": [], "2": []}}))
    assert main(["track", str(take_dir)]) == 0
    assert (t.out_dir / "tracked_net.json").is_file()
    assert "jumps per minute" in capsys.readouterr().out


def test_stability_separates_one_frame_excursions():
    from balltrack.detect.run import stability
    g = lambda u, p: {"cam0": [u, 100.0], "cam1": [u, 100.0], "p": p}
    s = {k: g(100 + 2 * k, 0.3) for k in range(114)}        # one minute... of 114 frames, smooth
    s[50] = g(600, 0.05)                                     # one frame on a shoe, low confidence
    r = stability(s, fps=114)
    assert r["jumps"] == 2 and r["excursions"] == 1          # out and back
    assert r["jumps_per_min"] == pytest.approx(2 * 60.0)     # the clip is 1 s long
    assert r["p_excursion"] == pytest.approx(0.05) and r["p_normal"] == pytest.approx(0.3)
    assert stability({0: None, 1: None})["excursions"] == 0


def test_track_uses_the_settings_of_the_detector_that_made_the_file(stereo_take):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    weak = lambda k: [{"cam0": [100.0 + 10 * k, 300.0], "cam1": [105.0 + 10 * k, 300.0],
                       "X": [1.0, 1.0, 1.0], "value": 0.05}]           # a ball at network scale
    doc = lambda det: {"k0": 0, "k1": 20, "stereo": {str(k): None for k in range(20)},
                       "pairs": {str(k): weak(k) for k in range(20)}, **({"detector": det} if det else {})}
    for name, det, tracked in (("detections_net", None, True), ("detections", None, False),
                               ("detections", "net", True), ("detections_net", "rules", False)):
        (t.out_dir / f"{name}.json").write_text(json.dumps(doc(det)))
        assert main(["track", str(take_dir), "--input", name]) == 0
        out = json.loads((t.out_dir / name.replace("detections", "tracked")).with_suffix(".json").read_text())
        assert any(v is not None for v in out["stereo"].values()) == tracked, (name, det)


def test_detect_range_records_the_detector(stereo_take):
    take_dir, _ = stereo_take
    out = Take(take_dir).out_dir / "det.json"
    detect_range(Take(take_dir), first=3, scorer=lambda P: np.full(len(P), 0.9, np.float32),
                 detector=NoPlayers(), out=out, progress=lambda *a: None)
    assert json.loads(out.read_text())["detector"] == "rules"


def test_detect_range_saves_each_cameras_top_peaks(stereo_take):
    take_dir, _ = stereo_take
    out = Take(take_dir).out_dir / "det.json"
    detect_range(Take(take_dir), first=4, scorer=lambda P: np.full(len(P), 0.9, np.float32),
                 detector=NoPlayers(), out=out, progress=lambda *a: None)
    cams = json.loads(out.read_text())["cams"]
    assert set(cams) == {str(k) for k in range(4)}
    for v in cams.values():
        assert set(v) == {"cam0", "cam1"} and all(len(v[c]) <= 3 for c in v)
        assert all(len(p) == 3 for c in v for p in v[c])        # u, v, score

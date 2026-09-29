import subprocess

import numpy as np

from balltrack.detect.run import detect_range
from balltrack.players import FramePlayers, Person
from balltrack.take import Take
from balltrack.viz.render import (PANEL, PLAYER_COLOURS, SURFACE_COLOURS, VCAM, assign_colours, draw_figures,
                                  draw_fit_camera, draw_fit_court, render)


def test_render_writes_video_with_all_frames(stereo_take):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    det = t.out_dir / "det.json"
    detect_range(t, first=12, scorer=lambda P: np.full(len(P), 0.9, np.float32),
                 use_players=False, out=det, progress=lambda *a: None)
    fp = FramePlayers([Person([100, 100, 200, 400], [[150, 150 + 10 * j, 0.9] for j in range(17)],
                              [[100, 100], [200, 100], [200, 400], [100, 400]])], [])
    out = render(t, det, t.out_dir / "v.mp4", players={c: {k: fp for k in range(12)} for c in ("cam0", "cam1")})
    w, fps, n = _probe(out)
    assert int(w) == 3 * 960                                   # cam0 | cam1 | 3D court
    # QuickTime plays > ~60 fps video as slow motion: every 2nd frame at 57 fps, still real time
    assert fps == "57/1" and int(n) == 6
    w, fps, n = _probe(render(t, det, t.out_dir / "all.mp4", all_frames=True))
    assert fps == "114/1" and int(n) == 12


def _probe(path):
    return subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                           "-show_entries", "stream=width,r_frame_rate,nb_read_frames", "-of", "csv=p=0",
                           str(path)], capture_output=True, text=True, check=True).stdout.strip().split(",")


def test_draw_figures_draws_stickman_and_racket_on_the_court_panel():
    from test_bodies import standing
    P = standing(3.0, 5.0)
    blank = np.zeros((PANEL[1], PANEL[0], 3), np.uint8)
    m = blank.copy()
    draw_figures(m, [P], [(P[10], P[10] + np.array([0.3, 0.3, 0.3]))])
    assert m.any(axis=2).sum() > 300                              # a visible figure, not a speck
    m2 = blank.copy()
    draw_figures(m2, [P], [])
    assert (m != m2).any()                                        # the racket adds pixels
    draw_figures(blank, [np.full((17, 3), np.nan)], [])           # unknown joints: no crash, nothing drawn
    assert not blank.any()



def test_player_colours_follow_players_when_detection_order_swaps():
    from test_bodies import standing
    A, B, last = standing(2.0, 4.0), standing(4.5, 7.0), {}
    first = assign_colours([A, B], last)
    assert sorted(first) == sorted(PLAYER_COLOURS)
    swapped = assign_colours([standing(4.4, 7.1), standing(2.1, 4.0)], last)
    assert swapped == first[::-1]


def test_wild_joints_are_not_drawn():
    from test_bodies import standing
    P = standing(3.0, 5.0)
    wild, hidden = P.copy(), P.copy()
    wild[10] = [3.0, -8.0, 0.5]                    # bad triangulation: far outside the court
    wild[9] = P[9] + [0.0, 1.5, 0.0]               # inside the court but a 1.5 m forearm
    hidden[[9, 10]] = np.nan
    a, b = (np.zeros((PANEL[1], PANEL[0], 3), np.uint8) for _ in range(2))
    draw_figures(a, [wild], [])
    draw_figures(b, [hidden], [])
    assert (a == b).all()



def _fit_frames(n=12):
    X = lambda k: [1.0 + 0.3 * k, 5.0 + 0.3 * k, 1.0 + 0.05 * k]
    return {str(k): {"X": X(k), "v": [30.0, 30.0, 5.0], "speed_kmh": 154.0,
                     "source": "arc" if k == 5 else "stereo", "flight": 0} for k in range(n)}


def test_draw_fit_court_draws_arc_ball_and_impact_cross():
    m = np.zeros((PANEL[1], PANEL[0], 3), np.uint8)
    arc = [np.array(v["X"]) for v in _fit_frames().values()]
    imp = {"X": [3.0, 9.73, 2.0], "surface": "front"}
    draw_fit_court(m, arc, raw=[a + 0.3 for a in arc], entry=_fit_frames()["11"], impacts=[imp])
    u, v = (int(x) for x in np.round(VCAM.project(np.array([imp["X"]]))[0]))
    patch = m[v - 3:v + 4, u - 3:u + 4].reshape(-1, 3)
    assert any(tuple(p) == SURFACE_COLOURS["front"] for p in patch)
    assert (m == (0, 255, 0)).all(axis=2).sum() > 20                   # the ball


def test_draw_fit_camera_rings_the_fitted_ball_dimmer_when_only_the_arc_saw_it(stereo_take):
    take_dir, _ = stereo_take
    cam = Take(take_dir).cameras()["cam0"]
    fr = _fit_frames()
    arc = [np.array(v["X"]) for v in fr.values()]
    seen, filled = (np.zeros((600, 960, 3), np.uint8) for _ in range(2))
    draw_fit_camera(seen, cam, arc, fr["4"])
    draw_fit_camera(filled, cam, arc, fr["5"] | {"X": fr["4"]["X"]})
    assert seen.sum() > filled.sum() > 0


def test_render_with_a_fit_writes_three_panels_at_57fps(stereo_take):
    import json
    take_dir, _ = stereo_take
    t = Take(take_dir)
    det = t.out_dir / "det.json"
    detect_range(t, first=12, scorer=lambda P: np.full(len(P), 0.9, np.float32),
                 use_players=False, out=det, progress=lambda *a: None)
    fit = {"frames": _fit_frames(), "impacts": [{"t": 0.1, "X": [3.0, 9.73, 2.0], "surface": "front"}]}
    w, fps, n = _probe(render(t, det, t.out_dir / "f.mp4", fit=fit))
    assert int(w) == 3 * 960 and fps == "57/1" and int(n) == 6


def test_cli_render_fit_needs_the_fitted_file(stereo_take, capsys):
    import json
    from balltrack.cli import main
    take_dir, _ = stereo_take
    t = Take(take_dir)
    (t.out_dir / "tracked_net.json").write_text(json.dumps({"k0": 0, "k1": 2, "stereo": {}}))
    assert main(["render", str(take_dir), "--fit"]) == 1
    assert "run fit first" in capsys.readouterr().err

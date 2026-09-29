import subprocess

import numpy as np

from balltrack.detect.run import detect_range
from balltrack.players import FramePlayers, Person
from balltrack.take import Take
from balltrack.viz.render import PANEL, PLAYER_COLOURS, assign_colours, draw_figures, render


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

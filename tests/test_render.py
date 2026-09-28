import subprocess

import numpy as np

from balltrack.detect.run import detect_range
from balltrack.players import FramePlayers, Person
from balltrack.take import Take
from balltrack.viz.render import render


def test_render_writes_video_with_all_frames(stereo_take):
    take_dir, _ = stereo_take
    t = Take(take_dir)
    det = t.out_dir / "det.json"
    detect_range(t, first=12, scorer=lambda P: np.full(len(P), 0.9, np.float32),
                 use_players=False, out=det, progress=lambda *a: None)
    fp = FramePlayers([Person([100, 100, 200, 400], [[150, 150 + 10 * j, 0.9] for j in range(17)],
                              [[100, 100], [200, 100], [200, 400], [100, 400]])], [])
    out = render(t, det, t.out_dir / "v.mp4", players={c: {k: fp for k in range(12)} for c in ("cam0", "cam1")})
    n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(out)],
                       capture_output=True, text=True, check=True).stdout.strip()
    assert int(n) == 12

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from test_detect import ball, scene  # noqa: E402

from follow.app import annotate, run  # noqa: E402


class FakeCam:
    """Frames of a ball that starts small (far) and is then brought nearer, then removed."""

    def __init__(self):
        bg = scene(7)
        near = [30 + 15 * i / 11 for i in range(12)]              # brought nearer over ~0.4 s
        self.frames = [ball(bg.copy(), 640, 360, 30) for _ in range(12)] + \
                      [ball(bg.copy(), 640, 360, d) for d in near] + [bg.copy() for _ in range(15)]
        self.i = 0

    def read(self):
        if self.i >= len(self.frames):
            return False, None
        self.i += 1
        return True, self.frames[self.i - 1]


def test_run_sets_the_target_then_backs_off_when_the_ball_comes_closer_then_stops():
    # keys: set the target once the ball is found (frame 6), nothing else
    keys = {6: ord("t")}
    log = run(FakeCam(), show=False, keys=lambda i: keys.get(i, -1), clock=lambda i: i / 30)
    cmds = [e["cmd"] for e in log]
    assert all(c == (0, 0, 0) for c in cmds[:6])                  # no target yet
    assert cmds[10] == (0, 0, 0)                                  # at the target size: hold
    assert cmds[22][1] < 0                                        # ball bigger (nearer): back off
    assert cmds[-1] == (0, 0, 0)                                  # ball gone: stop
    assert any(e["found"] for e in log) and not log[-1]["found"]


def test_annotate_draws_on_a_copy():
    f = scene(8)
    out = annotate(f, None, None, None, (0, 0, 0), 30, 12.0)
    assert out.shape == f.shape and (out != f).any() and not (f != scene(8)).any()

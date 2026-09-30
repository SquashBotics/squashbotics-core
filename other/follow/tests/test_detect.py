import cv2
import numpy as np
import pytest

from follow.detect import Tracker, candidates

H, W = 720, 1280


def scene(seed=0):
    """Cluttered grey background: panels, lines and noise, like a lab."""
    rng = np.random.default_rng(seed)
    f = np.full((H, W, 3), 170, np.uint8)
    for _ in range(25):
        x, y = rng.integers(0, W), rng.integers(0, H)
        cv2.rectangle(f, (int(x), int(y)), (int(x + rng.integers(40, 300)), int(y + rng.integers(40, 200))),
                      [int(v) for v in rng.integers(90, 230, 3)], -1)
    for _ in range(15):
        cv2.line(f, tuple(int(v) for v in rng.integers(0, [W, H])), tuple(int(v) for v in rng.integers(0, [W, H])),
                 [int(v) for v in rng.integers(60, 200, 3)], int(rng.integers(1, 4)))
    return np.clip(f + rng.normal(0, 6, f.shape), 0, 255).astype(np.uint8)


def ball(f, cx, cy, d):
    """A dark squash ball with soft shading and a small highlight."""
    cv2.circle(f, (int(cx), int(cy)), int(d / 2), (35, 35, 38), -1, cv2.LINE_AA)
    cv2.circle(f, (int(cx - d / 6), int(cy - d / 6)), max(1, int(d / 10)), (80, 80, 85), -1, cv2.LINE_AA)
    return f


def square(f, cx, cy, d):
    cv2.rectangle(f, (int(cx - d / 2), int(cy - d / 2)), (int(cx + d / 2), int(cy + d / 2)), (35, 35, 38), -1)
    return f


def ellipse(f, cx, cy, d):
    cv2.ellipse(f, (int(cx), int(cy)), (int(d / 2), int(d / 4)), 0, 0, 360, (35, 35, 38), -1)
    return f


@pytest.mark.parametrize("d", [12, 24, 48, 90])
def test_ball_found_with_its_size(d):
    f = ball(scene(d), 700, 380, d)
    c = candidates(f)
    assert c, "nothing found"
    best = c[0]
    assert abs(best.cx - 700) < 3 and abs(best.cy - 380) < 3
    assert abs(best.d - d) / d < 0.10


def test_square_and_ellipse_are_not_balls():
    f = ellipse(square(scene(1), 300, 300, 40), 900, 300, 60)
    assert all(abs(c.cx - 300) > 30 and abs(c.cx - 900) > 40 for c in candidates(f))
    f = ball(f, 600, 500, 40)
    assert abs(candidates(f)[0].cx - 600) < 3


def _run(tr, frames):
    return [tr.update(f) for f in frames]


def test_reacquires_after_being_hidden():
    bg = scene(2)
    tr = Tracker()
    out = _run(tr, [ball(bg.copy(), 500 + 3 * i, 360, 40) for i in range(10)])
    assert out[-1] is not None and tr.mode == "follow"
    hidden = _run(tr, [bg.copy() for _ in range(20)])
    assert hidden[-1] is None and tr.mode == "acquire"
    back = _run(tr, [ball(bg.copy(), 800, 300, 40) for _ in range(5)])
    assert back[-1] is not None and abs(back[-1].cx - 800) < 3


def test_follow_ignores_a_second_ball_far_away():
    bg = scene(3)
    tr = Tracker()
    _run(tr, [ball(bg.copy(), 400, 360, 40) for _ in range(8)])
    out = _run(tr, [ball(ball(bg.copy(), 400 + 2 * i, 360, 40), 1100, 200, 40) for i in range(10)])
    assert all(o is not None and abs(o.cx - (400 + 2 * i)) < 6 for i, o in enumerate(out))


def test_size_is_smoothed():
    bg = scene(4)
    tr = Tracker()
    ds = [40, 41, 39, 60, 40, 40]                  # one frame's size glitch (fingers)
    out = _run(tr, [ball(bg.copy(), 600, 360, d) for d in ds])
    assert abs(out[-1].d - 40) < 3


def test_a_dark_cable_across_the_ball_does_not_hide_it():
    f = scene(5)
    cv2.line(f, (400, 350), (1000, 400), (50, 50, 50), 5)          # e.g. a cable hanging in view
    f = ball(f, 700, 375, 30)
    c = candidates(f)
    assert c and abs(c[0].cx - 700) < 3 and abs(c[0].d - 30) / 30 < 0.10


def test_real_photo_ball_on_a_red_court_line():
    """A real squash ball sitting on a red line with a shadow under it (user's photo)."""
    from pathlib import Path
    f = cv2.imread(str(Path(__file__).parent / "data" / "real_ball_on_line.jpg"))
    c = candidates(f)
    assert c, "nothing found"
    assert abs(c[0].cx - 215) < 6 and abs(c[0].cy - 112) < 6
    assert 40 < c[0].d < 56


def test_a_very_cluttered_frame_is_searched_fast_and_the_ball_still_found():
    import time
    rng = np.random.default_rng(9)
    f = scene(9)
    for _ in range(250):                           # lots of dark junk: knobs, text, shadows
        x, y, s = int(rng.integers(0, W)), int(rng.integers(0, H)), int(rng.integers(6, 40))
        if rng.random() < 0.5:
            cv2.rectangle(f, (x, y), (x + s, y + int(s * rng.uniform(0.3, 2))), (40, 40, 40), -1)
        else:
            cv2.ellipse(f, (x, y), (s, max(3, s // 3)), float(rng.uniform(0, 180)), 0, 360, (40, 40, 40), -1)
    f = ball(f, 640, 360, 36)
    candidates(f)                                  # warm-up
    t = time.perf_counter()
    c = candidates(f)
    ms = 1000 * (time.perf_counter() - t)
    assert ms < 60, f"{ms:.0f} ms"
    assert any(abs(k.cx - 640) < 3 and abs(k.cy - 360) < 3 for k in c)

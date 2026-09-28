import cv2
import numpy as np

from balltrack.detect.motion import motion_candidates, valid_mask

BG = 180


def _frames(dot_xs, dot_y=300, dot_val=40, player_x=None, extra=None):
    """Three frames on a flat background with a moving dot, optional textured 'player'."""
    rng = np.random.default_rng(0)
    texture = rng.integers(0, 120, (150, 80)).astype(np.uint8)
    out = []
    for i, x in enumerate(dot_xs):
        f = np.full((600, 960), BG, np.uint8)
        cv2.circle(f, (x, dot_y), 2, dot_val, -1)
        if player_x is not None:
            px = player_x + 10 * i
            f[250:400, px:px + 80] = texture
        if extra is not None:
            ex, ey, ev = extra[i]
            cv2.circle(f, (ex, ey), 2, ev, -1)
        out.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    return out


def _bg():
    return np.full((600, 960, 3), BG, np.uint8)


def test_finds_moving_dark_dot():
    p, c, n = _frames([100, 200, 300])
    cands = motion_candidates(p, c, n, _bg())
    assert len(cands) == 1
    u, v, score = cands[0]
    assert abs(u - 200) < 0.5 and abs(v - 300) < 0.5 and score > 0


def test_static_frames_give_nothing():
    p, c, n = _frames([200, 200, 200])
    assert motion_candidates(p, c, n, _bg()) == []


def test_ignores_dot_next_to_player_and_bright_dots():
    # dot 8 px left of the moving player's edge; a bright moving dot elsewhere
    p, c, n = _frames([592, 592 - 1, 592 - 2], player_x=590,
                      extra=[(100, 100, 250), (200, 100, 250), (300, 100, 250)])
    p2, c2, n2 = _frames([150, 250, 350], player_x=590)   # control: far dot still found
    assert motion_candidates(p, c, n, _bg()) == []
    found = motion_candidates(p2, c2, n2, _bg())
    assert len(found) == 1 and abs(found[0][0] - 250) < 0.5


def test_mask_excludes_region():
    p, c, n = _frames([100, 200, 300])
    mask = np.ones((600, 960), bool)
    mask[:, :250] = False
    assert motion_candidates(p, c, n, _bg(), mask=mask) == []
    vign = np.zeros((600, 960, 3), np.uint8)
    cv2.circle(vign, (480, 300), 280, (170, 170, 170), -1)
    vm = valid_mask(vign)
    assert vm[300, 480] and not vm[5, 5]


def test_ignores_dot_next_to_untextured_player():
    """A plain-coloured player shows no three-frame motion inside its body, only at its
    edges; it must still be recognised (it differs from the background) and excluded."""
    def frames(dot_xs, player=True):
        out = []
        for i, x in enumerate(dot_xs):
            f = np.full((600, 960), BG, np.uint8)
            cv2.circle(f, (x, 300), 2, 40, -1)
            if player:
                px = 600 + 10 * i
                f[250:400, px:px + 80] = 70           # uniform grey body
            out.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        return out
    # body spans x 610..690 in the middle frame; the dot's centre is 13 px from it
    assert motion_candidates(*frames([590, 597, 604]), _bg()) == []
    found = motion_candidates(*frames([150, 250, 350]), _bg())
    assert len(found) == 1 and abs(found[0][0] - 250) < 0.5


def test_rejects_thin_racket_arcs_but_keeps_motion_streaks():
    def frames(draw):
        out = []
        for i in range(3):
            f = np.full((600, 960), BG, np.uint8)
            draw(f, i)
            out.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        return out
    # a racket frame fragment: thin dark arc sweeping across the view
    arc = lambda f, i: cv2.ellipse(f, (300 + 60 * i, 300), (30, 22), 0, 180, 300, 60, 2)
    assert motion_candidates(*frames(arc), _bg()) == []
    # a fast ball blurred into a short streak (about 3:1) must survive
    streak = lambda f, i: cv2.ellipse(f, (300 + 40 * i, 300), (6, 2), 0, 0, 360, 40, -1)
    found = motion_candidates(*frames(streak), _bg())
    assert len(found) == 1 and abs(found[0][0] - 340) < 0.5


def test_player_exclusion_can_be_turned_off():
    """With a learned re-ranker downstream, balls near players must stay candidates."""
    def frames(dot_xs):
        out = []
        for i, x in enumerate(dot_xs):
            f = np.full((600, 960), BG, np.uint8)
            cv2.circle(f, (x, 300), 2, 40, -1)
            f[250:400, 600 + 10 * i:680 + 10 * i] = 70
            out.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        return out
    fr = frames([590, 597, 604])
    assert motion_candidates(*fr, _bg()) == []
    found = motion_candidates(*fr, _bg(), exclude_players=False, k=30)
    assert any(abs(u - 597) < 0.5 and abs(v - 300) < 0.5 for u, v, _ in found)

"""Ball candidates from three-frame differencing: small, dark, moving blobs away from players.

A pixel counts as moving in `cur` only if it differs from BOTH neighbours, which removes the
ghost a moving object leaves at its old and new positions. Players move too, and their
differences fragment into many small blobs, so moving regions are first closed into
people-sized components and everything near those is excluded.
"""
import cv2
import numpy as np

DIFF_THRESH = 20      # grey levels
MIN_AREA, MAX_AREA = 2, 250
PLAYER_AREA = 400     # closed moving regions at least this big are people / rackets
PLAYER_MARGIN = 15    # px excluded around them
MIN_DARK = 8          # the ball must be this much darker than the background median


def valid_mask(background, thresh=60):
    """True inside the lens circle (the vignette corners are near-black in the median)."""
    g = cv2.GaussianBlur(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), (0, 0), 5)
    return g > thresh


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)


def motion_candidates(prev, cur, nxt, background, mask=None, k=3):
    """Up to k (u, v, score) ball candidates in `cur`, best (strongest motion) first."""
    gp, gc, gn, gb = _gray(prev), _gray(cur), _gray(nxt), _gray(background)
    d = np.minimum(np.abs(gc - gp), np.abs(gc - gn))
    moving = d > DIFF_THRESH
    if mask is not None:
        moving &= mask
    m = moving.astype(np.uint8)

    ell = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(9))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    big = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= PLAYER_AREA])
    near_player = cv2.dilate(big.astype(np.uint8), ell(2 * PLAYER_MARGIN + 1)) > 0

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not MIN_AREA <= area <= MAX_AREA:
            continue
        sel = lab[y:y + h, x:x + w] == i
        ys, xs = np.nonzero(sel)
        wts = d[y:y + h, x:x + w][sel].astype(float)
        u = x + float((xs * wts).sum() / wts.sum())
        v = y + float((ys * wts).sum() / wts.sum())
        if near_player[int(round(v)), int(round(u))]:
            continue
        dark = float(gb[y:y + h, x:x + w][sel].mean() - gc[y:y + h, x:x + w][sel].mean())
        if dark < MIN_DARK:
            continue
        out.append((u, v, float(wts.mean())))
    out.sort(key=lambda c: -c[2])
    return out[:k]

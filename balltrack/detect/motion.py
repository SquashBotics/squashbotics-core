"""Ball candidates from three-frame differencing: small, dark, moving blobs away from players.

A pixel counts as moving in `cur` only if it differs from BOTH neighbours, which removes the
ghost a moving object leaves at its old and new positions. Players move too, but a plain shirt
shows motion only along its edges, which fragment into ball-sized blobs. So people are found
by how they differ from the empty-court background median instead: those foreground regions
(and any large moving region) are closed into people-sized components, and every candidate
near one is excluded. Racket frames survive that (their strings barely differ from the
background), but their fragments are long thin arcs, so blobs more elongated than
MAX_ELONGATION are dropped too.
"""
import cv2
import numpy as np

DIFF_THRESH = 20      # grey levels
MIN_AREA, MAX_AREA = 2, 250
PLAYER_AREA = 400     # closed moving regions at least this big are people / rackets
PLAYER_MARGIN = 15    # px excluded around them
MIN_DARK = 8          # the ball must be this much darker than the background median
FG_THRESH = 30        # grey levels from the background median that count as foreground
MAX_ELONGATION = 4.0  # blob length/width; a blurred fast ball stays under it, racket arcs don't


def valid_mask(background, thresh=60):
    """True inside the lens circle (the vignette corners are near-black in the median)."""
    g = cv2.GaussianBlur(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), (0, 0), 5)
    return g > thresh


def neighbours(k, n, step=2):
    """Frames to difference against: k±step, mirrored to one side at the ends of the video."""
    p, q = k - step, k + step
    if p < 0:
        p = min(k + 2 * step, n - 1)
    if q > n - 1:
        q = max(k - 2 * step, 0)
    return p, q


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)


def _elongation(xs, ys):
    """sqrt of the pixel-covariance eigenvalue ratio (1 = round); pixel size sets a floor."""
    if len(xs) < 3:
        return 1.0
    ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float))) + 1.0 / 12
    return float(np.sqrt(ev[1] / ev[0]))


def motion_candidates(prev, cur, nxt, background, mask=None, k=3, exclude_players=True):
    """Up to k (u, v, score) ball candidates in `cur`, best (strongest motion) first.

    exclude_players=False keeps candidates near people (for the learned re-ranker, which
    rejects player fragments itself and would otherwise never see balls near a racket).
    """
    gp, gc, gn, gb = _gray(prev), _gray(cur), _gray(nxt), _gray(background)
    d = np.minimum(np.abs(gc - gp), np.abs(gc - gn))
    moving = d > DIFF_THRESH
    if mask is not None:
        moving &= mask
    m = moving.astype(np.uint8)

    ell = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    fg = np.abs(gc - gb) > FG_THRESH
    if mask is not None:
        fg &= mask
    closed = cv2.morphologyEx((fg | moving).astype(np.uint8), cv2.MORPH_CLOSE, ell(9))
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
        if (exclude_players and near_player[int(round(v)), int(round(u))]) or _elongation(xs, ys) > MAX_ELONGATION:
            continue
        dark = float(gb[y:y + h, x:x + w][sel].mean() - gc[y:y + h, x:x + w][sel].mean())
        if dark < MIN_DARK:
            continue
        out.append((u, v, float(wts.mean())))
    out.sort(key=lambda c: -c[2])
    return out[:k]

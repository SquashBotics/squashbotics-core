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
REFINE_PAD, REFINE_REL = 6, 0.5          # refine: search this far around the blob; spot = >= REL x peak
SPLIT_PAD, SPOT_MIN_DARK, SPOT_REL, SPOT_MAX_AREA = 3, 40, 0.6, 150   # split_big dark-spot search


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


def _ell(s):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))


def _dark_centre(dark, region):
    """Darkness-weighted centre (row, col) of the dark spot holding the darkest pixel in
    `region`, or None if nothing there is darker than the background by MIN_DARK."""
    dk = np.where(region, dark, 0).astype(float)
    peak = dk.max()
    if peak < MIN_DARK:
        return None
    _, lab = cv2.connectedComponents((dk >= REFINE_REL * peak).astype(np.uint8))
    comp = lab == lab[np.unravel_index(np.argmax(dk), dk.shape)]
    ys, xs = np.nonzero(comp)
    w = dk[comp]
    return float((ys * w).sum() / w.sum()), float((xs * w).sum() / w.sum())


def motion_candidates(prev, cur, nxt, background, mask=None, k=3, exclude_players=True,
                      max_elongation=MAX_ELONGATION, refine=False, split_big=False):
    """Up to k (u, v, score) ball candidates in `cur`, best (strongest motion) first.

    Options for the learned re-ranker path (it rejects junk itself, so recall matters most):
    * exclude_players=False keeps candidates near people (balls near a racket).
    * max_elongation: allow longer blobs (a fast ball blurs into a streak).
    * refine: re-centre each candidate on its darkest spot in `cur`. A fast or slowing ball's
      motion blob is smeared or crescent-shaped, so its motion-weighted centre can be off by
      3-8 px; the ball itself is the darkest thing there.
    * split_big: inside moving blobs too big to be a ball (the ball merged with a player or
      racket), look for small dark compact spots and offer those.
    """
    gp, gc, gn, gb = _gray(prev), _gray(cur), _gray(nxt), _gray(background)
    d = np.minimum(np.abs(gc - gp), np.abs(gc - gn))
    dark = gb - gc
    moving = d > DIFF_THRESH
    if mask is not None:
        moving &= mask
    m = moving.astype(np.uint8)
    H, W = gc.shape

    fg = np.abs(gc - gb) > FG_THRESH
    if mask is not None:
        fg &= mask
    closed = cv2.morphologyEx((fg | moving).astype(np.uint8), cv2.MORPH_CLOSE, _ell(9))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    big = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= PLAYER_AREA])
    near_player = cv2.dilate(big.astype(np.uint8), _ell(2 * PLAYER_MARGIN + 1)) > 0

    def window(x, y, w, h, pad):
        return max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area > MAX_AREA and split_big:
            X0, Y0, X1, Y1 = window(x, y, w, h, SPLIT_PAD)
            region = cv2.dilate((lab[Y0:Y1, X0:X1] == i).astype(np.uint8), _ell(2 * SPLIT_PAD + 1)) > 0
            dk = np.where(region, dark[Y0:Y1, X0:X1], 0)
            thr = max(SPOT_MIN_DARK, SPOT_REL * float(dk.max()))
            ns, slab, sstats, _ = cv2.connectedComponentsWithStats((dk >= thr).astype(np.uint8), connectivity=8)
            for j in range(1, ns):
                if not MIN_AREA <= sstats[j, cv2.CC_STAT_AREA] <= SPOT_MAX_AREA:
                    continue
                ys, xs = np.nonzero(slab == j)
                if _elongation(xs, ys) > max_elongation:
                    continue
                wts = dk[ys, xs].astype(float)
                u = X0 + float((xs * wts).sum() / wts.sum())
                v = Y0 + float((ys * wts).sum() / wts.sum())
                if exclude_players and near_player[int(round(v)), int(round(u))]:
                    continue
                out.append((u, v, float(d[Y0:Y1, X0:X1][ys, xs].mean())))
            continue
        if not MIN_AREA <= area <= MAX_AREA:
            continue
        sel = lab[y:y + h, x:x + w] == i
        ys, xs = np.nonzero(sel)
        wts = d[y:y + h, x:x + w][sel].astype(float)
        u = x + float((xs * wts).sum() / wts.sum())
        v = y + float((ys * wts).sum() / wts.sum())
        if (exclude_players and near_player[int(round(v)), int(round(u))]) or _elongation(xs, ys) > max_elongation:
            continue
        if float(gb[y:y + h, x:x + w][sel].mean() - gc[y:y + h, x:x + w][sel].mean()) < MIN_DARK:
            continue
        if refine:
            X0, Y0, X1, Y1 = window(x, y, w, h, REFINE_PAD)
            region = cv2.dilate((lab[Y0:Y1, X0:X1] == i).astype(np.uint8), _ell(2 * REFINE_PAD + 1)) > 0
            c = _dark_centre(dark[Y0:Y1, X0:X1], region)
            if c is not None:
                v, u = Y0 + c[0], X0 + c[1]
        out.append((u, v, float(wts.mean())))
    out.sort(key=lambda c: -c[2])
    return out[:k]

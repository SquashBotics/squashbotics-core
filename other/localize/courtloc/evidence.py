"""Line evidence: how strongly each pixel looks like part of a thin painted line.

Colour-agnostic on purpose. A line is a thin stripe darker than its surroundings in *some*
channel: a red line is dark in green and blue, a black one in all three. The response is the
largest per-channel black top-hat, so red, black and blue lines all score the same way and a
line's identity can only come from where it is (geometry), never from its colour.
"""
import cv2
import numpy as np

KERNEL = 21           # px; wider than the widest line we fit (a 5 cm line about 0.9 m away)


def line_evidence(img, kernel=KERNEL):
    """float32 (h, w): per-pixel max over B, G, R of (local closing - pixel)."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel))
    out = None
    for c in cv2.split(img):
        th = cv2.morphologyEx(c, cv2.MORPH_BLACKHAT, k)
        out = th if out is None else cv2.max(out, th)
    return out.astype(np.float32)


def grey(img):
    """float32 grey level, lightly smoothed: what the wall-corner edges are measured on (the
    fit takes brightness differences across each corner at its sample points only)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)


def features(img):
    """Everything a fit needs from one image: (line evidence, grey image)."""
    return line_evidence(img), grey(img)


def vignette_mask(frames, thresh=45, margin=12):
    """uint8 mask of pixels inside the lens's image circle, from a few frames of one camera.

    The wide lens leaves dark corners whose rim is a strong false "line"; it's fixed to the
    camera, so a median over a handful of frames finds it regardless of what's in view.
    """
    g = np.median(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]), 0)
    g = cv2.GaussianBlur(g.astype(np.uint8), (0, 0), 4)
    m = (g > thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return cv2.erode(m, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))

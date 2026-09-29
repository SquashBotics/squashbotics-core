"""Inputs and targets for the ball heatmap network, and the labelled-image dataset."""
import cv2
import numpy as np
import torch

from ..detect.motion import neighbours, valid_mask
from ..take import CAMS

SIGMA = 1.5     # px: target Gaussian around the labelled centre
CROP = 256      # px: training crop side (full frames are used at inference)
BALL_IN_CROP = 0.8


def make_input(prev, cur, nxt, background):
    """(6, H, W) float32: frames k-2, k, k+2, background (grey, 0-1) and |k-(k-2)|, |k-(k+2)|."""
    p, c, n, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                  for f in (prev, cur, nxt, background))
    return np.stack([p, c, n, b, np.abs(c - p), np.abs(c - n)]).astype(np.float32)


def heatmap(h, w, uv, sigma=SIGMA):
    """Gaussian target (peak ~1) centred on uv = (u, v); all zeros when uv is None."""
    if uv is None:
        return np.zeros((h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.exp(-((xs - uv[0]) ** 2 + (ys - uv[1]) ** 2) / (2 * sigma ** 2)).astype(np.float32)


class LabelledImages(torch.utils.data.Dataset):
    """One item per human-labelled camera image in `pairs`:
    (input (6,s,s), target heatmap (1,s,s), positive pixel (1,s,s), valid mask (1,s,s)).
    With train=False the full frame is returned un-augmented."""

    def __init__(self, take, store, pairs, crop=CROP, train=True, seed=0):
        pairs = set(pairs)
        self.take, self.crop, self.train = take, crop, train
        self.items = [(c, k, store.get(c, k)) for c in CAMS for k in sorted(pairs)
                      if store.get(c, k) and store.get(c, k)["source"] == "human"]
        self.bg = {c: cv2.imread(str(take.median_path(c))) for c in CAMS}
        self.mask = {c: valid_mask(self.bg[c]).astype(np.float32) for c in CAMS}
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def frames(self, cam, k):
        fs = self.take.frames(cam)
        a, b = neighbours(k, len(fs))
        return fs.frame(a), fs.frame(k), fs.frame(b)

    def __getitem__(self, i):
        c, k, r = self.items[i]
        x = make_input(*self.frames(c, k), self.bg[c])
        m = self.mask[c]
        H, W = x.shape[1:]
        uv = (r["u"], r["v"]) if r["visible"] else None
        x0 = y0 = 0
        s_w, s_h = W, H
        if self.train:
            s = s_w = s_h = self.crop
            if uv is not None and self.rng.random() < BALL_IN_CROP:
                x0 = int(np.clip(uv[0] - self.rng.integers(8, s - 8), 0, W - s))
                y0 = int(np.clip(uv[1] - self.rng.integers(8, s - 8), 0, H - s))
            else:
                x0, y0 = int(self.rng.integers(0, W - s + 1)), int(self.rng.integers(0, H - s + 1))
            x, m = x[:, y0:y0 + s, x0:x0 + s].copy(), m[y0:y0 + s, x0:x0 + s].copy()
        cuv = None if uv is None else (uv[0] - x0, uv[1] - y0)
        if self.train and self.rng.random() < 0.5:           # mirror: a ball is a ball either way
            x, m = x[:, :, ::-1].copy(), m[:, ::-1].copy()
            if cuv is not None:
                cuv = (s_w - 1 - cuv[0], cuv[1])
        if self.train:                                       # lighting: same gain/offset for all frames
            a, b = self.rng.uniform(0.8, 1.2), self.rng.uniform(-0.08, 0.08)
            x[:4] = np.clip(a * x[:4] + b, 0.0, 1.0)
            x[4:] *= a
        inside = cuv is not None and 0 <= cuv[0] <= s_w - 1 and 0 <= cuv[1] <= s_h - 1
        y = heatmap(s_h, s_w, cuv if inside else None)
        pos = np.zeros((s_h, s_w), np.float32)
        if inside:
            pos[int(round(cuv[1])), int(round(cuv[0]))] = 1.0
        t = lambda a_: torch.from_numpy(np.ascontiguousarray(a_))
        return t(x), t(y)[None], t(pos)[None], t(m)[None]

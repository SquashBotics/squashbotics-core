# Trained Ball Detector (Heatmap Network) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hand-written candidate finder with a trained neural network. It sees whole
frames and outputs a heatmap of the ball's centre, so it can find faint, blurred or merged balls
and centre on them precisely. Train it on the user's labels, measure it against the current
re-ranker on held-out labelled images, and plug it into the existing pipeline (stereo pairing,
player factor, causal tracker) as a candidate source.

**Architecture:**
- **Input** (`net/data.py`): 6 channels at full resolution — frames k−2, k, k+2 and the
  background median (grey, 0–1), plus two motion channels |k−(k−2)| and |k−(k+2)|.
- **Model** (`net/model.py`): a small U-Net that outputs one heatmap logit per pixel.
- **Training** (`net/train.py`):
  - random 256-px crops (80% contain the ball), with mirror and brightness augmentation
  - CenterNet focal loss against a Gaussian target (σ 1.5 px) at the user's click
  - model selection on held-out labelled clips
- **Inference** (`net/infer.py`): runs on the full 960×600 image and returns the top-k peaks
  after non-maximum suppression, with sub-pixel refinement.
- **Integration:** `suggest(..., net=...)` uses the network's peaks and scores in place of motion
  candidates and re-ranker probabilities.

**Tech Stack:** PyTorch 2.14 (Apple GPU via MPS), NumPy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-09-28-ball-3d-tracking-design.md` §2 (2D detection:
heatmap network, no downscaling, vignette mask, top-k peaks, one model for both cameras). This
is a deliberately simpler first version: a three-frame stack with explicit motion channels
instead of TrackNetV4's learned motion attention, and trained from scratch, since the pretrained
weights are unavailable.

## Global Constraints

- **No downscaling:** training uses 256-px crops of the 960×600 frames, and inference uses the
  full frame. Both sides divide by 8.
- **One model for both cameras.** The loss ignores pixels outside the lens circle
  (`valid_mask`).
- **Labels:** human labels only (never interpolated ones). An image labelled "no ball" is a
  negative whose whole heatmap target is 0.
- **Held-out split:** labelled `val`-split clips when there are any, otherwise 6 held-out
  labelled train clips (seed 0), for model selection and reporting. Held-out clips are never
  trained on.
- **Weights:** saved to `track/<seg>/models/detector.pt`, with its metadata (epoch, metrics,
  width, threshold).
- Never `rm -rf`.

## Review Focus

1. **An image labelled "no ball"** must teach "nothing here", not crash. Covered by
   `test_dataset_negative_image_has_empty_target`.
2. **A ball near the image edge or the lens circle.** A crop must still contain it and the
   target must be correct. Covered by `test_dataset_crop_keeps_ball_and_flips_consistently`.
3. **Sub-pixel peaks and two nearby balls-or-junk** must not merge. Covered by
   `test_peaks_subpixel_and_nms`.
4. **Training with too few labels** must stop clearly. Covered by
   `test_train_needs_labels`.
5. **The pipeline with the network in place of motion candidates** must still pair and output
   guesses. Covered by `test_suggest_with_net`.

---

### Task 1: Inputs, targets, model, loss

**Files:** `balltrack/net/__init__.py`, `balltrack/net/data.py`, `balltrack/net/model.py`,
`tests/test_net.py`

#### File: tests/test_net.py
```python
import numpy as np
import pytest
import torch

from balltrack.label.store import LabelStore
from balltrack.net.data import CROP, LabelledImages, heatmap, make_input
from balltrack.net.model import IN_CH, BallUNet, focal_loss
from balltrack.take import Take


def _flat(v=180):
    return np.full((600, 960, 3), v, np.uint8)


def test_make_input_channels():
    cur = _flat()
    cur[300, 400] = 40
    x = make_input(_flat(), cur, _flat(), _flat())
    assert x.shape == (IN_CH, 600, 960) and x.dtype == np.float32
    assert x[1, 300, 400] == pytest.approx(40 / 255) and x[4, 300, 400] == pytest.approx(140 / 255)
    assert x[4].sum() == pytest.approx(140 / 255) and x[5].sum() == pytest.approx(140 / 255)


def test_heatmap_peak_at_subpixel_label():
    h = heatmap(50, 60, (20.3, 30.0))
    y, x = np.unravel_index(np.argmax(h), h.shape)
    assert (x, y) == (20, 30) and h.max() > 0.9
    assert heatmap(50, 60, None).max() == 0


def test_unet_shapes():
    out = BallUNet(width=8)(torch.zeros(2, IN_CH, 64, 96))
    assert out.shape == (2, 1, 64, 96)


def test_focal_loss_prefers_the_right_peak():
    t = torch.from_numpy(heatmap(32, 32, (10.0, 12.0)))[None, None]
    pos = torch.zeros_like(t)
    pos[0, 0, 12, 10] = 1
    mask = torch.ones_like(t)
    good, bad = torch.full_like(t, -6.0), torch.full_like(t, -6.0)
    good[0, 0, 12, 10] = 6.0
    bad[0, 0, 20, 25] = 6.0
    assert focal_loss(good, t, pos, mask) < focal_loss(bad, t, pos, mask)


def _labelled(stereo_take, frames=range(4, 20)):
    take_dir, truth = stereo_take
    t = Take(take_dir)
    st = LabelStore(t.labels_dir)
    for k in frames:
        for c in ("cam0", "cam1"):
            st.set(c, k, True, *truth[c][k])
    st.set("cam0", 30, False)
    return t, st, truth


def test_dataset_crop_keeps_ball_and_flips_consistently(stereo_take):
    t, st, truth = _labelled(stereo_take)
    ds = LabelledImages(t, st, range(4, 20), crop=128, seed=1)
    for i in range(len(ds)):
        x, y, pos, m = ds[i]
        assert x.shape == (IN_CH, 128, 128) and y.shape == pos.shape == m.shape == (1, 128, 128)
        if pos.sum() > 0:                       # ball inside the crop: its brightest target pixel is the positive
            yy, xx = np.unravel_index(int(torch.argmax(y)), (128, 128))
            assert pos[0, yy, xx] == 1
            assert x[4, yy, xx] > 0.2          # and there is motion there


def test_dataset_negative_image_has_empty_target(stereo_take):
    t, st, _ = _labelled(stereo_take)
    ds = LabelledImages(t, st, [30], crop=128)
    x, y, pos, m = ds[0]
    assert y.max() == 0 and pos.sum() == 0
```

#### File: balltrack/net/__init__.py
```python
"""The trained ball detector: a heatmap network over a short stack of frames."""
```

#### File: balltrack/net/data.py
```python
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
```

#### File: balltrack/net/model.py
```python
"""Ball heatmap network: a small U-Net over the 6-channel frame stack, predicting a per-pixel
logit that the ball's centre is there (in the middle frame)."""
import torch
from torch import nn

IN_CH = 6


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class BallUNet(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        self.width = width
        self.e1, self.e2 = _block(IN_CH, w[0]), _block(w[0], w[1])
        self.e3, self.e4 = _block(w[1], w[2]), _block(w[2], w[3])
        self.d3, self.d2, self.d1 = _block(w[3] + w[2], w[2]), _block(w[2] + w[1], w[1]), _block(w[1] + w[0], w[0])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.head = nn.Conv2d(w[0], 1, 1)
        nn.init.constant_(self.head.bias, -4.0)     # start by predicting "no ball" everywhere

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        y = self.d3(torch.cat([self.up(x4), x3], 1))
        y = self.d2(torch.cat([self.up(y), x2], 1))
        y = self.d1(torch.cat([self.up(y), x1], 1))
        return self.head(y)                          # (N, 1, H, W); H and W divisible by 8


def focal_loss(logits, target, pos, mask, alpha=2.0, beta=4.0):
    """CenterNet focal loss: `pos` marks the one centre pixel per ball; other pixels are
    negatives down-weighted by (1 - target)^beta near the ball. Normalised by #balls."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos_l = -((1 - p) ** alpha) * torch.log(p) * pos
    neg_l = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos) * mask
    return (pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1.0)
```

- [ ] Run the tests and expect FAIL (no module). Write the three files, run again, and expect
  7 passed. Commit: `feat: ball heatmap network inputs, U-Net, focal loss, labelled-image dataset`

### Task 2: Inference (peaks) + training loop + evaluation

**Files:** `balltrack/net/infer.py`, `balltrack/net/train.py`, `tests/test_net_train.py`

#### File: tests/test_net_train.py
```python
import numpy as np
import pytest
import torch

from balltrack.label.store import LabelStore
from balltrack.net.infer import NetDetector, peaks
from balltrack.net.train import evaluate_images, train_detector
from balltrack.take import Take


def test_peaks_subpixel_and_nms():
    ys, xs = np.mgrid[0:60, 0:80].astype(np.float32)
    h = 0.9 * np.exp(-((xs - 20.4) ** 2 + (ys - 30) ** 2) / 4) + 0.6 * np.exp(-((xs - 29) ** 2 + (ys - 31) ** 2) / 4)
    p = peaks(h, k=5, thr=0.1)
    assert len(p) == 2 and p[0][2] > p[1][2]
    assert abs(p[0][0] - 20.4) < 0.2 and abs(p[0][1] - 30) < 0.2
    assert peaks(np.zeros((60, 80), np.float32)) == []


def test_train_needs_labels(stereo_take):
    take_dir, _ = stereo_take
    from balltrack.detect.bootstrap import bootstrap
    bootstrap(Take(take_dir), n_frames=16, workers=2)
    with pytest.raises(ValueError, match="label more"):
        train_detector(Take(take_dir), epochs=1, progress=lambda *a: None)


def test_training_learns_a_synthetic_ball(stereo_take):
    take_dir, truth = stereo_take
    t = Take(take_dir)
    from balltrack.detect.bootstrap import bootstrap
    bootstrap(t, n_frames=32, workers=2)                    # two clips
    st = LabelStore(t.labels_dir)
    for k in range(2, 46):
        for c in ("cam0", "cam1"):
            st.set(c, k, True, *truth[c][k])
    st.save()
    torch.manual_seed(0)
    rep = train_detector(t, epochs=25, batch=8, crop=128, width=8, n_hold=1, device="cpu",
                         eval_every=25, progress=lambda *a: None)
    assert (t.out_dir / "models" / "detector.pt").is_file()
    det = NetDetector(t.out_dir / "models" / "detector.pt", device="cpu")
    acc = evaluate_images(det, t, st, range(2, 46))
    assert acc["hit3"] / acc["ball"] >= 0.7, acc
    assert rep["best"]["hit5"] >= 0
```

#### File: balltrack/net/infer.py
```python
"""Run the ball heatmap network on full frames and read out ball candidates."""
import numpy as np
import torch
import torch.nn.functional as F

from .data import make_input
from .model import BallUNet

NMS = 7          # px window for local maxima
THRESH = 0.1     # default minimum peak probability


def peaks(heat, k=5, thr=THRESH, nms=NMS):
    """Top-k local maxima (u, v, score) of a probability map, best first, each refined to
    sub-pixel precision by the probability-weighted centre of its 3x3 neighbourhood."""
    h = torch.from_numpy(np.ascontiguousarray(heat, np.float32))[None, None]
    is_max = (F.max_pool2d(h, nms, stride=1, padding=nms // 2) == h) & (h >= thr)
    ys, xs = np.nonzero(is_max[0, 0].numpy())
    order = np.argsort(-heat[ys, xs])[:k]
    out = []
    H, W = heat.shape
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        y0, y1, x0, x1 = max(y - 1, 0), min(y + 2, H), max(x - 1, 0), min(x + 2, W)
        w = heat[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y1, x0:x1]
        out.append((float((gx * w).sum() / w.sum()), float((gy * w).sum() / w.sum()), float(heat[y, x])))
    return out


class NetDetector:
    def __init__(self, path, device=None):
        d = torch.load(path, map_location="cpu", weights_only=True)
        self.model = BallUNet(width=d["width"])
        self.model.load_state_dict(d["state"])
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.thr = float(d.get("thr", THRESH))

    def heat(self, prev, cur, nxt, background, mask=None):
        x = torch.from_numpy(make_input(prev, cur, nxt, background))[None].to(self.device)
        with torch.no_grad():
            h = torch.sigmoid(self.model(x))[0, 0].float().cpu().numpy()
        return h * mask if mask is not None else h

    def detect(self, prev, cur, nxt, background, mask=None, k=5, thr=None):
        return peaks(self.heat(prev, cur, nxt, background, mask), k, self.thr if thr is None else thr)
```

#### File: balltrack/net/train.py
```python
"""Train the ball heatmap network on the user's labels, choosing the model on held-out clips."""
import json

import numpy as np
import torch

from ..label.store import LabelStore
from ..take import CAMS
from .data import CROP, LabelledImages
from .infer import THRESH, NetDetector
from .model import BallUNet, focal_loss

MIN_BALL_IMAGES = 30


def held_out(take, store, n_hold=6, seed=0):
    """(train_pairs, holdout_pairs, source): labelled val clips if any, else n_hold labelled
    train clips. Held-out clips are never trained on."""
    clips = json.loads((take.labels_dir / "frames.json").read_text())["clips"]
    lab = lambda cl: any(store.get(c, k) and store.get(c, k)["source"] == "human" for c in CAMS for k in cl["pairs"])
    val = [cl for cl in clips if cl["split"] == "val" and lab(cl)]
    train = [cl for cl in clips if cl["split"] == "train" and lab(cl)]
    if val:
        hold, src = val, "val clips"
    else:
        idx = set(np.random.default_rng(seed).choice(len(train), min(n_hold, max(len(train) - 1, 0)), replace=False).tolist())
        hold, src = [cl for i, cl in enumerate(train) if i in idx], f"{len(idx)} held-out train clips"
        train = [cl for i, cl in enumerate(train) if i not in idx]
    pairs = lambda cls: [k for cl in cls for k in cl["pairs"]]
    return pairs(train), pairs(hold), src


def evaluate_images(det, take, store, pairs, tols=(3, 5)):
    """Per labelled camera image: is the top peak on the ball (within tol px)? Any peak on a
    no-ball image counts as a false detection."""
    ds = LabelledImages(take, store, pairs, train=False)
    out = {"ball": 0, "noball": 0, "false": 0, **{f"hit{t}": 0 for t in tols}}
    for c, k, r in ds.items:
        top = det.detect(*ds.frames(c, k), ds.bg[c], ds.mask[c], k=1)
        if r["visible"]:
            out["ball"] += 1
            for t in tols:
                out[f"hit{t}"] += bool(top and np.hypot(top[0][0] - r["u"], top[0][1] - r["v"]) <= t)
        else:
            out["noball"] += 1
            out["false"] += bool(top)
    return out


def train_detector(take, epochs=40, batch=12, lr=1e-3, crop=CROP, width=24, n_hold=6, seed=0,
                   device=None, eval_every=5, progress=print):
    store = LabelStore(take.labels_dir)
    train_pairs, hold_pairs, src = held_out(take, store, n_hold, seed)
    ds = LabelledImages(take, store, train_pairs, crop=crop, seed=seed)
    n_ball = sum(r["visible"] for _, _, r in ds.items)
    if n_ball < MIN_BALL_IMAGES:
        raise ValueError(f"only {n_ball} labelled ball images to train on (need {MIN_BALL_IMAGES}); label more first")
    dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    model = BallUNet(width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(ds) + batch - 1) // batch))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0)
    out_path = take.out_dir / "models" / "detector.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y, pos, m in loader:
            x, y, pos, m = x.to(dev), y.to(dev), pos.to(dev), m.to(dev)
            loss = focal_loss(model(x), y, pos, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss))
        msg = f"epoch {ep}/{epochs} loss {np.mean(losses):.3f}"
        if ep % eval_every == 0 or ep == epochs:
            model.eval()
            torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "width": width,
                        "thr": THRESH}, out_path.with_suffix(".tmp.pt"))
            acc = evaluate_images(NetDetector(out_path.with_suffix(".tmp.pt"), device=dev), take, store, hold_pairs) \
                if hold_pairs else {"ball": 0, "noball": 0, "false": 0, "hit3": 0, "hit5": 0}
            history.append({"epoch": ep, **acc})
            score = (acc["hit5"] - acc["false"]) / max(acc["ball"], 1)
            if best is None or score > best["score"]:
                best = {"epoch": ep, "score": score, **acc}
                out_path.with_suffix(".tmp.pt").replace(out_path)
            msg += f"  held-out ({src}): top peak on ball within 3 px {acc['hit3']}/{acc['ball']}, 5 px {acc['hit5']}/{acc['ball']}; false on no-ball images {acc['false']}/{acc['noball']}"
        progress(msg)
    tmp = out_path.with_suffix(".tmp.pt")
    if tmp.is_file():
        tmp.unlink()
    return {"best": best, "history": history, "holdout": src, "train_images": len(ds), "ball_images": n_ball}
```

- [ ] Run the tests and expect FAIL. Write `infer.py` and `train.py`, then expect 3 passed and
  the full suite green. Commit: `feat: train and evaluate the ball heatmap network; peak readout`

### Task 3: Pipeline integration + CLI

- **Files:**
  - `balltrack/detect/bootstrap.py`: `suggest(..., net=None)`. When `net` is given, candidates
    are `net.detect(*fr, bg, mask, k=KEEP_PAIRS)` and probs are their scores. It then goes
    through the same `pick_suggestion` (player factor adjust included). The scorer isn't needed.
  - `balltrack/detect/run.py`: `detect_range(..., net=None)`. When `net` is given, it's passed
    through and `scorer` isn't loaded. The default output name becomes `detections_net.json`.
  - `balltrack/cli.py`:
    - `train-detector TAKE [--epochs 40]` prints per-epoch lines and the best held-out result.
    - `detect TAKE --net` uses `models/detector.pt`.
    - `track` gains `--input NAME` (default `detections`).
- **Test** (append to `tests/test_run.py`):
```python
def test_suggest_with_net(stereo_take):
    """With a network in place of motion candidates, pairing + output still work."""
    take_dir, truth = stereo_take
    from balltrack.detect.bootstrap import suggest

    def net_for(k):                     # stands in for the trained network: called cam0 then cam1
        cams = iter(["cam0", "cam1"])
        class Net:
            def detect(self, *args, **kw):
                u, v = truth[next(cams)][k]
                return [(float(u), float(v), 0.95), (5.0, 5.0, 0.2)]
        return Net()

    t = Take(take_dir)
    for k in (10, 20, 30):
        s = suggest(t, [k], net=net_for(k), workers=1)[k]["stereo"]
        assert s and all(np.hypot(*(np.array(s[c]) - truth[c][k])) < 1e-6 for c in ("cam0", "cam1"))
```
- [ ] Watch the test fail, implement, watch it pass with the suite green, then commit:
  `feat: use the trained network as the candidate source (suggest/detect --net), train-detector CLI`

### Task 4: Real run
- [ ] `train-detector` on segment B (MPS). Record the per-epoch held-out numbers and the best.
- [ ] Compare against the re-ranker on the same held-out pairs, per camera image, within
  3 and 5 px, plus false detections on no-ball images.
- [ ] `detect --net --first 6850`, then `track --input detections_net`, then render. Compare
  jumps and guess counts against the current pipeline, and send the video.

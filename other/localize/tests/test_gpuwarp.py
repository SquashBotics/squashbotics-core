"""The device warp (gpuwarp, LIVE_GPU_WARP=1) builds the same crops as cv2's warp_box."""
import cv2
import numpy as np
import torch

from courtloc.ball import Warper
from courtloc.camera import Lens
from courtloc.gpuwarp import WarpBatch
from courtloc.live import BOX_GRID

W, H = 960, 600


def _pose(R, C):
    return R, -R @ C


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    lens = Lens([[369.0, 0, 480], [0, 369.0, 300], [0, 0, 1]], [0.05, -0.02, 0, 0, 0.004], (W, H))
    img = cv2.GaussianBlur(rng.integers(0, 256, (H, W), dtype=np.uint8), (0, 0), 2)
    yy, xx = np.mgrid[0:H, 0:W]
    mask = np.hypot(xx - W / 2, yy - H / 2) < 520           # a lens circle
    R0 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)   # facing the front wall, y up
    return rng, Warper(lens, grid=BOX_GRID), img, mask, _pose(R0, np.array([3.2, 1.0, 7.0])), R0


def test_matches_warp_box():
    rng, w, img, mask, cur, R0 = _setup()
    jobs, refs, wb = [], [], WarpBatch(128, 128)
    for _ in range(8):
        dR = cv2.Rodrigues(rng.normal(size=3) * np.radians(rng.uniform(0.2, 1.5)))[0]
        src = _pose(dR @ R0, np.array([3.2, 1.0, 7.0]) + rng.normal(scale=0.03, size=3))
        x0, y0 = int(rng.integers(100, W - 228)), int(rng.integers(100, H - 228))
        box = (x0, y0, x0 + 128, y0 + 128)
        refs.append(w.warp_box(img, cur, src, box, mask))
        r = wb.add_warp(img, mask, *w.box_coarse(cur, src, box))
        rc = wb.add_direct(img[y0:y0 + 128, x0:x0 + 128], mask[y0:y0 + 128, x0:x0 + 128])
        jobs.append(((r, rc, r, r), (rc, r, r)))
    x, m = wb.build(torch.device("cpu"), jobs)
    for i, (ref, vref) in enumerate(refs):
        assert ref.mean() > 20                                # (the crop does see the image)
        assert np.abs(x[i, 0].numpy().astype(int) - ref).max() <= 1
        assert (m[i].numpy() == vref).mean() > 0.999


def test_still_camera_is_the_crop():
    _, w, img, mask, cur, _ = _setup()
    assert w.box_coarse(cur, cur, (0, 0, 128, 128)) is None

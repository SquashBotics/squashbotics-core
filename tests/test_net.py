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

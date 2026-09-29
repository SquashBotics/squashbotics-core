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

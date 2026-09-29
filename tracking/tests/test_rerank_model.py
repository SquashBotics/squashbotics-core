import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balltrack.cli import main
from balltrack.detect.bootstrap import bootstrap
from balltrack.detect.rerank import PATCH
from balltrack.detect.rerank_model import load_scorer, save_model, train
from balltrack.label.store import LabelStore
from balltrack.take import Take


def _synthetic(n, rng):
    """Even rows: a round blob at the centre (ball). Odd rows: a thin line (racket edge)."""
    X = np.zeros((n, 3, PATCH, PATCH), np.float32)
    y = np.zeros(n, np.float32)
    yy, xx = np.mgrid[:PATCH, :PATCH]
    c = PATCH // 2
    for i in range(n):
        if i % 2 == 0:
            X[i, 1][(yy - c) ** 2 + (xx - c) ** 2 <= 4] = 0.6
            y[i] = 1
        else:
            X[i, 1][yy == c + rng.integers(-3, 4)] = 0.6
        X[i] += rng.normal(0, 0.05, X[i].shape).astype(np.float32)
    return X, y


def test_train_separates_ball_from_lines(tmp_path):
    X, y = _synthetic(400, np.random.default_rng(0))
    model = train(X, y, epochs=8, seed=0, device="cpu")
    save_model(model, tmp_path / "m.pt")
    score = load_scorer(tmp_path / "m.pt")
    Xt, yt = _synthetic(100, np.random.default_rng(1))
    assert ((score(Xt) > 0.5) == (yt > 0.5)).mean() > 0.95
    assert score(np.zeros((0, 3, PATCH, PATCH), np.float32)).shape == (0,)


def test_cli_rerank_end_to_end(stereo_take, capsys):
    take_dir, truth = stereo_take
    t = Take(take_dir)
    bootstrap(t, n_frames=16, seed=0, workers=2)
    clip = json.loads((t.labels_dir / "frames.json").read_text())["clips"][0]
    st = LabelStore(t.labels_dir)
    for k in clip["pairs"]:
        for c in ("cam0", "cam1"):
            st.set(c, k, True, *truth[c][k])
    st.save()
    before = (t.labels_dir / "suggestions.json").read_text()
    assert main(["rerank", str(take_dir), "--epochs", "2"]) == 0
    out = capsys.readouterr().out
    assert "not enough labelled clips" in out and "kept the current guesses" in out
    assert (t.labels_dir / "suggestions.json").read_text() == before     # unproven -> untouched
    assert (t.out_dir / "models" / "reranker.pt").is_file()
    assert main(["rerank", str(take_dir), "--epochs", "2", "--force"]) == 0
    assert "refreshed suggestions" in capsys.readouterr().out


def test_cli_rerank_needs_labels(stereo_take, capsys):
    take_dir, _ = stereo_take
    bootstrap(Take(take_dir), n_frames=16, seed=0, workers=2)
    assert main(["rerank", str(take_dir)]) == 1
    assert "label more first" in capsys.readouterr().err

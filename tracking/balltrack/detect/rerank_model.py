"""Tiny CNN that scores motion-candidate patches as ball / not ball (see rerank.py), and the
`rerank` command: evaluate on held-out labelled clips, train on all labels, refresh guesses."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..label.store import LabelStore
from .rerank import PATCH, suggestion_accuracy, training_set

MIN_BALL_EXAMPLES = 10
MIN_CLIPS_FOR_HOLDOUT = 4


class BallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        # keep the spatial layout: the ball must be at the centre, not just somewhere
        self.head = nn.Linear(32 * (PATCH // 4) ** 2, 1)

    def forward(self, x):
        return self.head(self.features(x).flatten(1)).squeeze(1)


def _augment(xb):
    """Flips and 90° turns: a ball is a ball in any orientation, and so is a racket edge."""
    if torch.rand(1).item() < 0.5:
        xb = xb.flip(3)
    if torch.rand(1).item() < 0.5:
        xb = xb.flip(2)
    k = int(torch.randint(0, 4, (1,)))
    return torch.rot90(xb, k, (2, 3)) if k else xb


def train(X, y, epochs=40, seed=0, device=None, lr=2e-3, batch=256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = BallNet().to(dev)
    Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32))
    yt = torch.from_numpy(np.asarray(y, np.float32))
    pos = float(yt.sum())
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((len(yt) - pos) / max(pos, 1.0), device=dev))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for idx in torch.from_numpy(rng.permutation(len(Xt))).split(batch):
            xb, yb = _augment(Xt[idx]).to(dev), yt[idx].to(dev)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    return model.to("cpu").eval()


def make_scorer(model):
    def score(patches):
        if len(patches) == 0:
            return np.zeros(0, np.float32)
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(patches, np.float32))
            return torch.sigmoid(model(x)).numpy()
    return score


def save_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "patch": PATCH}, path)


def load_scorer(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    model = BallNet()
    model.load_state_dict(d["state"])
    return make_scorer(model.eval())


def run_rerank(take, epochs=40, seed=0, holdout_frac=0.25, workers=8, force=False):
    """Train the re-ranker on the take's labels; replace suggestions.json only if the re-ranked
    guesses beat the current ones on held-out labelled clips (or `force`)."""
    from .bootstrap import bootstrap, suggest
    fp, sp = take.labels_dir / "frames.json", take.labels_dir / "suggestions.json"
    if not fp.is_file():
        raise FileNotFoundError(f"missing {fp}: run bootstrap first")
    clips = json.loads(fp.read_text())["clips"]
    current = json.loads(sp.read_text()) if sp.is_file() else {}
    store = LabelStore(take.labels_dir)
    clip_of = {k: c["clip"] for c in clips for k in c["pairs"]}
    X, y, g = training_set(take, store, clip_of)
    if y.sum() < MIN_BALL_EXAMPLES:
        raise ValueError(f"only {int(y.sum())} ball examples (need {MIN_BALL_EXAMPLES}); label more first")
    labelled = sorted(set(g.tolist()))
    report = {"examples": int(len(y)), "ball": int(y.sum()), "labelled_clips": len(labelled)}
    if len(labelled) >= MIN_CLIPS_FOR_HOLDOUT:
        rng = np.random.default_rng(seed)
        hold = set(rng.choice(labelled, max(1, round(len(labelled) * holdout_frac)),
                              replace=False).tolist())
        model = train(X[~np.isin(g, list(hold))], y[~np.isin(g, list(hold))], epochs, seed)
        pairs = [k for c in clips if c["clip"] in hold for k in c["pairs"]]
        fresh = suggest(take, pairs, make_scorer(model), workers)
        report["holdout"] = {"clips": len(hold),
                             "before": suggestion_accuracy(current, store, pairs),
                             "after": suggestion_accuracy(fresh, store, pairs)}
    final = train(X, y, epochs, seed)
    save_model(final, take.out_dir / "models" / "reranker.pt")
    h = report.get("holdout")
    better = h is not None and (h["after"]["hit"] + h["after"]["quiet"]
                                > h["before"]["hit"] + h["before"]["quiet"])
    report["replaced"] = bool(force or better)
    if report["replaced"]:
        rep = bootstrap(take, seed=seed, workers=workers, scorer=make_scorer(final))
        report.update(frames=rep["frames"], with_stereo=rep["with_stereo"])
    return report

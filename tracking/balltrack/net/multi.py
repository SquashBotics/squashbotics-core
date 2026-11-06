"""Train the ball heatmap network on several sources of labels at once, optionally starting from an
existing detector (`python -m balltrack train-multi`).

train_detector trains on one take from scratch. A source here is either a labelled take (its
frames and median background, as train_detector) or a directory of stored inputs (courtloc
build-training: a moving robot's labels with the warped inputs live mode gives the network).
More sources show the network more kinds of balls and look-alikes; and so that it can't get
better on one by getting worse on another:

* each source keeps its own held-out images (a take: its labelled val clips, else the 6 clips
  train_detector held out, so a detector trained there never saw them; stored inputs: their val
  clips), and the model kept is the one whose WORST source does best;
* every source is sampled with its weight, and within it no-ball images make up at least
  NOBALL_SHARE (most labels show the ball, and training on those alone makes the network fire
  everywhere);
* scores move when a network is retrained, so a model is judged at its best threshold (one for
  all sources, the one that does best on the worst), and that threshold is saved with it.
"""
import numpy as np
import torch

from ..label.store import LabelStore
from .data import CROP, LabelledImages, StoredImages
from .infer import NetDetector, peaks
from .model import BallUNet, focal_loss, fuse_for_inference
from .train import MIN_BALL_IMAGES, held_out

NOBALL_SHARE = 0.3
DISTILL = 1.0             # weight of the teacher's heatmap, if there is one
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


class Source:
    """A labelled take or a directory of stored inputs: train and held-out datasets."""

    def __init__(self, name, train, hold, weight=1.0):
        self.name, self.train, self.hold, self.weight = name, train, hold, weight

    @classmethod
    def take(cls, take, weight=1.0, crop=CROP, seed=0):
        st = LabelStore(take.labels_dir)
        tr, ho, _ = held_out(take, st)
        return cls(take.dir.name, LabelledImages(take, st, tr, crop=crop, seed=seed),
                   LabelledImages(take, st, ho, train=False), weight)

    @classmethod
    def stored(cls, directory, weight=1.0, crop=CROP, seed=0):
        import numpy as _np
        files = sorted(directory.glob("*.npz"))
        split = {f: str(_np.load(f)["split"]) for f in files}
        return cls(directory.name, StoredImages([f for f in files if split[f] != "val"], crop=crop, seed=seed),
                   StoredImages([f for f in files if split[f] == "val"], train=False), weight)


def top_peaks(det, ds):
    """Per held-out image: (has ball, top peak within 5 px of it, top peak's score)."""
    out = []
    for i, (c, k, r) in enumerate(ds.items):
        if isinstance(ds, StoredImages):
            x, m, uv = ds.load(i)
            with torch.no_grad():
                h = torch.sigmoid(det.model(torch.from_numpy(x)[None].to(det.device)))[0, 0].float().cpu().numpy()
            top = peaks(h * m, 1, 0.0)
        else:
            top = det.detect(*ds.frames(c, k), ds.bg[c], ds.mask[c], k=1, thr=0.0)
            uv = (r["u"], r["v"]) if r["visible"] else None
        s = top[0][2] if top else 0.0
        ok = bool(uv is not None and top and np.hypot(top[0][0] - uv[0], top[0][1] - uv[1]) <= 5)
        out.append((uv is not None, ok, s))
    return out


def score_at(rows, thr):
    ball = [r for r in rows if r[0]]
    nob = [r for r in rows if not r[0]]
    hit = sum(ok and s >= thr for _, ok, s in ball)
    false = sum(s >= thr for _, _, s in nob)
    return {"hit5": hit, "ball": len(ball), "false": false, "noball": len(nob),
            "score": hit / max(len(ball), 1) - false / max(len(nob), 1)}


def evaluate(det, sources):
    """Best threshold (for the worst source) and each source's held-out accuracy at it."""
    rows = {s.name: top_peaks(det, s.hold) for s in sources if len(s.hold)}   # (some only train)
    best = max(THRESHOLDS, key=lambda t: (min(score_at(r, t)["score"] for r in rows.values()), -t))
    return best, {n: score_at(r, best) for n, r in rows.items()}


def _weights(sources):
    w = []
    for s in sources:
        vis = np.array([r["visible"] for _, _, r in s.train.items], bool)
        nb = (~vis).sum()
        share = NOBALL_SHARE if nb else 0.0
        item = np.where(vis, (1 - share) / max(vis.sum(), 1), share / max(nb, 1))
        w.append(s.weight * item)
    return np.concatenate(w)


def train_multi(sources, out_path, init=None, epochs=8, batch=12, lr=1e-4, width=24, seed=0,
                device=None, eval_every=2, progress=print, teacher=None, distill=DISTILL, keep_epochs=False):
    """sources: Source objects; init: a detector.pt to start from. Saves the best model (by its
    worst source's held-out score, at its best threshold) to out_path.

    teacher: a detector.pt whose heatmaps the model also learns (distillation: a narrower
    `width` network, cheaper to run live, learns from every pixel of a trained one, not only
    the labelled centres): `distill` x their squared difference, normalised as the focal loss.
    keep_epochs: also save every judged epoch as <out>.ep<N>.pt (at its own best threshold), to
    pick by another measure later (e.g. the live pipeline on a held-out stretch)."""
    n_ball = sum(r["visible"] for s in sources for _, _, r in s.train.items)
    if n_ball < MIN_BALL_IMAGES:
        raise ValueError(f"only {n_ball} labelled ball images to train on")
    sources_t = [s for s in sources if len(s.train)]                          # (some only judge)
    data = torch.utils.data.ConcatDataset([s.train for s in sources_t])
    sampler = torch.utils.data.WeightedRandomSampler(_weights(sources_t), num_samples=len(data), replacement=True,
                                                     generator=torch.Generator().manual_seed(seed))
    loader = torch.utils.data.DataLoader(data, batch_size=batch, sampler=sampler, num_workers=0)
    dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    model = BallUNet(width)
    if init is not None:
        d = torch.load(init, map_location="cpu", weights_only=True)
        model = _loaded(d)
        width = d["width"]
    model.to(dev)
    teach = None
    if teacher is not None:
        d = torch.load(teacher, map_location="cpu", weights_only=True)
        teach = fuse_for_inference(_loaded(d)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    tmp, ckpt = out_path.with_suffix(".tmp.pt"), out_path.with_suffix(".ckpt.pt")   # ckpt: resume
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save = lambda p, thr: torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()},
                                      "width": width, "thr": thr}, p)

    def judge(ep):
        model.eval()
        save(tmp, 0.0)
        thr, ev = evaluate(NetDetector(tmp, device=dev), sources)
        return {"epoch": ep, "thr": thr, "worst": min(v["score"] for v in ev.values()), "sources": ev}

    best, history, start = None, [], 1
    if ckpt.is_file():
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        best, history, start = c["best"], c["history"], c["epoch"] + 1
        torch.set_rng_state(c["rng"])
        progress(f"resuming after epoch {c['epoch']}")
    elif init is not None:               # the starting point is a candidate too
        best = judge(0)
        history.append(best)
        save(out_path, best["thr"])
        progress("start: " + _line(best))
    for ep in range(start, epochs + 1):
        model.train()
        losses = []
        for x, y, pos, m in loader:
            x, y, pos, m = x.to(dev), y.to(dev), pos.to(dev), m.to(dev)
            out = model(x)
            loss = focal_loss(out, y, pos, m)
            if teach is not None:
                with torch.no_grad():
                    t = torch.sigmoid(teach(x))
                loss = loss + distill * ((torch.sigmoid(out) - t) ** 2).sum() / pos.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        msg = f"epoch {ep}/{epochs} loss {np.mean(losses):.3f}"
        if ep % eval_every == 0 or ep == epochs:
            j = judge(ep)
            history.append(j)
            if keep_epochs:
                save(out_path.with_suffix(f".ep{ep}.pt"), j["thr"])
            if best is None or j["worst"] > best["worst"]:
                best = j
                save(out_path, j["thr"])
            msg += "  " + _line(j)
        progress(msg)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "history": history, "epoch": ep, "rng": torch.get_rng_state()}, ckpt)
    for f in (tmp, ckpt):
        if f.is_file():
            f.unlink()
    return {"best": best, "history": history, "train_images": len(data), "ball_images": n_ball}


def _loaded(d):
    m = BallUNet(d["width"])
    m.load_state_dict(d["state"])
    return m


def _line(j):
    return f"thr {j['thr']}: " + "  ".join(
        f"{n} hit5 {v['hit5']}/{v['ball']} false {v['false']}/{v['noball']} ({v['score']:.3f})"
        for n, v in j["sources"].items())

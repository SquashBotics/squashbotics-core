"""Train the ball heatmap network on the labels of several takes at once, optionally starting from
an existing detector (`python -m balltrack train-multi`).

train_detector trains on one take from scratch. With more takes (another session, the robot's own
cameras) the network sees more kinds of balls and look-alikes. Each take keeps its own held-out
clips (held_out: its labelled val clips, else the same 6 train clips train_detector held out, so a
detector trained there has never seen them), and the model kept is the one whose WORST take does
best, so it can't get better on one take by getting worse on another.
"""
import numpy as np
import torch

from ..label.store import LabelStore
from .data import CROP, LabelledImages
from .infer import THRESH, NetDetector
from .model import BallUNet, focal_loss
from .train import MIN_BALL_IMAGES, evaluate_images, held_out


def _score(acc):
    """Held-out score of one take: share of ball images whose top peak is within 5 px, minus the
    share of no-ball images with any peak."""
    return acc["hit5"] / max(acc["ball"], 1) - acc["false"] / max(acc["noball"], 1)


def evaluate(det, takes):
    """{take name: held-out accuracy} for a detector."""
    out = {}
    for t in takes:
        st = LabelStore(t.labels_dir)
        _, hold, src = held_out(t, st)
        acc = evaluate_images(det, t, st, hold)
        out[t.dir.name] = dict(acc, score=round(_score(acc), 3), holdout=src)
    return out


def train_multi(takes, out_path, init=None, epochs=12, batch=12, lr=3e-4, crop=CROP, width=24, seed=0,
                device=None, eval_every=2, weights=None, progress=print):
    """takes: Take objects with labels; init: a detector.pt to start from. Saves the best model
    (by its worst take's held-out score) to out_path. weights: per-take sampling weights."""
    sets, n_ball = [], 0
    for t in takes:
        st = LabelStore(t.labels_dir)
        train_pairs, _, _ = held_out(t, st)
        ds = LabelledImages(t, st, train_pairs, crop=crop, seed=seed)
        n_ball += sum(r["visible"] for _, _, r in ds.items)
        sets.append(ds)
    if n_ball < MIN_BALL_IMAGES:
        raise ValueError(f"only {n_ball} labelled ball images to train on")
    data = torch.utils.data.ConcatDataset(sets)
    w = np.concatenate([np.full(len(ds), (weights or [1.0] * len(sets))[i] / len(ds)) for i, ds in enumerate(sets)])
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(data), replacement=True,
                                                     generator=torch.Generator().manual_seed(seed))
    loader = torch.utils.data.DataLoader(data, batch_size=batch, sampler=sampler, num_workers=0)
    dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    if init is not None:
        d = torch.load(init, map_location="cpu", weights_only=True)
        width = d["width"]
        model = BallUNet(width)
        model.load_state_dict(d["state"])
    else:
        model = BallUNet(width)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    tmp = out_path.with_suffix(".tmp.pt")
    ckpt = out_path.with_suffix(".ckpt.pt")          # after every epoch: a restart resumes here
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save = lambda p: torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()},
                                 "width": width, "thr": THRESH}, p)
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
        model.eval()
        save(tmp)
        ev = evaluate(NetDetector(tmp, device=dev), takes)
        best = {"epoch": 0, "worst": min(v["score"] for v in ev.values()), "takes": ev}
        tmp.replace(out_path)
        history.append(best)
        progress(f"start: " + "  ".join(f"{k} {v['score']}" for k, v in ev.items()))
    for ep in range(start, epochs + 1):
        model.train()
        losses = []
        for x, y, pos, m in loader:
            x, y, pos, m = x.to(dev), y.to(dev), pos.to(dev), m.to(dev)
            loss = focal_loss(model(x), y, pos, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        msg = f"epoch {ep}/{epochs} loss {np.mean(losses):.3f}"
        if ep % eval_every == 0 or ep == epochs:
            model.eval()
            save(tmp)
            ev = evaluate(NetDetector(tmp, device=dev), takes)
            worst = min(v["score"] for v in ev.values())
            history.append({"epoch": ep, "worst": worst, "takes": ev})
            if best is None or worst > best["worst"]:
                best = history[-1]
                tmp.replace(out_path)
            msg += "  held-out " + "  ".join(
                f"{k}: hit5 {v['hit5']}/{v['ball']} false {v['false']}/{v['noball']} ({v['score']})" for k, v in ev.items())
        progress(msg)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "history": history, "epoch": ep, "rng": torch.get_rng_state()}, ckpt)
    for f in (tmp, ckpt):
        if f.is_file():
            f.unlink()
    return {"best": best, "history": history, "train_images": len(data), "ball_images": n_ball}

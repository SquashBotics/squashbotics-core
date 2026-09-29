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
            losses.append(loss.item())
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

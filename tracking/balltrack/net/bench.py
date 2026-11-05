"""How long the ball network takes per call on this machine, for the crop sizes and batches live
mode uses (`python -m balltrack.net.bench detector.pt`).

Live mode's network cost is a few small calls per frame pair (~8.8 ms all in at 114 fps); on a
GPU a small call's time is mostly fixed overhead, not pixels, so this measures both. Each line:
side, batch, precision, BatchNorm folded or not -> ms per call (median of `reps`), with the
input upload and the heatmap download included, as live mode does them.
"""
import argparse
import json
import time

import numpy as np
import torch

from .infer import NetDetector
from .model import fuse_for_inference


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def bench(path, device=None, reps=30, sides=(96, 128, 192, 256), batches=(1, 2, 4)):
    det = NetDetector(path, device=device)
    dev = torch.device(det.device)
    gpu = dev.type in ("cuda", "mps")
    models = {"plain": det.model, "fused": fuse_for_inference(det.model).to(dev)}
    rows = []
    for name, m in models.items():
        for half in ((False, True) if gpu else (False,)):
            mm = m.half() if half else m.float()
            for side in sides:
                for b in batches:
                    x = np.random.rand(b, 6, side, side).astype(np.float32)
                    ts = []
                    for r in range(reps + 3):
                        _sync(dev)
                        t0 = time.perf_counter()
                        xt = torch.from_numpy(x).to(dev)
                        xt = xt.half() if half else xt
                        with torch.no_grad():
                            torch.sigmoid(mm(xt))[:, 0].float().cpu().numpy()
                        _sync(dev)
                        if r >= 3:                                    # (warm-up)
                            ts.append(time.perf_counter() - t0)
                    rows.append({"model": name, "fp16": half, "side": side, "batch": b,
                                 "ms": round(1000 * float(np.median(ts)), 2)})
                    print(json.dumps(rows[-1]), flush=True)
            mm.float()
    return {"device": str(dev), "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("detector")
    ap.add_argument("--device", help="cpu, mps or cuda (default: the GPU if there is one)")
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    res = bench(a.detector, a.device, a.reps)
    best = min((r for r in res["rows"] if r["side"] == 128 and r["batch"] == 2), key=lambda r: r["ms"])
    print(f"device {res['device']}: two 128 px windows (following the ball) in one call: {best['ms']} ms "
          f"({best['model']}, fp16 {best['fp16']})")


if __name__ == "__main__":
    main()

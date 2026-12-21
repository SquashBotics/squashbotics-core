"""Run the ball heatmap network on full frames and read out ball candidates."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import make_input
from .model import BallUNet

NMS = 7          # px window for local maxima
THRESH = 0.1     # default minimum peak probability


def _log_parabola(a, b, c):
    """Sub-pixel offset of a peak from samples at -1, 0, +1: a parabola through their logs,
    which is exact for a Gaussian-shaped peak."""
    la, lb, lc = (np.log(max(float(x), 1e-12)) for x in (a, b, c))
    den = la - 2 * lb + lc
    return 0.0 if den >= -1e-9 else float(np.clip(0.5 * (la - lc) / den, -0.5, 0.5))


SPARSE_MAX = 4096     # above this many pixels over the threshold, max-filter the whole map


def _local_maxima(heat, thr, nms):
    """(ys, xs) of the pixels >= thr that are the maximum of their nms x nms window (as a
    max_pool2d over the map, clipped at its border). A heatmap is near zero almost everywhere,
    so only the few pixels over the threshold are checked; a dense map is filtered whole."""
    ys, xs = np.nonzero(heat >= thr)
    if len(ys) > SPARSE_MAX:
        h = torch.from_numpy(heat)[None, None]
        is_max = (F.max_pool2d(h, nms, stride=1, padding=nms // 2) == h) & (h >= thr)
        return np.nonzero(is_max[0, 0].numpy())
    r, (H, W) = nms // 2, heat.shape
    keep = [heat[y, x] >= heat[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].max() for y, x in zip(ys, xs)]
    keep = np.array(keep, bool).reshape(-1)
    return ys[keep], xs[keep]


def peaks(heat, k=5, thr=THRESH, nms=NMS):
    """Top-k local maxima (u, v, score) of a probability map, best first, each refined to
    sub-pixel precision with a log-parabola fit along each axis."""
    heat = np.ascontiguousarray(heat, np.float32)
    ys, xs = _local_maxima(heat, thr, nms)
    order = np.argsort(-heat[ys, xs])[:k]
    out = []
    H, W = heat.shape
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        du = _log_parabola(heat[y, x - 1], heat[y, x], heat[y, x + 1]) if 0 < x < W - 1 else 0.0
        dv = _log_parabola(heat[y - 1, x], heat[y, x], heat[y + 1, x]) if 0 < y < H - 1 else 0.0
        out.append((x + du, y + dv, float(heat[y, x])))
    return out


class OrtModel:
    """An exported detector (balltrack.net.export) run by onnxruntime, called like the torch
    model: (B, 6, h, w) tensor in, (B, 1, h, w) logits out on the input's device. Providers: env
    BALLTRACK_ORT_PROVIDERS (comma-separated, e.g. "CPUExecutionProvider"), default TensorRT
    (fp16, its engines cached next to the .onnx), CUDA, CPU, whichever this onnxruntime has."""

    def __init__(self, path):
        import os
        import onnxruntime as ort
        have = ort.get_available_providers()
        want = os.environ.get("BALLTRACK_ORT_PROVIDERS")
        want = want.split(",") if want else ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        cache = str(Path(path).with_suffix("")) + "_trt"
        opts = {"TensorrtExecutionProvider": {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                              "trt_engine_cache_path": cache}}
        provs = [(p, opts[p]) if p in opts else p for p in want if p in have]
        # Its CPU threads: env BALLTRACK_ORT_THREADS, else OMP_NUM_THREADS, else onnxruntime's
        # default (one per core, spinning while idle: beside the localizer and other processes
        # that oversubscribes the cores; 4 runs on 4 cores went ~10x slower).
        so = ort.SessionOptions()
        n = os.environ.get("BALLTRACK_ORT_THREADS") or os.environ.get("OMP_NUM_THREADS")
        if n:
            so.intra_op_num_threads = int(n)
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), so, providers=provs or ["CPUExecutionProvider"])
        self.meta = self.session.get_modelmeta().custom_metadata_map

    def __call__(self, x):
        out = self.session.run(None, {"x": x.detach().float().cpu().numpy()})[0]
        return torch.from_numpy(out).to(x.device)

    def half(self):          # (the precision is the provider's: TensorRT's fp16 flag)
        return self

    def to(self, *_):
        return self

    def eval(self):
        return self


class NetDetector:
    def __init__(self, path, device=None):
        # the Jetson's GPU is "cuda": without it the live tracker ran the net on the CPU there
        self.device = (device or __import__("os").environ.get("BALLTRACK_DEVICE")
                       or ("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available() else "cpu"))
        if str(path).endswith(".onnx"):
            self.model = OrtModel(path)
            self.thr = float(self.model.meta.get("thr", THRESH))
            return
        d = torch.load(path, map_location="cpu", weights_only=True)
        self.model = BallUNet(width=d["width"])
        self.model.load_state_dict(d["state"])
        self.model.to(self.device).eval()
        self.thr = float(d.get("thr", THRESH))

    def heat(self, prev, cur, nxt, background, mask=None):
        x = torch.from_numpy(make_input(prev, cur, nxt, background))[None].to(self.device)
        with torch.no_grad():
            h = torch.sigmoid(self.model(x))[0, 0].float().cpu().numpy()
        return h * mask if mask is not None else h

    def detect(self, prev, cur, nxt, background, mask=None, k=5, thr=None):
        return peaks(self.heat(prev, cur, nxt, background, mask), k, self.thr if thr is None else thr)

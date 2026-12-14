"""Export a detector checkpoint to ONNX, for TensorRT on the Jetson (or onnxruntime anywhere).

    python -m balltrack.net.export detector.pt [detector.onnx]

The graph is the inference model (BatchNorm folded in, as the live tracker runs it): input "x"
(B, 6, h, w) float32 as make_input / live._to_input build it, output "logit" (B, 1, h, w), with
batch, h and w dynamic (h, w multiples of 8; the live tracker's crops are 128 and 256 squares).
The checkpoint's peak threshold and width go into the model's metadata, so NetDetector can load
the .onnx in place of the .pt.

On the Jetson, either let onnxruntime's TensorRT provider build and cache the engine (NetDetector
does: env BALLTRACK_ORT_PROVIDERS, default TensorRT, CUDA, CPU), or build one with trtexec to time
it:

    trtexec --onnx=detector.onnx --fp16 --saveEngine=detector.plan \\
            --minShapes=x:1x6x128x128 --optShapes=x:2x6x128x128 --maxShapes=x:4x6x256x256
"""
import sys
from pathlib import Path

import numpy as np
import torch

from .model import BallUNet, fuse_for_inference


def export(pt, out=None, opset=17):
    d = torch.load(pt, map_location="cpu", weights_only=True)
    model = BallUNet(width=d["width"])
    model.load_state_dict(d["state"])
    model = fuse_for_inference(model).eval()
    out = Path(out or Path(pt).with_suffix(".onnx"))
    x = torch.rand(2, 6, 128, 128)
    torch.onnx.export(model, (x,), str(out), input_names=["x"], output_names=["logit"], opset_version=opset,
                      dynamic_axes={"x": {0: "batch", 2: "h", 3: "w"}, "logit": {0: "batch", 2: "h", 3: "w"}},
                      dynamo=False)     # (the TorchScript exporter: plain conv graph, no onnxscript needed)
    import onnx
    m = onnx.load(str(out))
    for k, v in (("thr", str(float(d.get("thr", 0.1)))), ("width", str(d["width"]))):
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, str(out))
    return out, model


def check(model, onnx_path, sizes=((1, 128), (3, 128), (2, 256))):
    """Largest |sigmoid difference| between the torch model and onnxruntime (CPU) on random input."""
    import onnxruntime as ort
    s = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for b, side in sizes:
        x = torch.rand(b, 6, side, side)
        with torch.no_grad():
            ref = torch.sigmoid(model(x)).numpy()
        got = 1 / (1 + np.exp(-s.run(None, {"x": x.numpy()})[0]))
        worst = max(worst, float(np.abs(ref - got).max()))
    return worst


if __name__ == "__main__":
    path, model = export(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"{path}: max |p difference| vs torch {check(model, path):.2e}")

"""Time the ball predictor per frame on this machine (e.g. the Jetson), no footage needed.

    cd tracking && python bench_predict.py            # (numba installed: the compiled path)

Feeds a synthetic rally (tests/rally.py: real camera calibration, 114 fps, pixel noise, a
racket hit) through the predictor several times and prints the time per in-flight frame.
Live, the predictor runs on its own core beside the tracker: a fit that takes up to ~70 ms
(8 frames) costs no measurable accuracy at the racket contact (held-out, PREDICT_EVERY=4/8).
"""
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "tests"))
from rally import make_rally, real_cams                       # noqa: E402

from balltrack.physics import flight                          # noqa: E402
from balltrack.predict.engine import Frame, Predictor         # noqa: E402
from balltrack.predict.params import DEFAULTS                 # noqa: E402

PARAMS = {**DEFAULTS, "g": 9.81, "k": 0.016}


def frames(r):
    for i, k in enumerate(r["k"]):
        yield int(k), Frame(int(k), float(r["t"][i]), {c: float(r["cam_t"][c][i]) for c in ("cam0", "cam1")},
                            {c: r["uv"][c][i] for c in ("cam0", "cam1")}, r["X"][i])


def main(repeats=5):
    cams = real_cams()
    t0 = time.perf_counter()
    rallies = [make_rally(cams, seed=s) for s in range(repeats + 1)]
    first, T = None, []
    for j, r in enumerate(rallies):
        pr = Predictor(cams, PARAMS, local=True)
        for k, f in frames(r):
            t = time.perf_counter()
            pr.update(k, f)
            dt = time.perf_counter() - t
            if j == 0:
                first = max(first or 0.0, dt)            # includes the one-off compile
            elif pr.active:
                T.append(dt)
    T = np.array(T) * 1000
    print(f"{platform.machine()} {platform.processor() or ''} python {platform.python_version()}, "
          f"numba: {'yes' if flight._nb is not None else 'NO (pip install numba: ~5x faster)'}")
    print(f"per in-flight frame: mean {T.mean():.1f} ms, p50 {np.percentile(T, 50):.1f}, "
          f"p90 {np.percentile(T, 90):.1f}, max {T.max():.1f} ({len(T)} frames)")
    print(f"first rally's slowest frame (compile, first run only): {1000 * first:.0f} ms; "
          f"total {time.perf_counter() - t0:.0f} s")
    print("live budget: a fit beside the tracker should stay under ~70 ms (8 frames at 114 fps)")


if __name__ == "__main__":
    main()

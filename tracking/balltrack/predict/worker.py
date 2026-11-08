"""The predictor in a process of its own, beside the live tracker.

The tracker sends every frame (send: its ball, or None, and both cameras' poses) and never
waits. The worker takes all frames waiting for it, refits only on the newest, and publishes
that prediction; poll() returns the newest published one. So a fit's delay is its own compute
time, as with evaluate.run(every=N): held out, a fit up to ~8 frames (~70 ms) late costs no
measurable accuracy at the racket contact. bench_predict.py times a fit on the machine.
"""
import multiprocessing as mp
import queue
import time
import traceback

import numpy as np


def _worker(lenses, size, params, local, inq, outq):
    try:
        from balltrack.camera import LiveCameras
        from balltrack.predict.engine import Frame, Predictor
        from balltrack.physics.flight import simulate
        from balltrack.predict.propagate import propagate
        cams = LiveCameras(lenses, size)
        pr = Predictor(cams, params, local=local)
        simulate(np.zeros(3), np.ones(3), [0.1])                    # load / compile before the first ball
        propagate(np.ones((1, 3)), np.ones((1, 3)), 0.0, params, horizon=0.05)
        outq.put(("ready",))
        while True:
            msgs = [inq.get()]
            while True:
                try:
                    msgs.append(inq.get_nowait())
                except queue.Empty:
                    break
            stop = any(m is None for m in msgs)
            msgs = [m for m in msgs if m is not None]
            for i, (k, ball, poses, t, t_cam) in enumerate(msgs):
                for c, (rv, tv) in poses.items():
                    cams.set(k, c, rv, tv)
                last = i == len(msgs) - 1
                t0 = time.perf_counter()
                try:
                    f = None if ball is None else Frame(k, t, t_cam, {c: ball[c] for c in ("cam0", "cam1")},
                                                        np.asarray(ball["X"], float))
                    p = pr.update(k, f, fit=last)
                except Exception:               # one bad frame must not end the predictor: drop this shot
                    outq.put(("warn", k, traceback.format_exc()))
                    pr._reset()
                    continue
                if last and p is not None and p.k == k:
                    outq.put(("pred", k, p.to_json(), time.perf_counter() - t0, len(msgs)))
            if stop:
                outq.put(("done",))
                return
    except Exception:
        outq.put(("error", traceback.format_exc()))


class PredictorProcess:
    def __init__(self, lenses, size, params, local=True):
        """lenses: {cam: (K, dist)} of the ball cameras; params: bounce params (predict/params)."""
        ctx = mp.get_context("spawn")
        self.inq, self.outq = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=_worker, args=(lenses, size, params, local, self.inq, self.outq), daemon=True)
        self.proc.start()
        self.fit_s, self.batch, self.warnings = [], [], []
        m = self.outq.get(timeout=300)                 # imports and the compiled code: seconds, once
        if m[0] == "error":
            raise RuntimeError("the predictor process failed:\n" + m[1])

    def send(self, k, ball, poses, t, t_cam):
        """ball: {cam0, cam1, X, value} or None; poses: {cam: (rvec, tvec) or (None, None)}."""
        self.inq.put((k, ball, poses, t, t_cam))

    def poll(self):
        """[(k the fit was made at, Prediction json)] published since the last poll (oldest first)."""
        out = []
        while True:
            try:
                m = self.outq.get_nowait()
            except queue.Empty:
                return out
            if m[0] == "error":
                raise RuntimeError("the predictor process failed:\n" + m[1])
            if m[0] == "warn":
                self.warnings.append((m[1], m[2]))
            if m[0] == "pred":
                out.append((m[1], m[2]))
                self.fit_s.append(m[3])
                self.batch.append(m[4])

    def close(self, timeout=30):
        """Stop after the frames already sent; returns the predictions published meanwhile."""
        self.inq.put(None)
        out, t_end = [], time.time() + timeout
        while time.time() < t_end:
            try:
                m = self.outq.get(timeout=max(0.01, t_end - time.time()))
            except queue.Empty:
                break
            if m[0] == "done":
                break
            if m[0] == "error":
                raise RuntimeError("the predictor process failed:\n" + m[1])
            if m[0] == "warn":
                self.warnings.append((m[1], m[2]))
            if m[0] == "pred":
                out.append((m[1], m[2]))
                self.fit_s.append(m[3])
                self.batch.append(m[4])
        self.proc.join(timeout=5)
        return out

    def report(self):
        f, b = np.array(self.fit_s) * 1000, np.array(self.batch)
        if not len(f):
            return {"fits": 0, "errors": len(self.warnings)}
        return {"fits": len(f), "fit_ms_mean": round(float(f.mean()), 1), "fit_ms_p90": round(float(np.percentile(f, 90)), 1),
                "frames_per_fit_mean": round(float(b.mean()), 2), "frames_per_fit_max": int(b.max()),
                "errors": len(self.warnings), "first_error": self.warnings[0][1].splitlines()[-1] if self.warnings else None}

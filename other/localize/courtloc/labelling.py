"""Labels from the moving robot, and the network inputs to train on them.

`label-take` makes a stretch of a robot take labellable with the ball tracker's own tools: a
ball-tracker take of the stretch (synced videos, as balltrack-take) plus what its pick-frames
needs, from this package's live pipeline: the tracked ball and each camera's peaks
(detections_net / tracked_net), the physics fit (fitted_net) and each pair's cameras
(cams_per_pair.npz: the robot moves, so the fit is projected with each pair's own cameras).
Then: `balltrack pick-frames`, `balltrack label`.

`build-training` turns those labels into training data. On a moving robot the network doesn't
see raw frames: live mode gives it the neighbouring frames and a keyframe background warped into
the frame's view. So the stretch is replayed through the same code (LiveRobot._input) and, at
each labelled image, a REGION-px square around the label (anywhere, for a no-ball image) of
those inputs is saved for balltrack.net.data.StoredImages.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .balltake import subset_pairs, synced_videos
from .calib import masks_for
from .live import STEP, LiveRobot, run as live_run
from .track import Tracker

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.camera import save_cameras, Camera   # noqa: E402
from balltrack.label.store import LabelStore        # noqa: E402

SEGMENT = "M"
REGION = 384
BALL_MASK_PX = 16
CAMS = ("cam0", "cam1")


def _pair_map(take, take_dir):
    """{this package's pair: the label take's pair}, by cam0 frame."""
    with open(take_dir / "synced_frames.csv", newline="") as f:
        sub = {int(r["cam0_frame"]): int(r["pair"]) for r in csv.DictReader(f)}
    return {p: sub[int(f0)] for p, f0 in enumerate(take.pairs[:, 0]) if int(f0) in sub}


def label_take(take, rig, nominal, crt, t0, t1, out, net, players=None, log=print, videos=True):
    """videos=False: no synced videos (nothing to look at in the label tool; enough for fit labels)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, off = subset_pairs(take.dir, out, t0, t1)
    if videos:
        log(f"{len(rows)} frame pairs; building synced videos")
        synced_videos(take.dir, out, rows)
    info = json.loads((take.dir / "info.json").read_text())
    info["subset"] = {"from_take": take.dir.name, "t0": t0, "t1": t1, "offset_ns": off,
                      "pairs": len(rows), "moving": True}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    for name in ("cam0_timestamps.csv", "cam1_timestamps.csv"):
        (out / name).write_bytes((take.dir / name).read_bytes())
    seg = out / "track" / SEGMENT
    seg.mkdir(parents=True, exist_ok=True)
    (out / "track" / "segments.json").write_text(json.dumps({SEGMENT: {"t0": 0.0, "t1": float(t1 - t0)}}))

    t = np.array([take.pair_time(p) for p in range(len(take.pairs))])
    p0, p1 = int(np.searchsorted(t, t0)), int(np.searchsorted(t, t1))
    log("running the live pipeline over the stretch")
    live_dir = seg / "live"
    live_run(take, rig, nominal, crt, live_dir, net, p0, p1, players, log=log)
    from .ballfit import fit_ball
    fit_ball(take, live_dir, log=log)

    m = _pair_map(take, out)
    d = json.loads((live_dir / "balltrack.json").read_text())
    fitted = json.loads((live_dir / "fitted.json").read_text())["frames"]
    z = np.load(live_dir / "balltrack_cams.npz")
    n = len(rows)
    sub = lambda dct: {str(m[int(k)]): v for k, v in dct.items() if int(k) in m}
    stereo = sub(d["stereo"])
    (seg / "detections_net.json").write_text(json.dumps(
        {"k0": 0, "k1": n, "detector": "net", "stereo": stereo, "pairs": {}, "cams": sub(d["cams"])}))
    (seg / "tracked_net.json").write_text(json.dumps({"k0": 0, "k1": n, "stereo": stereo}))
    (seg / "fitted_net.json").write_text(json.dumps({"frames": sub(fitted)}))
    rv = {c: np.full((n, 3), np.nan) for c in (0, 1)}
    tv = {c: np.full((n, 3), np.nan) for c in (0, 1)}
    for p, k in m.items():
        for c in (0, 1):
            rv[c][k], tv[c][k] = z[f"rvec{c}"][p], z[f"tvec{c}"][p]
    np.savez(seg / "cams_per_pair.npz", rvec0=rv[0], tvec0=tv[0], rvec1=rv[1], tvec1=tv[1])
    # cameras.json (the label tool's epipolar curves; the robot moves, so only roughly right):
    # the pair in the middle with a pose.
    ok = [k for k in range(n) if np.isfinite(rv[0][k]).all()]
    if not videos:
        return {"pairs": n, "tracked": sum(v is not None for v in stereo.values()), "fitted": len(fitted),
                "out": str(out), "segment": SEGMENT}
    mid = ok[len(ok) // 2]
    save_cameras(seg / "cameras.json", {f"cam{c}": Camera(take.lens(c).K, take.lens(c).dist, rv[c][mid], tv[c][mid],
                                                          tuple(take.lens(c).size)) for c in (0, 1)},
                 {"report": {"source": f"robot pose at pair {mid} (moving: approximate)"}})
    return {"pairs": n, "tracked": sum(v is not None for v in stereo.values()), "fitted": len(fitted),
            "out": str(out), "segment": SEGMENT}


class _Replay(LiveRobot):
    """LiveRobot that searches nothing and, at the wanted pairs, saves its network inputs."""

    def __init__(self, *a, want=None, save=None, **kw):
        super().__init__(*a, **kw)
        self.want, self.save = want or {}, save

    def _candidates(self, frames, boxes):
        return {c: [] for c in CAMS}

    def _network(self, items):
        return [], [], []                       # (the batched search's network call: none either)

    def _end(self, k, images, pose, ball):
        super()._end(k, images, pose, ball)
        if k in self.want and pose is not None:
            self.save(self, k)


def build_training(take, rig, nominal, crt, label_dir, out, corners=True, seed=0, log=print,
                   sources=("human",), every=1):
    """Replays the label take's stretch and saves REGION-px inputs at its labels of `sources`
    ("human": clicked; "fit": fit-labels)."""
    label_dir, out = Path(label_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seg = label_dir / "track" / SEGMENT
    store = LabelStore(seg / "labels")
    split = {k: cl["split"] for cl in json.loads((seg / "labels" / "frames.json").read_text())["clips"]
             for k in cl["pairs"]}
    inv = {k: p for p, k in _pair_map(take, label_dir).items()}
    want = {}
    for c in CAMS:
        for k, r in store.data[c].items():
            if r["source"] in sources and k in inv:
                want.setdefault(inv[k], []).append((c, k, r))
    negs = []
    nf = seg / "labels" / "negatives.json"
    if "fit" in sources and nf.is_file():                    # fit-labels' look-alikes
        nd = json.loads(nf.read_text())
        for d in nd["negatives"]:
            if d["pair"] in inv:
                want.setdefault(inv[d["pair"]], []).append((d["cam"], d["pair"], {**d, "neg": True, "split": nd["split"]}))
                negs.append(d)
    if every > 1:                                            # neighbouring frames are near-duplicates: keep
        want = {p: [x for x in v if x[2].get("neg") or x[1] % every == 0] for p, v in want.items()}   # 1 in `every` ball labels
        want = {p: v for p, v in want.items() if v}
    if not want:
        raise ValueError(f"no {'/'.join(sources)} labels in {seg / 'labels'}")
    rng = np.random.default_rng(seed)
    lenses = [take.lens(0), take.lens(1)]
    masks = masks_for(take)
    W, H = lenses[0].size
    saved = []

    def save(live, p):
        for c, k, r in want[p]:
            if r.get("neg"):
                _save_negative(live, c, k, r, rng, out, saved, W, H)
                continue
            if r["visible"]:
                cx, cy = r["u"] + rng.integers(-REGION // 3, REGION // 3), r["v"] + rng.integers(-REGION // 3, REGION // 3)
            else:
                cx, cy = rng.integers(REGION // 2, W - REGION // 2), rng.integers(REGION // 2, H - REGION // 2)
            x0 = int(np.clip(cx - REGION // 2, 0, W - REGION))
            y0 = int(np.clip(cy - REGION // 2, 0, H - REGION))
            x, mask = live._input(c, (x0, y0, x0 + REGION, y0 + REGION), live.frames_now)
            g = lambda i: np.clip(np.round(x[i] * 255), 0, 255).astype(np.uint8)
            f = out / f"{c}_{k:06d}.npz"
            np.savez_compressed(f, prev=g(0), cur=g(1), next=g(2), bg=g(3), mask=mask > 0, cam=c, pair=k,
                                visible=r["visible"], u=(r["u"] - x0) if r["visible"] else -1.0,
                                v=(r["v"] - y0) if r["visible"] else -1.0, split=split.get(k, "train"))
            saved.append(f)

    trk = Tracker(lenses, rig, masks, nominal, court=crt, corners=corners)
    live = _Replay(lenses, rig, masks, net=_NoNet(), want=want, save=save)
    p0, p1 = min(want) - 9 * 114, max(want) + STEP + 1      # keyframes reach back 8 s
    p0 = max(p0, 0)
    for i, (pair, a0, a1) in enumerate(take.frames(p0, p1)):
        tt = take.pair_time(pair)
        if i % 4 == 0 or trk.seed is None:
            rec = trk.step(pair, tt, [a0, a1])
            pose = (rec.R, rec.t_vec) if rec.R is not None else None
        else:
            pose = trk.predict(tt) if trk.seed is not None else None
        live.push_pair(pair, {"cam0": a0, "cam1": a1}, pose)
        if (i + 1) % 1000 == 0:
            log(f"pair {pair}: {len(saved)} inputs saved")
    log(f"{len(saved)} inputs saved in {out}")
    return saved


def _save_negative(live, c, k, r, rng, out, saved, W, H):
    """A no-ball REGION-px square around a look-alike; if the ball is in it too, the ball's
    surroundings (BALL_MASK_PX) are masked out (neither ball nor no-ball to the loss)."""
    cx, cy = r["u"] + rng.integers(-REGION // 6, REGION // 6), r["v"] + rng.integers(-REGION // 6, REGION // 6)
    x0 = int(np.clip(cx - REGION // 2, 0, W - REGION))
    y0 = int(np.clip(cy - REGION // 2, 0, H - REGION))
    x, mask = live._input(c, (x0, y0, x0 + REGION, y0 + REGION), live.frames_now)
    ys, xs = np.mgrid[0:REGION, 0:REGION]
    mask = (mask > 0) & (np.hypot(xs - (r["ball_u"] - x0), ys - (r["ball_v"] - y0)) > BALL_MASK_PX)
    g = lambda i: np.clip(np.round(x[i] * 255), 0, 255).astype(np.uint8)
    f = out / f"{c}_{k:06d}_neg.npz"
    np.savez_compressed(f, prev=g(0), cur=g(1), next=g(2), bg=g(3), mask=mask, cam=c, pair=k,
                        visible=False, u=-1.0, v=-1.0, split=r["split"])
    saved.append(f)


class _NoNet:
    """Stands in for a NetDetector when only inputs are wanted."""
    device, thr = "cpu", 0.1

    class model:                              # noqa: N801  (LiveBall reads .model)
        @staticmethod
        def half():
            return None

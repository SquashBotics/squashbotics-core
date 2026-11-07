"""A self-contained labelling packet: one .html file with the frames and the detector's guesses
inside, for someone without the repo (`python -m courtloc label-packet`, then `import-packet`).

The frames are the ones balltrack's pick-frames would choose on a label-take (where the detector
misses the ball, fires on look-alikes, or is unsure; plus a few random), in clips of consecutive
pairs, cut from the take's raw videos. The labeller opens the file in a browser, clicks the
ball in both cameras (or marks it not visible) and downloads results_<name>.json. import-packet
writes those clicks into the label-take's labels/ (cam0.csv, cam1.csv: source "human"; frames
between two clicks in a clip interpolated), ready for build-training.
"""
import base64
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.label import pick as _pick           # noqa: E402
from balltrack.label.store import LabelStore        # noqa: E402

from .labelling import SEGMENT                      # noqa: E402

CAMS = ("cam0", "cam1")
JPEG_Q = 88
HTML = Path(__file__).with_name("packet.html")


class _LabelTake:
    """What pick-frames reads from a take, for a (no-videos) label-take directory."""

    def __init__(self, take, lt):
        self.out_dir = lt / "track" / SEGMENT
        self.labels_dir = self.out_dir / "labels"
        self._n = sum(1 for _ in open(lt / "synced_frames.csv")) - 1
        self._lens = {c: take.lens(i) for i, c in enumerate(CAMS)}

    def pair_range(self):
        return 0, self._n

    def cameras(self):
        return {c: type("Lens", (), {"K": l.K, "dist": l.dist})() for c, l in self._lens.items()}


def _frames(lt):
    with open(lt / "synced_frames.csv", newline="") as f:
        return {int(r["pair"]): (int(r["cam0_frame"]), int(r["cam1_frame"])) for r in csv.DictReader(f)}


def _grab(video, wanted):
    """{frame index: JPEG bytes} for the wanted frames, reading the video in order from its
    start: seeking in MJPEG .mkv isn't frame-accurate (it landed frames off, so the clicks
    were saved on the wrong frames)."""
    cap = cv2.VideoCapture(str(video))
    hi = max(wanted)
    i, out = 0, {}
    while i <= hi:
        if i not in wanted:
            if not cap.grab():
                break
            i += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        out[i] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes()
        i += 1
    cap.release()
    return out


def _suggestion(stereo, peaks, c):
    """The detector's guess in camera c: its stereo pair's, else its strongest peak."""
    if stereo and stereo.get(c):
        return [round(float(x), 1) for x in stereo[c][:2]]
    if peaks.get(c):
        return [round(float(x), 1) for x in peaks[c][0][:2]]
    return None


def build_packet(take, lt, out, n=400, seed=0, log=print):
    lt, out = Path(lt), Path(out)
    t = _LabelTake(take, lt)
    clips, ev = _pick.pick(t, n, seed=seed)
    log("events: " + ", ".join(f"{k} {v}" for k, v in ev.items()))
    det = json.loads((t.out_dir / "detections_net.json").read_text())
    fr = _frames(lt)
    pairs = sorted({k for c in clips for k in c["pairs"]})
    imgs = {}
    for ci, c in enumerate(CAMS):
        got = _grab(take.dir / f"{c}.mkv", {fr[k][ci] for k in pairs})
        imgs[c] = {k: got.get(fr[k][ci]) for k in pairs}
        log(f"{c}: {sum(v is not None for v in imgs[c].values())}/{len(pairs)} frames")
    frames = []
    for cl in clips:
        for k in cl["pairs"]:
            d = det.get("cams", {}).get(str(k), {})
            st = det.get("stereo", {}).get(str(k))
            frames.append({"pair": k, "clip": cl["clip"], "kind": cl["kind"],
                           "img": {c: base64.b64encode(imgs[c][k]).decode() if imgs[c][k] else None for c in CAMS},
                           "sugg": {c: _suggestion(st, d, c) for c in CAMS}})
    meta = {"take": take.dir.name, "label_take": lt.name, "clips": clips, "n_frames": len(frames)}
    html = HTML.read_text().replace("/*PACKET*/null", json.dumps({"meta": meta, "frames": frames}))
    out.write_text(html)
    log(f"{len(clips)} clips, {len(frames)} frame pairs -> {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return out


def import_packet(lt, results, log=print):
    """Writes the clicks in results_*.json into lt's labels (a fresh labels_human/ is not
    needed: the fit labels there have source "fit", the clicks "human")."""
    lt = Path(lt)
    seg = lt / "track" / SEGMENT
    store = LabelStore(seg / "labels")
    fp = seg / "labels" / "frames.json"
    clips = {}
    for r in results:
        d = json.loads(Path(r).read_text())
        for cl in d["meta"]["clips"]:
            clips[cl["clip"]] = cl
        n = 0
        for key, lab in d["labels"].items():
            for c in CAMS:
                x = lab.get(c)
                if x == "none":
                    store.set(c, int(key), False, source="human")
                elif isinstance(x, list):
                    store.set(c, int(key), True, x[0], x[1], source="human")
                else:
                    continue
                n += 1
        log(f"{r}: {n} labels ({d.get('labeller') or 'unnamed'})")
    for cl in clips.values():
        for c in CAMS:
            store.fill_gaps(c, cl["pairs"])
    store.save()
    old = json.loads(fp.read_text())["clips"] if fp.is_file() else []
    have = {k for cl in old for k in cl["pairs"]}
    new = [cl for cl in clips.values() if not have & set(cl["pairs"])]
    fp.write_text(json.dumps({"clips": old + new}))
    log(f"labels -> {seg / 'labels'} ({len(new)} clips added to frames.json)")

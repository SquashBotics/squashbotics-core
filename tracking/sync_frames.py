#!/usr/bin/env python3
"""Pair cam0/cam1 frames by timestamp for each take.

The cameras aren't frame-locked and each drops frames independently, so
frame N on cam0 is not frame N on cam1. For every take this writes
synced_frames.csv: one row per matched pair (mutual nearest neighbours in
time, within half a frame period). Frame indices are 0-based and line up
with decode order in the .mkv files.

Usage: python3 sync_frames.py [recordings_dir]
"""
import csv
import json
import statistics
import sys
from pathlib import Path

DEFAULT_DIR = Path(__file__).parent / "videos @ ca" / "recordings"


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    frames = [int(r["frame"]) for r in rows]
    take = [int(r["pts_ns_from_take_start"]) for r in rows]
    pipe = [int(r["pts_ns_pipeline"]) for r in rows]
    assert frames == list(range(len(rows))), f"{path}: frame column not 0..N-1"
    return take, pipe


def nearest(ts, other):
    """For each t in sorted ts, index of the closest value in sorted other."""
    out, j = [], 0
    for t in ts:
        while j + 1 < len(other) and abs(other[j + 1] - t) <= abs(other[j] - t):
            j += 1
        out.append(j)
    return out


def sync_take(take_dir):
    t0, p0 = load(take_dir / "cam0_timestamps.csv")
    t1, p1 = load(take_dir / "cam1_timestamps.csv")

    # Both cameras must share the take-start epoch for the times to be comparable.
    base0 = {p - t for p, t in zip(p0, t0)}
    base1 = {p - t for p, t in zip(p1, t1)}
    assert len(base0) == 1 and base0 == base1, f"{take_dir.name}: clocks don't share a base"

    info = json.loads((take_dir / "info.json").read_text())
    period_ns = info["sync"]["frame_period_ms"] * 1e6
    tol_ns = period_ns / 2

    n01, n10 = nearest(t0, t1), nearest(t1, t0)
    pairs = [(i, j) for i, j in enumerate(n01) if n10[j] == i and abs(t1[j] - t0[i]) <= tol_ns]

    with open(take_dir / "synced_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "cam0_frame", "cam1_frame", "cam0_ns", "cam1_ns", "dt_ms", "mid_ns"])
        for k, (i, j) in enumerate(pairs):
            w.writerow([k, i, j, t0[i], t1[j], f"{(t1[j] - t0[i]) / 1e6:.3f}", (t0[i] + t1[j]) // 2])

    dts = [abs(t1[j] - t0[i]) / 1e6 for i, j in pairs]
    return {
        "take": take_dir.name,
        "cam0": len(t0),
        "cam1": len(t1),
        "pairs": len(pairs),
        "unpaired0": len(t0) - len(pairs),
        "unpaired1": len(t1) - len(pairs),
        "median_dt": statistics.median(dts),
        "max_dt": max(dts),
    }


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    print(f"{'take':22} {'cam0':>7} {'cam1':>7} {'pairs':>7} {'unp0':>6} {'unp1':>6} {'med|dt|ms':>10} {'max|dt|ms':>10}")
    for d in sorted(p for p in root.iterdir() if (p / "info.json").is_file()):
        s = sync_take(d)
        print(f"{s['take']:22} {s['cam0']:7} {s['cam1']:7} {s['pairs']:7} {s['unpaired0']:6} "
              f"{s['unpaired1']:6} {s['median_dt']:10.3f} {s['max_dt']:10.3f}")


if __name__ == "__main__":
    main()

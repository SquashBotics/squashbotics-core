#!/usr/bin/env python3
"""Build frame-paired videos from synced_frames.csv (see sync_frames.py).

For each take writes cam0_synced.mkv and cam1_synced.mkv containing only the
matched frames, in pair order: frame k of both files is pair k. The MJPEG
frames are copied byte-for-byte out of the source files (no re-encode), and
every frame is stamped (via mkvmerge) with the pair's mid_ns time, so output pts
are time-from-take-start rounded to Matroska's 1 ms.

verify() checks each output against the source: frame count, per-frame md5
against the source packet, pts against mid_ns, and a full decode.

Usage: python3 pair_videos.py [recordings_dir] [take ...]
"""
import csv
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_DIR = Path(__file__).parent / "videos @ ca" / "recordings"


def packets(mkv):
    """(offset, size) of every video frame's JPEG bytes in the file, in decode order."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pos,size", "-of", "csv=p=0", str(mkv)],
        check=True, capture_output=True, text=True).stdout
    # ffprobe prints fields in its own order (size, pos), and pos points at the
    # Matroska block header, not the payload, so find the JPEG SOI after it.
    res = []
    with open(mkv, "rb") as f:
        for size, pos in (l.split(",") for l in out.split()):
            size, pos = int(size), int(pos)
            f.seek(pos)
            head = f.read(32)
            off = pos + head.index(b"\xff\xd8")
            f.seek(off + size - 2)
            assert f.read(2) == b"\xff\xd9", f"{mkv}: packet at {pos} doesn't end with JPEG EOI"
            res.append((off, size))
    return res


def load_pairs(take_dir):
    with open(take_dir / "synced_frames.csv", newline="") as f:
        return [(int(r["cam0_frame"]), int(r["cam1_frame"]), int(r["mid_ns"])) for r in csv.DictReader(f)]


def build(take_dir, cam, frames, mids):
    src = (take_dir / f"{cam}.mkv").resolve()
    dst = take_dir / f"{cam}_synced.mkv"
    pk = packets(src)
    assert max(frames) < len(pk)

    with tempfile.TemporaryDirectory(dir=take_dir) as tmp:
        # Stream-copy the chosen JPEGs into a placeholder-rate mkv...
        raw = Path(tmp) / "raw.mkv"
        ff = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "mjpeg", "-framerate", "120", "-i", "-",
             "-c", "copy", str(raw)], stdin=subprocess.PIPE)
        with open(src, "rb") as f:
            for fr in frames:
                off, size = pk[fr]
                f.seek(off)
                ff.stdin.write(f.read(size))
        ff.stdin.close()
        assert ff.wait() == 0, f"{dst.name}: ffmpeg failed"
        # ...then give every frame its pair's mid time.
        tc = Path(tmp) / "timestamps.txt"
        tc.write_text("# timestamp format v2\n" + "".join(f"{m / 1e6:.6f}\n" for m in mids))
        subprocess.run(["mkvmerge", "-q", "-o", str(dst), "--timestamps", f"0:{tc}", str(raw)], check=True)
    return src, pk, dst


def verify(src, pk, frames, mids, dst):
    md5 = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(dst), "-map", "0:v", "-c", "copy", "-f", "framemd5", "-"],
        check=True, capture_output=True, text=True).stdout
    hashes = [l.split(",")[-1].strip() for l in md5.splitlines() if l and not l.startswith("#")]
    pts = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
         "-of", "csv=p=0", str(dst)], check=True, capture_output=True, text=True).stdout.split()
    assert len(hashes) == len(pts) == len(frames), f"{dst.name}: {len(hashes)}/{len(pts)} frames, expected {len(frames)}"
    with open(src, "rb") as f:
        for k, (h, t, fr, mid) in enumerate(zip(hashes, pts, frames, mids)):
            off, size = pk[fr]
            f.seek(off)
            assert h == hashlib.md5(f.read(size)).hexdigest(), f"{dst.name}: frame {k} bytes differ from source frame {fr}"
            assert abs(float(t) * 1e9 - mid) <= 1e6, f"{dst.name}: frame {k} pts {t}s vs mid {mid} ns"
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", str(dst), "-fps_mode", "passthrough",
                          "-enc_time_base", "demux", "-f", "null", "-"],
                         capture_output=True, text=True)
    assert dec.returncode == 0 and not dec.stderr.strip(), f"{dst.name}: decode errors:\n{dec.stderr[:2000]}"


def main():
    args = sys.argv[1:]
    root = Path(args.pop(0)) if args and Path(args[0]).is_dir() and not (Path(args[0]) / "info.json").exists() else DEFAULT_DIR
    takes = [root / t for t in args] or sorted(p for p in root.iterdir() if (p / "synced_frames.csv").is_file())
    for d in takes:
        pairs = load_pairs(d)
        mids = [m for _, _, m in pairs]
        for ci, cam in enumerate(("cam0", "cam1")):
            frames = [p[ci] for p in pairs]
            src, pk, dst = build(d, cam, frames, mids)
            verify(src, pk, frames, mids, dst)
            print(f"{d.name} {cam}: {len(frames)} frames OK -> {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()

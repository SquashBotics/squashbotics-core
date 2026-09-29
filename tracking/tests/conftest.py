import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SERIALS = {"cam0": "305972320", "cam1": "307897933"}
# Roughly the real rig: low in the back-left corner, looking toward the front wall.
CENTERS = {"cam0": (0.40, 0.30, 0.50), "cam1": (0.70, 0.30, 0.50)}
TARGET = (4.0, 9.75, 1.2)


def make_video(path, seconds=2.0, offset=0.0, static=False):
    """Write a 960x600 MJPEG mkv test pattern; `offset` shifts its first pts (seconds).

    testsrc animates (scrolling gradient, counter); `static=True` loops its first frame as a
    still image instead, for tests that need an unchanging view.
    """
    if static:
        still = Path(path).with_suffix(".still.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc=size=960x600:rate=30", "-frames:v", "1", str(still)], check=True)
        src = ["-loop", "1", "-framerate", "30", "-t", str(seconds), "-i", str(still)]
    else:
        src = ["-f", "lavfi", "-i", f"testsrc=size=960x600:rate=30:duration={seconds}"]
    cmd = ["ffmpeg", "-v", "error", "-y", *src, "-c:v", "mjpeg", "-q:v", "3"]
    if offset:
        cmd += ["-output_ts_offset", str(offset)]
    subprocess.run(cmd + [str(path)], check=True)



def write_frames(path, frames, fps=30):
    """Encode a list of BGR uint8 frames as an MJPEG mkv."""
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "mjpeg", "-q:v", "2", str(path)],
        stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    assert p.wait() == 0

@pytest.fixture
def intrinsics():
    from balltrack.camera import load_factory_conf
    return {cam: load_factory_conf(REPO / "calib" / f"SN{sn}.conf") for cam, sn in SERIALS.items()}


@pytest.fixture
def synth_cams(intrinsics):
    from balltrack.camera import Camera, look_at
    cams = {}
    for cam, center in CENTERS.items():
        K, dist = intrinsics[cam]
        rvec, tvec = look_at(np.array(center), np.array(TARGET))
        cams[cam] = Camera(K, dist, rvec, tvec)
    return cams


@pytest.fixture
def fake_take(tmp_path):
    """A take directory (name has spaces and @) with info.json and placeholder videos."""
    d = tmp_path / "videos @ ca" / "take one"
    d.mkdir(parents=True)
    info = {"cameras": {"0": {"serial": SERIALS["cam0"]}, "1": {"serial": SERIALS["cam1"]}}}
    (d / "info.json").write_text(json.dumps(info))
    for cam in SERIALS:
        (d / f"{cam}_synced.mkv").touch()
    return d


BALL_FROM, BALL_TO = (1.0, 5.0, 0.8), (5.0, 8.5, 2.5)   # straight flight, metres
N_STEREO = 48


@pytest.fixture
def stereo_take(fake_take, synth_cams):
    """fake_take with synthetic videos of a dark ball flying past both synthetic cameras,
    flat grey median images and cameras.json. Returns (take_dir, truth), where truth[cam] is
    the (N_STEREO, 2) true pixel track."""
    import cv2
    from balltrack.camera import save_cameras
    from balltrack.take import Take
    a, b = np.array(BALL_FROM), np.array(BALL_TO)
    X = a + np.linspace(0, 1, N_STEREO)[:, None] * (b - a)
    bg = np.full((600, 960, 3), 170, np.uint8)
    take = Take(fake_take)
    truth = {}
    for cam, c in synth_cams.items():
        truth[cam] = c.project(X)
        frames = []
        for u, v in truth[cam]:
            f = bg.copy()
            cv2.circle(f, (int(round(u * 16)), int(round(v * 16))), 3 * 16, (30, 30, 30), -1,
                       cv2.LINE_AA, shift=4)
            frames.append(f)
        write_frames(fake_take / f"{cam}_synced.mkv", frames)
        cv2.imwrite(str(take.median_path(cam)), bg)
    save_cameras(take.cameras_path, synth_cams)
    return fake_take, truth

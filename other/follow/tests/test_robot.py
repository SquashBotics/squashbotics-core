import json
import threading
import urllib.request

from follow.robot import Robot, serve
from test_detect import scene
from test_marker import with_marker


class Frames:
    def __init__(self, frames):
        self.frames, self.i = list(frames), 0

    def read(self):
        if self.i >= len(self.frames):
            return True, None                                   # live stream: no new frame yet
        self.i += 1
        return True, self.frames[self.i - 1]


class FakeLink:
    def __init__(self):
        self.sent = []

    def set(self, cmd):
        self.sent.append(tuple(cmd))

    def status(self):
        return {"ok": True, "reply": "", "errors": 0, "sent": len(self.sent), "host": "fake"}


def _robot(frames):
    clock = {"t": 0.0}
    r = Robot(Frames(frames), FakeLink(), clock=lambda: clock["t"])
    return r, clock


def step(r, clock, n=1, dt=1 / 30):
    for _ in range(n):
        r.step()
        clock["t"] += dt


def test_nothing_moves_until_armed_then_commands_pass_then_stop():
    r, c = _robot([with_marker(100, 900, 360)] * 30)          # marker right of centre, same size
    r.heartbeat()
    step(r, c, 5)
    assert all(s == (0, 0, 0) for s in r.link.sent)            # disarmed
    assert not r.arm()                                         # no target yet
    r.set_target(scale=0.8)                                    # "keep it this size" x0.8: robot backs off
    assert r.arm()
    for _ in range(5):
        r.heartbeat()
        step(r, c)
    moving = r.link.sent[-1]
    assert moving[2] > 0 and moving[1] < 0                     # turn right, back off
    r.stop()
    step(r, c)
    assert r.link.sent[-1] == (0, 0, 0) and not r.safety.armed


def test_the_page_going_quiet_stops_it():
    r, c = _robot([with_marker(100)] * 60)
    r.heartbeat()
    step(r, c, 3)
    r.set_target(scale=0.8)
    r.arm()
    step(r, c, 40)                                             # >1 s without a heartbeat
    assert r.link.sent[-1] == (0, 0, 0) and not r.safety.armed


def test_no_video_sends_zeros():
    r, c = _robot([with_marker(100)] * 5)
    r.heartbeat()
    step(r, c, 5)
    r.set_target(scale=0.8)
    r.arm()
    for _ in range(20):                                        # the stream stalls
        r.heartbeat()
        step(r, c)
    assert r.link.sent[-1] == (0, 0, 0)


def test_control_page_api():
    r, c = _robot([with_marker(100)] * 5)
    step(r, c, 5)
    srv = serve(r, port=0)
    base = "http://127.0.0.1:%d" % srv.server_address[1]
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "STOP" in page and "Arm" in page
        post = lambda p: json.loads(urllib.request.urlopen(urllib.request.Request(base + p, method="POST")).read())
        assert post("/api/target")["ok"]
        st = json.loads(urllib.request.urlopen(base + "/api/status?hb=1").read())
        assert st["armed"] is False and st["target"] is not None and st["seen"] is True
        assert post("/api/arm")["ok"]
        assert post("/api/stop")["ok"] and not r.safety.armed
        assert urllib.request.urlopen(base + "/frame.jpg").read()[:2] == b"\xff\xd8"
    finally:
        srv.shutdown()

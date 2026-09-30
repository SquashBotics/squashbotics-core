"""The follow loop, on the Jetson: its camera -> marker -> command -> ESP32 -> Teensy -> motors.

    PYTHONPATH=~/follow/lib:~/follow python3 -m follow.robot     # (the follow-robot service)

Frames come from the recorder's local camera stream (it owns the cameras). Every frame the marker
is found, the controller turns its size and offset into `V x y r`, the safety gate decides
whether that may go out (armed + control page alive + marker seen recently; otherwise zeros), and
the ESP32 link sends it at 20 Hz. A control page (port 8090) shows the view and has Set target,
Arm and STOP: open it from a phone or laptop joined to "SRB-1". Nothing moves until Arm.
"""
import argparse
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from .app import _display, open_source
from .control import Controller, Settings, format_cmd
from .marker import MarkerTracker
from .safety import Safety

FRAME_EVERY_S = 0.2       # annotated view for the control page, 5 fps (the ESP32's Wi-Fi is slow)


class Robot:
    def __init__(self, source, link, clock=time.monotonic, settings=None):
        self.source, self.link, self.clock = source, link, clock
        self.tracker, self.ctrl, self.safety = MarkerTracker(), Controller(settings or Settings()), Safety()
        self.lock = threading.Lock()
        self.det, self.width, self.cmd, self.sent = None, None, (0, 0, 0), (0, 0, 0)
        self.jpg, self._jpg_t, self.fps, self._t = None, -1e9, 0.0, None

    # ---- the loop ------------------------------------------------------------------------ #
    def step(self):
        ok, frame = self.source.read()
        t = self.clock()
        with self.lock:
            det = None
            if ok and frame is not None:
                det = self.tracker.update(frame)
                self.width = frame.shape[1]
                if self._t is not None and t > self._t:
                    self.fps = 0.9 * self.fps + 0.1 / (t - self._t) if self.fps else 1 / (t - self._t)
                self._t = t
            self.det = det
            self.cmd = self.ctrl.update((det.cx, det.d, self.width) if det else None, t)
            self.sent = self.safety.gate(self.cmd, t, seen=det is not None)
            self.link.set(self.sent)
            if frame is not None and t - self._jpg_t >= FRAME_EVERY_S:
                img = _display(frame, det, None, self.ctrl.target, self.sent, self.ctrl.s.cap, self.fps)
                banner = ("ARMED" if self.safety.armed else "DISARMED: " + self.safety.reason)
                cv2.putText(img, banner, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 0, 255) if self.safety.armed else (0, 200, 255), 2)
                self.jpg = cv2.imencode(".jpg", cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1]))),
                                        [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes()
                self._jpg_t = t
        return ok

    # ---- control page actions ------------------------------------------------------------ #
    def heartbeat(self):
        with self.lock:
            self.safety.heartbeat(self.clock())

    def set_target(self, scale=1.0):
        with self.lock:
            if self.det is None:
                return False
            self.ctrl.set_target(self.det.d * scale)
            return True

    def arm(self):
        with self.lock:
            return self.safety.arm(self.clock(), self.ctrl.target is not None, self.det is not None)

    def stop(self, reason="STOP pressed"):
        with self.lock:
            self.safety.stop(reason)

    def nudge_cap(self, d):
        with self.lock:
            self.ctrl.s.cap = max(5, min(100, self.ctrl.s.cap + d))

    def status(self):
        with self.lock:
            return {"armed": self.safety.armed, "reason": self.safety.reason,
                    "seen": self.det is not None, "size": None if self.det is None else round(self.det.d, 1),
                    "target": self.ctrl.target, "cap": self.ctrl.s.cap, "cmd": format_cmd(self.cmd),
                    "sent": format_cmd(self.sent), "fps": round(self.fps, 1), "esp32": self.link.status()}


PAGE = """<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1,user-scalable=no">
<title>SRB Follow</title><style>
body{margin:0;background:#111;color:#eee;font:16px system-ui,sans-serif;text-align:center}
img{width:100%;max-width:640px;display:block;margin:0 auto;background:#000}
.row{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin:10px}
button{font:600 18px system-ui;border:0;border-radius:10px;padding:14px 18px;color:#fff;background:#30363d}
#arm{background:#2ea043}#stop{background:#da3633;font-size:28px;padding:22px;width:92%;max-width:600px}
#st{font:14px ui-monospace,monospace;color:#aaa;white-space:pre-wrap;margin:8px}
.armed{color:#ff5555!important;font-weight:700}
</style></head><body>
<img id=v src="/frame.jpg">
<div class=row><button id=stop>STOP</button></div>
<div class=row><button id=tgt>Set target (this size)</button><button id=arm>Arm</button>
<button id=dn>speed -</button><button id=up>speed +</button></div>
<div id=st>connecting...</div>
<script>
const $=id=>document.getElementById(id);
const post=u=>fetch(u,{method:'POST'}).then(r=>r.json()).catch(()=>({ok:false}));
$('stop').onclick=()=>post('/api/stop');
$('tgt').onclick=()=>post('/api/target');
$('arm').onclick=async()=>{const r=await post('/api/arm');if(!r.ok)alert(r.msg||'not armed')};
$('up').onclick=()=>post('/api/cap?d=5');$('dn').onclick=()=>post('/api/cap?d=-5');
document.onkeydown=e=>{if(e.code==='Space'){e.preventDefault();post('/api/stop')}};
setInterval(async()=>{try{const s=await (await fetch('/api/status?hb=1')).json();
 $('st').className=s.armed?'armed':'';
 $('st').textContent=(s.armed?'ARMED':'disarmed: '+s.reason)+'\\nmarker '+(s.seen?('seen, '+s.size+' px'):'not seen')+
 ', target '+(s.target?s.target.toFixed(0)+' px':'-')+', cap '+s.cap+'%\\nsending '+s.sent+'  ('+s.fps+' fps)'+
 '\\nESP32 '+(s.esp32.ok?'OK: '+s.esp32.reply:'NOT REACHABLE ('+s.esp32.errors+' errors)');}
 catch(e){$('st').textContent='robot not responding'}},250);
setInterval(()=>{$('v').src='/frame.jpg?'+Date.now()},250);
</script></body></html>"""


def serve(robot, port=8090):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            if isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            self._send(200, json.dumps(obj), "application/json")

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/":
                return self._send(200, PAGE, "text/html; charset=utf-8")
            if u.path == "/api/status":
                if "hb=1" in u.query:
                    robot.heartbeat()
                return self._json(robot.status())
            if u.path == "/frame.jpg":
                jpg = robot.jpg
                return self._send(200, jpg, "image/jpeg") if jpg else self.send_error(503)
            self.send_error(404)

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path == "/api/stop":
                robot.stop()
                return self._json({"ok": True})
            if u.path == "/api/target":
                ok = robot.set_target()
                return self._json({"ok": ok, "msg": "" if ok else "the marker isn't in view"})
            if u.path == "/api/arm":
                robot.heartbeat()
                ok = robot.arm()
                return self._json({"ok": ok, "msg": robot.safety.reason})
            if u.path == "/api/cap":
                robot.nudge_cap(int(q.get("d", ["0"])[0]))
                return self._json({"ok": True})
            self.send_error(404)

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main(argv=None):
    from .esp32 import ESP32Link
    ap = argparse.ArgumentParser(description="follow the marker: Jetson camera -> ESP32 -> motors")
    ap.add_argument("--url", default="http://127.0.0.1:8080/cam1", help="camera stream (the recorder's)")
    ap.add_argument("--esp32", default="192.168.4.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--cap", type=int, default=30, help="speed cap, percent")
    a = ap.parse_args(argv)
    link = ESP32Link(a.esp32)
    robot = Robot(open_source(a.url), link, settings=Settings(cap=a.cap))
    srv = serve(robot, a.port)
    print(f"follow robot: camera {a.url}, ESP32 {a.esp32}, control page on port {a.port}", flush=True)
    try:
        while True:
            robot.step()
    except KeyboardInterrupt:
        pass
    finally:
        robot.stop("shutting down")
        srv.shutdown()
        link.stop()                          # ends on zeros


if __name__ == "__main__":
    main()

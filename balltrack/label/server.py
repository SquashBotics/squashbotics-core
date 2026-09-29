"""Local ball-labelling tool: `python -m balltrack label <take> [--segment S]`."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..camera import SVGA
from ..stereo import epipolar_polyline
from ..take import CAMS
from .store import LabelStore

STATIC = Path(__file__).with_name("static")
FRAME_RE = re.compile(r"^/frame/(cam[01])/(\d+)\.jpg$")


def load_session(take):
    fp, sp = take.labels_dir / "frames.json", take.labels_dir / "suggestions.json"
    if not fp.is_file():
        raise FileNotFoundError(f"missing {fp}: run bootstrap first")
    clips = json.loads(fp.read_text())["clips"]
    sugg = json.loads(sp.read_text()) if sp.is_file() else {}
    return clips, sugg


def make_server(take, port, host="127.0.0.1"):
    clips, sugg = load_session(take)
    clip_of = {k: cl for cl in clips for k in cl["pairs"]}
    store = LabelStore(take.labels_dir)
    cams = take.cameras()
    frames = {c: take.frames(c) for c in CAMS}
    lock = threading.Lock()

    def labels_json(pairs=None):
        return {c: {str(p): r for p, r in store.data[c].items() if pairs is None or p in pairs}
                for c in CAMS}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype, cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            m = FRAME_RE.match(self.path)
            if self.path == "/":          # one image at a time: click the ball
                self._send(200, (STATIC / "quick.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/pair":    # the two-camera tool with guesses and epipolar curves
                self._send(200, (STATIC / "label.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/session":
                with lock:
                    self._json({"clips": clips, "suggestions": sugg, "labels": labels_json(),
                                "counts": store.counts(), "image_size": list(SVGA)})
            elif m:
                cam, k = m.group(1), int(m.group(2))
                if not 0 <= k < len(frames[cam]):
                    return self._send(404, b"no such frame", "text/plain")
                self._send(200, frames[cam].jpeg(k), "image/jpeg", cache=True)
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            cam = body.get("cam")
            if cam not in CAMS:
                return self._json({"error": f"unknown camera {cam!r}"}, 400)
            if self.path == "/api/label":
                pair = body.get("pair")
                if pair not in clip_of:
                    return self._json({"error": f"pair {pair!r} is not in this session"}, 400)
                with lock:
                    if body.get("clear"):
                        store.clear(cam, pair)
                    elif body.get("visible"):
                        store.set(cam, pair, True, body["u"], body["v"])
                    else:
                        store.set(cam, pair, False)
                    clip_pairs = clip_of[pair]["pairs"]
                    store.fill_gaps(cam, clip_pairs)
                    store.save()
                    resp = {"labels": labels_json(set(clip_pairs)), "counts": store.counts()}
                self._json(resp)
            elif self.path == "/api/epiline":
                other = "cam1" if cam == "cam0" else "cam0"
                poly = epipolar_polyline(cams[cam], cams[other], [body["u"], body["v"]])
                self._json({"cam": other, "polyline": poly.tolist()})
            else:
                self._send(404, b"not found", "text/plain")

    return ThreadingHTTPServer((host, port), Handler)


def serve(take, port=8766):
    srv = make_server(take, port)
    print(f"Label tool: http://127.0.0.1:{srv.server_address[1]}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

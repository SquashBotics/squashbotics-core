"""Local web tool for clicking court landmarks: `python -m balltrack calib-click <take>`."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from ..camera import SVGA
from ..court import LANDMARKS
from ..take import CAMS
from .overlay import court_polylines, visible_landmarks
from .pose import MIN_POINTS, rms, solve_pose

STATIC = Path(__file__).with_name("static")


def solve_view(clicks, K, dist):
    """Pose + diagnostics for one camera's clicks; errors are returned, never raised."""
    if len(clicks) < MIN_POINTS:
        return {"solved": False, "needed": MIN_POINTS - len(clicks)}
    names = sorted(clicks)
    try:
        cam, res = solve_pose(names, [clicks[n] for n in names], K, dist)
    except (ValueError, cv2.error) as e:
        return {"solved": False, "error": str(e)}
    return {
        "solved": True,
        "rms": rms(res),
        "residuals": {n: float(r) for n, r in zip(names, res)},
        "projected": {n: uv.tolist() for n, uv in visible_landmarks(cam).items()},
        "wireframe": [p.tolist() for p in court_polylines(cam)],
    }


def make_server(take, port, host="127.0.0.1"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path == "/":
                self._send(200, (STATIC / "click.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path in (f"/img/{c}.png" for c in CAMS):
                self._send(200, take.median_path(self.path[5:9]).read_bytes(), "image/png")
            elif self.path == "/api/state":
                self._json({"landmarks": {n: list(p) for n, p in LANDMARKS.items()},
                            "clicks": take.load_clicks(), "image_size": list(SVGA)})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/clicks":
                return self._send(404, b"not found", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            cam, new = body.get("cam"), body.get("clicks", {})
            if cam not in CAMS:
                return self._json({"error": f"unknown camera {cam!r}"}, 400)
            unknown = [n for n in new if n not in LANDMARKS]
            if unknown:
                return self._json({"error": f"unknown landmarks {unknown}"}, 400)
            clicks = take.load_clicks()
            clicks[cam] = {n: [float(u), float(v)] for n, (u, v) in new.items()}
            take.save_clicks(clicks)
            K, dist = take.intrinsics(cam)
            self._json(solve_view(clicks[cam], K, dist))

    return ThreadingHTTPServer((host, port), Handler)


def serve(take, port=8765):
    srv = make_server(take, port)
    print(f"Calibration tool: http://127.0.0.1:{srv.server_address[1]}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

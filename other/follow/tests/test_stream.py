import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from follow.app import open_source
from test_marker import with_marker


def _server(frames_per_connection):
    jpg = cv2.imencode(".jpg", cv2.resize(with_marker(200), (640, 400)))[1].tobytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                for _ in range(frames_per_connection):        # then drop the connection
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg + b"\r\n")
                    time.sleep(1 / 60)
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_reads_a_live_mjpeg_stream_and_reconnects_after_a_drop():
    srv = _server(frames_per_connection=40)
    src = open_source(f"http://127.0.0.1:{srv.server_address[1]}/cam1")
    try:
        got = []
        t0 = time.time()
        while len(got) < 70 and time.time() - t0 < 15:        # more frames than one connection gives
            ok, f = src.read()                   # (True, None) = no new frame yet: keep going
            assert ok
            if f is not None:
                got.append(f.shape)
        assert len(got) >= 70 and got[0] == (400, 640, 3)
    finally:
        src.release()
        srv.shutdown()

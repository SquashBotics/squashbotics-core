import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from follow.esp32 import ESP32Link


class FakeESP32:
    """Answers /cmd like the esp32_bridge firmware and records what it got."""

    def __init__(self):
        self.got = []
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                cmd = tuple(int(q[k][0]) for k in ("x", "y", "r"))
                outer.got.append((time.monotonic(), cmd, int(q["s"][0])))
                body = ("x=%d y=%d r=%d" % cmd).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.host = "127.0.0.1:%d" % self.srv.server_address[1]


def test_sends_the_latest_command_at_20_hz_then_zeros_when_it_goes_stale():
    esp = FakeESP32()
    link = ESP32Link(esp.host)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.5:
            link.set((3, 12, -5))
            time.sleep(0.02)
        time.sleep(0.6)                                    # the caller went quiet
        rates = [g for g in esp.got if g[0] - t0 < 0.5]
        assert 7 <= len(rates) <= 14                        # ~20 Hz
        assert all(g[1] == (3, 12, -5) and g[2] == 100 for g in rates[1:])
        assert esp.got[-1][1] == (0, 0, 0)                 # stale -> zeros
        assert link.status()["ok"]
    finally:
        link.stop()
        esp.srv.shutdown()
    assert esp.got[-1][1] == (0, 0, 0)                     # stop always ends on zeros


def test_esp32_unreachable_reports_down_without_crashing():
    link = ESP32Link("127.0.0.1:9", timeout=0.1)          # nothing listens there
    try:
        link.set((0, 10, 0))
        time.sleep(0.4)
        st = link.status()
        assert not st["ok"] and st["errors"] > 0
    finally:
        link.stop()

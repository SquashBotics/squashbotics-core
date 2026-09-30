"""The link to the ESP32 bridge ("SRB-1" access point, 192.168.4.1): drive commands over Wi-Fi.

The esp32_bridge firmware takes `GET /cmd?x=&y=&r=&s=` (x right, y forward, r clockwise, each
-100..100, scaled by s/100) and forwards `V x y r` to the Teensy at 20 Hz; it zeroes the drive if
requests stop for 500 ms, and the Teensy stops the motors after 300 ms without a command. This
link sends the latest command at 20 Hz (s=100: the command is already speed-capped), and sends
zeros whenever the caller hasn't updated it for STALE_S, so a stalled or crashed caller stops the
robot even before the firmware's own watchdogs do. stop() always ends on zeros.
"""
import http.client
import threading
import time

RATE_HZ = 20
STALE_S = 0.3


class ESP32Link:
    def __init__(self, host="192.168.4.1", timeout=0.25):
        self.host, self.timeout = host, timeout
        self._lock = threading.Lock()
        self._cmd, self._t = (0, 0, 0), 0.0
        self._last_ok, self._reply, self._errors, self._sent = None, "", 0, 0
        self._conn = None
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set(self, cmd):
        with self._lock:
            self._cmd, self._t = tuple(int(v) for v in cmd), time.monotonic()

    def _send(self, cmd):
        try:
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self.host, timeout=self.timeout)
            self._conn.request("GET", "/cmd?x=%d&y=%d&r=%d&s=100" % cmd)
            r = self._conn.getresponse()
            body = r.read().decode(errors="replace")
            with self._lock:
                self._last_ok, self._reply, self._sent = time.monotonic(), body, self._sent + 1
        except (OSError, http.client.HTTPException):
            with self._lock:
                self._errors += 1
            if self._conn is not None:
                self._conn.close()
            self._conn = None

    def _loop(self):
        period = 1.0 / RATE_HZ
        nxt = time.monotonic()
        while not self._stop:
            with self._lock:
                fresh = time.monotonic() - self._t <= STALE_S
                cmd = self._cmd if fresh else (0, 0, 0)
            self._send(cmd)
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))

    def status(self):
        with self._lock:
            ok = self._last_ok is not None and time.monotonic() - self._last_ok < 1.0
            return {"ok": ok, "reply": self._reply, "errors": self._errors, "sent": self._sent,
                    "host": self.host}

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2.0)
        for _ in range(3):                      # make sure the robot is told to stop
            self._send((0, 0, 0))
        if self._conn is not None:
            self._conn.close()

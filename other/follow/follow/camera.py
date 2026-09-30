"""Always the newest camera frame.

A webcam queues frames while the program is busy; reading them one by one after a slow frame
means working through old images, so the picture (and the robot) falls behind reality. A
background thread reads continuously and keeps only the latest; `read()` returns the newest frame
not handed out yet, waiting briefly for one if needed.
"""
import threading


class LatestFrame:
    def __init__(self, cam, timeout=2.0):
        self.cam, self.timeout = cam, timeout
        self._cond = threading.Condition()
        self._frame, self._seq, self._given, self._ok = None, 0, 0, True
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop:
            ok, frame = self.cam.read()
            with self._cond:
                if not ok:
                    self._ok = False
                    self._cond.notify_all()
                    return
                self._frame, self._seq = frame, self._seq + 1
                self._cond.notify_all()

    def read(self):
        with self._cond:
            self._cond.wait_for(lambda: self._seq > self._given or not self._ok, self.timeout)
            if self._seq > self._given:
                self._given = self._seq
                return True, self._frame
            return False, None

    def release(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        self.cam.release()

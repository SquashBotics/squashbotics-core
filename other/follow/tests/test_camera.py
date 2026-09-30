import threading
import time

import numpy as np

from follow.camera import LatestFrame


class SlowCam:
    """Produces numbered frames at 100 fps, like a camera that queues them."""

    def __init__(self):
        self.n = 0

    def read(self):
        time.sleep(0.01)
        self.n += 1
        return True, np.full((4, 4, 3), self.n % 256, np.uint8)

    def release(self):
        pass


def test_always_hands_over_the_newest_frame_not_a_queued_one():
    lf = LatestFrame(SlowCam())
    try:
        ok, a = lf.read()
        time.sleep(0.2)                                 # the program was busy for 200 ms
        ok, b = lf.read()
        assert ok and int(b[0, 0, 0]) - int(a[0, 0, 0]) >= 15   # skipped ahead, didn't replay the queue
        ok, c = lf.read()                               # never the same frame twice
        assert int(c[0, 0, 0]) > int(b[0, 0, 0])
    finally:
        lf.release()


def test_reports_end_of_stream():
    class Two:
        k = 0
        def read(self):
            self.k += 1
            return (self.k <= 2), (np.zeros((2, 2, 3), np.uint8) if self.k <= 2 else None)
        def release(self):
            pass
    lf = LatestFrame(Two())
    got = [lf.read()[0] for _ in range(4)]
    lf.release()
    assert got[-1] is False

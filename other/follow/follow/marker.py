"""Find the printed target: one ArUco marker, DICT_4X4_50 id 0.

4x4 is the coarsest ArUco grid, so for a given printed size each cell is as big as possible: it
reads from furthest away and survives motion blur and soft focus best. OpenCV's detector gives
the marker's four corners; the robot needs its centre (to turn toward it) and its size (to
approach until it looks big enough). Size = the mean side length in px, which doesn't change when
the marker is rotated in the image.

MarkerTracker has the same interface as the ball Tracker (update(frame) -> Detection or None,
.window), so the app and the control logic are unchanged.
"""
from collections import deque

import cv2
import numpy as np

from .detect import Candidate, Detection

DICT = cv2.aruco.DICT_4X4_50
MARKER_ID = 0
SMOOTH_D, SMOOTH_C = 5, 3

_detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), cv2.aruco.DetectorParameters())


def find_marker(frame, marker_id=MARKER_ID):
    """Candidate(centre, side length px) of marker `marker_id`, or None."""
    corners, ids, _ = _detector.detectMarkers(frame)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) == marker_id:
            p = c.reshape(4, 2)
            side = float(np.mean(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)))
            cx, cy = p.mean(axis=0)
            return Candidate(float(cx), float(cy), side, 1.0)
    return None


class MarkerTracker:
    def __init__(self, marker_id=MARKER_ID):
        self.marker_id = marker_id
        self.window = None                    # the detector searches the whole frame: no window
        self.mode = "acquire"
        self.ds, self.cs = deque(maxlen=SMOOTH_D), deque(maxlen=SMOOTH_C)

    def update(self, frame):
        c = find_marker(frame, self.marker_id)
        if c is None:
            self.ds.clear(), self.cs.clear()
            self.mode = "acquire"
            return None
        self.mode = "follow"
        self.ds.append(c.d)
        self.cs.append((c.cx, c.cy))
        cx, cy = np.mean(self.cs, axis=0)
        return Detection(float(cx), float(cy), float(np.median(self.ds)), c)

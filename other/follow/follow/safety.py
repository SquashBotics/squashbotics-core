"""Whether a drive command may reach the robot.

- It starts disarmed. Arming needs a target size and the marker in view.
- Armed, commands pass while the control page keeps sending heartbeats; if it goes quiet for
  HEARTBEAT_S (phone locked, Wi-Fi dropped, tab closed) it disarms.
- The marker out of view for LOST_DISARM_S disarms (short dropouts only stop the drive, via the
  controller's own zero command).
- stop() (the STOP button) disarms at once. Disarmed, the command is always V 0 0 0.
"""

HEARTBEAT_S = 1.0
LOST_DISARM_S = 3.0
ZERO = (0, 0, 0)


class Safety:
    def __init__(self):
        self.armed, self.reason = False, "not armed yet"
        self._hb, self._seen = None, None

    def heartbeat(self, t):
        self._hb = t

    def arm(self, t, has_target, seen):
        if not has_target:
            self.reason = "set a target size first"
            return False
        if not seen:
            self.reason = "the marker must be in view to arm"
            return False
        self.armed, self.reason, self._seen, self._hb = True, "armed", t, t if self._hb is None else self._hb
        return True

    def stop(self, reason="stopped"):
        self.armed, self.reason = False, reason

    def gate(self, cmd, t, seen):
        if seen:
            self._seen = t
        if self.armed and (self._hb is None or t - self._hb > HEARTBEAT_S):
            self.stop("control page went quiet")
        if self.armed and (self._seen is None or t - self._seen > LOST_DISARM_S):
            self.stop("marker lost for too long")
        return tuple(cmd) if self.armed else ZERO

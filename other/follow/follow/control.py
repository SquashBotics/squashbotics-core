"""From what the camera sees to the drive command the robot would get.

- Forward/back (y): the ball looks smaller than the target size -> toward it, bigger -> back.
  The error is log(target / size), so "20% too small" and "20% too big" are equal and opposite.
- Turning (r) and sliding (x): the ball's horizontal offset from the image centre. Turning does
  most of the work, sliding helps (x = X_RATIO of r).
- Everything is clamped to the speed cap and sent as the Teensy firmware's `V x y r`
  (-100..100 each). With no target set, or the ball lost for longer than LOST_S (the Teensy's own
  watchdog time), the command is V 0 0 0.
"""
import math
from dataclasses import dataclass


@dataclass
class Settings:
    cap: int = 30                # max |x|, |y|, |r| (of 100)
    k_y: float = 120.0           # per unit of log(target / size)
    k_r: float = 100.0           # per unit of offset (ball at the frame edge = 1)
    x_ratio: float = 0.3         # sliding as a share of turning
    dead_size: float = 0.08      # +-8% of the target size: hold still
    dead_offset: float = 0.05    # +-5% of half the width: centred
    lost_s: float = 0.3


def _clamp(v, cap):
    return int(round(max(-cap, min(cap, v))))


def command(diameter, cx, width, target, s):
    """(x, y, r) for a ball of `diameter` px centred at `cx` in a frame `width` px wide."""
    err = math.log(target / diameter)
    y = 0.0 if abs(err) <= math.log(1 + s.dead_size) else s.k_y * err
    off = (cx - width / 2) / (width / 2)
    r = 0.0 if abs(off) <= s.dead_offset else s.k_r * off
    return _clamp(s.x_ratio * r, s.cap), _clamp(y, s.cap), _clamp(r, s.cap)


def format_cmd(cmd):
    return "V %d %d %d" % cmd


class Controller:
    """Holds the target size and the last time the ball was seen."""

    def __init__(self, settings=None):
        self.s = settings or Settings()
        self.target = None
        self.last = None             # (time seen, cx, diameter, width)

    def set_target(self, diameter):
        self.target = float(diameter)

    def clear(self):
        self.target = None

    def update(self, obs, t):
        """obs: (cx, diameter, width) or None when the ball wasn't found this frame."""
        if obs is not None:
            self.last = (t, *obs)
        if self.target is None or self.last is None or t - self.last[0] > self.s.lost_s:
            return (0, 0, 0)
        _, cx, d, w = self.last
        return command(d, cx, w, self.target, self.s)

"""Causal ("online") ball tracker: picks each frame's ball from that frame's stereo candidates
using only the past and present, so it can run live on the robot.

It stops guesses ping-ponging between the ball and look-alikes (shoes, rackets, clutter):

* Tracks: candidates are linked frame to frame by predicted position in pixels in both cameras.
  Pixels, not metres: depth is noisy at 9 m, image positions are not.
* Trust is earned: a new track's ball value is scaled by hits / CONFIRM, and only a track seen
  CONFIRM times can take the output. The output then stays with its track while that track is
  still seen, unless a confirmed challenger is SWITCH_MARGIN times better (hysteresis).
* Ping-pong: when the top-scoring track keeps swapping (PINGPONG_SWAPS times within
  PINGPONG_WINDOW frames), the least ball-like live track involved has its ball value cut by
  PINGPONG_FACTOR. Ball-like means a high value and fast image motion; shoes and clutter move
  little. This is re-decided every frame, so a ball that briefly looked slow (apex, bounce,
  before a serve) gets its value back as soon as it flies.
* Dropouts: if the output track goes unseen, show nothing for up to HOLD frames rather than
  jumping to another track, unless a confirmed challenger is clearly more ball-like.

ball value = candidate value (P0 * P1 * player factor) x min(1, hits / CONFIRM) x penalty

Detectors score on different scales, so the value cut-offs come in per-detector Settings:
the re-ranker's real balls score ~1.0, the network's ~0.25. The network also often puts two
peaks ~5 px apart on a close (large) ball; left alone they become twin tracks, and when the
twin that isn't being shown gets the frame's only sighting the output blanks, so network
candidates this close in both cameras are merged (strongest kept) first.
"""
from dataclasses import dataclass, field

import numpy as np

CAMS = ("cam0", "cam1")
GATE_PX, GATE_SPEED = 30.0, 0.6
MAX_GAP = 8
CONFIRM = 4
SWITCH_MARGIN = 2.0
PINGPONG_WINDOW, PINGPONG_SWAPS, PINGPONG_FACTOR = 10, 3, 0.1
HOLD = 3                # frames to show nothing (not jump) while the output track is unseen


@dataclass(frozen=True)
class Settings:
    spawn_min: float = 0.1     # a new track needs a candidate at least this ball-like
    out_min: float = 0.05      # show nothing below this ball value
    merge_px: float = 0.0      # merge candidates this close in both cameras (0: off)
    weak_value: float = 0.0    # a sighting under this value is weak (0: off)...
    weak_run: int = 3          # ...and from this many weak ones in a row the track isn't shown


RULES = Settings()                                          # motion blobs + re-ranker
# network: weak = a peak kept only for being in the ball's gate (value floor 0.02). On the held-out
# moving stretch, the 3rd+ such sighting in a row was the ball 8 times in 70 (racket rim, hands);
# a strong sighting 96% of the time. The track lives on, so it is shown again on the next strong one.
NET = Settings(spawn_min=0.02, out_min=0.01, merge_px=12.0, weak_value=0.03)


def merge_close(pairs, px):
    """Strongest first; drop candidates within px (in both cameras) of a kept one."""
    out = []
    for p in sorted(pairs, key=lambda p: -p["value"]):
        if all(max(np.hypot(*np.subtract(p[c], q[c])) for c in CAMS) > px for q in out):
            out.append(p)
    return out


@dataclass
class Track:
    id: int
    k: int
    uv: dict                       # cam -> np.array([u, v]) at the last sighting
    vel: dict                      # cam -> px per frame
    hits: int = 1
    values: list = field(default_factory=list)
    penalty: float = 1.0
    weak: int = 0                  # weak sightings in a row (Settings.weak_value)

    def predict(self, k):
        return {c: self.uv[c] + self.vel[c] * (k - self.k) for c in CAMS}

    def gate(self, k):
        dt = k - self.k
        return {c: GATE_PX * np.sqrt(dt) + GATE_SPEED * float(np.linalg.norm(self.vel[c])) * dt for c in CAMS}

    def ballness(self):
        """Recent mean value x an image-speed term: balls fly, shoes and clutter barely move."""
        speed = max(float(np.linalg.norm(self.vel[c])) for c in CAMS)
        return float(np.mean(self.values[-PINGPONG_WINDOW:])) * float(np.clip(speed / 6.0, 0.2, 1.0))


class OnlineTracker:
    def __init__(self, settings=RULES):
        self.tracks, self.next_id, self.out_id, self.top = [], 0, None, []
        self.settings = settings

    def _ball_value(self, t, cand):
        return cand["value"] * min(1.0, t.hits / CONFIRM) * t.penalty

    def step(self, k, pairs):
        """pairs: this frame's stereo candidates [{cam0, cam1, X, value}]. Returns the ball for
        frame k ({cam0, cam1, X, p, ball_value, value, track}) or None, using frames <= k only."""
        self.tracks = [t for t in self.tracks if k - t.k <= MAX_GAP]
        if self.settings.merge_px > 0:
            pairs = merge_close(pairs, self.settings.merge_px)
        cands = [dict(p, uv={c: np.asarray(p[c], float) for c in CAMS}) for p in pairs]
        links = []
        for ti, t in enumerate(self.tracks):
            pred, g = t.predict(k), t.gate(k)
            for ci, cd in enumerate(cands):
                d = max(float(np.linalg.norm(cd["uv"][c] - pred[c])) / g[c] for c in CAMS)
                if d <= 1.0:
                    links.append((d, ti, ci))
        live, used = {}, set()
        for _, ti, ci in sorted(links):
            if ti in live or ci in used:
                continue
            t, cd = self.tracks[ti], cands[ci]
            dt = k - t.k
            for c in CAMS:
                v = (cd["uv"][c] - t.uv[c]) / dt
                t.vel[c] = v if t.hits == 1 else 0.5 * t.vel[c] + 0.5 * v
            t.uv, t.k = cd["uv"], k
            t.hits += 1
            t.values.append(cd["value"])
            t.weak = t.weak + 1 if cd["value"] < self.settings.weak_value else 0
            live[ti] = ci
            used.add(ci)
        for ci, cd in enumerate(cands):
            if ci not in used and cd["value"] >= self.settings.spawn_min:
                self.tracks.append(Track(self.next_id, k, cd["uv"], {c: np.zeros(2) for c in CAMS},
                                         values=[cd["value"]]))
                self.next_id += 1
                live[len(self.tracks) - 1] = ci
        self._pingpong(k, live, cands)
        return self._choose(k, live, cands)

    def _pingpong(self, k, live, cands):
        for t in self.tracks:
            t.penalty = 1.0
        if not live:
            return
        top = max(live, key=lambda ti: cands[live[ti]]["value"])
        self.top.append((k, self.tracks[top].id))
        self.top = [(kk, i) for kk, i in self.top if k - kk < PINGPONG_WINDOW]
        ids = [i for _, i in self.top]
        if sum(a != b for a, b in zip(ids, ids[1:])) >= PINGPONG_SWAPS:
            involved = [self.tracks[ti] for ti in live if self.tracks[ti].id in set(ids)]
            if len(involved) >= 2:
                min(involved, key=Track.ballness).penalty = PINGPONG_FACTOR

    def _choose(self, k, live, cands):
        if not live:
            return None
        bv = {ti: self._ball_value(self.tracks[ti], cands[ci]) for ti, ci in live.items()}
        confirmed = [ti for ti in live if self.tracks[ti].hits >= CONFIRM]
        best = max(confirmed, key=bv.get, default=None)
        cur = next((ti for ti in live if self.tracks[ti].id == self.out_id), None)
        held = next((t for t in self.tracks if t.id == self.out_id and 0 < k - t.k <= HOLD), None)
        if cur is not None and (best is None or best == cur or bv[best] < SWITCH_MARGIN * bv[cur]):
            choice = cur
        elif cur is None and held is not None and (
                best is None or self.tracks[best].ballness() < SWITCH_MARGIN * held.ballness()):
            return None                    # the ball was missed this frame: wait, don't jump
        else:
            choice = best
        if choice is None or bv[choice] < self.settings.out_min:
            return None
        if self.tracks[choice].weak >= self.settings.weak_run:
            self.out_id = self.tracks[choice].id
            return None                    # following only weak peaks (a racket's rim): show nothing
        t, cd = self.tracks[choice], cands[live[choice]]
        self.out_id = t.id
        return {"cam0": [float(v) for v in cd["cam0"]], "cam1": [float(v) for v in cd["cam1"]],
                "X": [float(v) for v in cd["X"]], "p": bv[choice], "ball_value": bv[choice],
                "value": cd["value"], "track": t.id}


def track_range(frames, k0, k1, settings=RULES):
    """Run the tracker over pairs k0..k1-1 in order; frames maps pair -> candidate list."""
    tr = OnlineTracker(settings)
    return {k: tr.step(k, frames.get(k, [])) for k in range(k0, k1)}

"""3D player bodies from both cameras' pose keypoints, modelled as capsules, used to answer:
is this ball candidate actually on a player (shoe, clothing, limb, racket)?"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .stereo import triangulate

KP_CONF = 0.3
# COCO: 0 nose, 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees, 15/16 ankles
LIMBS = [(5, 7, 0.12), (7, 9, 0.10), (6, 8, 0.12), (8, 10, 0.10),
         (11, 13, 0.14), (13, 15, 0.12), (12, 14, 0.14), (14, 16, 0.12),
         (5, 6, 0.20), (11, 12, 0.20), (5, 11, 0.22), (6, 12, 0.22), (0, 5, 0.15), (0, 6, 0.15)]
FOOT_R, RACKET_R = 0.15, 0.22
WRISTS = (9, 10)
BODY_NEAR, BODY_FAR = 0.15, 0.40
BODY_FACTOR, RACKET_FACTOR = 0.02, 0.3
FOOT_FACTOR = 1e-4   # shoes: the commonest look-alike (user: x0.0001)
LOOSE_FACTOR, LOOSE_MARGIN = 0.05, 4.0
# Shoes in 2D: side-by-side cameras make heel-in-one-view / toe-in-the-other stereo matches that
# triangulate 0.4-1.3 m off, so "on a shoe" is judged in the images: within a shoe-sized radius
# (a fraction of that player's shin length in px) of an ankle in BOTH views, unless the candidate
# is clearly elsewhere in 3D.
FOOT_2D_FRACTION, FOOT_2D_MIN_PX, FOOT_2D_MAX_3D = 0.6, 12.0, 1.5


def triangulate_person(p0, p1, cam0, cam1):
    """(17, 3) joints (nan where either camera is unsure), median reprojection error, count."""
    X, errs = np.full((17, 3), np.nan), []
    for j in range(17):
        a, b = p0.keypoints[j], p1.keypoints[j]
        if a[2] >= KP_CONF and b[2] >= KP_CONF:
            X[j], (e0, e1) = triangulate(cam0, cam1, a[:2], b[:2])
            errs.append(max(e0, e1))
    return X, (float(np.median(errs)) if errs else np.inf), len(errs)


def match_people(ppl0, ppl1, cam0, cam1, max_err=10.0, min_joints=4):
    """One-to-one pairing of people across cameras by keypoint consistency, best first."""
    cands = []
    for i, a in enumerate(ppl0):
        for j, b in enumerate(ppl1):
            X, err, n = triangulate_person(a, b, cam0, cam1)
            if n >= min_joints and err <= max_err:
                cands.append((err, i, j, X))
    out, used0, used1 = [], set(), set()
    for _, i, j, X in sorted(cands, key=lambda c: c[0]):
        if i not in used0 and j not in used1:
            out.append((i, j, X))
            used0.add(i)
            used1.add(j)
    return out


def _known(X, j):
    return not np.isnan(X[j]).any()


def foot_capsules(X):
    """Ankle down to the floor on each side: the shoes."""
    return [(X[j], np.array([X[j][0], X[j][1], 0.0]), FOOT_R) for j in (15, 16) if _known(X, j)]


def body_capsules(X):
    return [(X[a], X[b], r) for a, b, r in LIMBS if _known(X, a) and _known(X, b)] + foot_capsules(X)


def _centre(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def racket_capsules(rk0, rk1, joints_list, cam0, cam1, max_err=15.0, reach=1.2):
    """Rackets seen in both cameras: nearest wrist -> just past the racket centre."""
    wrists = [X[w] for X in joints_list for w in WRISTS if _known(X, w)]
    caps = []
    for a in rk0:
        best = None
        for b in rk1:
            R, (e0, e1) = triangulate(cam0, cam1, _centre(a.box), _centre(b.box))
            if max(e0, e1) <= max_err and (best is None or max(e0, e1) < best[1]):
                best = (R, max(e0, e1))
        if best is None:
            continue
        R = best[0]
        W = min(wrists, key=lambda w: np.linalg.norm(w - R), default=None)
        if W is not None and np.linalg.norm(W - R) <= reach:
            d = (R - W) / max(np.linalg.norm(R - W), 1e-9)
            caps.append((W, R + 0.15 * d, RACKET_R))
        else:
            caps.append((R, R, RACKET_R + 0.1))
    return caps


def capsule_distance(X, caps):
    """Distance (m) from X to the nearest capsule surface (negative inside); inf if none."""
    best = np.inf
    for a, b, r in caps:
        ab = b - a
        t = np.clip(np.dot(X - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(a + t * ab - X)) - r)
    return best


@dataclass
class Scene:
    bodies: list        # capsules of people seen in both cameras
    rackets: list       # racket capsules
    loose: dict         # cam -> outlines of people seen only in that camera
    feet: list = field(default_factory=list)   # shoe capsules (also part of `bodies`)
    ankles2d: dict = field(default_factory=dict)  # cam -> [(u, v, radius_px)] for every person

    def __eq__(self, other):   # capsules hold arrays; compare structure for tests
        return (isinstance(other, Scene) and len(self.bodies) == len(other.bodies)
                and len(self.rackets) == len(other.rackets) and len(self.feet) == len(other.feet)
                and self.loose == other.loose)


def _ankles2d(people):
    out = []
    for p in people:
        k = p.keypoints
        for ankle, knee in ((15, 13), (16, 14)):
            if k[ankle][2] < KP_CONF:
                continue
            r = FOOT_2D_MIN_PX
            if k[knee][2] >= KP_CONF:
                r = max(r, FOOT_2D_FRACTION * float(np.hypot(k[knee][0] - k[ankle][0], k[knee][1] - k[ankle][1])))
            out.append((float(k[ankle][0]), float(k[ankle][1]), r))
    return out


def build_scene(fp0, fp1, cam0, cam1):
    matches = match_people(fp0.people, fp1.people, cam0, cam1)
    joints = [X for _, _, X in matches]
    m0, m1 = {i for i, _, _ in matches}, {j for _, j, _ in matches}
    loose = {"cam0": [p.polygon for i, p in enumerate(fp0.people) if i not in m0 and p.polygon],
             "cam1": [p.polygon for j, p in enumerate(fp1.people) if j not in m1 and p.polygon]}
    return Scene([c for X in joints for c in body_capsules(X)],
                 racket_capsules(fp0.rackets, fp1.rackets, joints, cam0, cam1), loose,
                 [c for X in joints for c in foot_capsules(X)],
                 {"cam0": _ankles2d(fp0.people), "cam1": _ankles2d(fp1.people)})


def figures(fp0, fp1, cam0, cam1):
    """For drawing: (17, 3) joints of each person seen in both cameras, and rackets as
    (wrist or centre, head) point pairs."""
    joints = [X for _, _, X in match_people(fp0.people, fp1.people, cam0, cam1)]
    return joints, [(a, b) for a, b, _ in racket_capsules(fp0.rackets, fp1.rackets, joints, cam0, cam1)]


def _ramp(d, lo):
    return lo + (1.0 - lo) * float(np.clip((d - BODY_NEAR) / (BODY_FAR - BODY_NEAR), 0.0, 1.0))


def ball_factor(scene, X, uv):
    """Multiplier on P(ball) for a stereo candidate at X; uv = {cam: (u, v)}."""
    X = np.asarray(X, float)
    f = min(_ramp(capsule_distance(X, scene.bodies), BODY_FACTOR),
            _ramp(capsule_distance(X, scene.feet), FOOT_FACTOR),
            _ramp(capsule_distance(X, scene.rackets), RACKET_FACTOR))
    near_ankle = all(any(np.hypot(uv[c][0] - a, uv[c][1] - b) <= r for a, b, r in scene.ankles2d.get(c, []))
                     for c in ("cam0", "cam1"))
    if near_ankle and (not scene.feet or capsule_distance(X, scene.feet) <= FOOT_2D_MAX_3D):
        f = min(f, FOOT_FACTOR)
    for cam, polys in scene.loose.items():
        pt = tuple(float(v) for v in uv[cam])
        for poly in polys:
            if cv2.pointPolygonTest(np.asarray(poly, np.float32), pt, True) >= -LOOSE_MARGIN:
                f = min(f, LOOSE_FACTOR)
    return f

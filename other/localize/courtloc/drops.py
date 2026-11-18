"""Ball drops as ground truth (`python -m courtloc drop-check`): the tracker's 3D accuracy in metres.

A ball let go from rest over a marked spot falls straight down at exactly g = 9.81 m/s^2 and
bounces at height 0 on that spot. So each drop the live pipeline tracked gives three checks no
self-consistency test can: where it bounced against where the spot is (horizontal error, cm), the
gravity its fall implies (a scale error shows here: 2% too big a court gives g 2% too big), and
how high it came back (the floor's restitution, for prediction).

A drop is found in the tracked 3D points (balltrack.json): a floor bounce (height under BOUNCE_Z,
falling before and rising after) whose fall lasted at least MIN_FALL frames from at least
MIN_HEIGHT, with almost no sideways speed (MAX_SIDEWAYS: a drop, not a shot).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tracking"))
from balltrack.court import LANDMARKS            # noqa: E402

SPOTS = ("T", "short_L", "short_R", "box_L_front_inner", "box_R_front_inner", "box_L_back_inner", "box_R_back_inner")
BOUNCE_Z = 0.12        # m: the ball's centre at a floor bounce (radius 2 cm, plus noise)
MIN_HEIGHT = 0.4       # m: dropped from at least this high
MIN_FALL = 12          # frames of the fall (~0.1 s)
MAX_SIDEWAYS = 0.6     # m/s
G = 9.81


def _fit_parabola(t, z):
    """z = a + b t - g/2 t^2 fitted with g free: (a, b, g, rms m)."""
    A = np.c_[np.ones_like(t), t, -0.5 * t ** 2]
    c, *_ = np.linalg.lstsq(A, z, rcond=None)
    return c[0], c[1], c[2], float(np.sqrt(np.mean((A @ c - z) ** 2)))


def find_drops(ts, X):
    """ts (N,) s and X (N, 3) ball-frame points of consecutive tracked frames (NaN rows where
    untracked) -> [drop dict]."""
    out = []
    z = X[:, 2]
    ok = np.isfinite(z)
    for i in range(1, len(z) - 1):
        if not (ok[i] and z[i] < BOUNCE_Z and ok[i - 1] and ok[i + 1] and z[i - 1] >= z[i] <= z[i + 1]):
            continue
        j = i                                              # back up the fall while it rises going back
        while j - 1 >= 0 and ok[j - 1] and z[j - 1] >= z[j] - 0.005:
            j -= 1
        fall = np.arange(j, i + 1)
        if len(fall) < MIN_FALL or z[j] - z[i] < MIN_HEIGHT:
            continue
        tf, Xf = ts[fall] - ts[i], X[fall]
        side = np.polyfit(tf, Xf[:, :2], 1)[0]             # sideways velocity (m/s, x and y)
        if np.hypot(*side) > MAX_SIDEWAYS:
            continue
        free = np.arange(j, i)                              # (not the bounce frame itself)
        a, b, g, rms = _fit_parabola(ts[free] - ts[i], z[free])
        k = i                                               # the rebound, up to its top
        while k + 1 < len(z) and ok[k + 1] and z[k + 1] >= z[k] - 0.005:
            k += 1
        rise = np.arange(i + 1, k + 1)
        e = None
        if len(rise) >= 5:
            _, b_up, g_up, _ = _fit_parabola(ts[rise] - ts[i], z[rise])
            v_in = abs(b)                                   # the fall's speed at the bounce (t = 0)
            e = float(b_up / v_in) if v_in > 0.5 else None
        bounce = np.r_[np.median(Xf[-4:, :2], axis=0), 0.0]
        out.append({"t": float(ts[i]), "frame": int(i), "height_m": float(z[j]), "fall_frames": int(len(fall)),
                    "g": float(g), "fall_rms_m": rms, "sideways_m_s": float(np.hypot(*side)),
                    "bounce_xy": bounce[:2].tolist(), "restitution": e})
    return out


def match_spots(drops, spots=SPOTS, order=None):
    """Each drop's spot (the user's order if given, else the nearest of `spots`) and its
    horizontal error in cm."""
    for n, d in enumerate(drops):
        name = order[n] if order and n < len(order) else min(
            spots, key=lambda s: np.hypot(*(np.array(LANDMARKS[s][:2]) - d["bounce_xy"])))
        d["spot"] = name
        d["error_cm"] = float(100 * np.hypot(*(np.array(LANDMARKS[name][:2]) - d["bounce_xy"])))
        d["error_xy_cm"] = (100 * (np.array(d["bounce_xy"]) - LANDMARKS[name][:2])).round(1).tolist()
    return drops


def drop_check(played, order=None, log=print):
    st = json.loads((played / "balltrack.json").read_text())["stereo"]
    tm = np.load(played / "balltrack_cams.npz")["tmid"]
    ks = sorted(int(k) for k in st)
    k0, k1 = ks[0], ks[-1] + 1
    X = np.full((k1 - k0, 3), np.nan)
    for k, v in st.items():
        if v:
            X[int(k) - k0] = v["X"]
    drops = match_spots(find_drops(tm[k0:k1], X), order=order)
    for d in drops:
        d["pair"] = k0 + d.pop("frame")
    log(f"{len(drops)} drops found")
    log("  time s | spot              | error cm (x, y)        | height m | g m/s^2 | restitution")
    for d in drops:
        e = "-" if d["restitution"] is None else f"{d['restitution']:.2f}"
        log(f"{d['t']:8.2f} | {d['spot']:17s} | {d['error_cm']:5.1f} ({d['error_xy_cm'][0]:+.1f}, "
            f"{d['error_xy_cm'][1]:+.1f}) | {d['height_m']:8.2f} | {d['g']:7.2f} | {e}")
    if drops:
        err = np.array([d["error_cm"] for d in drops])
        g = np.array([d["g"] for d in drops])
        log(f"horizontal error: median {np.median(err):.1f} cm, worst {err.max():.1f} cm; "
            f"g: median {np.median(g):.2f} m/s^2 (true {G}: a scale error of {100 * (np.median(g) / G - 1):+.1f}%)")
    (played / "drops.json").write_text(json.dumps(drops, indent=1))
    return drops

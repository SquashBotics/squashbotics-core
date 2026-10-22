"""Survey a court from footage: how far each painted line sits from its regulation position.

Real courts are a few centimetres off regulation here and there. Facing the front wall, the
fit can only explain a mis-painted service line by tilting or lowering the camera, which
biases the pose; with the lines where they really are, it doesn't have to.

One joint least-squares problem over well-constrained frames: every frame's pose plus one
offset per line (along its `across` direction, within its own wall or floor) and per wall corner
(see court.EDGE_ACROSS), with a weak prior pulling offsets toward regulation. Poses and offsets are strongly coupled (moving the short
line back looks like moving the robot forward), so they're solved together, not in turns.
"""
import numpy as np

from . import court as courtmod
from .fit import _floor_terms, _model, _observe, _residuals, fit_pose
from .pose import perturb

PRIOR_M = 0.05           # 1-sigma of an offset before any evidence
MIN_SAMPLES = 500        # a line needs this many inlier measurements to be surveyed ...
MIN_SAMPLES_CORNER = 150  # ... a wall corner this many (shorter, and seen less often)
INLIER_PX = 2.5
EPS = 1e-5


def _frame_terms(views, rig, R, t, crt, floor, corners):
    """Residuals and Jacobians (pose, per-sample line offset) for one frame at radius 3."""
    m = _model(crt)
    obs, _ = _observe(views, rig, R, t, 3, m, corners)
    r = _residuals(views, rig, R, t, obs, m)
    Jp = np.empty((len(r), 6))
    for k in range(6):
        d = np.zeros(6)
        d[k] = EPS
        Jp[:, k] = (_residuals(views, rig, *perturb(R, t, d), obs, m) - r) / EPS
    ids = np.concatenate([m.ids[idx] for _, (idx, _, _) in obs]) if obs else np.zeros(0, int)
    across = np.array([crt.across[n] for n in courtmod.NAMES])
    jo = []
    for i, (idx, target, normal) in obs:
        Ri, ti = rig.cam(i, R, t)
        P = m.P[idx]
        uv0, _ = views[i].lens.project_cam(P @ Ri.T + ti)
        uv1, _ = views[i].lens.project_cam((P + EPS * across[m.ids[idx]]) @ Ri.T + ti)
        jo.append(np.sum((uv1 - uv0) * normal, 1) / EPS)
    jo = np.concatenate(jo) if jo else np.zeros(0)
    fl = None
    if floor is not None:
        fr = _floor_terms(rig, R, t, floor)
        Jf = np.empty((3, 6))
        for k in range(6):
            d = np.zeros(6)
            d[k] = EPS
            Jf[:, k] = (_floor_terms(rig, *perturb(R, t, d), floor) - fr) / EPS
        fl = (fr, Jf)
    return r, Jp, ids, jo, fl


def survey(frames, rig, rounds=12, floor=None, log=print, min_samples=MIN_SAMPLES, base=None,
           free=None):
    """frames: list of (views, R0, t0) with good starting poses. Returns (Court, per-line
    inlier counts, history of the largest offset change per round).

    base: a surveyed Court to start from; free: names whose offsets may change (default: the
    painted lines). The rest stay at base. Wall corners are measured only when some are free:
    survey the lines first, then the corners against them (free=EDGES). Freeing everything at
    once lets the whole set drift together."""
    names = courtmod.NAMES
    L, F = len(names), len(frames)
    crt = base or courtmod.REGULATION
    off0 = np.array([crt.offsets.get(n, 0.0) for n in names])
    off = off0.copy()
    free = set(courtmod.LINES) if free is None else set(free)
    movable = np.array([n in free for n in names])
    corners = bool(free & set(courtmod.EDGES))
    # Settle each pose on the starting court first (cheap, and gets inliers right).
    poses = []
    for views, R, t in frames:
        f = fit_pose(views, rig, R, t, (12, 6, 4, 3), floor=floor, court=crt)
        poses.append((f.R, f.t))
    hist, counts = [], np.zeros(L, int)
    for k in range(rounds):
        n = 6 * F + L
        H, g = np.zeros((n, n)), np.zeros(n)
        counts = np.zeros(L, int)
        for fi, ((views, _, _), (R, t)) in enumerate(zip(frames, poses)):
            r, Jp, ids, jo, fl = _frame_terms(views, rig, R, t, crt, floor, corners)
            w = (np.abs(r) < INLIER_PX).astype(float)
            sl = slice(6 * fi, 6 * fi + 6)
            H[sl, sl] += Jp.T @ (w[:, None] * Jp)
            g[sl] += Jp.T @ (w * r)
            # Each residual depends on one line's offset: column 6F + its line id.
            Jo = np.zeros((len(r), L))
            Jo[np.arange(len(r)), ids] = jo
            H[sl, 6 * F:] += Jp.T @ (w[:, None] * Jo)
            H[6 * F:, sl] += (Jp.T @ (w[:, None] * Jo)).T
            H[6 * F:, 6 * F:] += Jo.T @ (w[:, None] * Jo)
            g[6 * F:] += Jo.T @ (w * r)
            np.add.at(counts, ids, w.astype(int))
            if fl is not None:
                fr, Jf = fl
                H[sl, sl] += Jf.T @ Jf
                g[sl] += Jf.T @ fr
        # Prior toward regulation; lines with too little evidence stay at regulation.
        enough = counts >= np.where(courtmod.IS_EDGE, min(min_samples, MIN_SAMPLES_CORNER),
                                    min_samples)
        # Prior toward regulation for what's being surveyed; everything else held where it is.
        sig = np.where(enough & movable, PRIOR_M, 1e-4)
        H[6 * F:, 6 * F:] += np.diag(1 / sig ** 2)
        g[6 * F:] += np.where(movable, off, off - off0) / sig ** 2
        H += 1e-9 * np.eye(n)
        step = -np.linalg.solve(H, g)
        poses = [perturb(R, t, step[6 * i:6 * i + 6]) for i, (R, t) in enumerate(poses)]
        off = off + step[6 * F:]
        off = np.where(movable & ~enough, 0.0, np.where(movable, off, off0))
        change = float(np.max(np.abs(step[6 * F:])))
        crt = courtmod.Court({nm: float(o) for nm, o, e, mv in zip(names, off, enough, movable)
                              if (e and mv) or (not mv and o != 0.0)}, crt.mirrored)
        hist.append(change)
        log(f"round {k + 1}: max change {change * 100:.2f} cm; "
            + ", ".join(f"{nm} {v * 100:+.1f}" for nm, v in crt.offsets.items()))
        if change < 2e-4:
            break
    return fill_from_mirror(crt), {nm: int(c) for nm, c in zip(names, counts)}, hist


def fill_from_mirror(crt):
    """Give each unsurveyed line its mirror partner's offset (mirrored), if the partner was
    surveyed. Courts are painted to one convention on both sides: on 2026-10-16 the right
    service box came out about 5 cm off regulation, and leaving the barely-seen left box at
    regulation biased poses that leaned on it by up to 14 cm."""
    offs, mirrored = dict(crt.offsets), dict(crt.mirrored)
    for name, (partner, sign) in courtmod.MIRROR_PARTNER.items():
        if name not in offs and partner in crt.offsets and partner not in crt.mirrored:
            offs[name] = sign * crt.offsets[partner]
            mirrored[name] = partner
    return courtmod.Court(offs, mirrored)


def pick_frames(rows, n):
    """Up to n passing frames from a take's poses.csv rows, spread evenly over the take."""
    good = [r for r in rows if r["ok"] == "1"]
    if len(good) <= n:
        return good
    return [good[int(i)] for i in np.linspace(0, len(good) - 1, n)]


def seed_pose(row, rig):
    """Camera-0 pose from a poses.csv row (rig midpoint + camera-0 yaw/pitch/roll)."""
    from .pose import center, from_center_ypr
    R, _ = from_center_ypr((0, 0, 0), float(row["yaw"]), float(row["pitch"]), float(row["roll"]))
    mid = np.array([float(row["x"]), float(row["y"]), float(row["z"])])
    c1 = center(rig.R[-1], rig.t[-1])                 # camera 1 centre in camera-0 coordinates
    C0 = mid - R.T @ c1 / 2 if len(rig.R) > 1 else mid
    return R, -R @ C0

"""fit._search_kind compiled with numba (when it's installed): the same profiles, peaks and stripe
centres, in one pass per sample instead of a dozen numpy passes over (N, S, A) arrays, which is
most of the localizer's time per fit.

The sampling is cv2.remap's (OpenCV 5): plain float32 bilinear, zero outside the image (values
agree to ~3e-5 grey levels, rounding order); INTER_NEAREST rounds to the nearest pixel.
"""
import numpy as np

try:
    from numba import njit
except ImportError:          # (fit falls back to its numpy path)
    njit = None

def _impl(img, msk, uvx, uvy, nx, ny, s, a, radius, is_edge, floor, off, top):
    H, W = img.shape
    N, S, A = uvx.shape[0], s.shape[0], a.shape[0]
    prof = np.zeros(S, np.float32)
    g = np.zeros(S, np.float32)
    ins = np.zeros(S, np.bool_)
    one = np.float32(1.0)
    for n in range(N):
        bx, by = np.float32(uvx[n]), np.float32(uvy[n])
        nxf, nyf = np.float32(nx[n]), np.float32(ny[n])
        tx, ty = nyf, -nxf
        for i in range(S):
            acc = np.float32(0.0)
            inside = True
            for j in range(A):
                x = bx + s[i] * nxf + a[j] * tx
                y = by + s[i] * nyf + a[j] * ty
                xf, yf = np.floor(x), np.floor(y)
                x0, y0 = int(xf), int(yf)
                fx, fy = x - xf, y - yf
                w00 = (one - fx) * (one - fy)
                w01 = fx * (one - fy)
                w10 = (one - fx) * fy
                w11 = fx * fy
                v00 = img[y0, x0] if 0 <= x0 < W and 0 <= y0 < H else np.float32(0)
                v01 = img[y0, x0 + 1] if 0 <= x0 + 1 < W and 0 <= y0 < H else np.float32(0)
                v10 = img[y0 + 1, x0] if 0 <= x0 < W and 0 <= y0 + 1 < H else np.float32(0)
                v11 = img[y0 + 1, x0 + 1] if 0 <= x0 + 1 < W and 0 <= y0 + 1 < H else np.float32(0)
                acc += v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11
                if is_edge:
                    xn, yn = int(np.rint(x)), int(np.rint(y))
                    if not (0 <= xn < W and 0 <= yn < H and msk[yn, xn] > 0):
                        inside = False
            g[i] = acc / np.float32(A)
            ins[i] = inside
        if is_edge:
            prof[0] = 0
            prof[S - 1] = 0
            for i in range(1, S - 1):
                prof[i] = (abs(g[i + 1] - g[i - 1]) / np.float32(2)) if (ins[i + 1] and ins[i - 1]) else np.float32(0)
        else:
            for i in range(S):
                prof[i] = g[i]
        # the peak: nearest to the prediction (stripes) or strongest (edges) within the radius
        best, bj = np.inf, -1
        for i in range(1, S - 1):
            c = prof[i]
            if c >= prof[i - 1] and c >= prof[i + 1] and c >= floor and abs(s[i]) <= radius:
                d = -c if is_edge else abs(s[i])
                if d < best:
                    best, bj = d, i
        if bj < 0:
            off[n], top[n] = np.nan, 0.0
            continue
        t = prof[bj]
        half = np.float32(0.5) * t
        lf, rt = -1, S
        for k in range(bj - 1, -1, -1):
            if prof[k] < half:
                lf = k
                break
        for k in range(bj + 1, S):
            if prof[k] < half:
                rt = k
                break
        if lf < 0 or rt >= S:
            off[n], top[n] = np.nan, 0.0
            continue
        p0, p1 = prof[lf], prof[lf + 1]
        xl = lf + (half - p0) / (p1 - p0 if p1 - p0 != 0 else np.float32(1))
        q0, q1 = prof[rt - 1], prof[rt]
        xr = rt - 1 + (q0 - half) / (q0 - q1 if q0 - q1 != 0 else np.float32(1))
        off[n] = s[0] + 0.5 * (xl + xr)
        top[n] = t


_kernel = njit(cache=True, nogil=True)(_impl) if njit is not None else None


def search_kind(view, uv, normal, radius, is_edge, along, margin, min_peak, min_edge):
    """fit._search_kind's (offset, top) via the compiled kernel."""
    s = np.arange(-radius - margin, radius + margin + 1, dtype=np.float32)
    a = np.asarray(along, np.float32)
    img = view.grey if is_edge else view.evidence
    img = np.ascontiguousarray(img, np.float32)
    msk = np.ascontiguousarray(view.mask, np.uint8)
    off = np.empty(len(uv))
    top = np.empty(len(uv))
    _kernel(img, msk, np.ascontiguousarray(uv[:, 0], np.float64), np.ascontiguousarray(uv[:, 1], np.float64),
            np.ascontiguousarray(normal[:, 0], np.float64), np.ascontiguousarray(normal[:, 1], np.float64),
            s, a, float(radius), bool(is_edge), float(min_edge if is_edge else min_peak), off, top)
    return off, top


def _proj(X0, X1, X2, R, t, K, dist, w, h, cos_max):
    """camera.Lens.project_cam for one point (R X + t): (u, v, ok)."""
    x = R[0, 0] * X0 + R[0, 1] * X1 + R[0, 2] * X2 + t[0]
    y = R[1, 0] * X0 + R[1, 1] * X1 + R[1, 2] * X2 + t[1]
    z = R[2, 0] * X0 + R[2, 1] * X1 + R[2, 2] * X2 + t[2]
    ok = z > 0.05
    zs = z if ok else 1.0
    a, b = x / zs, y / zs
    k1, k2, p1, p2, k3, k4, k5, k6 = dist[0], dist[1], dist[2], dist[3], dist[4], dist[5], dist[6], dist[7]
    r2 = a * a + b * b
    r4, r6 = r2 * r2, r2 * r2 * r2
    rad = (1 + k1 * r2 + k2 * r4 + k3 * r6) / (1 + k4 * r2 + k5 * r4 + k6 * r6)
    xd = a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
    yd = b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
    u = K[0, 0] * xd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    ok = ok and z > cos_max * np.sqrt(x * x + y * y + z * z)
    ok = ok and u >= 0 and u <= w - 1 and v >= 0 and v <= h - 1
    return u, v, ok


def _samples_impl(P, D, ids, R, t, K, dist, w, h, cos_max, mask, spacing_px, min_per_line):
    N = P.shape[0]
    idx = np.empty(N, np.int64)
    us = np.empty(N)
    vs = np.empty(N)
    tx = np.empty(N)
    ty = np.empty(N)
    M = 0
    mh, mw = mask.shape
    for i in range(N):
        u, v, ok = _proj(P[i, 0], P[i, 1], P[i, 2], R, t, K, dist, w, h, cos_max)
        if not ok:
            continue
        ui = min(max(int(np.rint(u)), 0), mw - 1)
        vi = min(max(int(np.rint(v)), 0), mh - 1)
        if mask[vi, ui] == 0:
            continue
        u2, v2, ok2 = _proj(P[i, 0] + 0.02 * D[i, 0], P[i, 1] + 0.02 * D[i, 1], P[i, 2] + 0.02 * D[i, 2],
                            R, t, K, dist, w, h, cos_max)
        du, dv = u2 - u, v2 - v
        nrm = np.sqrt(du * du + dv * dv)
        if not (ok2 and nrm > 1e-6):
            continue
        idx[M], us[M], vs[M], tx[M], ty[M] = i, u, v, du / nrm, dv / nrm
        M += 1
    # Thin each visible run of a line (consecutive model samples of one line) to ~spacing_px.
    newrun = np.empty(M, np.bool_)
    cum = np.empty(M)
    run = np.empty(M, np.int64)
    c, r = 0.0, -1
    for k in range(M):
        newrun[k] = k == 0 or idx[k] - idx[k - 1] != 1 or ids[idx[k]] != ids[idx[k - 1]]
        seg = 0.0 if newrun[k] else np.sqrt((us[k] - us[k - 1]) ** 2 + (vs[k] - vs[k - 1]) ** 2)
        c += seg
        cum[k] = c
        if newrun[k]:
            r += 1
        run[k] = r
    starts = np.empty(r + 1, np.int64)
    length = np.full(r + 1, -np.inf)
    arc = np.empty(M)
    for k in range(M):
        if newrun[k]:
            starts[run[k]] = k
        arc[k] = cum[k] - cum[starts[run[k]]]
        if arc[k] > length[run[k]]:
            length[run[k]] = arc[k]
    keep = np.empty(M, np.bool_)
    qprev = -1.0
    K_ = 0
    for k in range(M):
        sp = min(max(length[run[k]] / min_per_line, 3.0), spacing_px)
        q = np.floor(arc[k] / sp)
        keep[k] = newrun[k] or q != qprev
        qprev = q
        K_ += keep[k]
    oi = np.empty(K_, np.int64)
    ouv = np.empty((K_, 2))
    onr = np.empty((K_, 2))
    j = 0
    for k in range(M):
        if keep[k]:
            oi[j] = idx[k]
            ouv[j, 0], ouv[j, 1] = us[k], vs[k]
            onr[j, 0], onr[j, 1] = -ty[k], tx[k]
            j += 1
    return oi, ouv, onr


if njit is not None:
    _proj = njit(cache=True, nogil=True, inline="always")(_proj)
    _samples_kernel = njit(cache=True, nogil=True)(_samples_impl)


def samples(view, R, t, m, spacing_px, min_per_line):
    """fit._samples via the compiled kernel."""
    L = view.lens
    return _samples_kernel(m.P, m.D, m.ids, np.ascontiguousarray(R, np.float64), np.ascontiguousarray(t, np.float64),
                           np.ascontiguousarray(L.K, np.float64), L.dist, float(L.size[0]), float(L.size[1]),
                           float(L._cos_max), view.mask, float(spacing_px), float(min_per_line))

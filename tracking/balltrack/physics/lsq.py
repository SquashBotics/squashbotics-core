"""Small robust nonlinear least squares (Levenberg-Marquardt), since SciPy isn't available.

`fun` is batched: it takes parameter sets X (B, P) and returns residuals (B, R), so the
forward-difference Jacobian costs one call. The soft-L1 loss, rho(z) = 2(sqrt(1 + z) - 1) with
z = (r / f_scale)^2, is minimised by iteratively reweighted least squares: each residual is
weighted by 1 / sqrt(1 + z), so gross outliers barely pull the fit.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Result:
    x: np.ndarray
    cost: float
    cov: np.ndarray        # parameter covariance, scaled by the weighted residual variance
    ok: bool
    n_iter: int
    residuals: np.ndarray


def _weights(r, f, loss):
    return np.ones_like(r) if loss == "linear" else 1.0 / np.sqrt(1.0 + (r / f) ** 2)


def _cost(r, f, loss):
    if loss == "linear":
        return 0.5 * float(np.sum(r ** 2))
    return float(f ** 2 * np.sum(np.sqrt(1.0 + (r / f) ** 2) - 1.0))


def solve(fun, x0, f_scale=1.0, loss="soft_l1", max_iter=100, step=1e-6, tol=1e-10):
    x = np.asarray(x0, float).copy()
    P = x.size
    r = fun(x[None])[0]
    if not np.all(np.isfinite(r)):
        return Result(x, np.inf, np.full((P, P), np.inf), False, 0, r)
    cost, lam, it = _cost(r, f_scale, loss), 1e-3, 0
    A = np.eye(P)
    for it in range(1, max_iter + 1):
        h = step * np.maximum(1.0, np.abs(x))
        R = fun(np.vstack([x, x + np.diag(h)]))
        r = R[0]
        J = (R[1:] - r[None]) / h[:, None]            # (P, R): row i = d r / d x_i
        w = _weights(r, f_scale, loss)
        A = (J * w) @ J.T
        g = (J * w) @ r
        improved = False
        for _ in range(10):
            try:
                d = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            except np.linalg.LinAlgError:
                lam *= 4
                continue
            rn = fun((x + d)[None])[0]
            cn = _cost(rn, f_scale, loss) if np.all(np.isfinite(rn)) else np.inf
            if cn < cost:
                done = cost - cn <= tol * max(cost, 1e-300) or np.all(np.abs(d) <= 1e-12 * (1 + np.abs(x)))
                x, cost, lam, improved = x + d, cn, max(lam / 3, 1e-12), True
                break
            lam *= 4
        if not improved or done:
            break
    r = fun(x[None])[0]
    w = _weights(r, f_scale, loss)
    dof = max(r.size - P, 1)
    s2 = float(np.sum(w * r ** 2)) / dof
    try:
        cov = np.linalg.inv(A) * s2
    except np.linalg.LinAlgError:
        cov = np.full((P, P), np.inf)
    return Result(x, cost, cov, bool(np.all(np.isfinite(x))), it, r)

import numpy as np

from balltrack.physics.lsq import solve


def _line(t, y):
    return lambda X: X[:, :1] + X[:, 1:2] * t[None] - y[None]


def test_recovers_a_linear_model_exactly():
    t = np.linspace(0, 1, 20)
    r = solve(_line(t, 2.0 + 3.0 * t), np.zeros(2), loss="linear")
    assert r.ok and np.allclose(r.x, [2.0, 3.0], atol=1e-8)


def test_exponential_within_its_uncertainty():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2, 200)
    y = 1.5 * np.exp(-0.8 * t) + rng.normal(0, 0.01, t.size)
    r = solve(lambda X: X[:, :1] * np.exp(-X[:, 1:2] * t[None]) - y[None], np.array([1.0, 0.1]),
              loss="linear")
    sd = np.sqrt(np.diag(r.cov))
    assert r.ok and np.all(np.abs(r.x - [1.5, 0.8]) < 3 * sd) and np.all(sd < 0.02)


def test_soft_l1_shrugs_off_a_gross_outlier():
    t = np.linspace(0, 1, 30)
    y = 2.0 + 3.0 * t
    y[10] += 50.0
    robust = solve(_line(t, y), np.zeros(2), f_scale=0.1)
    plain = solve(_line(t, y), np.zeros(2), loss="linear")
    assert np.allclose(robust.x, [2.0, 3.0], atol=0.05)
    assert np.abs(plain.x - [2.0, 3.0]).max() > 0.5


def test_not_ok_when_residuals_are_not_finite():
    r = solve(lambda X: np.full((len(X), 3), np.nan), np.zeros(2))
    assert not r.ok


def test_exact_residuals_stay_quadratic_under_soft_l1():
    """A hard constraint written as a big residual must not be down-weighted like an outlier."""
    t = np.linspace(0, 1, 30)
    y = 2.0 + 3.0 * t
    def fun(X):                       # the line, plus "intercept must be 5" as a 1e-3-scale penalty
        return np.hstack([_line(t, y)(X), (X[:, :1] - 5.0) / 1e-3])
    soft = solve(fun, np.zeros(2), f_scale=0.1)
    exact = solve(fun, np.zeros(2), f_scale=0.1, n_exact=1)
    assert abs(exact.x[0] - 5.0) < 1e-3
    assert abs(soft.x[0] - 5.0) > abs(exact.x[0] - 5.0)

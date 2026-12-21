"""The pose fit's analytic Jacobian (fit._residuals_jac) matches finite differences."""
import numpy as np

from courtloc import court
from courtloc.camera import Lens
from courtloc.fit import _model, _residuals, _residuals_jac
from courtloc.pose import Rig, perturb


class _V:
    def __init__(self, lens):
        self.lens = lens


def test_matches_finite_differences():
    rng = np.random.default_rng(1)
    lenses = [Lens([[369.0, 0, 480], [0, 371.0, 300], [0, 0, 1]], [0.05, -0.02, 0.001, -0.002, 0.004,
                                                                     0.01, -0.003, 0.001], (960, 600))] * 2
    Rr = np.array([[0.999, 0, 0.0447], [0, 1, 0], [-0.0447, 0, 0.999]])
    rig = Rig([np.eye(3), Rr / np.linalg.norm(Rr, axis=0)], [np.zeros(3), np.array([-0.3, 0, 0.01])])
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    t = -R @ np.array([3.2, 0.6, 7.0])
    m = _model(court.REGULATION)
    obs = []
    for i in (0, 1):
        Ri, ti = rig.cam(i, R, t)
        _, ok = lenses[i].project_cam(m.P @ Ri.T + ti)       # (a fit only measures visible samples)
        idx = rng.choice(np.flatnonzero(ok), 300, replace=False)
        th = rng.uniform(0, 2 * np.pi, len(idx))
        obs.append((i, (idx, rng.uniform(0, 900, (len(idx), 2)), np.stack([np.cos(th), np.sin(th)], 1))))
    views = [_V(l) for l in lenses]
    r, J = _residuals_jac(views, rig, R, t, obs, m)
    assert np.allclose(r, _residuals(views, rig, R, t, obs, m))
    for k in range(6):
        d = np.zeros(6)
        d[k] = 1e-6
        num = (_residuals(views, rig, *perturb(R, t, d), obs, m)
               - _residuals(views, rig, *perturb(R, t, -d), obs, m)) / 2e-6
        assert np.allclose(J[:, k], num, rtol=1e-4, atol=1e-3 * np.abs(num).max())

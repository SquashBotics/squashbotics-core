import json

import numpy as np
import pytest

from balltrack.physics.refine import Obs
from balltrack.predict.params import DEFAULTS, bounce_params, flight_g, load_params
from rally import make_rally, real_cams


def _imp(surface, e, grip):
    return {"surface": surface, "restitution": e, "grip": grip}


def test_bounce_params_are_medians_per_surface_group():
    imps = [_imp("floor", e, 0.5) for e in (0.5, 0.6, 0.7)] + [_imp("left", 0.4, 0.9), _imp("right", 0.6, 0.7),
                                                               _imp("left", 0.5, 0.8)] + [_imp("racket", None, None)]
    b = bounce_params(imps)
    assert b["floor"] == {"e": 0.6, "grip": 0.5, "n": 3}
    assert b["side"] == {"e": 0.5, "grip": 0.8, "n": 3}
    assert b["back"] == DEFAULTS["back"]                     # none seen: textbook fallback


def test_too_few_impacts_fall_back():
    assert bounce_params([_imp("floor", 0.9, 0.9)] * 2)["floor"] == DEFAULTS["floor"]


def test_load_params_without_a_file_gives_defaults(tmp_path):
    p = load_params(tmp_path / "missing.json")
    assert p["g"] == 9.81 and p["floor"] == DEFAULTS["floor"] and p["source"] == "defaults"
    (tmp_path / "p.json").write_text(json.dumps({"g": 9.7, "k": 0.01}))
    q = load_params(tmp_path / "p.json")
    assert q["g"] == 9.7 and q["side"] == DEFAULTS["side"]


def test_flight_g_recovers_gravity_on_one_off_wall_flight():
    cams = real_cams()
    r = make_rally(cams)
    m = (r["k"] >= 48) & (r["k"] <= 67)                   # between the front wall and the right wall
    rows = [(ci, r["cam_t"][c][i], *r["uv"][c][i], r["k"][i]) for i in np.nonzero(m)[0] for ci, c in enumerate(("cam0", "cam1"))]
    a = np.array(rows)
    obs = Obs(a[:, 0].astype(int), a[:, 1], a[:, 2:4], a[:, 4].astype(int))
    i0 = int(np.nonzero(m)[0][0])
    t0, p, v = r["flights"][1]
    from balltrack.physics.flight import simulate
    X0, V0 = simulate(p, v, [r["t"][i0] - t0])
    flight = {"t0": float(r["t"][i0]), "t1": float(r["t"][np.nonzero(m)[0][-1]]), "p0": X0[0].tolist(),
              "v0": (V0[0] * 1.05).tolist(), "pairs": r["k"][m].tolist(), "outliers": []}
    g, sd = flight_g(flight, obs, cams)
    assert g == pytest.approx(9.81, abs=3 * sd + 0.3)


def test_front_wall_bounces_are_their_own_group():
    b = bounce_params([_imp("front", e, 0.8) for e in (0.3, 0.35, 0.4)])
    assert b["front"] == {"e": 0.35, "grip": 0.8, "n": 3}
    assert bounce_params([])["front"] == DEFAULTS["front"]


def test_restitution_follows_speed_where_it_clearly_does():
    from balltrack.predict.params import bounce_params, restitution
    speeds = np.linspace(8, 35, 20)
    front = [{"surface": "front", "restitution": 1.3 * s ** -0.45, "grip": 0.35, "speed_in": s} for s in speeds]
    rng = np.random.default_rng(0)
    floor = [{"surface": "floor", "restitution": 0.6 + 0.05 * rng.standard_normal(), "grip": 0.6, "speed_in": s}
             for s in np.linspace(2, 9, 20)]
    p = bounce_params(front + floor)
    assert abs(p["front"]["e_b"] - 0.45) < 0.01 and abs(restitution(p["front"], 10.0) - 1.3 * 10 ** -0.45) < 0.01
    assert "e_a" not in p["floor"] and restitution(p["floor"], 5.0) == p["floor"]["e"]   # no clear trend: the median

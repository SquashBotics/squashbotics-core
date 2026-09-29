import numpy as np
import pytest

from balltrack.physics.refine import Obs, chains, refine
from balltrack.physics.segment import evaluate, pass1
from rally import FPS, make_rally, real_cams


@pytest.fixture(scope="module")
def cams():
    return real_cams()


def _obs(r, pairs, drop_frac=0.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = {k: i for i, k in enumerate(r["k"])}
    rows = []
    for k in pairs:
        i = idx[k]
        drop = rng.integers(2) if rng.random() < drop_frac else None      # one camera missing
        for ci, c in enumerate(("cam0", "cam1")):
            if ci != drop:
                rows.append((ci, r["cam_t"][c][i], *r["uv"][c][i], k))
    a = np.array(rows)
    return Obs(cam=a[:, 0].astype(int), t=a[:, 1], uv=a[:, 2:4], k=a[:, 4].astype(int))


@pytest.fixture(scope="module")
def rally(cams):
    r = make_rally(cams)
    p1 = pass1(r["k"], r["t"], r["X"], cams)
    pairs = sorted(k for f in p1["flights"] for k in f["pairs"])
    return r, p1, pairs


@pytest.fixture(scope="module")
def refined(rally, cams):
    r, p1, pairs = rally
    return refine(chains(p1), _obs(r, pairs), cams)


def _err(r, flights, g, k):
    ok = np.array([kk not in r["junk"] for kk in r["k"]])
    fit = evaluate(flights, r["t"][ok], g, k)
    return np.nanmedian(np.linalg.norm(fit - r["X_true"][ok], axis=1))


def test_gravity_recovered(refined):
    _, g, k, fallbacks = refined
    assert g == pytest.approx(9.81, rel=0.03) and fallbacks == 0


def test_more_accurate_than_pass1(rally, refined):
    r, p1, _ = rally
    out, g, k, _ = refined
    flights = [f for c in out for f in c["flights"]]
    assert _err(r, flights, g, k) <= _err(r, p1["flights"], 9.81, 0.016)


def test_impacts_labelled_on_their_surface_and_flights_meet(rally, refined):
    r, _, _ = rally
    out, g, k, _ = refined
    impacts = [i for c in out for i in c["impacts"]]
    assert sorted(i["surface"] for i in impacts) == sorted(s for _, _, s in r["impacts"])
    for c in out:
        for i, imp in enumerate(c["impacts"]):
            if imp["surface"] == "floor":
                assert abs(imp["X"][2] - 0.02) < 1e-3
            end = evaluate([c["flights"][i]], [imp["t"]], g, k, slack=1.0)[0]
            start = np.array(c["flights"][i + 1]["p0"])
            assert np.linalg.norm(end - start) < 1e-6


def test_single_camera_frames_still_fit(rally, cams):
    r, p1, pairs = rally
    out, g, k, fallbacks = refine(chains(p1), _obs(r, pairs, drop_frac=0.2), cams)
    flights = [f for c in out for f in c["flights"]]
    assert fallbacks == 0 and g == pytest.approx(9.81, rel=0.05)
    assert _err(r, flights, g, k) <= _err(r, p1["flights"], 9.81, 0.016)


def test_noise_falls_back_to_pass1(rally, cams):
    r, p1, pairs = rally
    obs = _obs(r, pairs)
    obs = Obs(obs.cam, obs.t, np.random.default_rng(3).uniform(0, 900, obs.uv.shape), obs.k)
    out, g, k, fallbacks = refine(chains(p1), obs, cams)
    assert fallbacks == len(out) and all(not c["ok"] for c in out)

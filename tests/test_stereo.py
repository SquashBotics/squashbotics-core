import numpy as np

from balltrack.camera import Camera, look_at
from balltrack.stereo import epipolar_polyline, in_court, match_candidates, triangulate

P = np.array([2.5, 6.0, 1.3])


def test_triangulate_exact(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    X, (e0, e1) = triangulate(c0, c1, c0.project(P[None])[0], c1.project(P[None])[0])
    assert np.linalg.norm(X - P) < 1e-4 and e0 < 1e-3 and e1 < 1e-3


def test_match_keeps_consistent_pair_and_rejects_others(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    u0, u1 = c0.project(P[None])[0], c1.project(P[None])[0]
    c0_cands = [(*(u0 + [0, 40]), 5.0), (*u0, 9.0)]             # decoy first
    c1_cands = [(*u1, 7.0), (*(u1 + [60, -30]), 8.0)]
    m = match_candidates(c0_cands, c1_cands, c0, c1)
    assert m[0]["i"] == 1 and m[0]["j"] == 0 and m[0]["err"] < 0.01
    assert all(x["err"] <= 3.0 for x in m)
    assert np.allclose(m[0]["X"], P, atol=1e-3)


def test_in_court():
    assert in_court([3.2, 5.0, 1.0])
    assert in_court([-0.2, 9.9, 5.5])
    assert not in_court([-0.5, 5.0, 1.0]) and not in_court([3.0, 5.0, 6.5])


def _seg_dist(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
    return np.linalg.norm(a + t * (b - a) - p)


def test_epipolar_polyline_passes_through_true_point(synth_cams):
    c0, c1 = synth_cams["cam0"], synth_cams["cam1"]
    poly = epipolar_polyline(c0, c1, c0.project(P[None])[0])
    target = c1.project(P[None])[0]
    assert len(poly) > 10
    assert min(_seg_dist(target, a, b) for a, b in zip(poly, poly[1:])) < 0.5


def test_epipolar_polyline_empty_when_out_of_view(synth_cams):
    c0 = synth_cams["cam0"]
    c = c0.center()
    away = Camera(c0.K, c0.dist, *look_at(c + [0, 0.3, 0], c + [0, -5.0, 0]))  # faces backwards
    poly = epipolar_polyline(c0, away, c0.project(P[None])[0])
    assert poly.shape == (0, 2)

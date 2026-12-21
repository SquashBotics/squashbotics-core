import numpy as np

from balltrack.physics.flight import G, simulate


def test_without_drag_it_is_the_textbook_parabola():
    p0, v0 = np.array([1.0, 2.0, 1.5]), np.array([3.0, 15.0, 4.0])
    ts = np.linspace(-0.05, 1.5, 37)
    pos, vel = simulate(p0, v0, ts, k=0.0)
    g = np.array([0.0, 0.0, -G])
    assert np.abs(pos - (p0 + v0 * ts[:, None] + 0.5 * g * ts[:, None] ** 2)).max() < 1e-9
    assert np.abs(vel - (v0 + g * ts[:, None])).max() < 1e-9


def test_drag_slows_a_fast_shot_as_the_1d_solution_says():
    v0 = 40.0
    ts = np.array([0.0, 0.25, 0.5])
    _, vel = simulate(np.zeros(3), np.array([0.0, v0, 0.0]), ts, g=0.0, k=0.016)
    assert np.allclose(vel[:, 1], v0 / (1 + 0.016 * v0 * ts), rtol=0.01)


def test_batched_equals_separate_calls():
    p0 = np.array([[1.0, 2.0, 1.0], [3.0, 4.0, 0.5]])
    v0 = np.array([[5.0, 20.0, 3.0], [-2.0, 10.0, 6.0]])
    ts = np.array([0.0, 0.1, 0.33, 0.7])
    pos, vel = simulate(p0, v0, ts)
    for i in range(2):
        p, v = simulate(p0[i], v0[i], ts)
        assert np.allclose(pos[i], p) and np.allclose(vel[i], v)


def test_simulate_each_row_at_its_own_times():
    from balltrack.physics.flight import simulate_each
    p0 = np.array([[1.0, 2.0, 1.0], [3.0, 4.0, 0.5]])
    v0 = np.array([[5.0, 20.0, 3.0], [-2.0, 10.0, 6.0]])
    ts = np.array([[0.0, 0.1, 0.33], [-0.01, 0.2, 0.9]])
    pos, vel = simulate_each(p0, v0, ts)
    for i in range(2):
        p, v = simulate(p0[i], v0[i], ts[i])
        assert np.allclose(pos[i], p, atol=1e-9) and np.allclose(vel[i], v, atol=1e-9)


def test_simulate_each_wild_times_give_nan_rows():
    """A fit's wild trial step (huge or non-finite times) must not allocate a grid of 1e9 steps."""
    from balltrack.physics.flight import simulate_each
    p0 = np.array([[1.0, 2.0, 1.0], [3.0, 4.0, 0.5], [0.0, 0.0, 1.0]])
    v0 = np.array([[5.0, 20.0, 3.0], [-2.0, 10.0, 6.0], [1.0, 1.0, 1.0]])
    ts = np.array([[0.0, 0.1], [0.2, 1e9], [np.nan, 0.1]])
    pos, vel = simulate_each(p0, v0, ts)
    assert np.isnan(pos[1:]).all() and np.isnan(vel[1:]).all()
    p, v = simulate(p0[0], v0[0], ts[0])
    assert np.allclose(pos[0], p, atol=1e-9) and np.allclose(vel[0], v, atol=1e-9)

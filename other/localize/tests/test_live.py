import numpy as np

from courtloc.live import _sorted_median, _valid_median


def test_the_fast_median_is_the_sorting_median():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 4, 5):
        for shape in ((60, 90), (20, 30, 3)):
            for frac in (0.0, 0.1, 0.5, 1.0):
                x = rng.integers(0, 256, (n,) + shape, dtype=np.uint8)
                ok = rng.random((n,) + shape[:2]) >= frac
                assert np.array_equal(_valid_median(x, ok), _sorted_median(x, ok))


def test_median_of_valid_images_only():
    x = np.array([[[10]], [[200]], [[20]], [[30]]], np.uint8)
    ok = np.array([[[True]], [[False]], [[True]], [[True]]])
    assert _valid_median(x, ok)[0, 0] == 20
    assert _valid_median(x, np.zeros_like(ok))[0, 0] == 0

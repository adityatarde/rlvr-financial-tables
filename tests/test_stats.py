import math

import pytest

from rlvr_fin.stats import pass_at_k, wilson


def test_wilson_bounds_always_contain_p():
    # wilson(108, 108) once returned high = 0.9999999999999998 < p = 1.0, which
    # crashed the report's error bars.
    for n in range(1, 301):
        for s in {0, 1, n // 2, n - 1, n}:
            p, lo, hi = wilson(s, n)
            assert 0.0 <= lo <= p <= hi <= 1.0, (s, n)
    assert wilson(108, 108)[2] == 1.0 and wilson(0, 11)[1] == 0.0


def test_wilson_known_value():
    p, lo, hi = wilson(50, 100)
    assert math.isclose(lo, 0.4038, abs_tol=1e-4) and math.isclose(hi, 0.5962, abs_tol=1e-4)


def test_pass_at_k():
    assert pass_at_k(8, 0, 8) == 0.0
    assert pass_at_k(8, 1, 8) == 1.0
    assert math.isclose(pass_at_k(8, 1, 1), 1 / 8)
    assert math.isclose(pass_at_k(8, 4, 2), 1 - math.comb(4, 2) / math.comb(8, 2))
    with pytest.raises(ValueError):
        pass_at_k(4, 0, 8)  # once returned 1.0 for an all-wrong item

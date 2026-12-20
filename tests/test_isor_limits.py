"""NEW (1.8.0): sensitivity of the ISOR lines to the minor isotope, their lower and upper limits, and
the isotopic ratio of a star from them (fitting.isor_sensitivity, fitting.isor_limit,
summary.isor_star_limit)."""
import numpy as np
import pytest

from salvador.fitting import ISOR_NONE, ISOR_REF, ISOR_REJECTED, isor_fraction, isor_limit, isor_sensitivity
from salvador.summary import FLAG_ISOR_LL, FLAG_ISOR_UL, MISSING, isor_star_limit

X = np.linspace(-0.3, 0.3, 31)
LINE = 0.08 * np.exp(-0.5 * (X / 0.06) ** 2)           # depth of the minor-isotope line at x = 1


def profile(ratio):
    """Flux with the minor-isotope line linear in its fraction (weak line)."""
    return 1.0 - isor_fraction(ratio) * LINE


def test_sensitivity_recovers_the_fraction_and_its_error():
    rng = np.random.default_rng(1)
    snr, ratio = 200.0, 8.0
    xs = [isor_sensitivity(profile(ratio) + rng.normal(0, 1 / snr, X.size), profile(ISOR_NONE), profile(ISOR_REF), snr)
          for _ in range(2000)]
    x, ex = np.array(xs).T
    assert np.mean(x) == pytest.approx(isor_fraction(ratio), abs=3 * ex[0] / np.sqrt(x.size))
    assert np.std(x) == pytest.approx(ex[0], rel=0.05)                  # the error is the scatter
    # a poor fit (Q = 2) doubles the error; MISSING_Q and nan mean Q = 1
    assert isor_sensitivity(profile(ratio), profile(ISOR_NONE), profile(ISOR_REF), snr, 2.0)[1] == pytest.approx(2 * ex[0])
    assert isor_sensitivity(profile(ratio), profile(ISOR_NONE), profile(ISOR_REF), snr, 99.99)[1] == pytest.approx(ex[0])
    assert np.isnan(isor_sensitivity(profile(ratio), profile(ISOR_NONE), profile(ISOR_NONE), snr)[0])
    assert np.isnan(isor_sensitivity(profile(ratio), profile(ISOR_NONE), profile(ISOR_REF), 0.0)[0])


def test_limits():
    assert isor_limit(12, 1 / 13, 0.01, 3) == ('D', 12)                 # 7.7 sigma
    # not detected: x + 3 sigma = 0.02 + 0.03 -> ratio > 19
    assert isor_limit(40, 0.02, 0.01, 3) == ('LL', 19.0)
    assert isor_limit(150, -0.01, 0.01, 3) == ('LL', 32.0)              # a negative x counts as 0
    assert isor_limit(3, 0.10, 0.15, 3) == ('LL', ISOR_REJECTED)        # limit below 1: no constraint
    # chi2 minimum at the ratio 1: x - 3 sigma = 0.6 - 0.3 -> ratio < 3 (rounded up); at least 1
    assert isor_limit(1, 0.6, 0.1, 3) == ('UL', 3.0)
    assert isor_limit(1, 0.9, 0.01, 3) == ('UL', 1.0)
    # ISOR_NSIG = 0 or no sensitivity (grid, parameter reruns): as before
    assert isor_limit(150, -0.01, 0.01, 0) == ('D', 150)
    assert isor_limit(1, np.nan, np.nan, 3) == ('D', 1)


def test_star_limit():
    nelem = np.array([6.0, 6.0, 6.0, 8.0])
    abu = np.array([20.0, 35.0, 2.0, 99.99])
    assert isor_star_limit(nelem, abu, 6.0, np.array([1, 0, 1, -3]), 2, 11.0) == ('D', 11.0)
    flags = np.array([FLAG_ISOR_LL, FLAG_ISOR_LL, FLAG_ISOR_UL, -3])
    assert isor_star_limit(nelem, abu, 6.0, flags, 0, MISSING) == ('LL', 35.0)      # the largest lower limit
    assert isor_star_limit(nelem, abu, 6.0, np.array([-3, -3, FLAG_ISOR_UL, -3]), 0, MISSING) == ('UL', 2.0)
    assert isor_star_limit(nelem, abu, 8.0, flags, 0, MISSING) == ('-', MISSING)

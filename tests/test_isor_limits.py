"""NEW (1.8.0): sensitivity of the ISOR lines to the minor isotope, their lower and upper limits, and
the isotopic ratio of a star from them (fitting.isor_sensitivity, fitting.isor_limit;
1.9.0: error from the residuals, summary.isor_star_ratio)."""
import numpy as np
import pytest

from salvador.fitting import (ISOR_NONE, ISOR_REF, ISOR_REJECTED, interp_in_abundance, isor_fraction, isor_limit, isor_ratio_error, isor_sensitivity,
                              isor_template)
from salvador.summary import MISSING, isor_star_ratio

X = np.linspace(-0.3, 0.3, 31)
LINE = 0.08 * np.exp(-0.5 * (X / 0.06) ** 2)           # depth of the minor-isotope line at x = 1


def profile(ratio):
    """Flux with the minor-isotope line linear in its fraction (weak line)."""
    return 1.0 - isor_fraction(ratio) * LINE


D = isor_template(profile(ISOR_NONE), ISOR_NONE, profile(ISOR_REF), ISOR_REF)
PAD = 400                                               # pixels of the window on each side of the fit region


def window(ratio):
    """The profile in a window without other lines."""
    return np.concatenate([np.ones(PAD), profile(ratio), np.ones(PAD)])


def measure(noise, ratio, best, snr):
    """isor_sensitivity of a line of the given ratio with the noise added, for a best fit at another ratio."""
    return isor_sensitivity(window(ratio) + noise, window(best), best, D, PAD, snr)


def test_sensitivity_recovers_the_fraction_and_its_error():
    rng = np.random.default_rng(1)
    snr, ratio = 200.0, 8.0
    x, ex = np.array([measure(rng.normal(0, 1 / snr, 2 * PAD + X.size), ratio, 12, snr) for _ in range(500)]).T
    assert np.mean(x) == pytest.approx(isor_fraction(ratio), abs=3 * np.std(x) / np.sqrt(x.size))
    # white noise: the error is the scatter; the largest of three estimates of it (noise, Q, residuals) is a bit larger
    assert 1.0 <= np.median(ex) / np.std(x) < 1.25
    photon = 1 / (snr * np.sqrt(np.sum(D ** 2)))
    assert np.min(ex) == pytest.approx(photon)
    assert np.isnan(measure(0.0, ratio, ratio, 0.0)[0])                 # no SNR
    assert np.isnan(isor_sensitivity(window(8), window(8), 8, 0 * D, PAD, snr)[0])


def test_error_includes_correlated_residuals():
    # noise correlated over 10 pixels: the error from the pixels alone is too small, that from the residuals is not
    rng = np.random.default_rng(2)
    snr, kernel = 200.0, np.ones(10) / np.sqrt(10)
    noise = [np.convolve(rng.normal(0, 1 / snr, 2 * PAD + X.size + 9), kernel, mode='valid') for _ in range(500)]
    x, ex = np.array([measure(n, 8, 8, snr) for n in noise]).T
    photon = 1 / (snr * np.sqrt(np.sum(D ** 2)))
    assert np.std(x) > 2 * photon
    assert np.median(ex) == pytest.approx(np.std(x), rel=0.2)
    # a window too narrow for the residuals: the error from the pixels
    short = slice(PAD - 40, PAD + X.size + 40)
    x1, ex1 = isor_sensitivity((window(8) + noise[0])[short], window(8)[short], 8, D, 40, snr)
    assert x1 == pytest.approx(x[0]) and ex1 < 0.7 * np.std(x)


def test_interpolation_in_the_fraction():
    # exact for a depth proportional to the fraction; linear in the ratio, the depth at 12 was that of 13.2
    nodes = np.array([10.0, 20.0, 30.0])
    out = interp_in_abundance(np.array([12.0, 25.0, 40.0]), nodes, np.array([profile(r) for r in nodes]), 'isor')
    assert out == pytest.approx(np.array([profile(r) for r in (12.0, 25.0, 30.0)]))


def test_limits():
    assert isor_limit(12, 1 / 13, 0.01, 3) == ('D', 12)                 # 7.7 sigma
    # not detected: x + 3 sigma = 0.02 + 0.03 -> ratio > 19
    assert isor_limit(40, 0.02, 0.01, 3) == ('LL', 19.0)
    assert isor_limit(150, -0.01, 0.01, 3) == ('LL', 32.0)              # a negative x counts as 0
    assert isor_limit(3, 0.10, 0.15, 3) == ('LL', ISOR_REJECTED)        # limit below 1: no constraint
    # 1.9.3: upper limit only if the lighter isotope is not detected: 1 - x = 0.02 + 0.03 -> ratio < 0.05 / 0.95 (rounded up)
    assert isor_limit(0.02, 0.98, 0.01, 3) == ('UL', 0.053)
    assert isor_limit(1, 0.6, 0.1, 3) == ('D', 1)                       # before, 'UL': the search stopped at the ratio 1
    assert isor_limit(0.08, 0.926, 0.01, 3) == ('D', 0.08)              # 6Li/7Li
    assert isor_limit(1, 0.9, 0.4, 3) == ('LL', ISOR_REJECTED)          # none of the two isotopes detected
    # ISOR_NSIG = 0 or no sensitivity (grid, parameter reruns): as before
    assert isor_limit(150, -0.01, 0.01, 0) == ('D', 150)
    assert isor_limit(1, np.nan, np.nan, 3) == ('D', 1)


def test_ratio_error():
    assert isor_ratio_error(0.1, 0.01) == pytest.approx(1.0)            # ratio 9 +- 1
    assert isor_ratio_error(-0.1, 0.01) == MISSING


def test_star_ratio():
    nelem = np.array([6.0, 6.0, 6.0, 8.0])
    # consistent lines: weighted mean, error 0.01 / sqrt(3)
    out = isor_star_ratio(nelem, np.array([0.1, 0.1, 0.1, np.nan]), np.array([0.01, 0.01, 0.01, np.nan]), 6.0, 2)
    assert (out['lim'], out['n'], out['e_param']) == ('D', 3, 999)
    assert out['ratio'] == pytest.approx(9.0) and out['e_int'] == pytest.approx(1 / np.sqrt(3)) == pytest.approx(out['e_tot'])
    # lines that disagree: larger error; a detection in one line only, not supported by the others, is a lower limit
    x, ex = np.array([0.20, 0.0, 0.0, np.nan]), np.array([0.05, 0.05, 0.05, np.nan])
    assert isor_star_ratio(nelem[:1], x[:1], ex[:1], 6.0, 2)['lim'] == 'D'
    out = isor_star_ratio(nelem, x, ex, 6.0, 2)
    assert out['lim'] == 'LL' and out['ratio'] == np.floor(1 / (0.2 / 3 + 2 * 0.2 / 3) - 1)     # sd 0.1155 / sqrt(3)
    # not detected in each line, detected with all of them
    x, ex = np.full(4, 0.10), np.full(4, 0.06)
    assert isor_star_ratio(nelem[:1], x[:1], ex[:1], 6.0, 2)['lim'] == 'LL' and isor_star_ratio(nelem, x, ex, 6.0, 2)['lim'] == 'D'
    # negative fraction, ratio below 1, no constraint, no lines
    assert isor_star_ratio(nelem[:1], np.array([-0.02]), np.array([0.02]), 6.0, 2)['ratio'] == 24
    out = isor_star_ratio(nelem[:1], np.array([0.6]), np.array([0.1]), 6.0, 2)
    assert out['lim'] == 'D' and out['ratio'] == pytest.approx(2 / 3)       # 1.9.3 (before, 'UL')
    assert isor_star_ratio(nelem[:1], np.array([0.98]), np.array([0.02]), 6.0, 2)['lim'] == 'UL'
    assert isor_star_ratio(nelem[:1], np.array([0.1]), np.array([0.3]), 6.0, 2)['lim'] == '-'
    assert isor_star_ratio(nelem, x, np.array([0.1, 0.1, 0.1, np.nan]), 8.0, 2)['ratio'] == MISSING
    # parameter errors: changes of the fraction, combined with their sign over the lines
    changes = [np.array([0.01, 0.01, 0.01, 0]), np.array([0.01, -0.02, 0.01, 0]), np.array([np.nan, 0.02, 0.02, 0])]
    out = isor_star_ratio(nelem, np.full(4, 0.1), np.array([0.01, 0.01, 0.01, np.nan]), 6.0, 2, changes)
    assert out['e_param'] == pytest.approx(np.hypot(0.01, 0.02) / 0.01) and out['e_tot'] == pytest.approx(np.hypot(out['e_param'], out['e_int']))
    # the changes with a parameter not available for any line: no parameter error, no total error
    changes[2] = np.full(4, np.nan)
    out = isor_star_ratio(nelem, np.full(4, 0.1), np.array([0.01, 0.01, 0.01, np.nan]), 6.0, 2, changes)
    assert (out['lim'], out['e_param'], out['e_tot']) == ('D', 999, 999) and np.isnan(out['ex']) and out['e_int'] < 1

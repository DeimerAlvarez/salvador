"""Monte Carlo error of a line (abu_mc_line, 1.7.0): simulated observations sampled as the observed
spectrum, the whole error distribution (range not capped, no clipping), both regions of ABU2.
NEW (1.7.0): the noise multiplied by max(1, Q) and the error of the continuum level (continuum_sigma)."""
import dataclasses

import numpy as np
import pytest

from salvador.config import Config, cfg
from salvador.fitting import (ABU_INTERP, MCInputs, abu_mc_line, continuum_sigma, extend_in_abundance,
                              interp_in_abundance)
from salvador.normalization import norm2

X = np.arange(-0.4, 0.4, 0.02)                   # observed pixels [A], relative to the line


def depth(abu, d0=0.3):
    """Linear part of the curve of growth: depth proportional to 10^A (A = 7.0: d0)."""
    return d0 * 10 ** (np.asarray(abu, dtype=float)[:, None] - 7.0) * np.exp(-0.5 * (X / 0.08) ** 2)


def inputs(abu_fin, d0=0.3, abu=(6.8, 7.0, 7.2)):
    abu = np.array(abu)
    spectra = 1 - depth(abu, d0)
    model = interp_in_abundance(np.array([abu_fin]), abu, spectra)[0]
    return MCInputs(fitx=X, model=model, abu=abu, spectra=spectra, abu_fin=abu_fin)


def analytic_sigma(d0, snr, abu_fin=7.0):
    """Cramer-Rao error: (1/SNR) / sqrt(sum (dF/dA)^2), dF/dA = -ln(10) x depth."""
    return (1 / snr) / np.sqrt(np.sum((np.log(10) * depth([abu_fin], d0)[0]) ** 2))


def expected_error(d0, snr):
    """Half the 16-84% range of A for the linear curve of growth: the depth is measured with the
    relative error r = sigma ln(10) (sigma: Cramer-Rao), and A = 7 + log10(depth / d0)."""
    r = analytic_sigma(d0, snr) * np.log(10)
    return (np.log10(1 + r) - np.log10(1 - r)) / 2


def test_extension_inside_and_outside_the_range():
    p = inputs(7.0)
    inside = np.array([6.85, 7.1])
    assert np.allclose(extend_in_abundance(inside, p.abu, p.spectra), interp_in_abundance(inside, p.abu, p.spectra, ABU_INTERP))
    assert np.allclose(extend_in_abundance(inside, p.abu, p.spectra), 1 - depth(inside), atol=2e-4)     # NEW: exact
    outside = np.array([6.0, 7.4])
    # exact (exponential), except in the far wings (depth < DEPTH_MIN: linear)
    assert np.allclose(extend_in_abundance(outside, p.abu, p.spectra), 1 - depth(outside), atol=2e-4)
    assert np.all(extend_in_abundance(np.array([9.0]), p.abu, p.spectra) >= 0)              # depth at most 1


@pytest.mark.parametrize('d0, snr, error', [(0.3, 100.0, 0.0054), (0.03, 100.0, 0.055), (0.005, 100.0, 0.42),
                                            (0.004, 100.0, 0.76)])
def test_error_is_the_noise_error(d0, snr, error):
    # from a strong line to weak lines (Cramer-Rao 0.33 and 0.41 dex, asymmetric errors): before, the
    # weak lines were capped at ~0.1 dex by the range of the synthetics of the fit
    p = inputs(7.0, d0)
    p.sigma_fit = analytic_sigma(d0, snr)
    assert expected_error(d0, snr) == pytest.approx(error, rel=0.05)
    assert abu_mc_line(p, snr, seed=3) == pytest.approx(error, rel=0.2)


def test_undetected_line_is_a_lower_limit(capsys):
    p = inputs(7.0, 0.0005)                       # Cramer-Rao error 3 dex: the line is not detected
    p.sigma_fit = analytic_sigma(0.0005, 100.0)
    assert abu_mc_line(p, 100.0, seed=3) > 0.5
    assert 'the MC error is a lower limit' in capsys.readouterr().out


def test_range_is_extended_without_sigma_fit(capsys):
    p = inputs(7.0, 0.005)                        # sigma_fit not given: half range 0.5 dex, doubled
    assert abu_mc_line(p, 100.0, seed=3) == pytest.approx(expected_error(0.005, 100.0), rel=0.2)
    assert 'lower limit' not in capsys.readouterr().out


def test_error_does_not_depend_on_the_sampling_of_the_synthetics():
    # FIX: the noise was added on the points of the synthetic spectrum: 4 times finer -> 2 times smaller error.
    # Now the inputs are on the observed pixels: the sampling of the synthetic spectrum does not enter
    p = inputs(7.0, 0.3)
    assert abu_mc_line(p, 100.0, seed=1) == pytest.approx(analytic_sigma(0.3, 100.0), rel=0.15)


def test_isotopic_ratio_uses_the_ratios_of_the_fit():
    ratios = np.array([5.0, 10.0, 15.0])
    spectra = 1 - np.array([0.30, 0.25, 0.22])[:, None] * np.exp(-0.5 * (X / 0.08) ** 2)
    fine = np.arange(5.0, 16.0, 1.0)
    p = MCInputs(fitx=X, model=interp_in_abundance(np.array([10.0]), ratios, spectra)[0], abu=ratios, spectra=spectra,
                 abu_fin=10.0, fine=fine)
    assert 0 <= abu_mc_line(p, 100.0, seed=1) <= 5


@pytest.fixture
def norm(request):
    """Settings with NORM = request.param."""
    previous = cfg._config
    cfg.use(Config(input_stars='x', type_norm=request.param, window=4, inter='n', sclip=3.0))
    yield request.param
    cfg.use(previous)


WVL = np.arange(6000.0, 6100.0, 0.05)               # observed pixels of the continuum tests [A]


@pytest.mark.parametrize('norm', [2], indirect=True)
@pytest.mark.parametrize('left', [[6010.0, 6070.0], [6005.0, 6020.0, 6045.0, 6070.0, 6090.0]])
def test_continuum_error_of_norm2_matches_a_simulation(norm, left):
    # NORM = 2: windows of 2 A (40 pixels); continuum at the line 6050.0 from 2 windows (linear) or 5 (cubic)
    left = np.array(left)
    right = left + 2.0
    snr = 100.0
    rng = np.random.default_rng(1)
    i_line = np.searchsorted(WVL, 6050.0)
    level = []
    for _ in range(2000):
        flux = 1 + rng.normal(0, 1 / snr, WVL.size)
        flux[i_line] = 1.0                        # pixel without noise: its normalized flux is 1/continuum
        level.append(norm2(left, right, WVL, flux)[i_line])
    sim = np.std(level)
    assert continuum_sigma(WVL, 6050.0, snr, left, right) == pytest.approx(sim, rel=0.1)


@pytest.mark.parametrize('norm', [2], indirect=True)
def test_continuum_error_of_two_symmetric_windows(norm):
    n = np.count_nonzero((WVL >= 6010.0) & (WVL <= 6012.0))
    assert continuum_sigma(WVL, 6050.0, 100.0, [6010.0, 6088.0], [6012.0, 6090.0]) == pytest.approx(
        1 / (100.0 * np.sqrt(2 * n)), rel=0.02)


@pytest.mark.parametrize('norm', [0, 1], indirect=True)
def test_continuum_error_of_norm0_and_norm1(norm):
    wl_syn = np.arange(6046.0, 6054.0, 0.01)
    fl_syn = 1 - 0.5 * np.exp(-0.5 * ((wl_syn - 6050.0) / 0.1) ** 2)
    sigma = continuum_sigma(WVL, 6050.0, 100.0, wl_syn=wl_syn, fl_syn=fl_syn, window=4.0)
    if norm == 0:
        assert sigma == 0.0                       # continuum of the input spectrum: not known
    else:                                         # median of ~70 pixels (the line excluded)
        assert 0.0014 < sigma < 0.0016


def test_noise_is_multiplied_by_q():
    p = inputs(7.0, 0.3)
    p.sigma_fit = analytic_sigma(0.3, 100.0)
    e1 = abu_mc_line(p, 100.0, seed=1)
    assert abu_mc_line(dataclasses.replace(p, q_scale=2.0), 100.0, seed=1) == pytest.approx(2 * e1, rel=0.02)


def test_continuum_error_of_a_weak_line():
    # without photon noise, a continuum higher by e makes the line deeper: weighted least squares
    p = inputs(7.0, 0.03)
    p.sigma_fit = analytic_sigma(0.03, 100.0)
    flux = p.model
    g = np.log(10) * (1 - flux)                   # -dF/dA
    slope = np.sum(g * flux / flux) / np.sum(g ** 2 / flux)       # dA / de
    rng = np.random.default_rng(1)                # the draws of abu_mc_line: noise, then continuum
    rng.normal(0, 1e-6, (200, X.size))
    p16, p84 = np.percentile(rng.normal(0, 0.001, 200), [16, 84])
    error = abu_mc_line(dataclasses.replace(p, sigma_cont=0.001), 1e6, seed=1)
    assert error == pytest.approx(slope * (p84 - p16) / 2, rel=0.03)

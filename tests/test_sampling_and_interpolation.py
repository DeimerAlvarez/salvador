"""NEW (1.7.1): the synthetics averaged over the observed pixels (to_pixels, pixel_edges) and interpolated
in abundance on the curve of growth (interp_in_abundance, kind 'cog'): the two causes of the
-0.005/-0.01 dex bias found on noiseless synthetic spectra."""
import numpy as np
import pytest
from scipy.special import erf

from salvador.fitting import interp_in_abundance, pixel_edges, to_pixels

WAVE = np.arange(5499.0, 5501.0, 0.0005)        # fine synthetic [A]


def gaussian_line(wave, depth=0.6, sigma=0.017, centre=5500.0):
    return 1 - depth * np.exp(-0.5 * ((wave - centre) / sigma) ** 2)


def gaussian_line_pixel_mean(lo, hi, depth=0.6, sigma=0.017, centre=5500.0):
    """Exact mean of gaussian_line between lo and hi."""
    s = np.sqrt(2) * sigma
    area = depth * sigma * np.sqrt(np.pi / 2) * (erf((hi - centre) / s) - erf((lo - centre) / s))
    return 1 - area / (hi - lo)


def test_pixel_edges_are_halfway_and_symmetric_at_the_ends_and_gaps():
    x = np.array([1.0, 1.1, 1.2, 5.0, 5.1, 5.2])       # two regions (ABU2)
    lo, hi = pixel_edges(x)
    assert np.allclose(lo, [0.95, 1.05, 1.15, 4.95, 5.05, 5.15])
    assert np.allclose(hi, [1.05, 1.15, 1.25, 5.05, 5.15, 5.25])


def test_linear_flux_gives_the_value_at_the_pixel_centre():
    x = np.arange(5499.5, 5500.5, 0.01)
    assert np.allclose(to_pixels(x, WAVE, 0.3 + 1e-3 * (WAVE - 5499.0)), 0.3 + 1e-3 * (x - 5499.0))


def test_pixel_mean_of_a_line_and_difference_from_the_centre():
    """4 pixels per FWHM (ESPRESSO): the pixel mean is shallower than the centre value."""
    step = 2.355 * 0.017 / 4
    x = 5500.0 + np.arange(-20, 21) * step
    lo, hi = x - step / 2, x + step / 2
    mean = to_pixels(x, WAVE, gaussian_line(WAVE))
    assert np.allclose(mean, gaussian_line_pixel_mean(lo, hi), atol=1e-4)      # linear between the WAVE points
    assert mean[20] - gaussian_line(x)[20] > 0.008


def test_order_of_the_pixels_does_not_matter():
    """ABU2: the second region can be bluer than the first one."""
    x = np.r_[np.arange(5500.0, 5500.3, 0.01), np.arange(5499.5, 5499.7, 0.01)]
    order = np.argsort(x)
    f = gaussian_line(WAVE)
    assert np.allclose(to_pixels(x, WAVE, f)[order], to_pixels(x[order], WAVE, f))


def test_rows_are_averaged_as_single_spectra():
    x = np.arange(5499.6, 5500.4, 0.013)
    flux = np.array([gaussian_line(WAVE, d) for d in (0.2, 0.5)])
    assert np.allclose(to_pixels(x, WAVE, flux), [to_pixels(x, WAVE, f) for f in flux])


def test_pixel_smaller_than_the_synthetic_step_equals_np_interp():
    coarse = np.arange(5499.0, 5501.0, 0.05)
    x = 5500.0123 + np.arange(5) * 0.001          # inside one segment of the synthetic
    f = gaussian_line(coarse)
    assert np.allclose(to_pixels(x, coarse, f), np.interp(x, coarse, f))


def depth_cog(abu, d0=0.3):
    """Linear part of the curve of growth: depth proportional to 10^A."""
    profile = np.exp(-0.5 * (np.linspace(-0.3, 0.3, 31) / 0.08) ** 2)
    return d0 * 10 ** (np.asarray(abu, dtype=float)[:, None] - 7.0) * profile


def test_cog_interpolation_is_exact_on_the_linear_curve_of_growth():
    abu = np.array([6.8, 7.0, 7.2])
    spectra = 1 - depth_cog(abu)
    new = np.array([6.8, 6.93, 7.07, 7.2])
    cog = interp_in_abundance(new, abu, spectra, 'cog')
    assert np.allclose(cog, 1 - depth_cog(new), atol=2e-4)           # DEPTH_MIN in the far wings
    core = 15
    lin = interp_in_abundance(new, abu, spectra)[:, core]
    assert np.all(lin[1:3] < (1 - depth_cog(new))[1:3, core])        # linear: too deep between the nodes
    assert np.allclose(cog[[0, 3]], spectra[[0, 2]])                  # the nodes are kept


def test_cog_interpolation_with_two_spectra_and_clamping():
    abu = np.array([7.0, 7.2])
    spectra = 1 - depth_cog(abu)
    assert np.allclose(interp_in_abundance(np.array([7.1]), abu, spectra, 'cog'), 1 - depth_cog(np.array([7.1])),
                       atol=2e-4)
    assert np.allclose(interp_in_abundance(np.array([6.5, 7.5]), abu, spectra, 'cog'), spectra)


@pytest.mark.parametrize('kind', ['linear', 'cog'])
def test_continuum_pixels_stay_at_one(kind):
    spectra = np.ones((3, 10))
    out = interp_in_abundance(np.array([7.05]), np.array([6.8, 7.0, 7.2]), spectra, kind)
    assert np.allclose(out, 1.0)

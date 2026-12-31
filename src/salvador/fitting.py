"""Line profile and resolution, convolution, abundance determination (chi2), Monte Carlo errors."""
import warnings
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
import astropy.units as u
from astropy.stats import mad_std, sigma_clip
from PyAstronomy import pyasl
from specutils import SpectralRegion
from specutils import Spectrum
from specutils.analysis import equivalent_width
from specutils.manipulation import extract_region

from .config import SYNTH_OUT, cfg, init_ans, plt
from .k2_interface import autok
from .normalization import continuum_weights, window_means

def interp_in_abundance(abu_new, abu, spectra, kind='linear'):
    """Interpolation in abundance of a set of spectra, for all pixels at once.
    abu: (N,) increasing; spectra: (N, Npix); abu_new: (M,), clamped to the range of abu.
    Returns (M, Npix).

    kind 'linear': linear in the flux between the two nearest spectra (same formula and edge
    clamping as np.interp applied pixel by pixel). NEW (1.7.1): kind 'cog' (ABU_INTERP, abundances of the
    fit): the depth 1 - F of each pixel interpolated quadratically in ln(depth) through the three
    nearest spectra (linearly with N = 2); exact on the linear part of the curve of growth, where
    the depth is proportional to 10^A, where the linear interpolation of the flux (0.2 dex apart)
    gives lines too deep between the synthetics and abundances ~0.005 dex too low. Pixels with a
    depth below DEPTH_MIN in one of the spectra stay linear in the flux. NEW (1.9.0): kind 'isor' (abu:
    isotopic ratios): linear in the fraction of the minor isotope, 1/(ratio + 1), to which the depth of its
    lines is proportional; linear in the ratio, with synthetics 10 apart, the ratios were too high. Outside the range the MC
    extrapolates ln(depth) linearly (extend_in_abundance), so the two agree at the edges."""
    if kind == 'isor':
        abu, abu_new, kind = -isor_fraction(abu), -isor_fraction(abu_new), 'linear'     # increasing with the ratio
    abu = np.asarray(abu, dtype=float)
    spectra = np.asarray(spectra, dtype=float)
    abu_new = np.clip(np.asarray(abu_new, dtype=float), abu[0], abu[-1])
    j = np.clip(np.searchsorted(abu, abu_new, side='right') - 1, 0, len(abu) - 2)
    slope = (spectra[j + 1] - spectra[j]) / (abu[j + 1] - abu[j])[:, None]
    linear = slope * (abu_new - abu[j])[:, None] + spectra[j]
    if kind == 'linear':
        return linear
    n = min(3, len(abu))
    first = np.clip(np.abs(abu[None, :] - abu_new[:, None]).argmin(axis=1) - 1, 0, len(abu) - n)
    idx = first[:, None] + np.arange(n)                     # (M, n): the n nearest spectra
    nodes = abu[idx]
    weights = np.ones(idx.shape)                            # Lagrange weights
    for a in range(n):
        for b in range(n):
            if a != b:
                weights[:, a] *= (abu_new - nodes[:, b]) / (nodes[:, a] - nodes[:, b])
    depth = 1.0 - spectra[idx]                              # (M, n, Npix)
    ok = np.all(depth > DEPTH_MIN, axis=1)
    log_depth = np.log(np.where(depth > DEPTH_MIN, depth, 1.0))
    return np.where(ok, 1.0 - np.exp(np.einsum('mn,mnp->mp', weights, log_depth)), linear)


def pixel_edges(x: np.ndarray, gap: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """NEW (1.7.1): edges of the observed pixels centred on x (increasing, >= 2 pixels): halfway between
    adjacent pixels. At the two ends, and next to a gap (a step more than gap times the step on the
    other side, e.g. between the two regions of ABU2), the pixel is symmetric about its centre."""
    step = np.diff(x)
    left = np.r_[step[:1], step]            # step to the previous pixel (the first: to the next)
    right = np.r_[step, step[-1:]]
    gap_left, gap_right = left > gap * right, right > gap * left
    left, right = np.where(gap_left, right, left), np.where(gap_right, left, right)
    return x - left / 2, x + right / 2


def to_pixels(x, wave, flux) -> np.ndarray:
    """NEW (1.7.1): a synthetic spectrum (wave increasing, flux (Npts,) or (N, Npts) on the same wave)
    averaged over each observed pixel centred on x (in any order, e.g. the two regions of ABU2),
    as a detector integrates the flux over the pixel: the exact mean of the linear interpolation of
    the synthetic between the pixel edges (pixel_edges); outside wave the flux is constant (as
    np.interp). Before, the synthetics were
    sampled at the pixel centres (np.interp): when the pixel is not much smaller than the
    resolution element the observed lines are shallower than the synthetic at the same abundance,
    e.g. -0.01 dex at 4 pixels per FWHM (ESPRESSO).

    Returns:
        The flux on x, shape (len(x),) or (N, len(x)).
    """
    x = np.asarray(x, dtype=float)
    wave = np.asarray(getattr(wave, 'value', wave), dtype=float)
    flux = np.asarray(getattr(flux, 'value', flux), dtype=float)
    if x.size < 2:
        return np.interp(x, wave, flux) if flux.ndim == 1 else np.array([np.interp(x, wave, f) for f in flux])
    cum = np.concatenate([np.zeros(flux.shape[:-1] + (1,)),
                          np.cumsum(0.5 * (flux[..., 1:] + flux[..., :-1]) * np.diff(wave), axis=-1)], axis=-1)

    def integral(e):
        """Integral of the interpolated flux from wave[0] to e."""
        j = np.clip(np.searchsorted(wave, e, side='right') - 1, 0, wave.size - 1)
        nxt = np.minimum(j + 1, wave.size - 1)
        span = wave[nxt] - wave[j]
        t = np.where(span > 0, np.clip((e - wave[j]) / np.where(span > 0, span, 1.0), 0.0, 1.0), 0.0)
        f_e = flux[..., j] * (1 - t) + flux[..., nxt] * t
        return cum[..., j] + (e - wave[j]) * (flux[..., j] + f_e) / 2

    order = np.argsort(x, kind='stable')
    lo, hi = np.empty_like(x), np.empty_like(x)
    lo[order], hi[order] = pixel_edges(x[order])
    return (integral(hi) - integral(lo)) / (hi - lo)


MISSING_SIGMA = 99.999      # profile error not available (as summary.MISSING_SIGMA)
SIGMA_STEP = 0.2            # dex: synthetics at the best abundance +- SIGMA_STEP (as CALC_BEST)
MISSING_Q = 99.99           # fit-quality ratio not available (as summary.MISSING_Q)
# NEW (1.7.0): Monte Carlo error (abu_mc_line)
N_MC = 200                  # simulated observations
MC_POINTS = 400             # abundances on each side of the final one
MC_HALF_MIN = 0.2           # dex: smallest half range of the abundances (5 sigma_fit if larger)
MC_HALF_START = 0.5         # dex: half range without sigma_fit
MC_HALF_MAX = 2.0           # dex: largest half range
MC_EDGE_MAX = 0.01          # fraction of the results at the edges above which the range is doubled
MC_EDGE_LIMIT = 0.16        # fraction at one edge from which the error is a lower limit (a percentile there)
MC_BLOCK = 25               # simulated observations fitted together (memory)
DEPTH_MIN = 1e-4            # smallest depth extrapolated exponentially (extend_in_abundance)
ABU_INTERP = 'cog'          # NEW (1.7.1): interpolation in abundance of the synthetics of the fit (interp_in_abundance)
NORM1_DELTA = 0.005         # continuum points of the synthetic for NORM = 1 (as norm1)
NORM1_MIN_POINTS = 10       # fewer continuum points: norm1 does not normalize
DER_SNR_NOISE = 1.482602 / np.sqrt(6.0)     # noise / median |2 f_i - f_(i-2) - f_(i+2)| (Gaussian noise)
# NEW (1.8.0): sensitivity of an ISOR line to the minor isotope (isor_sensitivity, isor_limit)
ISOR_NONE = 10000           # isotopic ratio of the synthetic without the minor isotope
ISOR_REF = 4                # isotopic ratio of the reference synthetic
ISOR_PURE = 0.0001          # NEW (1.9.3): isotopic ratio of the synthetic without the lighter isotope (K2 needs a ratio > 0)
# NEW (1.9.3): ratios of the synthetics of the search (isor_first_grid, isor_next), from only the heavier to only the
# lighter isotope: the fraction of the heavier one, 1/(ratio + 1), goes from 1 to 0
ISOR_RATIOS = (ISOR_PURE, 0.05, 0.15, 0.4, 1, 2, 4, 7, 12, 20, 35, 60, 120, 300, 1000, ISOR_NONE)
ISOR_CLOSE = 1.15           # NEW (1.9.3): two ratios of the search differ by more than this factor
ISOR_FAR = 9                # NEW (1.9.0): ratio above which dF/dx uses ISOR_REF (isor_perturbed_fraction)
ISOR_OFF_MIN = 5            # NEW (1.9.0): positions of the template outside the fit region / its pixels (isor_sensitivity)
ISOR_EDGE = 0.5             # NEW (1.9.0): A at the ends of the window not used for the error (isor_sensitivity)
ISOR_REJECTED = 99.99       # result of a rejected line (as line_analysis._rejected_result)
MIN_FLUX = 1e-3             # NEW (1.9.3): smallest flux of the interpolated synthetics in the chi2 (abu_determination)
MIN_DER_PIXELS = 10         # second differences needed by der_snr
SNR_LEVEL = 0.98            # NEW (1.9.3): flux of the synthetic above which a pixel has no lines (_snr_from_synthetic)
MIN_SNR_DIFFS = 40          # NEW (1.9.3): second differences needed from those pixels; otherwise the residuals are used


def profile_sigma(dflux: np.ndarray, step: float, snr: float) -> float:
    """NEW: error of the abundance of a line due to the noise of its profile [dex].

    sigma_fit = (1 / SNR) / sqrt(sum_i (dF_i / dA)^2), with dF_i / dA = dflux_i / (2 step) on the
    observed pixels of the chi2 region: the smallest error of the abundance from the profile fit
    for white noise (Cramer-Rao bound). It measures how much the profile changes with the abundance
    with respect to the noise: a saturated line whose core still changes is precise, a line whose
    profile hardly changes is not, whatever its EW.

    Args:
        dflux: F(A + step) - F(A - step) on the observed pixels of the chi2 region.
        step: Half of the abundance difference of the two synthetics [dex].
        snr: Signal-to-noise ratio near the line.

    Returns:
        sigma_fit [dex], or MISSING_SIGMA if the SNR is not available or the profile does not change.
    """
    dflux = np.asarray(dflux, dtype=float)
    norm = float(np.sqrt(np.sum((dflux / (2 * step)) ** 2))) if step > 0 else 0.0
    if not (np.isfinite(snr) and snr > 0) or not np.isfinite(norm) or norm == 0:
        return MISSING_SIGMA
    return float((1.0 / snr) / norm)


def isor_fraction(ratio):
    """NEW (1.8.0): fraction of the minor isotope, 1 / (ratio + 1), for an isotopic ratio of ISOR
    (lighter / heavier isotope). With a ratio below 1 (e.g. 6Li/7Li) it is the fraction of the heavier isotope,
    which is the more abundant one."""
    return 1.0 / (np.asarray(ratio, dtype=float) + 1.0)


def isor_first_grid(start: float) -> np.ndarray:
    """NEW (1.9.3): isotopic ratios of the first three synthetics of an ISOR line: the starting ratio (linelist) and
    the ones of ISOR_RATIOS next to it. Before: start, start -+ 20, start -+ 10 or start -+ 30, start -+ 40, never below 1."""
    ratios = np.array(sorted([r for r in ISOR_RATIOS if max(r / start, start / r) > ISOR_CLOSE] + [start]), dtype=float)
    k = int(np.clip(np.searchsorted(ratios, start), 1, ratios.size - 2))
    return ratios[k - 1:k + 2]


def isor_next(ratio: float, direction: str) -> float | None:
    """NEW (1.9.3): next isotopic ratio of the search, above ('up') or below ('down') ratio; None at the ends of ISOR_RATIOS."""
    if direction == 'up':
        return next((float(r) for r in ISOR_RATIOS if r > ratio * ISOR_CLOSE), None)
    return next((float(r) for r in ISOR_RATIOS[::-1] if r < ratio / ISOR_CLOSE), None)


def isor_fine_grid(low: float, high: float) -> np.ndarray:
    """NEW (1.9.3): isotopic ratios between low and high (included) where the chi2 is computed: in steps of 1 above 10 (10
    above 100, 100 above 1000), as before, but 0.01 below 10 and 0.001 below 0.1 (before, 1: 10-15% at a ratio of 3-5)."""
    steps = ((0.0, 0.1, 0.001), (0.1, 10.0, 0.01), (10.0, 100.0, 1.0), (100.0, 1000.0, 10.0), (1000.0, 10000.0, 100.0))
    grid = np.concatenate([a + step * np.arange(int(round((b - a) / step))) for a, b, step in steps])
    return np.unique(np.round(np.r_[low, grid[(grid > low) & (grid < high)], high], 4))


def isor_text(ratio: float) -> str:
    """NEW (1.9.3): an isotopic ratio (or its error) as text: integer from 10, 2 decimals below 10, 3 below 0.1."""
    return f'{ratio:.0f}' if abs(ratio) >= 9.995 else f'{ratio:.2f}' if abs(ratio) >= 0.0995 else f'{ratio:.3f}'


def isor_around(ratio: float) -> tuple[float, float]:
    """Isotopic ratios of the synthetics shown on the two sides of the best fit: -+ 5; NEW (1.9.3): half and twice the
    ratio below 10 and above 100."""
    if 10 <= ratio <= 100:
        return ratio - 5.0, ratio + 5.0
    return max(round(ratio / 2, 4), ISOR_PURE), min(max(round(ratio * 2, 4), 0.01), float(ISOR_NONE))


def isor_template_ratios(ratio: float) -> tuple[float, float]:
    """NEW (1.9.3): isotopic ratios of the two synthetics for dF/dx (isor_template) of a line with this ratio: without the
    minor isotope and ISOR_REF, as before; below 1, on the other side: without the lighter isotope and 1 (or
    1 / ISOR_REF, below 1 / ISOR_FAR)."""
    if ratio >= 1:
        return ISOR_NONE, ISOR_REF
    return ISOR_PURE, (1.0 if ratio > 1 / ISOR_FAR else 1 / ISOR_REF)


def isor_template(f_1: np.ndarray, ratio_1: float, f_2: np.ndarray, ratio_2: float) -> np.ndarray:
    """NEW (1.9.0): change of the profile of an ISOR line for a unit change of the fraction of the minor
    isotope, dF/dx, from two synthetics on the same pixels at the isotopic ratios ratio_1 and ratio_2."""
    return (np.asarray(f_2, dtype=float) - np.asarray(f_1, dtype=float)) / float(isor_fraction(ratio_2) - isor_fraction(ratio_1))


def isor_sensitivity(flux: np.ndarray, best: np.ndarray, ratio: float, d: np.ndarray, start: int, snr: float) -> tuple[float, float]:
    """Fraction of the minor isotope x = 1 / (ratio + 1) of an ISOR line and its error. The profile is
    linear in x around the best fit: F(x) = F_best + (x - x_best) d, so x = x_best + sum((F_obs - F_best) d)
    / sum(d^2) on the pixels of the fit region.

    CHANGED (1.9.0), the error: the largest of
      * the noise of the pixels, max(1, Q) / (SNR sqrt(sum(d^2))), as profile_sigma (the only one before);
      * the scatter (MAD) of the fractions found by moving the template d along the residuals of the best
        fit outside the fit region, where they should be zero. It includes the residuals correlated between
        pixels (blends, lines missing in the synthesis, continuum), which the noise of the pixels does not.
        Used when the window has at least ISOR_OFF_MIN times the pixels of the fit region.
    Also CHANGED: x is measured from the best fit and not from the synthetic without the minor isotope
    (the ratios were lower than those of the chi2 minimum, by 8% (median) for 13CH).

    Args:
        flux, best: Observed flux and best fit on the pixels of the window of the line.
        ratio: Isotopic ratio of the best fit.
        d: dF/dx on the pixels of the fit region (isor_template).
        start: Index of the first pixel of the fit region in flux.
        snr: Signal-to-noise ratio near the line.

    Returns:
        (x, sigma_x), or (nan, nan) if the SNR is not available or the profile does not change.
    """
    flux, best, d = (np.asarray(a, dtype=float) for a in (flux, best, d))
    n, norm2 = d.size, float(np.sum(d ** 2))
    if not (np.isfinite(snr) and snr > 0) or not np.isfinite(norm2) or norm2 == 0:
        return np.nan, np.nan
    fractions = np.lib.stride_tricks.sliding_window_view(flux - best, n) @ d / norm2    # template at each position
    q = fit_quality(flux[start:start + n], best[start:start + n], snr)
    sigma = max(1.0, q if q != MISSING_Q else 1.0) / (snr * np.sqrt(norm2))
    position = np.arange(fractions.size)
    off = fractions[((position + n <= start) | (position >= start + n)) & np.isfinite(fractions)]
    if off.size >= ISOR_OFF_MIN * n:
        sigma = max(sigma, float(mad_std(off)))
    return float(isor_fraction(ratio) + fractions[start]), sigma


def isor_ratio_error(x: float, sigma_x: float) -> float:
    """NEW (1.9.0): error of the isotopic ratio 1/x - 1 from the error of the fraction x (first order);
    99.99 if x is not positive."""
    return float(sigma_x / x ** 2) if x > 0 else 99.99


def isor_perturbed_fraction(wvl: np.ndarray, flux: np.ndarray, fit1: float, fit2: float, ratio: float, param1: dict,
                            window: float) -> float:
    """NEW (1.9.0): fraction of the minor isotope of an ISOR line with other atmospheric parameters (param1), from
    two K2 synthetics: at the ratio of the nominal best fit and, for dF/dx, without the minor isotope or (ratio
    above ISOR_FAR) at the ratio ISOR_REF. NEW (1.9.3): below 1, without the lighter isotope or (ratio below
    1 / ISOR_FAR) at the ratio 1 / ISOR_REF."""
    region = (wvl >= fit1) & (wvl <= fit2)
    if ratio >= 1:
        other = ISOR_REF if ratio > ISOR_FAR else ISOR_NONE
    else:
        other = 1 / ISOR_REF if ratio < 1 / ISOR_FAR else ISOR_PURE
    f_ratio, f_other = (to_pixels(wvl[region], w, convolve_gauss2(w, f, int(param1['res'])))
                        for w, f in (autok(param1, ratio, window), autok(param1, other, window)))
    d = isor_template(f_ratio, ratio, f_other, other)
    return float(isor_fraction(ratio) + np.sum((flux[region] - f_ratio) * d) / np.sum(d ** 2))


def _limit_value(ratio: float, up: bool) -> float:
    """NEW (1.9.3): a limit of the isotopic ratio, rounded up or down to the step 1 (0.1 below 10, 0.01 below 1, 0.001
    below 0.1)."""
    decimals = 0 if ratio >= 10 else 1 if ratio >= 1 else 2 if ratio >= 0.1 else 3
    scaled = ratio * 10 ** decimals
    return float(round((np.ceil(scaled - 1e-6) if up else np.floor(scaled + 1e-6)) / 10 ** decimals, 3))


def isor_limit(ratio: float, x: float, sigma_x: float, nsig: float) -> tuple[str, float]:
    """NEW (1.8.0): result of an ISOR line from the fraction of the minor isotope x and its error
    (isor_sensitivity):
      'LL'  the minor (heavier) isotope is not detected (x < nsig sigma_x): the ratio is larger than
            1 / (max(x, 0) + nsig sigma_x) - 1 (rounded down); a line whose limit is below 1 does not
            constrain the ratio and is rejected (ISOR_REJECTED);
      'UL'  the lighter isotope is not detected (1 - x < nsig sigma_x): with y = max(1 - x, 0) + nsig sigma_x, the
            ratio is smaller than y / (1 - y) (rounded up);
      'D'   both detected: the ratio of the chi2 minimum.
    Before, the ratio of the chi2 minimum was always given as a measurement: it followed the noise
    when the lines of the minor isotope were below it, and was 1 when the observed line was stronger
    than all the synthetics. CHANGED (1.9.3): the search goes below 1 (6Li/7Li, 151Eu/153Eu); before, it stopped there
    and every line at the ratio 1 was an upper limit.

    Returns:
        (limit, value); ('D', ratio) with nsig = 0 (ISOR_NSIG) or without the sensitivity.
    """
    if nsig <= 0 or not (np.isfinite(x) and np.isfinite(sigma_x)):
        return 'D', ratio
    if x < nsig * sigma_x:
        x_hi = max(x, 0.0) + nsig * sigma_x
        return 'LL', (_limit_value(1.0 / x_hi - 1.0, up=False) if x_hi < 0.5 else ISOR_REJECTED)
    if 1 - x < nsig * sigma_x:
        y_hi = max(1.0 - x, 0.0) + nsig * sigma_x
        return 'UL', (_limit_value(y_hi / (1.0 - y_hi), up=True) if y_hi < 1 else ISOR_REJECTED)
    return 'D', ratio


def gaussian(x, aux):
    """Gaussian profile on a continuum: aux = (height, center, width (sigma), offset)."""
    height, center, width, offset = aux
    return height*np.exp(-(x - center)**2/(2*width**2)) + offset

def gaussian_cf(x, amp, center, sigma, offset):
    """Gaussian profile on a continuum, with separate parameters (form required by curve_fit)."""
    return amp * np.exp(-(x - center)**2 / (2 * sigma**2)) + offset

def fwhm_empirica(wvl_fit, flux_fit):
    """Empirical FWHM and center of an absorption line, from the two points where a spline of the
    profile crosses half depth. Returns (None, None) if they cannot be found."""
    min_flux = np.min(flux_fit)
    continuum = np.max(flux_fit)

    depth = continuum - min_flux
    half_max = continuum - (depth / 2.0)

    spline = UnivariateSpline(wvl_fit, flux_fit - half_max, s=0)

    roots = spline.roots()

    fwhm_measured = None
    center_measured = None
    if len(roots) >= 2:
        fwhm_measured = roots[-1] - roots[0]
        center_measured = (roots[-1] + roots[0]) / 2.0

    # --- PLOT (debug) ---
    plot = False
    if plot:
        plt.figure(figsize=(8, 5))
        plt.plot(wvl_fit, flux_fit, 'o-', color='darkgray', markersize=5, label='Original data (Synthetic)')

        wvl_dense = np.linspace(wvl_fit.min(), wvl_fit.max(), 500)
        flux_dense = spline(wvl_dense) + half_max
        plt.plot(wvl_dense, flux_dense, '-', color='dodgerblue', linewidth=2, label='Spline')
        plt.axhline(half_max, color='tab:red', linestyle=':', alpha=0.7, label=f'Half-Max Level ({half_max:.3f})')

        if len(roots) >= 2:
            plt.plot(roots, [half_max] * len(roots), 'x', color='crimson', markersize=10, markeredgewidth=2, zorder=5)
            plt.hlines(y=half_max, xmin=roots[0], xmax=roots[-1], color='crimson', linewidth=3, label=f'Measured FWHM = {fwhm_measured:.4f} A')

        plt.title('Empirical measure of FWHM', fontsize=14, pad=10)
        plt.xlabel('Wavelength (A)', fontsize=12)
        plt.ylabel('Normalized Flux', fontsize=12)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.show()

    return fwhm_measured, center_measured

@dataclass
class ShiftResult:
    """Result of template_shift: shift [A] to subtract from the observed wavelengths, its error [A],
    the depth of the line in units of the noise, and whether it can be applied (reason if not)."""
    shift: float
    error: float
    depth_snr: float
    ok: bool
    reason: str = ''


def template_shift(wave: np.ndarray, flux: np.ndarray, wave_t: np.ndarray, flux_t: np.ndarray,
                   lo: float, hi: float, max_shift: float, pixel: float, step_pix: float = 0.02,
                   min_depth_snr: float = 3.0) -> ShiftResult:
    """Local wavelength shift of an observed line, by fitting a template (NEW 1.4.0).

    The observed pixels between lo and hi are fitted with c + a * (T(lambda - d) - 1), where T is
    the broadened synthetic spectrum (it contains the blends and the hyperfine/isotopic structure
    of the line), c (continuum level) and a (depth scale) are free (linear least squares) and d is
    scanned from -(max_shift + 0.5 pixel) to +(max_shift + 0.5 pixel) in steps of step_pix pixels.
    The minimum of the chi2 is refined with a parabola; its error is the shift where the chi2 grows
    by the variance of the residuals (Delta chi2 = 1). The shift is applied only if the minimum is
    inside the scanned range and within max_shift, and the line is detected (a > 0 and depth of the
    fitted line > min_depth_snr times the noise).

    Args:
        wave, flux: Observed (normalized) spectrum.
        wave_t, flux_t: Template (broadened synthetic spectrum).
        lo, hi: Region of the fit [A].
        max_shift: Largest shift that can be applied [A] (NPIX_RV pixels).
        pixel: Pixel step of the observed spectrum [A].
    """
    mask = (wave >= lo) & (wave <= hi)
    x, y = np.asarray(wave, float)[mask], np.asarray(flux, float)[mask]
    if x.size < 5 or pixel <= 0:
        return ShiftResult(0.0, 0.0, 0.0, False, 'too few pixels')
    wave_t, flux_t = np.asarray(wave_t, float), np.asarray(flux_t, float)
    span = max_shift + 0.5 * pixel
    shifts = np.arange(-span, span + 0.5 * step_pix * pixel, step_pix * pixel)
    chi2, coefs = np.empty(shifts.size), []
    for k, d in enumerate(shifts):
        design = np.c_[np.ones_like(x), np.interp(x - d, wave_t, flux_t) - 1.0]
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        chi2[k] = np.sum((y - design @ coef) ** 2)
        coefs.append(coef)
    k = int(np.argmin(chi2))
    a = coefs[k][1]
    sigma2 = chi2[k] / max(x.size - 3, 1)                       # variance of the residuals
    depth = a * (1.0 - np.min(np.interp(x - shifts[k], wave_t, flux_t)))
    depth_snr = depth / np.sqrt(sigma2) if sigma2 > 0 else np.inf
    if k in (0, shifts.size - 1):
        return ShiftResult(shifts[k], np.inf, depth_snr, False, 'no minimum within the allowed shift')
    c_m, c_0, c_p = chi2[k - 1], chi2[k], chi2[k + 1]
    curvature = (c_m - 2 * c_0 + c_p) / (shifts[1] - shifts[0]) ** 2       # d2 chi2 / d shift2
    shift = shifts[k] + (0.5 * (c_m - c_p) / (c_m - 2 * c_0 + c_p) * (shifts[1] - shifts[0]) if curvature > 0 else 0.0)
    error = float(np.sqrt(2 * sigma2 / curvature)) if curvature > 0 else np.inf
    if a <= 0 or depth_snr < min_depth_snr:
        return ShiftResult(shift, error, depth_snr, False, f'line not detected (depth = {depth_snr:.1f} x noise)')
    if abs(shift) > max_shift:
        return ShiftResult(shift, error, depth_snr, False, 'shift larger than NPIX_RV')
    return ShiftResult(float(shift), error, float(depth_snr), True)


def new_res_est(wvl, flux, line, resol, fit1, fit2, tana):
    """Measure the observed line between fit1 and fit2: FWHM, center and area, each the mean of a
    Gaussian fit and of the empirical profile. Returns (resolution = center/FWHM, FWHM, center,
    area). If the FWHM cannot be measured: resolution 0, line/resol, line and the area of the
    empirical profile. FIX (1.9.1): before, the input resolution, as if it were measured, and the area
    0, so that the first synthetics were always at lower abundances. For ABU2: 0, line/resol, line, 0."""
    if tana == 'ABU2':
        return 0, line/resol, line, 0.0

    mask = (wvl > fit1) & (wvl < fit2)
    wvl_fit, flux_fit = wvl[mask], flux[mask]

    new_res = 0
    fwhm = line/resol
    mean = line
    area = max(trapezoid(1.0 - flux_fit, wvl_fit), 0.0) if len(wvl_fit) > 1 else 0.0

    # FIX (1.9.2): at least 4 pixels for the 4 parameters of the Gaussian and for the cubic spline of
    # fwhm_empirica. Before, with the older scipy versions (those for Python 3.10 and 3.11) the spline stopped
    # with an error that is not caught below, and the line was skipped
    if len(wvl_fit) < 4:
        return new_res, fwhm, mean, area

    # Parameters: [height (depth), center, width, offset (continuum)]
    initial_guess = [-0.2, line, line/resol, 1.0]
    # FIX (1.9.1): the first guess of the width must be inside its limits also at low resolution. Before
    # (limit of 1 A) the fit failed for line/resol > 1 A and AUTO_RES did nothing, without a message
    width_max = max(1.0, 2.0 * line/resol)
    bounds = ([-2.0, line - 0.5, 0.001, 0.5],   # Lower limits (the absorption amplitude is negative)
        [ 0.0, line + 0.5, width_max, 1.5])     # Upper limits (the offset cannot be 100)
    try:
        optim, _ = curve_fit(gaussian_cf, wvl_fit, flux_fit, p0=initial_guess, bounds=bounds)
        if optim is not None and len(optim) == 4:
            amp_opt, mean_opt, sigma_opt, offset_opt = optim

            # Gaussian fit
            fwhm_gauss = np.sqrt(8 * np.log(2)) * np.abs(sigma_opt)
            mean_gauss = mean_opt

            wvl_dense = np.linspace(wvl_fit[0], wvl_fit[-1], max(200, len(wvl_fit) * 2))
            y_fit_dense = gaussian(wvl_dense, optim)
            area_gauss = max(trapezoid(1.0 - y_fit_dense, wvl_dense), 0.0)

            # Empirical fit
            fwhm_emp, mean_emp = fwhm_empirica(wvl_fit, flux_fit)
            area_emp = max(trapezoid(1.0 - flux_fit, wvl_fit), 0.0)

            # ==========================================
            valid_fwhm = [f for f in (fwhm_emp, fwhm_gauss) if f is not None and f > 0]
            fwhm = np.mean(valid_fwhm) if valid_fwhm else line / resol

            valid_means = [m for m in (mean_emp, mean_gauss) if m is not None and m > 0]
            mean = np.mean(valid_means) if valid_means else line

            valid_areas = [a for a in (area_emp, area_gauss) if a is not None and a > 0]
            area = np.mean(valid_areas) if valid_areas else 0.0

            new_res = int(mean / fwhm)

            # Plot
            plot = False
            if plot:
                print(f'FWHM: {fwhm:.4f} | Res_est: {new_res} | In_Res: {resol}')

                plt.figure()
                plt.step(wvl_dense, y_fit_dense, c='k', alpha=0.5, label='Gaussian fit')
                plt.step(wvl, flux, c='r', label='Data')
                plt.axvline(mean, c='b', ls=':', label='Center')
                plt.axvline(fit1, c='k', ls='--')
                plt.axvline(fit2, c='k', ls='--')
                plt.xlim(fit1-2, fit2+2)
                plt.ylim(min(flux_fit)-0.1, 1.2)
                plt.legend()
                plt.show()

    except (RuntimeError, ValueError, TypeError, ZeroDivisionError):
        pass

    return new_res, fwhm, mean, area


def isolate_pure_line(wave, flux):
    """Part of a synthetic profile that belongs to the main line only: from the minimum, outwards
    until the flux starts decreasing again (beginning of a nearby line). Returns (wave, flux)."""
    core_idx = np.argmin(flux)
    tol = 1e-5

    left_idx = core_idx
    while left_idx > 0:
        if flux[left_idx - 1] < flux[left_idx] - tol:
            break
        left_idx -= 1

    right_idx = core_idx
    while right_idx < len(flux) - 1:
        if flux[right_idx + 1] < flux[right_idx] - tol:
            break
        right_idx += 1

    return wave[left_idx:right_idx+1], flux[left_idx:right_idx+1]

def convolve_gauss(wave_syn, list_syn, res, fwhm_obs, line, fit1, fit2, tana, ans):
    ## reading the spectra NOT broadened
    """Broaden the synthetic spectra to the resolution res (Gaussian instrumental profile). With
    AUTO_RES, at the first fit the resolution is re-estimated from the observed line, within the
    allowed range. FIX (1.9.1): only if the FWHM of the observed line (fwhm_obs, nan otherwise) and that
    of the synthetic line were measured. Returns (tuple of broadened spectra, resolution used)."""
    fl_syn_res = ()
    for index in range(len(list_syn)):
        bbb, fwhm_syn = pyasl.instrBroadGaussFast(wave_syn.value, list_syn[index].value, res, edgeHandling='firstlast', fullout=True, maxsig=5., equid=True)
        bbb = bbb * u.count

        fl_syn_res += (bbb,)

    ### fit RES vs FWHM. This provides an automatic estimation of the resolution to apply to the line
    if cfg.auto_res_limit > 0. and ans == init_ans:
        mask_syn = (wave_syn.value > fit1) & (wave_syn.value < fit2)
        wave_syn_nb, fl_syn_nb = isolate_pure_line(wave_syn.value[mask_syn], list_syn[0].value[mask_syn])
        measured, fwhm_syn_pure, _, _ = new_res_est(wave_syn_nb, fl_syn_nb, line, res, fit1, fit2, tana)
        measured = bool(measured) and np.isfinite(fwhm_obs)
        if not measured and tana != 'ABU2':
            print(f"AUTO_RES: the width of line {line:.3f} could not be measured. Kept res = {res}")

        if measured and fwhm_obs > fwhm_syn_pure:
            fwhm_instr_needed = np.sqrt(fwhm_obs**2 - fwhm_syn_pure**2)

            r_estimated = line / fwhm_instr_needed
            r_estimated = int(round(r_estimated, -2))
        else:
            r_estimated = res


        var_perc = abs(r_estimated - res) / res
        if var_perc > 0.:
            if cfg.verbose == 1:
                print(f"Suggested res = {r_estimated:.0f} (Variation: {var_perc*100:.1f}%).\n")

        min_tol = 0.02 if cfg.auto_res_limit > 0.02 else 0.0
        if min_tol < var_perc <= cfg.auto_res_limit:
            if cfg.verbose == 0:
                print(f"for line {line:.3f} is tried res = {r_estimated}")

            temp_fl_syn_res = ()
            try:
                for index in range(len(list_syn)):
                    bbb, fwhm_syn = pyasl.instrBroadGaussFast(wave_syn.value, list_syn[index].value, r_estimated,
                    edgeHandling='firstlast', fullout=True, maxsig=5., equid=True)
                    bbb = bbb * u.count
                    temp_fl_syn_res += (bbb,)

                res = r_estimated
                fl_syn_res = temp_fl_syn_res

            except ValueError:
                if cfg.verbose == 1:
                    print(f"Interpolation error (weak or noisy line). \nKept res = {res}")
                pass

        elif var_perc > cfg.auto_res_limit:
            if cfg.verbose == 1:
                print(f"Security Block: Estimated res ({r_estimated}) differs by >{cfg.auto_res_limit*100:.0f}% from input. \nKept res = {res}")

    return fl_syn_res, res


def convolve_gauss2(wave_syn, syn, res):
    ## reading the spectrum NOT broadened
    """Broaden one spectrum to the resolution res (Gaussian instrumental profile)."""
    w = getattr(wave_syn, 'value', wave_syn)
    f = getattr(syn, 'value', syn)
    bbb, _ = pyasl.instrBroadGaussFast(w, f, res, edgeHandling='firstlast', fullout=True, maxsig=5., equid=True)
    bbb = bbb * u.count

    return bbb


def fit_quality(fity: np.ndarray, best: np.ndarray, snr: float) -> float:
    """NEW (1.6.0): fit-quality ratio Q = rms(observed - best fit) * SNR on the pixels of the chi2
    region. Q ~ 1: the best fit reproduces the profile within the noise; Q >> 1: it does not (a
    blend, bad pixels or a failed normalization in the region, a wavelength shift, or a profile
    that the synthetic cannot reproduce), and sigma_fit, which assumes residuals = noise, is too
    small.

    Args:
        fity: Observed flux on the pixels of the chi2 region.
        best: Best-fit synthetic on the same pixels.
        snr: Signal-to-noise ratio near the line.

    Returns:
        Q (at most 99.98), or MISSING_Q if the SNR is not available or there are fewer than 3 pixels.
    """
    if fity.size < 3 or not (np.isfinite(snr) and snr > 0):
        return MISSING_Q
    q = float(np.sqrt(np.mean((fity - best) ** 2)) * snr)
    return min(q, MISSING_Q - 0.01) if np.isfinite(q) else MISSING_Q


def der_snr(segments: Sequence[np.ndarray]) -> float:
    """Signal-to-noise ratio of the flux of one or more contiguous segments (DER_SNR, Stoehr et al.
    2008, ADASS XVII, ASP Conf. Ser.; ST-ECF Newsletter 42).

    Signal: median flux of all the pixels. Noise: 1.482602 / sqrt(6) * median of
    |2 f_i - f_(i-2) - f_(i+2)| within each segment. The second differences cancel a continuum that
    is linear over 5 pixels, and the medians ignore bad pixels and spikes as long as they affect
    less than about half of the differences. Pixels two apart are used, so noise correlated between
    adjacent pixels (resampled spectra) is not underestimated; noise correlated over more pixels
    (strongly oversampled spectra) is, and the SNR is then overestimated.

    Args:
        segments: Flux of each contiguous segment (e.g. one per continuum window).

    Returns:
        The signal-to-noise ratio, or NaN with fewer than MIN_DER_PIXELS differences (segments
        shorter than 5 pixels give none) or a zero noise.
    """
    diffs = [np.abs(2 * s[2:-2] - s[:-4] - s[4:]) for s in segments if s.size >= 5]
    diffs = np.concatenate(diffs) if diffs else np.empty(0)
    if diffs.size < MIN_DER_PIXELS:
        return float('nan')
    noise = DER_SNR_NOISE * np.median(diffs)
    if not noise > 0:
        return float('nan')
    return float(np.median(np.concatenate(segments)) / noise)


def _clipped_snr(flux: np.ndarray) -> float:
    """Mean/std of the 3-sigma-clipped flux; NaN if fewer than 2 pixels remain or std = 0."""
    sel = sigma_clip(flux, sigma=3, maxiters=5).compressed()
    if sel.size < 2 or np.std(sel) == 0:
        return float('nan')
    return float(np.mean(sel) / np.std(sel))


def _snr_from_synthetic(wave: np.ndarray, flux: np.ndarray, wl_syn: np.ndarray, fl_syn: np.ndarray) -> float:
    """NEW (1.9.3): SNR (der_snr) of the pixels covered by the synthetic wl_syn, fl_syn (the best fit) where it is
    above SNR_LEVEL, i.e. without lines (groups of at least 5 pixels); if they give fewer than
    MIN_SNR_DIFFS second differences (low resolution, crowded spectra), of the residuals observed - synthetic of all the
    pixels. NaN if there are too few pixels."""
    inside = (wave >= wl_syn[0]) & (wave <= wl_syn[-1])
    if np.count_nonzero(inside) < 5:
        return float('nan')
    f, model = flux[inside], np.interp(wave[inside], wl_syn, fl_syn)
    groups = np.split(np.arange(f.size), np.flatnonzero(np.diff(model > SNR_LEVEL)) + 1)
    segments = [f[g] for g in groups if g.size >= 5 and model[g[0]] > SNR_LEVEL]
    if sum(seg.size - 4 for seg in segments) >= MIN_SNR_DIFFS:
        return der_snr(segments)
    return der_snr([f - model + 1.0])


def _estimate_snr(wave: np.ndarray, flux: np.ndarray, line: float,
                  wv_left: Sequence[float], wv_right: Sequence[float],
                  wl_syn: np.ndarray | None = None, fl_syn: np.ndarray | None = None) -> float:
    """SNR near the line (within +-20 A).

    NORM = 2: DER_SNR (der_snr) of the pixels inside the continuum windows, each window a separate
    segment (FIX: before, mean/std of the window pixels, 3-sigma-clipped in 1.5.0: a smooth
    structure in a window, such as a weak line or a wave of the normalization, still gave a much
    lower SNR, e.g. 9.5 instead of ~85, hence wrong sigma_fit and Monte Carlo errors). If the
    windows give fewer than MIN_DER_PIXELS differences: mean/std of their clipped pixels.
    If no window pixel is within +-20 A, and for NORM != 2: the pixels without lines in the synthetic (_snr_from_synthetic).
    FIX (1.9.3): before, DER_SNR of all the pixels within +-20 A, where the lines count as noise: at high SNR and
    resolution the SNR was 0.3-0.9 of the true one, and the errors (SIGFIT, Monte Carlo, ISOR) too large by the
    same factor. This is still used if the synthetic is not given or covers too few pixels (or mean/std of the clipped
    flux). NaN if none can be computed.

    Args:
        wave: Observed wavelengths [A].
        flux: Normalized observed flux.
        line: Wavelength of the line [A].
        wv_left: Left edges of the continuum windows (NORM = 2).
        wv_right: Right edges of the continuum windows (NORM = 2).
        wl_syn, fl_syn: Best-fit synthetic near the line.

    Returns:
        The signal-to-noise ratio, or NaN if it cannot be estimated.
    """
    near = (wave > line - 20) & (wave < line + 20)
    if cfg.type_norm == 2 and len(wv_left) > 0:
        segments = [flux[near & (wave > left) & (wave < right)] for left, right in zip(wv_left, wv_right)]
        segments = [s for s in segments if s.size > 0]
        if segments:
            snr = der_snr(segments)
            if not np.isfinite(snr):
                snr = _clipped_snr(np.concatenate(segments))
            if np.isfinite(snr):
                return snr
        warnings.warn(f'no continuum window within +-20 A of {line:.3f}: SNR from the flux within +-20 A', stacklevel=2)
    if wl_syn is not None and len(wl_syn) > 1:
        snr = _snr_from_synthetic(wave, flux, np.asarray(wl_syn, dtype=float), np.asarray(fl_syn, dtype=float))
        if np.isfinite(snr):
            return snr
    snr = der_snr([flux[near]])
    return snr if np.isfinite(snr) else _clipped_snr(flux[near])


def abu_determination(spec, fit1, fit2, wl_syn, fl_syn_br, abu, line, elem, ans, wv_left, wv_right, param1, save='y', window=None, **kwargs):
    """Abundance of the line from the synthetics at the abundances abu: chi2 of each synthetic in the
    fit region (fit1-fit2, plus the second region of ABU2), fine grid in steps of 0.01 dex by
    interpolation, minimum. Also the EW of the best fit and the SNR near the line. With
    ans = 'y' (final fit, plot saved) the best-fit and +-0.2 dex synthetics are computed with K2.
    Returns (abundance, EW, SNR, chi2 of the fine grid, inputs for the Monte Carlo, data for the plot).
    NEW: the data for the plot also hold 'sigma_fit', the error of the abundance due to the noise of
    the profile (profile_sigma; 99.999 if not available), and NEW (1.6.0) 'q_fit', the fit-quality
    ratio (fit_quality; 99.99 if not available)."""
    if window is None:      # window of the line (passed by measure_line)
        window = cfg.window
    fit11 = kwargs.get('wind_l1')
    fit22 = kwargs.get('wind_r1')

    abu0 = float(param1['abu0'])
    nelem = float(param1['nelem'])

    norm_dop2 = Spectrum(flux=spec.flux, spectral_axis=spec.spectral_axis)
    reg = SpectralRegion(fit1*u.AA, fit2*u.AA)
    if fit11 is not None:
        reg2 = SpectralRegion(fit11*u.AA, fit22*u.AA)
        reg = reg + reg2

    fit = extract_region(norm_dop2, reg)
    if fit11 is not None:
        fitx = np.concatenate([segment.spectral_axis.value for segment in fit])
        fity = np.concatenate([segment.flux.value for segment in fit])
    else:
        fitx = fit.spectral_axis.value
        fity = fit.flux.value

    ### first guess of the abundance from the entire grid of synthetic
    # NEW (1.7.1): the synthetics averaged over the observed pixels (to_pixels), as the detector does; before,
    # sampled at the pixel centres
    ss_fitx = to_pixels(fitx, wl_syn, np.array([getattr(f, 'value', f) for f in fl_syn_br]))
    chis = np.sum((fity - ss_fitx) ** 2 / ss_fitx, axis=1)
    minind = np.argmin(chis)
    mindif = minind
    last_ind = len(abu) - 1
    ind1 = min(mindif + 1, last_ind)
    ind2 = max(mindif - 1, 0)

    type_abu = str(param1['tana'])
    kind = ABU_INTERP if type_abu != 'ISOR' else 'isor'     # NEW (1.7.1): see interp_in_abundance
    if type_abu != 'ISOR':
        abu3 = np.arange(abu[ind2], abu[ind1], 0.01)
    elif type_abu == 'ISOR':
        abu3 = isor_fine_grid(abu[ind2], abu[ind1])

    ### determination of the abundance from the 3 synthetic spectra
    # SPEED: vectorized: the synthetics are first resampled on the observed pixels, then interpolated
    # in abundance.
    # FIX (1.9.3): at least MIN_FLUX: the interpolated flux of a very strong band can be zero or negative, and the chi2 was
    # negative there (a false minimum)
    grid_fitx = np.maximum(interp_in_abundance(abu3, abu, ss_fitx, kind), MIN_FLUX)
    chis = np.sum((fity - grid_fitx) ** 2 / grid_fitx, axis=1)
    minind = np.argmin(chis)
    abu_fin = np.round(abu3[minind], 2 if type_abu != 'ISOR' else 4)

    ### creation of the interpolated spectrum corresponding to the final abundance
    if fit11 is not None:
        mask = (wl_syn.value > fit1 - (window / 2)) & (wl_syn.value < fit22 + (window / 2))
    else:
        mask = (wl_syn.value > fit1 - (window / 2)) & (wl_syn.value < fit2 + (window / 2))


    wl_syn2 = np.array(wl_syn[mask])
    syn_br2 = {f'syn_{i}_br2': xtmp[mask] for i, xtmp in enumerate(fl_syn_br)}
    ss = np.array([syn_br2[f'syn_{k}_br2'] for k in range(len(abu))])
    fake = interp_in_abundance(np.array([abu_fin]), abu, ss, kind)[0] # SPEED: vectorized

    # EW determination on the best fit (used only with a grid of synthetic spectra: with K2 the EW
    # of the line alone is computed by eqw_k2).
    # FIX: the synthetic spectra are normalized, so the continuum is 1. Before, the continuum was
    # the mean flux of the best fit at the two edges of the fit region: with the edges in the wings
    # of the line or on nearby lines (crowded spectra) the EW was underestimated, or even negative.
    spec_ew = Spectrum(spectral_axis=wl_syn2*u.AA, flux=fake*u.count)
    EW = equivalent_width(spec_ew, continuum=1.0, regions=SpectralRegion(fit1 * u.AA, fit2 * u.AA)).value * 1000


    # estimate of SNR around each line
    SNR = _estimate_snr(spec.spectral_axis.value, spec.flux.value, line, wv_left, wv_right, wl_syn2, fake)

    if ans != 'y':
        print('')
        if type_abu != 'ISOR':
            print(f'A({elem}) = {abu_fin:.2f}')
        elif type_abu == 'ISOR':
            print(f'Isotopic ratio ({elem}) = {isor_text(abu_fin)}')

        if ans == init_ans: print('SNR = %.0f' % SNR)

    ###
    syn1, syn2 = fl_syn_br[ind2], fl_syn_br[ind1]

    ### calculating the bestfit spectrum and saving the info for the line
    # SPEED + FIX: the 'save' argument was never used, so the parameter-error reruns (save='n')
    # computed 3 extra K2 syntheses (bestfit, -0.2, +0.2) for a plot that is never saved, and
    # overwrote the nominal bestfit_*.txt file with the perturbed fit.
    do_best = (ans == 'y' and cfg.grid == 'n' and save == 'y')
    if do_best:
        name_star = param1['name_star']

        if type_abu == 'ISOR':
            bestabu = abu_fin
        else:
            bestabu = np.round(abu_fin - abu0 + float(param1['delta']), 2)

        wl_best, fl_best = autok(param1, bestabu, window)
        fl_best = convolve_gauss2(wl_best, fl_best, int(param1['res']))

        ### saving the info
        half_wind = window / 2
        min_lim = line - half_wind
        max_lim = line + half_wind

        mask_obs1 = (norm_dop2.spectral_axis.value >= min_lim) & (norm_dop2.spectral_axis.value <= max_lim)
        wave_obs_cut = norm_dop2.spectral_axis.value[mask_obs1]
        flux_obs_cut = norm_dop2.flux.value[mask_obs1]

        flux_syn_interp = to_pixels(wave_obs_cut, wl_best, fl_best)

        df_final = pd.DataFrame({'Codice_Riga': nelem,
                    'Lambda': line,
                    'Wave_Obs': wave_obs_cut,
                    'Flux_Syn': flux_syn_interp,
                    'Flux_Obs': flux_obs_cut})

        df_final['Codice_Riga'] = df_final['Codice_Riga'].map('{:>8.2f}'.format)
        df_final['Lambda'] = df_final['Lambda'].map('{:>8.3f}'.format)
        df_final['Wave_Obs'] = df_final['Wave_Obs'].map('{:>10.5f}'.format)
        df_final['Flux_Syn'] = df_final['Flux_Syn'].map('{:>8.5f}'.format)
        df_final['Flux_Obs'] = df_final['Flux_Obs'].map('{:>10.5f}'.format)

        output_dir = SYNTH_OUT
        output_dir.mkdir(exist_ok=True)

        output_file_name = f"bestfit_{name_star}_line_{line:.3f}.txt"
        destination_file_path = output_dir / output_file_name

        custom_header = "#Element_code\tLambda\t\tWave\t\tFlux_Syn\t  Flux_Obs\n"
        with open(destination_file_path, 'w') as f:
            f.write(custom_header)

            df_final.to_csv(f, sep='\t', index=False, header=False)


    ### creating 2 synthetic of +-0.2 wrt the bestfit abundance
    abu3_plot, chis_plot = abu3, chis       # chi2 shown in the plot (recomputed below with CALC_BEST = y)
    if do_best and cfg.calc_best == 'y':
        if type_abu != 'ISOR':
            delta_tmp = np.round(abu_fin - abu0 - 0.2 + float(param1['delta']), 2)
            wl_syn1, syn1 = autok(param1, delta_tmp, window)
            syn1 = convolve_gauss2(wl_syn1, syn1, int(param1['res']))

            delta_tmp = np.round(abu_fin - abu0 + 0.2 + float(param1['delta']), 2)
            wl_syn_tmp, syn2 = autok(param1, delta_tmp, window)
            syn2 = convolve_gauss2(wl_syn_tmp, syn2, int(param1['res']))

            wl_syn = wl_syn_tmp.value
            # synthetics around the best fit: (abundance, wavelength, flux), for the chi2 plot below
            around_best = [(abu_fin - 0.2, wl_syn1, syn1), (abu_fin, wl_best, fl_best), (abu_fin + 0.2, wl_syn_tmp, syn2)]
        elif type_abu == 'ISOR':
            # NEW (1.9.3): isor_around (before: -+ 5, not below 1)
            low, high = isor_around(abu_fin)
            wl_syn1, syn1 = autok(param1, high, window)
            syn1 = convolve_gauss2(wl_syn1, syn1, int(param1['res']))

            wl_syn_tmp, syn2 = autok(param1, low, window)
            syn2 = convolve_gauss2(wl_syn_tmp, syn2, int(param1['res']))

            wl_syn = wl_syn_tmp.value
            around_best = [(low, wl_syn_tmp, syn2), (abu_fin, wl_best, fl_best), (high, wl_syn1, syn1)]

        # FIX (plot only): the chi2 panel must match the synthetics shown at +-0.2 dex (ISOR: +-5).
        # The chi2 is recomputed from these three K2 synthetics, interpolated in abundance as in the fit;
        # the abundance found (abu_fin) does not change. Before, the panel kept the range of the 3
        # synthetics of the fit, so the minimum could appear at its edge.
        levels = {}
        for a, w, f in around_best:     # distinct abundances (ISOR: the lowest ratio is ISOR_PURE)
            levels.setdefault(round(float(a), 6), (w, f))
        abu_levels = np.array(sorted(levels))
        if len(abu_levels) >= 2:
            ss_plot = np.array([to_pixels(fitx, *levels[a]) for a in abu_levels])
            abu3_plot = (np.round(np.arange(abu_levels[0], abu_levels[-1] + 0.005, 0.01), 2) if type_abu != 'ISOR'
                         else isor_fine_grid(abu_levels[0], abu_levels[-1]))
            grid_plot = interp_in_abundance(abu3_plot, abu_levels, ss_plot, kind)
            chis_plot = np.sum((fity - grid_plot) ** 2 / grid_plot, axis=1)


    ### NEW: error of the abundance due to the noise of the profile (selection SIGMA_FIT_MAX). From
    ### the K2 synthetics at abu_fin +- 0.2 dex when they were computed (CALC_BEST = y), otherwise
    ### from the synthetics of the fit interpolated in abundance (as in the chi2) at +- 0.2 dex
    ### within their range. Not for ISOR (the variable is an isotopic ratio).
    sigma_fit = MISSING_SIGMA
    if type_abu != 'ISOR':
        if do_best and cfg.calc_best == 'y':
            (_, w_lo, f_lo), _, (_, w_hi, f_hi) = around_best
            dflux = to_pixels(fitx, w_hi, f_hi) - to_pixels(fitx, w_lo, f_lo)
            sigma_fit = profile_sigma(dflux, SIGMA_STEP, SNR)
        else:
            lo, hi = np.clip([abu_fin - SIGMA_STEP, abu_fin + SIGMA_STEP], abu[0], abu[-1])
            if hi > lo:
                f_lo, f_hi = interp_in_abundance(np.array([lo, hi]), abu, ss_fitx, kind)
                sigma_fit = profile_sigma(f_hi - f_lo, (hi - lo) / 2, SNR)

    ###
    wl_syn2 = wl_best.value if do_best else wl_syn2
    fake = fl_best.value if do_best else fake

    ### NEW (1.6.0): fit-quality ratio Q on the pixels of the chi2 region(s), with the best fit (the
    ### K2 synthetic at the final abundance, or the synthetics of the fit interpolated at it). Not
    ### for ISOR, as sigma_fit.
    q_fit = fit_quality(fity, to_pixels(fitx, wl_syn2, fake), SNR) if type_abu != 'ISOR' else MISSING_Q

    ### NEW (1.8.0): sensitivity of an ISOR line to the minor isotope (isor_sensitivity), from two more
    ### K2 synthetics, without the minor isotope and at the ratio ISOR_REF (isor_template_ratios); only for the final fit.
    ### CHANGED (1.9.0): its error also from the residuals of the best fit in the window of the line.
    isor_x = isor_ex = np.nan
    if type_abu == 'ISOR' and do_best:
        r_none, r_ref = isor_template_ratios(abu_fin)
        f_none, f_ref = (to_pixels(fitx, w, convolve_gauss2(w, f, int(param1['res'])))
                         for w, f in (autok(param1, r_none, window), autok(param1, r_ref, window)))
        wave_obs = norm_dop2.spectral_axis.value
        near = ((wave_obs >= min(max(line - window / 2, wl_syn2[0]) + ISOR_EDGE, fitx[0]))
                & (wave_obs <= max(min(line + window / 2, wl_syn2[-1]) - ISOR_EDGE, fitx[-1])))
        isor_x, isor_ex = isor_sensitivity(norm_dop2.flux.value[near], to_pixels(wave_obs[near], wl_syn2, fake), abu_fin,
                                           isor_template(f_none, r_none, f_ref, r_ref),
                                           int(np.searchsorted(wave_obs[near], fitx[0])), SNR)

    ### NEW (1.7.0): inputs of the Monte Carlo (abu_mc_line): the observed pixels of the chi2
    ### region(s) and the synthetics of the fit on them (before: the points of the synthetic spectrum
    ### in the first region only)
    abu_arr = np.asarray(abu, dtype=float)
    param_mc = MCInputs(fitx=fitx, model=interp_in_abundance(np.array([abu_fin]), abu_arr, ss_fitx, kind)[0], abu=abu_arr,
                        spectra=ss_fitx, abu_fin=float(abu_fin), sigma_fit=sigma_fit,
                        fine=np.asarray(abu3, dtype=float) if type_abu == 'ISOR' else None,
                        # NEW (1.7.0): error of the continuum and noise of the fit (Q)
                        sigma_cont=continuum_sigma(norm_dop2.spectral_axis.value, line, SNR, wv_left, wv_right,
                                                   wl_syn2, fake, window),
                        q_scale=max(1.0, q_fit) if np.isfinite(q_fit) and q_fit != MISSING_Q else 1.0)


    plot_data = {"wl_syn": wl_syn, "fl_syn1": syn1, "fl_syn2": syn2, "xfit": wl_syn2, "bestfit": fake,
    "xspec": norm_dop2.spectral_axis, "yspec": norm_dop2.flux,
    "fit1": fit1, "fit2": fit2, "line": line, "abund": abu3_plot, "chi": chis_plot,
    "abu_fin": abu_fin, "elem": elem, "wv_left": wv_left, "wv_right": wv_right,
    "window": window, "type_norm": cfg.type_norm, "type_abu": type_abu, "sigma_fit": sigma_fit,
    "q_fit": q_fit, "isor_x": isor_x, "isor_ex": isor_ex, "isor_best": abu_fin if type_abu == 'ISOR' else np.nan}

    if fit11 is not None:
        plot_data['fit1_new'] = fit11
        plot_data['fit2_new'] = fit22

    return abu_fin, EW, SNR, chis, param_mc, plot_data

def mc_seed(param1):
    """Reproducible seed for the Monte Carlo of one line: the same star, line, element and keyword
    always give the same noise, independently of the order of the lines. crc32 (not hash()) is
    stable between Python sessions."""
    key = f"{param1['name_star']}|{float(param1['line']):.3f}|{float(param1['nelem']):.2f}|{param1['tana']}"
    return zlib.crc32(key.encode())


@dataclass
class MCInputs:
    """NEW (1.7.0): inputs of the Monte Carlo error of a line (abu_mc_line), from abu_determination.

    Attributes:
        fitx: Observed pixels of the chi2 region(s) [A] (both regions of ABU2).
        model: Best fit on them: the synthetics of the fit interpolated at abu_fin, as in the fit.
        abu: Abundances (or isotopic ratios) of the synthetics of the fit, increasing.
        spectra: The synthetics of the fit on fitx, shape (len(abu), len(fitx)).
        abu_fin: Final abundance.
        sigma_fit: Error due to the noise of the profile (profile_sigma; MISSING_SIGMA if not available).
        fine: ISOR only: the isotopic ratios of the fit (the range is not extended).
        sigma_cont: NEW (1.7.0): relative error of the continuum level at the line (continuum_sigma;
            0 if not known, NORM = 0).
        q_scale: NEW (1.7.0): factor of the noise, max(1, Q) (fit_quality; 1 if not available).
    """
    fitx: np.ndarray
    model: np.ndarray
    abu: np.ndarray
    spectra: np.ndarray
    abu_fin: float
    sigma_fit: float = MISSING_SIGMA
    fine: np.ndarray | None = None
    sigma_cont: float = 0.0
    q_scale: float = 1.0


def continuum_sigma(wvl: np.ndarray, line: float, snr: float, wv_left: Sequence[float] = (),
                    wv_right: Sequence[float] = (), wl_syn: np.ndarray | None = None,
                    fl_syn: np.ndarray | None = None, window: float = 0.0) -> float:
    """NEW (1.7.0): relative error of the continuum level at the line due to the noise of the pixels
    used by the normalization (cfg.type_norm), for the Monte Carlo error (abu_mc_line).

    NORM = 2 (norm2): the continuum at the line is a linear combination of the mean fluxes of the continuum
    windows, each with error 1/(SNR sqrt(N_k)), with the weights of normalization.continuum_weights, so
    the error is exact.
    NORM = 1 (norm1): the median of the observed flux at the continuum points of the synthetic
    (wl_syn, fl_syn within +-window/2), sqrt(pi/2)/(SNR sqrt(N)) with N the observed pixels next to
    them. NORM = 0: the continuum is not known, 0.

    Args:
        wvl: Observed wavelengths [A].
        line: Wavelength of the line [A].
        snr: Signal-to-noise ratio per pixel near the line.
        wv_left, wv_right: Edges of the continuum windows (NORM = 2).
        wl_syn, fl_syn: Synthetic spectrum near the line (NORM = 1).
        window: Width of the region of the line [A] (NORM = 1).

    Returns:
        The relative error of the continuum, 0 if it cannot be computed.
    """
    if not np.isfinite(snr) or snr <= 0:
        return 0.0
    wvl = np.asarray(wvl, dtype=float)
    if cfg.type_norm == 2:
        centres, n_pix = window_means(wv_left, wv_right, wvl)
        if centres.size < 2:
            return 0.0
        weights = continuum_weights(centres, n_pix, np.array([line]))[0]
        return float(np.sqrt(np.sum(weights ** 2 / n_pix)) / snr)
    if cfg.type_norm == 1 and wl_syn is not None and fl_syn is not None:
        wl_syn, fl_syn = np.asarray(wl_syn, dtype=float), np.asarray(fl_syn, dtype=float)
        near = np.abs(wl_syn - line) <= window / 2
        if not np.any(near):
            return 0.0
        points = wl_syn[near][fl_syn[near] >= np.nanmax(fl_syn[near]) - NORM1_DELTA]
        if points.size < NORM1_MIN_POINTS:
            return 0.0
        n_pix = np.unique(np.clip(np.searchsorted(wvl, points), 0, wvl.size - 1)).size
        return float(np.sqrt(np.pi / 2) / (snr * np.sqrt(n_pix)))
    return 0.0


def extend_in_abundance(abu_new: np.ndarray, abu: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    """Synthetics at the abundances abu_new from the synthetics of the fit (abu, spectra).

    Inside the range of abu: interpolation in abundance as in the fit (interp_in_abundance, ABU_INTERP).
    Outside it: the depth 1 - F of each pixel extrapolated exponentially from the last two synthetics
    (exact on the linear part of the curve of growth, where the depth is proportional to 10^A), or
    linearly where the depth is below DEPTH_MIN; the depth is kept between 0 and 1.

    Args:
        abu_new: Abundances, shape (M,).
        abu: Abundances of the synthetics, increasing, shape (N,), N >= 2.
        spectra: Synthetics, shape (N, Npix).

    Returns:
        Synthetics at abu_new, shape (M, Npix).
    """
    abu_new = np.asarray(abu_new, dtype=float)
    abu = np.asarray(abu, dtype=float)
    spectra = np.asarray(spectra, dtype=float)
    out = interp_in_abundance(abu_new, abu, spectra, ABU_INTERP)
    for sel, i0, i1, i_edge in ((abu_new < abu[0], 0, 1, 0), (abu_new > abu[-1], -2, -1, -1)):
        if not np.any(sel):
            continue
        d0, d1 = 1 - spectra[i0], 1 - spectra[i1]
        step = abu[i1] - abu[i0]
        da = (abu_new[sel] - abu[i_edge])[:, None]
        d_edge = 1 - spectra[i_edge]
        ok = (d0 > DEPTH_MIN) & (d1 > DEPTH_MIN)
        ratio = np.where(ok, d1 / np.where(ok, d0, 1.0), 1.0)
        depth = np.where(ok, d_edge * ratio ** (da / step), d_edge + (d1 - d0) / step * da)
        out[sel] = 1 - np.clip(depth, 0.0, 1.0)
    return out


def _mc_solutions(observed: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Index of the best synthetic of grid for each simulated observation: chi2 weighted by the
    synthetic, as in the fit. In blocks of draws, to limit the memory."""
    weights = np.where(grid <= 0, 1.0, grid)
    best = np.empty(len(observed), dtype=int)
    for i in range(0, len(observed), MC_BLOCK):
        block = observed[i:i + MC_BLOCK, None, :]
        best[i:i + MC_BLOCK] = np.argmin(np.sum((block - grid[None]) ** 2 / weights[None], axis=2), axis=1)
    return best


def abu_mc_line(param_mc: MCInputs | None, snr: float, seed: int | None = None) -> float:
    """Monte Carlo error of the abundance of a line: N_MC simulated observations, i.e. the best fit
    on the observed pixels of the chi2 region(s) plus noise max(1, Q)/SNR on each pixel, divided by
    1 + e (e: error of the continuum level), are fitted with the synthetics of the fit; the error
    is half the 16-84% range of the results. seed makes it reproducible (see mc_seed).

    NEW (1.7.0), the simulated observations are sampled as the observed spectrum. Before: (1) the
    noise was added on the points of the synthetic spectrum, often finer than the observed pixels
    (e.g. 5.7 points per pixel for PEPSI at 8800 A), as a spectrum with a SNR higher by the square
    root of that factor, so the error was too small (by 2.4 for PEPSI, 2 for GIRAFFE); (2) only the
    first region of ABU2; (3) the abundances only between the two synthetics next to the best one
    (+-0.1-0.2 dex), so the error of the weak lines was capped at ~0.1 dex: now abu_fin +- 5
    sigma_fit (at least MC_HALF_MIN), doubled up to MC_HALF_MAX while more than MC_EDGE_MAX of the
    results are at its edges, with the synthetics extrapolated outside their range
    (extend_in_abundance), and a warning if a percentile is still at an edge; (4) the standard
    deviation of the 90% central results, 0.79 times the error for Gaussian errors; (5) only the
    photon noise: now the noise is multiplied by max(1, Q) (param_mc.q_scale: residuals of the fit
    larger than the noise) and each simulated spectrum is divided by 1 + e, e the error of the
    continuum level from the normalization (param_mc.sigma_cont, continuum_sigma). For the
    isotopic ratios the ratios of the fit are used, as before.

    Returns:
        The error [dex], or 99.99 if the SNR is not defined.
    """
    print('---')
    print('calculating the MC \n')
    # FIX: an undefined SNR gave NaN noise, all chi2 NaN and an error of exactly 0
    if not np.isfinite(snr) or snr <= 0:
        print(f'Warning: SNR not defined near the line (SNR = {snr}): MC error set to 99.99')
        return 99.99
    p = param_mc
    # NEW (1.7.0): the noise of the pixels multiplied by max(1, Q), and each simulated spectrum
    # divided by 1 + e, e the error of the continuum level (drawn after the noise: with Q <= 1 and
    # no continuum error the simulations are those of 1.7.0)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, p.q_scale / snr, (N_MC, p.fitx.size))
    cont = rng.normal(0, p.sigma_cont, N_MC) if p.sigma_cont > 0 else np.zeros(N_MC)
    observed = (p.model + noise) / (1 + cont)[:, None]
    if p.fine is not None:                  # ISOR
        results = p.fine[_mc_solutions(observed, interp_in_abundance(p.fine, p.abu, p.spectra, 'isor'))]
    else:
        sig_ok = np.isfinite(p.sigma_fit) and p.sigma_fit != MISSING_SIGMA
        half = float(np.clip(5 * p.sigma_fit * p.q_scale, MC_HALF_MIN, MC_HALF_MAX)) if sig_ok else MC_HALF_START
        while True:
            fine = p.abu_fin + np.linspace(-half, half, 2 * MC_POINTS + 1)
            best = _mc_solutions(observed, extend_in_abundance(fine, p.abu, p.spectra))
            low, high = np.mean(best == 0), np.mean(best == fine.size - 1)
            if low + high <= MC_EDGE_MAX or half >= MC_HALF_MAX:
                break
            half = min(2 * half, MC_HALF_MAX)
        if max(low, high) >= MC_EDGE_LIMIT:         # e.g. a line not detected in many simulations
            print(f'Warning: {100 * max(low, high):.0f}% of the Monte Carlo results at {half:.1f} dex from the '
                  'abundance: the MC error is a lower limit')
        results = fine[best]
    p16, p84 = np.percentile(results, [16, 84])
    return float((p84 - p16) / 2)



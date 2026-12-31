"""Continuum normalization (NORM = 1, 2; NORM = 3 under development) and continuum regions."""
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import medfilt
from astropy.stats import mad_std
from astropy.stats import sigma_clip

from .config import ksize, plt


MIN_ISLAND = 3      # pixels: smallest group of continuum pixels used by NORM = 2 (find_clipped_regions)
# NEW (1.9.3): local continuum of NORM = 2 (continuum_weights)
CONT_HALF_WIDTH = 4.0   # A: windows within this distance are used for the continuum at a wavelength
CONT_STEP = 0.25        # A: step of the wavelengths where the continuum is computed (linear in between)
CONT_FAR = 10.0         # A: without a window within this distance of a line, a warning (cli._norm2_window_warning)


def norm1(wvl_obs, fl_obs, wvl_syn, fl_syn, continuum_delta=0.005):
    """Re-scale the observed spectrum using the sythetic one: its median flux at the continuum points of the
    synthetic (flux within continuum_delta of the maximum) is set to that of the synthetic at the same points.
    FIX (1.9.3): before, it was set to 1, also when the synthetic is below 1 there (crowded spectra or low
    resolution, no real continuum in the window): the observed lines were too shallow."""

    try:
        max_continuum_syn = np.nanmax(fl_syn)
    except ValueError:
        print("Warning: Synthetic spectrum empty. Imposible re-normalize.")
        return fl_obs

    threshold = max_continuum_syn - continuum_delta

    # find conti points on the synthetic and extract the lambda
    continuum_mask_syn = (fl_syn >= threshold)
    wv_continuum_points = wvl_syn[continuum_mask_syn]

    # Check the number of points
    if len(wv_continuum_points) < 10:
        print("Warning: few continuum points (<10) found.")
        return fl_obs

    obs_interpolator = interp1d(wvl_obs, fl_obs, kind='linear', bounds_error=False, fill_value=np.nan)
    fl_obs_at_continuum = obs_interpolator(wv_continuum_points)

    current_continuum_level = np.nanmedian(fl_obs_at_continuum)

    if np.isnan(current_continuum_level) or current_continuum_level == 0:
        print("Warning: Continuum level not valid. Impossible to re-normalize.")
        return fl_obs

    level_syn = np.nanmedian(fl_syn[continuum_mask_syn][np.isfinite(fl_obs_at_continuum)])
    fl_obs_renorm = fl_obs / current_continuum_level * level_syn
    return fl_obs_renorm


def load_cw_regions(file_path):
    """Reads the cw file: remove the duplciates and merge the overlapping regions"""
    # --- 1. Read the file with pandas ---
    try:
        # FIX (1.9.1): comments (#) allowed, as in the other input files (before, they stopped the run)
        df = pd.read_csv(file_path, header=None, sep=r'\s+', names=['lambda1', 'lambda2'], usecols=[0, 1], comment='#', dtype=float)

    except FileNotFoundError:
        print(f"Error: file not found {file_path}")
        return np.array([]), np.array([])
    except pd.errors.EmptyDataError:
        print(f"Error: file {file_path} empty.")
        return np.array([]), np.array([])
    except ValueError as e:
        print(f"Error: continuum windows not read from {file_path} (two columns, in A, are needed): {e}")
        return np.array([]), np.array([])

    return merge_windows(df['lambda1'].to_numpy(), df['lambda2'].to_numpy())


def merge_windows(left, right) -> tuple[np.ndarray, np.ndarray]:
    """Continuum windows in order of wavelength, with the duplicated and the overlapping ones merged
    (1.9.3: a function of its own, used also by the command aw of the interactive mode)."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    merged: list[list[float]] = []
    for k in np.argsort(left, kind='stable'):
        if merged and left[k] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right[k])
        else:
            merged.append([left[k], right[k]])
    return np.array([m[0] for m in merged]), np.array([m[1] for m in merged])


def find_clipped_regions(wv_left_raw, wv_right_raw, wvl, fl):
    """Continuum regions cleaned of absorption features: in each region the pixels outside 5 sigma
    (median, MAD) are removed and the groups of consecutive valid pixels ("islands") become the new
    regions. FIX (1.9.1): the islands with fewer than MIN_ISLAND pixels are not used if the region has a larger
    one (otherwise its largest is used): the mean flux of 1-2 pixels next to an absorption line, or
    between two rejected pixels, made the cubic interpolation of the continuum oscillate.
    Returns the arrays of their left and right edges."""
    wv_left_new = []
    wv_right_new = []

    for i in range(len(wv_left_raw)):
        l = np.where((wvl > wv_left_raw[i]) & (wvl < wv_right_raw[i]))
        wv_tmp, fl_tmp = wvl[l], fl[l]

        if len(wv_tmp) <= 1: # Skip if 0 or 1 points
            continue

        clipped_data = sigma_clip(fl_tmp, sigma_lower=5, sigma_upper=5, cenfunc='median', stdfunc=mad_std)
        mask = ~clipped_data.mask

        if not np.any(mask):
            continue

        # Find the "islands" (groups of consecutive valid points)
        mask_int = mask.astype(int)
        padded_mask = np.pad(mask_int, 1, 'constant')
        diffs = np.diff(padded_mask)

        start_indices = np.where(diffs == 1)[0]
        end_indices = np.where(diffs == -1)[0] - 1

        size = end_indices - start_indices + 1
        keep = size >= min(MIN_ISLAND, size.max())
        start_indices, end_indices = start_indices[keep], end_indices[keep]

        new_starts_lambda = wv_tmp[start_indices]
        new_ends_lambda = wv_tmp[end_indices]

        wv_left_new.extend(new_starts_lambda)
        wv_right_new.extend(new_ends_lambda)

    return np.array(wv_left_new), np.array(wv_right_new)


def continuum_weights(centres: np.ndarray, n_pix: np.ndarray, wave: np.ndarray) -> np.ndarray:
    """NEW (1.9.3): weights of the continuum windows for the continuum at the wavelengths wave (NORM = 2):
    continuum = weights @ (value of each window).

    The continuum at a wavelength is a straight line fitted to the windows around it, evaluated there. Each
    window has a weight in the fit equal to its number of pixels times the tricube function of its distance,
    (1 - (distance / h)^3)^3, with h = CONT_HALF_WIDTH, or more if needed to have at least two windows on
    each side. Outside the first or the last window: the line of the windows within CONT_HALF_WIDTH of it
    (at least two).

    Args:
        centres: Mean wavelengths of the windows, in increasing order (at least 2) [A].
        n_pix: Number of pixels of the windows.
        wave: Wavelengths [A].

    Returns:
        Weights, shape (len(wave), len(centres)); the sum of each row is 1.
    """
    x, wave = np.asarray(centres, dtype=float), np.atleast_1d(np.asarray(wave, dtype=float))
    d = x[None, :] - wave[:, None]
    k = np.searchsorted(x, wave)            # windows on the left of each wavelength
    # the third window on each side is at the edge of the tricube (weight ~0): two on each side are used
    far = np.maximum(np.abs(wave - x[np.clip(k - 3, 0, x.size - 1)]), np.abs(x[np.clip(k + 2, 0, x.size - 1)] - wave))
    outside = np.maximum(x[0] - wave, wave - x[-1])
    h = np.maximum(CONT_HALF_WIDTH + np.maximum(outside, 0.0), 1.01 * far)
    w = np.clip(1.0 - (np.abs(d) / h[:, None]) ** 3, 0.0, None) ** 3 * np.asarray(n_pix, dtype=float)[None, :]
    s0, s1, s2 = w.sum(axis=1), (w * d).sum(axis=1), (w * d ** 2).sum(axis=1)
    det = s0 * s2 - s1 ** 2
    line = det > 1e-6 * s0 ** 2             # otherwise (one window, or all at the same wavelength): the mean
    return np.where(line[:, None], w * (s2[:, None] - s1[:, None] * d) / np.where(line, det, 1.0)[:, None], w / s0[:, None])


def window_means(wv_left, wv_right, wvl: np.ndarray, *fluxes: np.ndarray) -> tuple[np.ndarray, ...]:
    """NEW (1.9.3): mean wavelength and number of pixels of each continuum window, and the mean of each of the
    given fluxes in it, in order of wavelength. The windows without pixels are left out."""
    rows = []
    for left, right in zip(wv_left, wv_right):
        inside = (wvl >= left) & (wvl <= right)
        if np.any(inside):
            rows.append([np.mean(wvl[inside]), np.count_nonzero(inside), *(np.mean(f[inside]) for f in fluxes)])
    table = np.array(sorted(rows)) if rows else np.empty((0, 2 + len(fluxes)))
    table = table[np.all(np.isfinite(table), axis=1)]
    return tuple(table.T)


def norm2(wv_left_clean, wv_right_clean, wvl, fl, fl_syn=None):
    """Normalization with continuum windows (NORM = 2). The continuum is the ratio of the mean observed flux
    to the mean flux of the synthetic fl_syn (1 if not given) in the windows, so that weak lines inside the
    windows do not lower it; between the windows, a straight line fitted to those within a few A of each
    wavelength (continuum_weights). Returns the normalized flux (the input flux if there are < 2 windows).

    CHANGED (1.9.3): before, a cubic interpolation through all the windows (linear with fewer than 4), of the
    observed and of the synthetic levels. The cubic followed the noise of the narrow windows and amplified it
    in the gaps between them: errors of the continuum at the lines 2-4 times larger than now, up to several
    per cent for the lines in a gap."""
    fluxes = (fl,) if fl_syn is None else (fl, fl_syn)
    centres, n_pix, *levels = window_means(wv_left_clean, wv_right_clean, wvl, *fluxes)
    if centres.size < 2:
        print("Error: not enough points to perform the normalization.")
        return fl

    ratio = levels[0] if fl_syn is None else levels[0] / levels[1]
    # up to 50 A from the first and the last window (constant farther away: a line needs windows within 50 A)
    first, last = max(float(np.min(wvl)), centres[0] - 50.0), min(float(np.max(wvl)), centres[-1] + 50.0)
    grid = np.linspace(first, last, max(2, int(np.ceil((last - first) / CONT_STEP)) + 1))
    return fl / np.interp(wvl, grid, continuum_weights(centres, n_pix, grid) @ ratio)

def norm3(wv_obs, fl_obs, wv_syn, fl_syn):  # TO BE IMPROVED (NORM = 3 is still under development)
    # work more on this normalization mode
    """Normalization with a polynomial fit of observed/synthetic (NORM = 3). STILL UNDER DEVELOPMENT:
    salvador stops at start-up if NORM = 3."""
    fl_syn = np.interp(wv_obs, wv_syn, fl_syn)

    plt.plot(wv_obs, fl_obs)
    plt.plot(wv_obs, fl_syn)
    plt.show()

    residuals = fl_obs / fl_syn
    coeffs = np.polyfit(wv_obs, residuals, 5)
    polynomial = np.poly1d(coeffs)

    # Fitted values (the estimated continuum)
    fitted_flux = polynomial(wv_obs)
    fl_norm1 = fl_obs / fitted_flux

    ##
    padded_flux = np.pad(residuals, (ksize//2, ksize//2), mode='reflect')
    smoothed_flux = medfilt(padded_flux, kernel_size=ksize)
    continuum = smoothed_flux[ksize//2 : -ksize//2 +1]

    # normalization
    fl_norm2 = fl_obs / continuum

    plt.plot(residuals, fitted_flux)
    plt.plot(residuals, continuum)
    plt.show()

    plt.plot(wv_obs, fl_norm1, c='b')
    plt.plot(wv_obs, fl_norm2, c='r')
    plt.plot(wv_obs, fl_syn)
    plt.show()


    return fl_norm2

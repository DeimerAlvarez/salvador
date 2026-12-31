"""Final abundances of a star: mean, sigma-clipping and errors (extract_abu*), the rows of
abundance_final.txt (star_abundance_rows, also used by salvador-merge), the selection of the lines
by their strength and by the sensitivity of their profile (ew_selection_flag, also used by
salvador-merge), the check of the saturated lines (saturation_check), linear fits."""
import numpy as np
from scipy import stats
from astropy.stats import mad_std
from astropy.stats import sigma_clip

from .config import cfg
from .fitting import ISOR_REJECTED, isor_limit
from .elements import abu_absolute, abundance_link, get_element_symbol, model_abundances, strip_ion, symbol_map

MISSING = 99.99     # value not available (in the .fit files and in the results)
MISSING_SLOPE = 99.999      # COG slope not available (grid, molecules, K2 could not compute it)
FLAG_EW = -1        # rejected by the reduced EW (EWR_MIN, EWR_MAX)
FLAG_SLOPE = -4     # NEW (1.4.0): rejected by the slope of the curve of growth (COG_SLOPE_MIN)
FLAG_SIGMA = -5     # NEW: rejected by the sensitivity of the profile to the abundance (SIGMA_FIT_MAX)
MISSING_SIGMA = 99.999      # profile error not available (no SNR, no synthetics around the fit)
FLAG_Q = -6        # NEW (1.6.0): rejected by the quality of the fit (Q_MAX)
MISSING_Q = 99.99  # fit-quality ratio not available (no SNR, isotopic ratios)
FLAG_ISOR_LL = -7  # NEW (1.8.0): ISOR, lower limit: minor isotope not detected (fitting.isor_limit)
FLAG_ISOR_UL = -8  # NEW (1.8.0): ISOR, upper limit: lighter isotope not detected (fitting.isor_limit)
SATURATION_SLOPE = 0.35     # NEW: COG slope that separates the saturated lines in saturation_check
# NEW (1.7.2): passes of the sigma-clipping of the line abundances (SCLIP). One pass: the median and
# the MAD are already robust to the outliers, and each further pass computes the MAD without the tails
# removed by the previous one, so the cut narrows and removes good lines (before: up to 5 passes,
# the astropy default; at SCLIP = 2 about 5 of 60 Gaussian lines instead of 3)
SCLIP_PASSES = 1
# NEW (1.9.0): error of the mean of the species with few lines (_clip_and_average)
CLIP_FLOOR = 0.5    # NEW (1.9.3): the dispersion of the clipping is at least this fraction of the scatter of Fe I
FEW_LINES = 3       # up to this number of lines, the scatter of the lines is not smaller than that of Fe I
FE_LINES_MIN = 10   # smallest number of Fe I lines to use their scatter


def reduced_ew(ew: float, line: float) -> float:
    """log(EW / lambda) (EW in mA, lambda in A); 99.99 if the EW is not available or not positive."""
    if ew == MISSING or not ew > 0:
        return MISSING
    return float(np.log10((ew / 1000.0) / line))


def slope_available(slope: float) -> bool:
    """True if the COG slope is a number (not 99.999 and not NaN)."""
    return bool(np.isfinite(slope)) and slope != MISSING_SLOPE


def sigma_available(sigma: float) -> bool:
    """True if the profile error is a number (not 99.999 and not NaN)."""
    return bool(np.isfinite(sigma)) and sigma != MISSING_SIGMA


def q_available(q: float) -> bool:
    """True if the fit-quality ratio is a number (not 99.99 and not NaN)."""
    return bool(np.isfinite(q)) and q != MISSING_Q


def ew_selection_flag(ew: float, line: float, slope: float, ewr_min: float, ewr_max: float,
                      slope_min: float | None, sigma_fit: float = MISSING_SIGMA,
                      sigma_max: float | None = None, q_fit: float = MISSING_Q,
                      q_max: float | None = None) -> int:
    """Flag of a line from its strength, the quality of its fit and the sensitivity of its profile:
    0 (kept), FLAG_EW (-1), FLAG_Q (-6), FLAG_SIGMA (-5) or FLAG_SLOPE (-4), checked in this order.

    NEW (1.4.0). The line is rejected (-1) if its reduced EW, log(EW/lambda), is below ewr_min or
    above ewr_max, or if the EW is 0 (K2 did not find the line); NEW: then, if sigma_max is given,
    it is rejected (-5) if the error of its abundance due to the noise of the profile is larger
    than sigma_max (the profile hardly changes with the abundance); then, if slope_min is given,
    it is rejected (-4) if the slope of its curve of growth is below slope_min. A line without EW
    (99.99) is not judged by its strength; a line without slope or profile error (99.999 or NaN)
    is not judged by them. NEW (1.6.0): after the EWR, if q_max is given, the line is rejected (-6)
    if its fit-quality ratio Q is larger than q_max (the best fit does not reproduce the profile;
    sigma_fit assumes it does, so Q is checked first); a line without Q (99.99) is not judged by it.

    Args:
        ew: Equivalent width [mA] (99.99 = not available).
        line: Wavelength [A].
        slope: Slope of the curve of growth, d log(EW/lambda) / d A(X) (99.999 = not available).
        ewr_min, ewr_max: Limits of the reduced EW.
        slope_min: Minimum slope, or None (not used: default, or EWR_MAX given).
        sigma_fit: Error of the abundance due to the noise of the profile [dex] (99.999 = not available).
        sigma_max: Largest sigma_fit, or None (not used).
        q_fit: Fit-quality ratio rms(observed - best fit) x SNR (99.99 = not available).
        q_max: Largest Q, or None (not used).
    """
    if ew != MISSING:
        ewr = reduced_ew(ew, line)
        if ewr == MISSING or not ewr_min <= ewr <= ewr_max:
            return FLAG_EW
    if q_max is not None and q_available(q_fit) and q_fit > q_max:
        return FLAG_Q
    if sigma_max is not None and sigma_available(sigma_fit) and sigma_fit > sigma_max:
        return FLAG_SIGMA
    if ew != MISSING and slope_min is not None and slope_available(slope) and slope < slope_min:
        return FLAG_SLOPE
    return 0


def describe_ew_selection(ewr_min: float, ewr_max: float, slope_min: float | None,
                          sigma_max: float | None = None, q_max: float | None = None) -> str:
    """One line describing the selection of the lines by their strength, the quality of their fit
    (NEW 1.6.0) and the sensitivity of their profile (printed and written in the header of the .fit
    files)."""
    extra = f'; fit quality Q <= {q_max:.1f}' if q_max is not None else ''
    extra += f'; profile error <= {sigma_max:.2f} dex' if sigma_max is not None else ''
    if slope_min is None:
        return f'EWR from {ewr_min:.2f} to {ewr_max:.2f}{extra} (COG slope not used)'
    return (f'EWR >= {ewr_min:.2f} and COG slope >= {slope_min:.2f} (EWR <= {ewr_max:.2f} for the very strong lines; '
            f'saturated lines used only for the species without other lines){extra}')


def saturation_check(abu: np.ndarray, slope: np.ndarray, slope_ref: float = SATURATION_SLOPE,
                     min_lines: int = 2) -> tuple[int, int, float, float] | None:
    """NEW: mean abundance of the saturated lines (COG slope < slope_ref) minus that of the other
    lines of the same species. The saturated lines are more sensitive to the microturbulence and
    to the damping: a clear difference suggests to check them (e.g. a too high vt gives lower
    abundances from the saturated lines).

    Args:
        abu: Abundances of the usable lines of one species (99.99 = not available).
        slope: Their COG slopes (99.999 = not available).
        slope_ref: Slope below which a line is saturated.
        min_lines: Minimum number of lines in each group.

    Returns:
        (number of saturated lines, number of the others, difference of the means [dex], its error
        [dex] from the scatter of each group), or None if a group has fewer than min_lines lines.
    """
    abu = np.asarray(abu, dtype=float)
    slope = np.asarray(slope, dtype=float)
    ok = (abu != MISSING) & np.isfinite(abu) & np.isfinite(slope) & (slope != MISSING_SLOPE)
    sat, other = abu[ok & (slope < slope_ref)], abu[ok & (slope >= slope_ref)]
    if sat.size < min_lines or other.size < min_lines:
        return None
    diff = float(np.mean(sat) - np.mean(other))
    err = float(np.sqrt(np.var(sat, ddof=1) / sat.size + np.var(other, ddof=1) / other.size))
    return int(sat.size), int(other.size), diff, err


def use_saturated_species(nelem: np.ndarray, flag_line: np.ndarray, label: str = '') -> np.ndarray:
    """NEW (1.4.0): the lines rejected only by the slope of the curve of growth (flag -4) are used
    (flag 0) for the species that have no other usable line (flag 0), e.g. K I 7699 or the Ba II
    lines of a cool giant: their abundance is kept, with the larger uncertainty shown by the
    parameter errors. For a species with unsaturated lines the saturated ones stay rejected.
    A note is printed for each species concerned. Returns the new flags (the input is not changed).
    """
    flags = np.array(flag_line, dtype=int, copy=True)
    nelem = np.asarray(nelem, dtype=float)
    for nel in np.unique(nelem):
        species = nelem == nel
        saturated = species & (flags == FLAG_SLOPE)
        if np.any(saturated) and not np.any(flags[species] == 0):
            flags[saturated] = 0
            name = get_element_symbol(nel, symbol_map)
            print(f"Note{f' ({label})' if label else ''}: {name} ({nel:.2f}): all its lines are saturated (COG slope < "
                  f"COG_SLOPE_MIN): {np.count_nonzero(saturated)} line(s) used anyway")
    return flags


def species_rejected_by_fit_quality(nelem: np.ndarray, flag_line: np.ndarray, label: str = '') -> list[float]:
    """NEW (1.6.0): the species whose usable lines were all rejected by the quality of the fit
    (flag -6, no line with flag 0): they get no abundance. Unlike the saturated lines (flag -4,
    use_saturated_species) they are not used anyway: the synthetic does not reproduce their
    profile. A note is printed for each of them. Returns their codes."""
    flags = np.asarray(flag_line, dtype=int)
    nelem = np.asarray(nelem, dtype=float)
    lost = [float(nel) for nel in np.unique(nelem)
            if np.any(flags[nelem == nel] == FLAG_Q) and not np.any(flags[nelem == nel] == 0)]
    for nel in lost:
        name = get_element_symbol(nel, symbol_map)
        print(f"Note{f' ({label})' if label else ''}: {name} ({nel:.2f}): all its lines rejected by the fit quality "
              f"(Q > Q_MAX, flag -6): no abundance; check the plots, or set a larger Q_MAX")
    return lost


def _mean_valid(values: np.ndarray) -> float:
    """Mean of the values that are available (not 99.99 and not NaN); 99.99 if there are none.

    FIX: a parameter error of 99.99 (the fit with the changed parameter could not be measured) or
    missing (NaN) entered the mean of the species, e.g. 25 dex from one line in four."""
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values) & (values != MISSING)
    return float(np.mean(values[ok])) if np.any(ok) else MISSING


def line_errors(abu_mc, sigma_fit, q_fit) -> np.ndarray:
    """NEW (1.9.0): error of each line for the species with one line: the Monte Carlo error or, for the
    species with 10 or more lines in the linelist (no Monte Carlo, 99.99), the error from the noise of the
    profile, sigma_fit max(1, Q). Before, when only one of these lines was kept, the error of the species was 99.99."""
    abu_mc, sigma_fit, q_fit = (np.asarray(a, dtype=float) for a in (abu_mc, sigma_fit, q_fit))
    q = np.where(np.isfinite(q_fit) & (q_fit != MISSING_Q), np.maximum(q_fit, 1.0), 1.0)
    profile = np.isfinite(sigma_fit) & (sigma_fit != MISSING_SIGMA)
    return np.where((abu_mc == MISSING) & profile, sigma_fit * q, abu_mc)


def _quad(*terms: float) -> float:
    """Sum in quadrature; 99.99 if a term is not available."""
    if any(t == MISSING for t in terms):
        return MISSING
    return np.sqrt(sum(t**2 for t in terms))


def _diff(a: float, b: float) -> float:
    """a - b; 99.99 if a or b is not available."""
    return MISSING if MISSING in (a, b) else a - b


def _clip_and_average(nelem, abu, abu_mc, nel, flag_abu, param_errors=None, select_flag=0, clip=True, sd_ref=None):
    """Common core of extract_abu_fe, extract_abu and extract_abu_isor (grid mode).

    Selects the valid lines of the species nel (abundance != 99.99 and flag select_flag), sigma-clips
    them if clip (median and MAD, SCLIP sigma, SCLIP_PASSES pass; only with 3 or more lines and a non-zero dispersion;
    FIX (1.9.3): the dispersion is at least CLIP_FLOOR sd_ref: the MAD of a few lines is often much smaller than their
    scatter, and good lines were rejected, one star out of three with 3 lines and SCLIP = 3) and sets flag 1, in place, for the lines used. Returns None if there are no valid lines, otherwise a dict:
      n       number of lines used
      mean    mean of the (absolute) values of the lines used
      stat    statistical error: the MC error for one line, std/sqrt(n) for more lines. NEW (1.9.0): with
              2-FEW_LINES lines std is not smaller than sd_ref, the scatter of the Fe I lines of the star (with
              two lines std/sqrt(n) is below half of the true error in 4 cases out of 10, and can be 0); without
              sd_ref, stat is not smaller than the MC errors of the lines combined, sqrt(sum(MC^2))/n
      params  (sigma_T, sigma_g, sigma_v): mean parameter errors (signed) of the lines used, 99.99 if
              not available, or None if param_errors (the three arrays abu_pT, abu_pg, abu_pv) is not given
    select_flag = 1 and clip = False use the lines already selected (salvador-merge, flags kept).
    """
    mask = (nelem == nel) & (abu != 99.99) & (flag_abu == select_flag)
    nlin = np.count_nonzero(mask)
    if nlin == 0:
        return None
    original_indices = np.where(mask)[0]
    abu_elem = abu[mask]

    if nlin == 1:
        flag_abu[original_indices[0]] = 1
        mean = abu_elem[0]
        stat = abu_mc[mask][0]
        params = tuple(_mean_valid(err[mask]) for err in param_errors) if param_errors is not None else None
        return {'n': nlin, 'mean': mean, 'stat': stat, 'params': params}    # nlin == 1 (same integer type as before)

    clip_mask = np.ones(nlin, dtype=bool)
    if clip and nlin >= 3:
        floor = CLIP_FLOOR * sd_ref if sd_ref is not None else 0.0

        def dispersion(values, axis=None):
            """MAD (as a standard deviation), not smaller than the floor."""
            return np.maximum(mad_std(values, axis=axis), floor)

        disp = dispersion(abu_elem)
        if np.isfinite(disp) and disp > 0.0:
            clipped_abu = sigma_clip(abu_elem, sigma=cfg.sclip, maxiters=SCLIP_PASSES, cenfunc='median', stdfunc=dispersion)
            if clipped_abu.count() > 0:
                clip_mask = ~clipped_abu.mask
                nlin = clipped_abu.count()

    flag_abu[original_indices[clip_mask]] = 1       # lines used
    mean = np.mean(abu_elem[clip_mask])
    std = np.std(abu_elem[clip_mask], ddof=1)
    if nlin <= FEW_LINES and sd_ref is not None:
        std = max(std, sd_ref)
    stat = std / np.sqrt(nlin)
    if nlin <= FEW_LINES and sd_ref is None:
        mc = np.asarray(abu_mc, dtype=float)[mask][clip_mask]
        if np.all(np.isfinite(mc) & (mc != MISSING)):
            stat = max(stat, np.sqrt(np.sum(mc ** 2)) / nlin)
    params = tuple(_mean_valid(err[mask][clip_mask]) for err in param_errors) if param_errors is not None else None
    return {'n': nlin, 'mean': mean, 'stat': stat, 'params': params}


def extract_abu_fe(nelem, abu, abu_mc, nel, flag_abu, abu_pT=None, abu_pg=None, abu_pv=None, select_flag=0, clip=True, sd_ref=None):
    """[Fe/H] from the Fe I (or Fe II) lines: mean, errors and the absolute abundance (params_XH).
    With the three parameter-error arrays: (nlin, [Fe/H], sigma_tot, sigma_stat, sigma_T, sigma_g,
    sigma_v, flags, sigma_params, params_XH); without: (nlin, [Fe/H], sigma_stat, flags, 99.99, params_XH)."""
    full_error_mode = all(err is not None for err in [abu_pT, abu_pg, abu_pv])
    res = _clip_and_average(nelem, abu, abu_mc, nel, flag_abu, (abu_pT, abu_pg, abu_pv) if full_error_mode else None,
                            select_flag, clip, sd_ref)

    abu_sol = abundance_link.get(strip_ion(get_element_symbol(nel, symbol_map))) if res is not None else None
    if res is None or np.isnan(res['mean'] - abu_sol):
        params_XH = {'abu_abs': 99.99, 's_tot': 99.99, 's_int': 99.99, 's_params': 99.99}
        return (0, 99.99, 99.99, 99.99, 99.99, 99.99, 99.99, flag_abu, 99.99, params_XH) if full_error_mode else (0, 99.99, 99.99, flag_abu, 99.99, params_XH)

    nlin, s1 = res['n'], res['stat']
    mean = res['mean'] - abu_sol                    # [Fe/H]
    mean_abs = np.floor((mean + abu_sol) * 100 + 0.5) / 100

    if full_error_mode:
        s2, s3, s4 = res['params']
        sigma_total = _quad(s1, s2, s3, s4)
        sigma_params = _quad(s2, s3, s4)
        params_XH = {'abu_abs': mean_abs, 's_tot': sigma_total, 's_int': s1, 's_params': sigma_params}
        return nlin, mean, sigma_total, s1, s2, s3, s4, flag_abu, sigma_params, params_XH
    else:
        params_XH = {'abu_abs': mean_abs, 's_tot': s1, 's_int': s1, 's_params': 99.99}
        return nlin, mean, s1, flag_abu, 99.99, params_XH


def extract_abu(nelem, abu, abu_mc, nel, feh, flag_abu, s_stat_Fe, param_errors=None, fe_errors=None, select_flag=0, clip=True, sd_ref=None):
    """[X/Fe] of the species nel and its errors, combined with those of Fe (s_stat_Fe, fe_errors);
    params_XH has the absolute abundance and the [X/H] errors. feh None ([Fe/H] not known, only in
    salvador-merge): [X/Fe] and its errors are 99.99, the absolute abundance and [X/H] errors are given.
    Returns (nlin, [X/Fe], sigma_tot, flags, sigma_params, sigma_int, params_XH), rounded to 0.01."""
    full_error_mode = param_errors is not None and fe_errors is not None
    res = _clip_and_average(nelem, abu, abu_mc, nel, flag_abu, param_errors if full_error_mode else None,
                            select_flag, clip, sd_ref)

    abu_sol = abundance_link.get(strip_ion(get_element_symbol(nel, symbol_map))) if res is not None else None
    if res is None or np.isnan(res['mean'] - abu_sol - (0.0 if feh is None else feh)):
        params_XH = {'abu_abs': 99.99, 's_tot': 99.99, 's_int': 99.99, 's_params': 99.99}
        return 0, 99.99, 99.99, flag_abu, 99.99, 99.99, params_XH

    nlin, sigma_stat_X = res['n'], res['stat']

    if full_error_mode:
        sigma_T_X, sigma_g_X, sigma_v_X = res['params']
        s_T_Fe, s_g_Fe, s_v_Fe = fe_errors
        # [X/Fe]: the parameter errors of X and Fe are correlated, hence the differences (with their
        # sign: species that change in the opposite way to Fe have a larger error)
        final_sigma = _quad(s_stat_Fe, sigma_stat_X, _diff(sigma_T_X, s_T_Fe), _diff(sigma_g_X, s_g_Fe), _diff(sigma_v_X, s_v_Fe))
        sigma_params = _quad(_diff(sigma_T_X, s_T_Fe), _diff(sigma_g_X, s_g_Fe), _diff(sigma_v_X, s_v_Fe))
        sigma_int = _quad(s_stat_Fe, sigma_stat_X)
        # [X/H]
        final_sigma_XH = _quad(sigma_stat_X, sigma_T_X, sigma_g_X, sigma_v_X)
        sigma_params_XH = _quad(sigma_T_X, sigma_g_X, sigma_v_X)
    else:
        if s_stat_Fe != 99.99:
            final_sigma = np.sqrt(s_stat_Fe**2 + sigma_stat_X**2)
            sigma_int = np.sqrt(s_stat_Fe**2 + sigma_stat_X**2)
        else:
            final_sigma = sigma_stat_X
            sigma_int = sigma_stat_X
        sigma_params = 99.99
        # [X/H]
        final_sigma_XH = sigma_stat_X
        sigma_params_XH = 99.99
    sigma_int_XH = sigma_stat_X

    if feh is None:         # [Fe/H] not known: no [X/Fe]
        mean = final_sigma = sigma_params = sigma_int = 99.99
        mean_abs = np.floor(res['mean'] * 100 + 0.5) / 100
    else:
        mean = res['mean'] - abu_sol - feh          # [X/Fe]
        mean_abs = np.floor((mean + abu_sol + feh) * 100 + 0.5) / 100
    params_XH = {'abu_abs': mean_abs, 's_tot': final_sigma_XH, 's_int': sigma_int_XH, 's_params': sigma_params_XH}
    return nlin, np.round(mean, 2), np.round(final_sigma, 2), flag_abu, np.round(sigma_params, 2), np.round(sigma_int, 2), params_XH


def extract_abu_isor(nelem, abu, abu_mc, nel, flag_abu, param_errors=None):
    """Isotopic ratio of the species nel in grid mode (with K2: isor_star_ratio): mean and errors, rounded to integers (2 decimals below 10).
    Returns (nlin, ratio, sigma_tot, flags, sigma_params, sigma_int); 999 marks missing errors."""
    full_error_mode = param_errors is not None
    res = _clip_and_average(nelem, abu, abu_mc, nel, flag_abu, param_errors if full_error_mode else None)

    if res is None or np.isnan(res['mean']):
        return 0, 99.99, 999, flag_abu, 999, 999

    nlin, mean, sigma_stat_X = res['n'], res['mean'], res['stat']
    if full_error_mode:
        sigma_T_X, sigma_g_X, sigma_v_X = res['params']
        final_sigma = _quad(sigma_stat_X, sigma_T_X, sigma_g_X, sigma_v_X)
        sigma_params = _quad(sigma_T_X, sigma_g_X, sigma_v_X)
    else:
        final_sigma = sigma_stat_X
        sigma_params = 999
    sigma_int = sigma_stat_X

    def to_ratio(value: float) -> float:
        """Rounded half up (2 decimals below 10, NEW 1.9.3); 999 if not available."""
        return 999 if value == MISSING else int(np.floor(value + 0.5)) if abs(value) >= 9.5 else round(float(value), 2)

    return nlin, to_ratio(mean), to_ratio(final_sigma), flag_abu, to_ratio(sigma_params), to_ratio(sigma_int)


def isor_star_ratio(nelem, x, ex, nel, nsig, x_errors=None) -> dict:
    """NEW (1.9.0): isotopic ratio of the species nel of a star from the fractions of the minor isotope x
    of ALL its ISOR lines, also those where it is not detected (fitting.isor_sensitivity). Before, the mean ratio
    of the lines with a detection, which neglected the other lines of the star.

    Weighted mean of x (weights 1/ex^2); its error, 1/sqrt(sum(1/ex^2)), is multiplied by sqrt(chi2/(n - 1))
    when the lines differ by more than their errors. With x and its error s: the ratio 1/x - 1 ('D'), a lower limit
    ('LL') if x < nsig s or an upper limit ('UL') if 1 - x < nsig s, as for a line (fitting.isor_limit; CHANGED in 1.9.3:
    before, an upper limit whenever the ratio was below 1). '-' without lines, or with a lower limit below 1.

    Args:
        nelem, x, ex: Species code, fraction and its error of each line (x, ex not finite: line not used).
        nsig: ISOR_NSIG.
        x_errors: changes of x of each line with Teff, logg and vt (three arrays, signed), or None.

    Returns:
        dict: n, lim, ratio, e_tot, e_int, e_param (errors of the ratio, 999 if not available, also for a limit), x, ex (total error).
    """
    use = (np.asarray(nelem) == nel) & np.isfinite(x) & np.isfinite(ex)
    out = {'n': int(np.count_nonzero(use)), 'lim': '-', 'ratio': MISSING, 'e_tot': 999, 'e_int': 999, 'e_param': 999, 'x': np.nan, 'ex': np.nan}
    if out['n'] == 0:
        return out
    x, ex = np.asarray(x, dtype=float)[use], np.asarray(ex, dtype=float)[use]
    w = ex ** -2.0
    mean, s = float(np.sum(w * x) / np.sum(w)), float(np.sum(w) ** -0.5)
    if x.size > 1:
        s *= max(1.0, float(np.sqrt(np.sum(w * (x - mean) ** 2) / (x.size - 1))))
    s_param = np.nan
    if x_errors is not None:
        changes = []
        for change in x_errors:
            change = np.asarray(change, dtype=float)[use]
            ok = np.isfinite(change)
            changes.append(float(np.sum((w * change)[ok]) / np.sum(w[ok])) if np.any(ok) else np.nan)
        s_param = _quad(*changes)
    # parameter errors requested but not available (K2 failed): total error not available, as for the abundances
    total = s if x_errors is None else float(np.hypot(s, s_param))
    out.update(x=mean, ex=total)
    if nsig <= 0 and not 0 < mean < 1:      # no ratio, and the limits are not used
        return out
    lim, ratio = isor_limit(1 / mean - 1 if mean > 0 else np.inf, mean, s, nsig)
    if ratio == ISOR_REJECTED:
        return out
    out.update(lim=lim, ratio=ratio)
    if lim == 'D':
        out.update(e_tot=total / mean ** 2 if np.isfinite(total) else 999, e_int=s / mean ** 2,
                   e_param=s_param / mean ** 2 if np.isfinite(s_param) else 999)
    return out


def _row(ID, code, nlin, abu, err, e_int, e_param, a_abs, e_xh, e_xh_int, e_xh_param) -> str:
    """One row of abundance_final.txt (and abundance_final_merged.txt)."""
    return (f"{ID:<30}  {code:>5.2f}  {nlin:>5}  {abu:>5.2f}  {err:>5.2f}  {e_int:>5.2f}  {e_param:>5.2f}       "
            f"{a_abs:>5.2f}  {e_xh:>5.2f}   {e_xh_int:>5.2f}   {e_xh_param:>5.2f}")


def star_abundance_rows(ID, nelem, abu, abu_mc, flag_line, param_errors=None, feh_model=None, external_feh=None,
                        select_flag=0, clip=True):
    """Rows of abundance_final.txt of one star: [Fe/H] first, then [X/Fe] of the other species
    (Fe II: [Fe II/H]). The same function is used by salvador and by salvador-merge.

    Args:
        ID: Name of the star in the rows.
        nelem, abu, abu_mc: Species code, abundance and MC error of each line.
        flag_line: Flag of each line (0 = usable): updated (1 = used) and returned.
        param_errors: (d_Teff, d_logg, d_vt) of each line, or None.
        feh_model: [M/H] of the model atmosphere, used without Fe I lines (salvador): [Fe/H] is its
            Fe on the SOLAR_REF scale. None in salvador-merge ([X/Fe] not available).
        external_feh: (value, error) of an external [Fe/H] (salvador-merge), or None.
        select_flag, clip: lines to use and sigma-clipping (see _clip_and_average).

    Returns:
        (list of rows, flags).
    """
    rows = []
    errors = param_errors is not None
    fe_errors = None
    fe_row = None
    if 26.00 in nelem:
        if errors:
            nlin, feh, sigma, s1, s2, s3, s4, flag_line, s_param, params_XH = extract_abu_fe(
                nelem, abu, abu_mc, 26.00, flag_line, *param_errors, select_flag=select_flag, clip=clip)
            fe_errors = (s2, s3, s4)
        else:
            nlin, feh, sigma, flag_line, s_param, params_XH = extract_abu_fe(nelem, abu, abu_mc, 26.00, flag_line,
                                                                             select_flag=select_flag, clip=clip)
            s1 = sigma
        # FIX (1.4.0): when all the Fe I lines are rejected (e.g. by their EW or COG slope), as without
        # Fe I lines (before: [Fe/H] = 99.99 entered the [X/Fe], e.g. [Mg/Fe] = -100.51)
        if nlin > 0:
            fe_row = (nlin, feh, sigma, s1, s_param, params_XH['abu_abs'], params_XH['s_tot'], params_XH['s_int'], params_XH['s_params'])
        else:
            fe_errors = None
    # NEW (1.9.0): scatter of the Fe I lines, for the error of the species with few lines
    fe_used = (np.asarray(nelem) == 26.00) & (np.asarray(flag_line) == 1)
    sd_fe = float(np.std(np.asarray(abu, dtype=float)[fe_used], ddof=1)) if np.count_nonzero(fe_used) >= FE_LINES_MIN else None

    if fe_row is not None:
        pass
    elif feh_model is not None:     # salvador without (usable) Fe I lines: the Fe of the model atmosphere
        # FIX: A(Fe) of the model is [M/H] + the solar Fe of the models (Caffau & Lodders), and [Fe/H]
        # is relative to SOLAR_REF (before: [Fe/H] = [M/H] and A(Fe) = [M/H] + the SOLAR_REF value)
        a_fe = abu_absolute('Fe', feh_model, feh_model)
        feh = feh_model + (model_abundances['Fe'] - abundance_link['Fe'])
        if errors:
            s1, fe_errors = 0.0, (0.0, 0.0, 0.0)
            fe_row = (0, feh, 0.0, 0.0, 0.0, a_fe, 99.99, 99.99, 99.99)
        else:
            s1 = 99.99
            fe_row = (0, feh, 99.99, 99.99, 99.99, a_fe, 99.99, 99.99, 99.99)
    else:                           # salvador-merge without (usable) Fe I lines: [Fe/H] not known
        feh, s1 = None, 99.99
        fe_errors = (0.0, 0.0, 0.0) if errors else None
        fe_row = (0, 99.99, 99.99, 99.99, 99.99, 99.99, 99.99, 99.99, 99.99)

    if external_feh is not None:    # salvador-merge: external [Fe/H] and its error
        feh, s1 = external_feh
        if errors and fe_errors is None:
            fe_errors = (0.0, 0.0, 0.0)
        # A(Fe) from the external [Fe/H], which is relative to the chosen solar reference
        fe_row = (0, feh, s1, s1, 99.99, np.round(feh + abundance_link['Fe'], 2), s1, s1, 99.99)
    rows.append(_row(ID, 26.00, *fe_row))

    for nel in np.unique(nelem):
        if nel == 26.00:
            continue
        if nel == 26.01:
            if errors:
                nlin, mean, sigma, s_int, *_, flag_line, s_param, params_XH = extract_abu_fe(
                    nelem, abu, abu_mc, nel, flag_line, *param_errors, select_flag=select_flag, clip=clip, sd_ref=sd_fe)
            else:
                nlin, mean, sigma, flag_line, s_param, params_XH = extract_abu_fe(nelem, abu, abu_mc, nel, flag_line,
                                                                                  select_flag=select_flag, clip=clip, sd_ref=sd_fe)
                s_int = sigma
        else:
            nlin, mean, sigma, flag_line, s_param, s_int, params_XH = extract_abu(
                nelem, abu, abu_mc, nel, feh, flag_line, s1, param_errors=param_errors if errors else None,
                fe_errors=fe_errors, select_flag=select_flag, clip=clip, sd_ref=sd_fe)
        rows.append(_row(ID, nel, nlin, mean, sigma, s_int, s_param, params_XH['abu_abs'], params_XH['s_tot'],
                         params_XH['s_int'], params_XH['s_params']))
    return rows, flag_line


def get_coeffs(xx, yy):
    """Linear fit y = m x + c. Returns (fitted values, m, c, error of m, error of c)."""
    result = stats.linregress(xx, yy)

    m = result.slope
    c = result.intercept
    em = result.stderr
    ec = result.intercept_stderr

    y_fit = m * xx + c
    return y_fit, m, c, em, ec

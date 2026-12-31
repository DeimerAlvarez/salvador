"""Analysis of one line: measure_line (first fit, interactive menu, automatic iterations) and helpers."""
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d
import astropy.units as u
from specutils import Spectrum

from .config import cfg, init_ans, path_plot_file, path_tmp
from .elements import abu_absolute, define_abu0
from .k2_interface import autok, eqw_k2
from .spectra_io import readsyn
from .normalization import find_clipped_regions, merge_windows, norm1, norm2, norm3
from .fitting import (ISOR_RATIOS, abu_determination, abu_mc_line, convolve_gauss, convolve_gauss2, isor_first_grid, isor_limit,
                      isor_next, isor_perturbed_fraction, isor_ratio_error, isor_text, mc_seed, new_res_est, template_shift)
from .rotation import analysis_rotat
from .plotting import NullPlotter, PlotManager

### keywords of the lines analysed as abundances (ROTAT is the rotation)
ABU_KEYS = ('ABU', 'ABU2', 'MOLEC', 'ABU_GF', 'ABUF', 'ISOR')

def _rejected_result():
    """Result of a line that could not be measured (out of limit, or no usable synthetics)."""
    return {"abu_fin": 99.99, "answer": 'y', "ew_k2": 99.99, "snr": 0, "abu_err_mc": 99.99, "abu0": 99.99, "EP": 99.999, "loggf": 99.999,
            "slope": 99.999}

def fit_window(line: float, resol: float, regions: list[tuple[float, float]], window: int) -> int:
    """Width [A] of the synthetic spectra of a line, centred on it: WINDOW, or more if needed to contain
    the fit regions and a margin on both sides: 1 A, or 3 sigma of the instrumental profile if larger
    because the lines at that distance enter the pixels at the edges.
    FIX (1.9.1): before, WINDOW was compared with the width of the region + 2 A, so an edge farther from
    the line than the other could be outside the synthetics, and the margin was always 1 A.

    Args:
        line: Wavelength of the line [A].
        resol: Resolution of the linelist.
        regions: Fit regions (left, right) [A]; two for ABU2.
        window: WINDOW of input.salvador [A].
    """
    half = max(max(line - left, right - line) for left, right in regions)
    margin = max(1.0, 3 * line / resol / 2.355)
    return max(window, int(np.ceil(2 * (half + margin) - 1e-6)))


def _at_grid_edge(abu_fin: float, abu, chi, tana: str) -> bool:
    """True if the chi2 minimum is at the first or the last abundance of the grid of synthetic
    spectra (PATH_SYN), where the real minimum may be outside the grid.

    Args:
        abu_fin: Abundance (or isotopic ratio) found.
        abu: Abundances of the synthetic spectra of the grid, increasing.
        chi: chi2 on the fine grid between the synthetics around the minimum.
        tana: Keyword of the line (fine step 1 for ISOR, 0.01 dex otherwise).
    """
    step = 1.0 if tana == 'ISOR' else 0.01
    k = int(np.argmin(chi))
    return bool((k == 0 and abu_fin - abu[0] < step / 2) or (k == len(chi) - 1 and abu[-1] - abu_fin < 1.5 * step))


### SPEED: cache of the NORM = 2 reference synthetic (whole spectral range), see measure_line
_norm2_syn_cache = {}


def _calculate_line_area(wave, flux, fit1, fit2):
    """Calculates the area of a spectral line within a given window."""
    mask = (wave.value > fit1) & (wave.value < fit2)
    w_masked, f_masked = wave[mask], flux[mask]

    if w_masked.size == 0:
        return 0.0

    absorption_depth = 1 - f_masked.value
    return trapezoid(absorption_depth, w_masked.value)


def _update_grid_step(direction, abu, delta_arr, fl_syn_br, param1, window, resol, tana, fl_syn_nb=None):
    """Move the 3 synthetics of the fit by one step (0.2 dex; for ISOR the next ratio of the search, fitting.isor_next,
    which must exist) towards higher ('up') or lower ('down') abundances: one new synthetic is computed and the one at
    the other end is dropped. Also the unbroadened synthetics, if given (interactive mode)."""
    step = 0.20

    if direction == 'up':
        new_abu = abu[-1] + step if tana != 'ISOR' else isor_next(abu[-1], 'up')
        new_delta = delta_arr[-1] + step if tana != 'ISOR' else new_abu

        wl_syn, new_raw_spectrum = autok(param1, new_delta, window)
        new_fl_syn_br = convolve_gauss2(wl_syn, new_raw_spectrum, resol)

        # Roll arrays to the left and update the last element
        abu = np.roll(abu, -1)
        abu[-1] = new_abu
        delta_arr = np.roll(delta_arr, -1)
        delta_arr[-1] = new_delta
        fl_syn_br = tuple(fl_syn_br[1:]) + (new_fl_syn_br,)
        if fl_syn_nb is not None:
            fl_syn_nb = tuple(fl_syn_nb[1:]) + (new_raw_spectrum * u.count,)

    elif direction == 'down':
        if tana != 'ISOR':
            new_abu = abu[0] - step
            new_delta = delta_arr[0] - step
        elif tana == 'ISOR':
            new_abu = new_delta = isor_next(abu[0], 'down')

        wl_syn, new_raw_spectrum = autok(param1, new_delta, window)
        new_fl_syn_br = convolve_gauss2(wl_syn, new_raw_spectrum, resol)

        # Roll arrays to the right and update the first element
        abu = np.roll(abu, 1)
        abu[0] = new_abu
        delta_arr = np.roll(delta_arr, 1)
        delta_arr[0] = new_delta
        fl_syn_br = (new_fl_syn_br,) + tuple(fl_syn_br[:-1])
        if fl_syn_nb is not None:
            fl_syn_nb = (new_raw_spectrum * u.count,) + tuple(fl_syn_nb[:-1])

    if fl_syn_nb is not None:
        return abu, delta_arr, fl_syn_br, wl_syn, fl_syn_nb
    return abu, delta_arr, fl_syn_br, wl_syn

def _direction_of_minimum(chi: np.ndarray) -> str | None:
    """Side where new synthetics are needed: 'up' or 'down' if the chi2 minimum is at the last or the first abundance of the fine
    grid, None if it is inside. FIX (1.9.3): from the position of the minimum. Before, from the slope of the chi2 at the
    ends of the grid: with a chi2 that is not a simple parabola (molecular bands, blends) or flat at one end, the
    synthetics were moved away from a minimum already found, then back, until the line was rejected as out of limit."""
    k = int(np.argmin(chi))
    return 'up' if k == len(chi) - 1 else 'down' if k == 0 else None


def get_type_input(prompt, target_type, valid=None, hint='Insert a valid value.'):
    """Ask for a value until it can be converted to target_type (e.g. float) and, if valid (a
    function) is given, valid(value) is True; hint is printed after a wrong value."""
    while True:
        try:
            value = target_type(input(prompt))
        except ValueError:
            print('Insert a valid value.')
            continue
        if valid is None or valid(value):
            return value
        print(hint)

def confirm_resolution_change(old_resol, new_resol):
    # Whether to apply the new value
    """New resolution, asking for a confirmation if it differs from the old one by more than a
    factor 1.5 (or less than 0.5). Returns the old resolution if the change is cancelled."""
    apply_change = True

    if old_resol != 0:
        ratio = new_resol / old_resol

        # Check whether the ratio is OUTSIDE the safe range
        if not (0.5 <= ratio <= 1.5):
            # Chiedi conferma
            prompt = (f"\nWarning: The new resolution ({new_resol}) is a drastic change.\n"
                f"Apply anyway? (y/n): ")

            confirmation = input(prompt).lower()

            if confirmation != 'y':
                apply_change = False # Cancel the change

    if apply_change:
        print(f"Resolution updated: {new_resol}")
        return new_resol # Apply the change
    else:
        print("Change canceled. The old resolution remains.")
        return old_resol # Cancel the change: return the old value


def measure_line(wvl, flux, sss, fit1, fit2, elem, param1, name_star, abu, wv_left, wv_right, ct_elem, fixed_params, **kwargs):
    # window of THIS line: starts from WINDOW of input.salvador and may be widened below (it was a
    # global variable modified here and read silently by eqw_k2 and abu_determination)
    """Measure one line: abundance (ABU, ABU2, MOLEC, ABU_GF, ABUF), isotopic ratio (ISOR) or
    rotation (ROTAT).
    Steps: normalization of the spectrum (NORM), local RV correction, synthetic spectra around the
    observed line (from K2, or from the grid), first fit and plot. Then either the interactive menu
    (INTER = y) or, in automatic mode, new synthetics until the chi2 minimum is inside the grid.
    Returns a dictionary with the result (see abundance_result, rotation_result).
    save_plot=False for the parameter-error reruns: no plot, no EW and no Monte Carlo. NEW (1.9.0): with
    isor_ratio (parameter-error reruns of ISOR) only the fraction of the minor isotope, {'isor_x': x}.
    FIX (1.9.1): with res_fit (the other parameter-error reruns) the synthetics have this resolution and
    AUTO_RES is not used."""
    window = cfg.window

    # edges for ABU2 inside kwargs
    save_plot = kwargs.pop('save_plot', True)
    isor_ratio = kwargs.pop('isor_ratio', None)
    res_fit = kwargs.pop('res_fit', None)
    arg_extra = kwargs.copy()

    # param k2
    teff = int(param1['teff'])
    logg = float(param1['logg'])
    met = float(param1['met'])
    alpha = int(param1['alpha'])
    vt = float(param1['vt'])
    resol = res_input = int(param1['res'])
    line = float(param1['line'])
    nelem = float(param1['nelem'])
    abu_var = str(param1['abu_var'])
    delta = float(param1['delta'])
    tana = str(param1['tana'])

    save_flag = 'y' if save_plot else 'n'

    # re-defining window
    regions = [(fit1, fit2)] + ([(kwargs['wind_l1'], kwargs['wind_r1'])] if tana == 'ABU2' else [])
    window = fit_window(line, resol, regions, window)

    # defining abu0
    abu0 = define_abu0(int(nelem), alpha, met, delta, elem)
    param1['abu0'] = abu0

    # adding name_star to param1
    param1['name_star'] = name_star

    # Copies of original arrays (flux_orig: not normalized, for the commands dw and aw)
    flux_orig = np.copy(flux)
    fit1_orig, fit2_orig = np.copy(fit1), np.copy(fit2)
    wv_left_orig, wv_right_orig = np.copy(wv_left), np.copy(wv_right)

    def perform_analysis(wvl, flux, fit1, fit2, wv_left, wv_right, answer, wl_syn, fl_syn_br, abu, param1, **new_args):
        """Abundance fit (abu_determination) of the current spectrum, edges and synthetics."""
        spec = Spectrum(spectral_axis=wvl * u.AA, flux=flux * u.count)
        return abu_determination(spec, fit1, fit2, wl_syn, fl_syn_br, abu, line, elem, answer, wv_left, wv_right, param1, save=save_flag, window=window, **new_args)

    ### Normalization
    if cfg.type_norm == 1 and cfg.grid == 'n':
        wl_syn_tmp, fl_syn_tmp = autok(param1, delta, window)
        fl_syn_tmp = convolve_gauss2(wl_syn_tmp, fl_syn_tmp, resol)

        flux = norm1(wvl, flux, wl_syn_tmp.value, fl_syn_tmp.value)

    elif cfg.type_norm == 2:
        fl_syn_norm2 = None

        if cfg.grid == 'n':
            wind_fixed = np.round(wvl[-1] - wvl[0], 3)
            # SPEED: this reference synthetic covers the whole spectrum and depends only on the star,
            # the resolution and the observed wavelength grid, so it is computed once and reused for
            # every line and every parameter-error rerun (before: ~150 ms of reading/convolving each time).
            norm2_key = (tuple(sorted(fixed_params.items())), wind_fixed, resol, wvl.size, hash(np.ascontiguousarray(wvl).tobytes()))
            fl_syn_norm2 = _norm2_syn_cache.get(norm2_key)
            if fl_syn_norm2 is None:
                wl_syn_tmp, fl_syn_tmp = autok(fixed_params, float(fixed_params['delta']), wind_fixed)
                fl_syn_tmp = convolve_gauss2(wl_syn_tmp, fl_syn_tmp, resol)

                interpolator = interp1d(wl_syn_tmp, fl_syn_tmp, kind='cubic', bounds_error=False, fill_value=1.0)
                fl_syn_norm2 = interpolator(wvl)
                fl_syn_norm2.setflags(write=False)
                if len(_norm2_syn_cache) >= 8:
                    _norm2_syn_cache.clear()
                _norm2_syn_cache[norm2_key] = fl_syn_norm2

        flux = norm2(wv_left, wv_right, wvl, flux, fl_syn_norm2)
        wvl_norm2 = wvl                 # wavelengths of fl_syn_norm2 (rest wavelengths, as the windows)

    def normalize_again():
        """NEW (1.9.3): NORM = 2 with the current wavelengths and windows, times the factor of the command c."""
        level = None if fl_syn_norm2 is None else np.interp(wvl, wvl_norm2, fl_syn_norm2)
        return norm2(wv_left, wv_right, wvl, flux_orig, level) * cont_factor

    cont_factor = 1.0                   # product of the factors of the command c
    if cfg.type_norm == 3:
        param_tmp = (teff, logg, met, alpha, vt, resol, line, nelem, abu_var)
        wl_syn_tmp, fl_syn_tmp = autok(param_tmp, 0.0, window)
        fl_syn_tmp = convolve_gauss2(wl_syn_tmp, fl_syn_tmp, resol)
        flux = norm3(wvl, flux, wl_syn_tmp.value, fl_syn_tmp.value)


    ### measure of the observed line: FWHM (AUTO_RES), area (first synthetics)
    newr, fwhm_obs, pos_line, area_line = new_res_est(wvl, flux, line, resol, fit1, fit2, tana)

    ### NEW (1.4.0): local RV correction (NPIX_RV) by fitting the broadened synthetic spectrum of the
    ### starting abundance to the observed line (see fitting.template_shift). Before, the centre of the
    ### observed line (Gaussian fit and half depth) was compared with the laboratory wavelength: it
    ### failed with blends, weak lines and asymmetric profiles (hyperfine/isotopic structure), and an
    ### unreliable shift was applied anyway when it was within NPIX_RV.
    grid_syn = readsyn(sss, resol, line) if cfg.grid == 'y' else None     # read once (also used below)
    near = (wvl >= line - 1.5 * fwhm_obs) & (wvl <= line + 1.5 * fwhm_obs)
    pixel_step = float(np.mean(np.diff(wvl[near]))) if np.count_nonzero(near) > 1 else float(np.median(np.diff(wvl)))
    if fwhm_obs / pixel_step < 2.0:
        print("WARNING: The line is not correctly sampled.")
    if cfg.n_pix_rv > 0 and tana != 'ABU2':
        if cfg.grid == 'y':
            wl_tmpl, fl_tmpl = (grid_syn[0].value, grid_syn[1][len(grid_syn[1]) // 2].value) if grid_syn[1] else (None, None)
        else:
            wl_tmpl, fl_tmpl = autok(param1, delta, window)
            fl_tmpl = getattr(convolve_gauss2(wl_tmpl, fl_tmpl, resol), 'value', None)
            wl_tmpl = getattr(wl_tmpl, 'value', wl_tmpl)
        if fl_tmpl is not None:
            fwhm_syn = line / resol
            rv = template_shift(wvl, flux, wl_tmpl, fl_tmpl, fit1 - fwhm_syn, fit2 + fwhm_syn,
                                cfg.n_pix_rv * pixel_step, pixel_step)
            if rv.ok:
                wvl = wvl - rv.shift
                # FIX (1.9.3): the continuum windows are rest wavelengths: with the spectrum shifted they are on other
                # pixels. Before, the normalization was that of the spectrum before the shift: with a shift of some
                # pixels and narrow windows, lines entered them (e.g. -0.06 dex for a shift of 0.05 A)
                if cfg.type_norm == 2:
                    flux = normalize_again()
                if cfg.verbose == 1:
                    print(f"Local RV correction of line {line}: shifted by {-rv.shift:.4f} A "
                          f"({-rv.shift / pixel_step:+.2f} +- {rv.error / pixel_step:.2f} pixels)\n")
            else:
                print(f"Local RV correction of line {line} not applied: {rv.reason} "
                      f"(best shift {-rv.shift / pixel_step:+.2f} pixels, NPIX_RV = {cfg.n_pix_rv})\n")


    if isor_ratio is not None:      # NEW (1.9.0)
        return {'isor_x': isor_perturbed_fraction(wvl, flux, fit1, fit2, isor_ratio, param1, window)}


    def first_abundances():
        """Abundances of the first three synthetics (delta and absolute) and the synthetics: on the side of delta
        where the area of the line is reached, 0.0, 0.2 and 0.4 dex or 0.4, 0.6 and 0.8 dex from it."""
        # 1. Calculate the area of the first synthetic spectrum.
        wl_syn1, fl_syn1 = autok(param1, delta, window)
        area_syn1 = _calculate_line_area(wl_syn1, fl_syn1, fit1, fit2)

        # 2. Determine the direction of the abundance change needed.
        #    direction = 1  --> need higher abundance
        #    direction = -1 --> need lower abundance
        direction = 1 if area_line > area_syn1 else -1

        # 3. Calculate the second spectrum at a 0.4 dex step in the determined direction.
        delta2 = delta + 0.4 * direction
        wl_syn2, fl_syn2 = autok(param1, delta2, window)
        area_syn2 = _calculate_line_area(wl_syn2, fl_syn2, fit1, fit2)

        # 4. The true value is between delta and delta2 (then the midpoint), or beyond delta2 (two more spectra)
        if (area_line - area_syn2) * direction < 0:
            delta3 = delta + 0.2 * direction
            deltas = [delta, delta3, delta2]
            spectra = [fl_syn1, autok(param1, delta3, window)[1], fl_syn2]
        else:
            delta3, delta4 = delta + 0.6 * direction, delta + 0.8 * direction
            fl_syn4 = autok(param1, delta4, window)[1]
            deltas = [delta2, delta3, delta4]
            spectra = [fl_syn2, autok(param1, delta3, window)[1], fl_syn4]

        # 5. Sorted by abundance
        order = np.argsort(deltas)
        delta_arr = np.array(deltas)[order]
        return delta_arr, abu0 + (delta_arr - delta), wl_syn1, [spectra[k] for k in order]

    ###  syn
    if cfg.grid == 'y':
        abu = abu_absolute(elem, abu, met)
        wl_syn, fl_syn_br, used = grid_syn
        # FIX: keep names and abundances aligned with the spectra actually read
        sss, abu = [sss[k] for k in used], np.asarray(abu)[used]
        if len(used) < 2:
            print('---')
            print(f'Fewer than 2 usable synthetic spectra for line {line}: line skipped\n')
            return _rejected_result()
        if cfg.type_norm == 1:
            flux = norm1(wvl, flux, wl_syn.value, fl_syn_br[0].value)

    elif cfg.grid == 'n' and tana != 'ROTAT':
        if tana == 'ISOR':
            # NEW (1.9.3): the ratios next to the starting one, also below 1 (before: at most three more synthetics chosen
            # from the area of the line, not below 1)
            delta_arr = abu = isor_first_grid(delta)
            spectra = [autok(param1, ratio, window) for ratio in delta_arr]
            wl_syn, fl_syn_tmp = spectra[0][0], [f for _, f in spectra]     # the same wavelengths for all
        else:
            delta_arr, abu, wl_syn, fl_syn_tmp = first_abundances()
        fl_syn_nb = [getattr(flux_array, 'value', flux_array) * u.count for flux_array in fl_syn_tmp]

        ### broadening the original spectra to the given resolution
        # FIX (1.9.1): no AUTO_RES in the parameter-error reruns (res_fit): before, the resolution was estimated
        # again in each of them, and its changes were included in the errors
        fl_syn_br, res_obs = convolve_gauss(wl_syn, fl_syn_nb, res_fit or resol, fwhm_obs if newr else np.nan, line, fit1, fit2, tana,
                                            init_ans if res_fit is None else 'n')

        resol = res_obs
        param1['res'] = resol

        # copies of the unbroadened (nb) and broadened (br) synthetics
        resol_orig = np.copy(resol)
        fl_syn_br_orig = fl_syn_br[:]
        fl_syn_nb_orig = fl_syn_nb[:]
        wl_syn_orig = wl_syn.copy()
        abu_orig = np.copy(abu)
        delta_arr_orig = np.copy(delta_arr)


    # FIX: initial values for the 'restore' command (i) also for ROTAT and grid mode: they were
    # saved only for abundance lines without grid, so 'i' stopped with an error in these cases
    if not (cfg.grid == 'n' and tana != 'ROTAT'):
        resol_orig = np.copy(resol)
        abu_orig = np.copy(abu)
        delta_arr_orig = None

    # NEW: state of the spectrum before the first fit (normalized, with the local RV correction),
    # restored by the command 'i' (before, the local RV correction was lost)
    wvl_init, flux_init = np.copy(wvl), np.copy(flux)

    ### first calculation of the abundance or rotation and plot
    name_title = rf'{name_star} -- $T_{{\rm eff}}={teff}$ K -- $\log g={logg}$ -- $\xi={vt}$ km/s'

    def rotation_fit():
        """Rotation (and abundance) fit with the current settings, with the keys the plot needs."""
        fit_data = analysis_rotat(nelem, alpha, met, delta, elem, wvl, flux, line, window, param1, resol, fit1, fit2, **arg_extra)
        fit_data.update({"wv_left": wv_left, "wv_right": wv_right, "type_norm": cfg.type_norm})
        return fit_data

    def refit(answer):
        """Fit again with the current settings (edges, continuum, shift, windows, resolution,
        synthetics) and update the plot. Used after every menu command and in the automatic mode."""
        nonlocal abu_fin, ew, snr, chi, param_mc, plot_data, rot_data
        if tana.startswith(ABU_KEYS):
            abu_fin, ew, snr, chi, param_mc, plot_data = perform_analysis(wvl, flux, fit1, fit2, wv_left, wv_right, answer, wl_syn, fl_syn_br, abu, param1, **arg_extra)
            show(plot_data)
        elif tana == 'ROTAT':
            rot_data = rotation_fit()
            show(rot_data)

    def show(data):
        """Update the plot; NEW (1.4.0): with the resolution used for the line (legend of the main
        panel; with AUTO_RES the measured one)."""
        plotter.update({**data, 'resol': param1['res']})

    def save_line_plot():
        """Save the plot of the line (PDF), record its name for the final merged PDF, close it."""
        filename = plotter.save(path_tmp, line)
        plotter.write_log(path_plot_file, filename)
        plotter.close()

    def keep_better_resolution():
        """NEW (1.9.3): with AUTO_RES, the resolution estimated from the line is kept only if its best fit is better than that
        with the input one (smaller chi2); otherwise the input resolution is used again. Before, it was
        always kept: a blended line looks broader, and its fit became worse. Returns True if the resolution was changed back."""
        nonlocal resol, fl_syn_br
        if cfg.grid == 'y' or not tana.startswith(ABU_KEYS) or res_fit is not None or resol == res_input:
            return False
        print(f'AUTO_RES: line {line:.3f}: fit with the input resolution, for comparison')
        res_line, fl_line = resol, fl_syn_br
        resol, param1['res'] = res_input, res_input
        fl_syn_br = tuple(convolve_gauss2(wl_syn, f, res_input) for f in fl_syn_nb)
        chi_input = perform_analysis(wvl, flux, fit1, fit2, wv_left, wv_right, 'rrr', wl_syn, fl_syn_br, abu, param1, **arg_extra)[3]
        if np.min(chi_input) < np.min(chi):
            print(f'AUTO_RES: the fit with res = {res_line} is not better: kept res = {res_input}\n')
            return True
        resol, param1['res'], fl_syn_br = res_line, res_line, fl_line
        return False

    def at_last_ratio(direction):
        """True for an ISOR line at the end of the search (synthetic with only one of the two isotopes)."""
        return tana == 'ISOR' and direction is not None and isor_next(abu[-1 if direction == 'up' else 0], direction) is None

    def final_ew_and_mc():
        """EW, EP, log gf and slope of the curve of growth of the line (from K2; in grid mode the
        fitted EW and no slope) and the Monte Carlo error. Only for the nominal fit (save_plot): the
        parameter-error reruns skip them."""
        if cfg.grid == 'y':
            ew_k2, EP, loggf, slope = (ew if save_plot else 99.99), 99.999, 99.999, 99.999
        elif tana not in ['MOLEC', 'ABU2', 'ISOR']:
            ew_k2, EP, loggf, slope = (eqw_k2(param1, abu_fin-abu0+delta, window) if save_plot else (99.99, 99.999, 99.999, 99.999))
        else:
            ew_k2, EP, loggf, slope = 99.99, 99.999, 99.999, 99.999
        if tana == 'ISOR' and np.isfinite(plot_data.get('isor_ex', np.nan)):
            # NEW (1.9.0): error of the ratio from that of the fraction (before: Monte Carlo, only the noise)
            abu_err_mc = isor_ratio_error(plot_data['isor_x'], plot_data['isor_ex'])
        else:
            abu_err_mc = abu_mc_line(param_mc, snr, seed=mc_seed(param1)) if save_plot and ct_elem < 10 else 99.99
        return ew_k2, EP, loggf, slope, abu_err_mc

    def abundance_result(answer, ew_k2, EP, loggf, slope, abu_err_mc, limit='D'):
        """Result of an abundance (or isotopic ratio) line, as read by salvador.py. NEW (1.8.0): limit
        of an ISOR line: 'D' (measured), 'LL' or 'UL' (abu_fin is the limit, see classify_isor)."""
        return {"abu_fin": abu_fin, "answer": answer, "ew_k2": ew_k2, "snr": snr, "abu_err_mc": abu_err_mc, "abu0": abu0, "EP": EP, "loggf": loggf,
                "slope": slope, "sigma_fit": plot_data.get('sigma_fit', 99.999) if plot_data else 99.999,
                "q_fit": plot_data.get('q_fit', 99.99) if plot_data else 99.99, "limit": limit,
                # NEW (1.9.0): fraction of the minor isotope, its error and the ratio of the best fit (ISOR)
                **{key: plot_data.get(key, np.nan) if plot_data and answer == 'y' else np.nan
                   for key in ('isor_x', 'isor_ex', 'isor_best')}}

    def classify_isor():
        """NEW (1.8.0): an ISOR line after the final fit is a measurement, a lower limit (minor isotope
        not detected) or an upper limit (lighter isotope not detected), see fitting.isor_limit; for a
        limit, abu_fin becomes its value (99.99 if rejected) and the plot shows it. 'D' for the other
        keywords, the parameter-error reruns and the grid mode (no sensitivity)."""
        nonlocal abu_fin
        if tana != 'ISOR' or not plot_data:
            return 'D'
        x, ex = plot_data.get('isor_x', np.nan), plot_data.get('isor_ex', np.nan)
        limit, value = isor_limit(abu_fin, x, ex, cfg.isor_nsig)
        if limit != 'D':
            abu_fin = value
            sign = '>' if limit == 'LL' else '<'
            print(f"Line {line:.3f}: minor isotope fraction {x:.4f} +- {ex:.4f} ({x / ex:.1f} sigma, ISOR_NSIG = {cfg.isor_nsig:g}): "
                  + (f"ratio {sign} {isor_text(value)} ({'lower' if limit == 'LL' else 'upper'} limit)" if value != 99.99
                     else "the lower limit is below 1: line rejected"))
            plot_data.update({"isor_label": f"ISOR ({elem}) {sign} {isor_text(value)}" if value != 99.99 else f"ISOR ({elem}): rejected"})
            show(plot_data)
        return limit

    def rotation_result(answer):
        """Result of a ROTAT line (last fit; 99.99 if rejected), as read by salvador.py."""
        if answer == 'r':
            return {"rot_fin": 99.99, "answer": answer, "abu_err_mc": 99.99, "abu_rot": 99.99, "err_abu_rot": 99.99,
                    "vmac": rot_data['vmac'], "err_rot_vmac": 99.99, "limit": '-'}
        # rot_fin: the value to report (for an upper limit: v sin i + error)
        return {"rot_fin": rot_data['rot_value'], "answer": answer, "abu_err_mc": rot_data['err_rot'],
                "abu_rot": rot_data['best_abu_fine'], "err_abu_rot": rot_data['err_abu'],
                "vmac": rot_data['vmac'], "err_rot_vmac": rot_data['err_rot_vmac'], "limit": rot_data['limit']}

    abu_fin = ew = snr = chi = param_mc = plot_data = rot_data = None
    if tana.startswith(ABU_KEYS):
        abu_fin, ew, snr, chi, param_mc, plot_data = perform_analysis(wvl, flux, fit1, fit2, wv_left, wv_right, init_ans, wl_syn, fl_syn_br, abu, param1, **arg_extra)
        first_plot = plot_data
    elif tana == 'ROTAT':
        rot_data = rotation_fit()       # always the latest fit (updated by every menu command)
        first_plot = rot_data
    plotter = PlotManager(star_title=name_title, tana=tana) if (cfg.inter == 'y' or save_plot) else NullPlotter()   # SPEED
    show(first_plot)
    if cfg.inter == 'y' and keep_better_resolution():       # (automatic mode: after the search of the minimum)
        resol_orig, fl_syn_br_orig = resol, fl_syn_br[:]
        refit(init_ans)


    ### INTERACTIVE MODE
    if cfg.inter == 'y':
        edge_accepted = False
        while True:
            print('\n# ok and next line (y)' )
            if cfg.grid == 'n': print('# new fit (f)' )
            print('# rule out and next line (r)')
            print('# new continuum (c)')
            print('# wave shift in Angstroms (wa)')
            print('# new left edge (f1), new right edge (f2)')
            if tana == 'ABU2': print('# new left_new edge (f3), new right_new edge (f4)')
            print('# new resolution (res)')
            if cfg.type_norm == 2: print('# delete window (dw)')
            if cfg.type_norm == 2: print('# add window (aw)')
            print('# restore initial values (i)')
            print('# exit (e) \n')

            answer = input('insert: ').lower()

            # NEW (1.9.3): before, the abundance at the edge of the synthetics was accepted without a message
            edge = _direction_of_minimum(chi) if answer == 'y' and tana.startswith(ABU_KEYS) else None
            if edge and not at_last_ratio(edge) and not edge_accepted:
                print(f"WARNING: the chi2 minimum is at the {'highest' if edge == 'up' else 'lowest'} value of the synthetic spectra: this is not the "
                      + ('best fit. New synthetic (f), rule out the line (r)' if cfg.grid == 'n' else 'best fit. Rule out the line (r)')
                      + ', or y again to accept it as it is.\n')
                edge_accepted = True
                continue
            edge_accepted = False

            if answer not in ['c', 'r', 'y', 'f1', 'f2', 'wa', 'res', 'i', 'e', 'dw', 'aw', 'f', 'f3', 'f4']:
                print('Wrong option.\n')
                continue

            if answer == 'c':
                cshift = get_type_input('new continuum value: ', float, lambda v: v > 0, 'The value must be positive.')
                flux = flux*cshift
                cont_factor *= cshift
                refit(answer)

            elif answer == 'f1':
                print(f'old left edge = {fit1:.2f}')
                fit1 = get_type_input('new left edge: ', float)
                while fit1 >= fit2:
                    print('left edge >= right edge')
                    fit1 = get_type_input('new left edge: ', float)
                refit(answer)

            elif answer == 'f2':
                print(f'old right edge = {fit2:.2f}')
                fit2 = get_type_input('new right edge: ', float)
                while fit2 <= fit1:
                    print('right edge <= left edge')
                    fit2 = get_type_input('new right edge: ', float)
                refit(answer)

            elif tana == 'ABU2' and answer == 'f3':
                wind_l1 = arg_extra['wind_l1']
                print(f'old left_new edge = {wind_l1:.2f}')
                fit3 = get_type_input('new left_new edge: ', float)
                while fit3 >= arg_extra['wind_r1']:
                    print('left edge >= right edge')
                    fit3 = get_type_input('new left_new edge: ', float)
                arg_extra['wind_l1'] = fit3
                refit(answer)

            elif tana == 'ABU2' and answer == 'f4':
                wind_r1 = arg_extra['wind_r1']
                print(f'old right_new edge = {wind_r1:.2f}')
                fit4 = get_type_input('new right_new edge: ', float)
                while fit4 <= arg_extra['wind_l1']:
                    print('right edge <= left edge')
                    fit4 = get_type_input('new right_new edge: ', float)
                arg_extra['wind_r1'] = fit4
                refit(answer)

            elif answer == 'wa':
                wv_shift = get_type_input('new wv shift: ', float)
                wvl = wvl - wv_shift
                if cfg.type_norm == 2:              # FIX (1.9.3): as for the local RV correction
                    flux = normalize_again()
                refit(answer)

            elif answer == 'res' and (tana.startswith(ABU_KEYS) or tana == 'ROTAT'):
                print(f'old res = {resol}')
                resol_new = get_type_input('new res: ', int, lambda v: v > 0, 'The resolution must be positive.')
                resol = confirm_resolution_change(resol, resol_new)
                param1['res'] = resol
                if tana.startswith(ABU_KEYS) and cfg.grid == 'y':
                    # FIX: the confirmed resolution (before: resol_new, also when the change was cancelled)
                    wl_syn, fl_syn_br, _ = readsyn(sss, resol, line)
                elif tana.startswith(ABU_KEYS) and cfg.grid == 'n':
                    fl_syn_br, res_obs = convolve_gauss(wl_syn, fl_syn_nb, resol, fwhm_obs, line, fit1, fit2, tana, answer)
                # ROTAT: the resolution is passed to the fit directly
                refit(answer)

            elif answer == 'dw' and cfg.type_norm == 2:
                # FIX: only the number of a window shown in the plot (before, 0 deleted the last window
                # and a number too large stopped salvador); at least 2 windows are needed by NORM = 2
                if len(wv_left) <= 2:
                    print('At least 2 continuum windows are needed: no window deleted.\n')
                    continue
                wtd = get_type_input(f'select window (1-{len(wv_left)}): ', int, lambda v: 1 <= v <= len(wv_left),
                                     f'Insert the number of a window, from 1 to {len(wv_left)}.')
                wv_left = np.delete(wv_left, wtd - 1)
                wv_right = np.delete(wv_right, wtd - 1)

                flux = normalize_again()            # FIX (1.9.3): also with the factor of the command c (before, lost)
                refit(answer)

            elif answer == 'aw' and cfg.type_norm == 2:
                new_wv_left = get_type_input('new left window: ', float)
                new_wv_right = get_type_input('new right window: ', float, lambda v: v > new_wv_left,
                                              'The right edge must be larger than the left edge.')

                new_left, new_right = find_clipped_regions([new_wv_left], [new_wv_right], wvl, flux_orig)
                if len(new_left) == 0:
                    print('No pixels of the spectrum in this window: not added.\n')
                    continue
                # FIX (1.9.3): in order, and merged with the windows it overlaps. Before, a window already present
                # stopped the analysis of the line with an error
                wv_left, wv_right = merge_windows(np.append(wv_left, new_left), np.append(wv_right, new_right))
                flux = normalize_again()
                refit(answer)

            elif answer in ['aw', 'dw'] and cfg.type_norm != 2:
                print('Option valid only for NORM = 2 \n')

            elif answer in ['f3', 'f4'] and tana != 'ABU2':
                print('Option valid only with ABU2 \n')

            elif answer == 'f' and cfg.grid == 'y':
                print('Working on a grid. Cannot call k2!!! \n')

            elif answer == 'f' and cfg.grid == 'n' and tana != 'ROTAT':
                # new synthetic beyond the edge of the grid where the chi2 decreases, as in the automatic
                # mode (same helper: steps of 0.2 dex, or the ratios of the search for ISOR)
                direction = _direction_of_minimum(chi)

                if direction is None:
                    # the minimum is already inside the grid: no new synthetic (before, one was computed and not used)
                    print('The chi2 minimum is already inside the grid: no new synthetic spectrum needed.\n')
                elif at_last_ratio(direction):
                    print('Only one of the two isotopes in the last synthetic: no new synthetic spectrum.\n')
                else:
                    abu, delta_arr, fl_syn_br, wl_syn, fl_syn_nb = _update_grid_step(direction, abu, delta_arr, fl_syn_br, param1, window, resol, tana, fl_syn_nb=fl_syn_nb)
                refit(answer)

            elif answer == 'i':
                # FIX: the spectrum as at the first fit: normalized and with the local RV correction
                resol, wvl, flux = resol_orig, np.copy(wvl_init), np.copy(flux_init)
                fit1, fit2, wv_left, wv_right, abu = fit1_orig, fit2_orig, wv_left_orig, wv_right_orig, abu_orig
                delta_arr = delta_arr_orig
                arg_extra = kwargs.copy()
                param1['res'] = resol
                cont_factor = 1.0

                if tana.startswith(ABU_KEYS) and cfg.grid == 'y':
                    wl_syn, fl_syn_br, _ = readsyn(sss, resol, line)
                elif tana.startswith(ABU_KEYS) and cfg.grid == 'n':
                    fl_syn_nb, fl_syn_br, wl_syn = fl_syn_nb_orig, fl_syn_br_orig, wl_syn_orig
                refit(answer)

            elif answer == 'y':
                refit(answer)
                limit = classify_isor()             # NEW (1.8.0)
                plotter.close()
                if tana.startswith(ABU_KEYS):
                    ew_k2, EP, loggf, slope, abu_err_mc = final_ew_and_mc()
                    if limit != 'D':
                        abu_err_mc = 99.99          # no error for a limit
                break

            elif answer in ['r', 'e']:
                plotter.close()
                abu_fin, abu0, abu_err_mc, EP, loggf, ew_k2, slope = 99.99, 99.99, 99.99, 99.999, 99.999, 99.99, 99.999
                break

        if answer in ['y', 'r'] and save_flag == 'y':
            save_line_plot()

        if tana.startswith(ABU_KEYS):
            return abundance_result(answer, ew_k2, EP, loggf, slope, abu_err_mc, limit if answer == 'y' else 'D')
        elif tana == 'ROTAT':
            # result of the LAST fit, error from the Monte Carlo; 99.99 if rejected (r)
            return rotation_result(answer)


    ### AUTOMATIC MODE
    elif cfg.inter == 'n' and cfg.grid == 'n' and tana == 'ROTAT':
        if save_flag == 'y':
            save_line_plot()
        return rotation_result('y')

    elif cfg.inter == 'n' and cfg.grid == 'y' and tana.startswith(ABU_KEYS):    # FIX: ISOR was missing (function returned None)
        # CHECK: with the chi2 minimum at the first or last abundance of the grid, the real minimum
        # may be outside the grid: the line is rejected, as 'Out of limit' in the automatic mode with K2
        if _at_grid_edge(abu_fin, abu, chi, tana):
            plot_data.update({"abu_fin": 99.99})
            show(plot_data)
            if save_flag == 'y':
                save_line_plot()
            print('---')
            print(f'Minimum of the chi2 at the edge of the grid of synthetic spectra ({abu[0]:.2f} - {abu[-1]:.2f}): line rejected\n')
            return _rejected_result()
        if save_flag == 'y':
            save_line_plot()
        ew_k2, EP, loggf, slope, abu_err_mc = final_ew_and_mc()
        return abundance_result('y', ew_k2, EP, loggf, slope, abu_err_mc)

    elif cfg.inter =='n' and cfg.grid == 'n' and tana.startswith(ABU_KEYS):
        iterations = 0
        answer = 'rrr'

        skip_loop = False       # ISOR: True if the best fit has only one of the two isotopes

        # FIX (1.9.1): the abundances up to LIMIT_ABU from the initial one, on both sides. Before, a number of
        # steps (limit_iter): a search started on the wrong side of the initial
        # abundance stopped 1.2 dex before the limit
        # ISOR: all the ratios of the search (1.9.3)
        limit_iter = 2 * len(ISOR_RATIOS) if tana == 'ISOR' else 10 * cfg.limit_abu     # (never reached by a search on one side)

        for _ in range(2):          # once more if AUTO_RES goes back to the input resolution (1.9.3)
            while iterations < limit_iter and not skip_loop:
                direction_to_shift = _direction_of_minimum(chi)

                # If the minimum is in the middle, we have converged.
                if direction_to_shift is None:
                    break
                # ISOR: only one of the two isotopes: the final fit gives a limit (classify_isor)
                if at_last_ratio(direction_to_shift):
                    skip_loop = True
                    break
                if tana != 'ISOR' and (delta_arr[-1] if direction_to_shift == 'up' else -delta_arr[0]) > (
                        cfg.limit_abu + (delta if direction_to_shift == 'up' else -delta) - 0.1):
                    break

                abu, delta_arr, fl_syn_br, wl_syn, fl_syn_nb = _update_grid_step(
                    direction_to_shift, abu, delta_arr, fl_syn_br, param1, window, resol, tana, fl_syn_nb=fl_syn_nb)

                # Recalculate chi-squared with the new grid
                refit(answer)

                iterations += 1

            if not keep_better_resolution():
                break
            iterations, skip_loop = 0, False
            refit(answer)

        # --- Final Return Block (handles both convergence and limit reached) ---
        # FIX: decide on convergence, not on the iteration counter. Before, a line whose chi2
        # minimum became bracketed exactly at the last allowed step was flagged as out of limit.
        converged = skip_loop or _direction_of_minimum(chi) is None
        if not converged:
            plot_data.update({"abu_fin": 99.99})
            show(plot_data)
            if save_flag == 'y':
                save_line_plot()

            print('---')
            print(f'Line {line:.3f}: out of limit of calculation (no chi2 minimum within {cfg.limit_abu} dex of the starting abundance, LIMIT_ABU)\n')
            return _rejected_result()
        else:
            # final fit (with the synthetics at +-0.2 dex from the best fit for the plot)
            refit('y')
            limit = classify_isor()                 # NEW (1.8.0)
            if skip_loop and limit == 'D':
                # (1.9.3) the best fit has only one of the two isotopes, but there is no limit (ISOR_NSIG = 0, or no
                # sensitivity): the ratio of the last synthetic is not a measurement
                plot_data.update({"abu_fin": 99.99, "isor_label": f"ISOR ({elem}): rejected"})
                show(plot_data)
                if save_flag == 'y':
                    save_line_plot()
                print(f'Line {line:.3f}: only one of the two isotopes in the best fit, and no limit: line rejected\n')
                return _rejected_result()
            if save_flag == 'y':
                save_line_plot()
            ew_k2, EP, loggf, slope, abu_err_mc = final_ew_and_mc()
            if limit != 'D':
                abu_err_mc = 99.99                  # no error for a limit
            return abundance_result('y', ew_k2, EP, loggf, slope, abu_err_mc, limit)

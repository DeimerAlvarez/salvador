"""The salvador command: abundance analysis of the stars of input.salvador.

Run it in the folder with input.salvador (and the files it names): for every star the lines of
its linelist are analysed (in parallel with NPROC > 1), the results are written to <star>.fit,
<star>_isor.fit, <star>_rot.fit and abundance_final*.txt, and the plots to <star>.pdf.
This is the former salvador.py: same steps, same order, same output files.
"""
import argparse
import importlib.metadata
import multiprocessing
import os
import re
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
from pypdf import PdfWriter

from . import __version__
from .config import WORK_DIR, c, cfg, configure_warnings, path_tmp, patterns_to_delete, plt, select_backend
from .elements import abundance_variation, define_abu0, get_element_symbol, solar_table_path, strip_ion, symbol_map
from .fitting import isor_text
from .fit_files import (FIT_COLS, add_errors_to_file, append_flag_column, check_if_has_data, count_header_cols,
                        fit_file_header, read_fit_file)
from .k2_interface import K2_FORMAT_MESSAGE, K2FormatError, autok, check_k2_linelist, check_synth_out_linelists, cleanup_linelist_cut
from .line_analysis import ABU_KEYS, measure_line
from .normalization import CONT_FAR, find_clipped_regions, load_cw_regions
from .parallel import cleanup_parallel_work, ensure_models, init_parallel_worker, parallel_available
from .plotting import fe_diagnostic_plot
from .rotation import check_rotat_settings
from .spectra_io import cleaning_tmp_files, model_name_codes, read_spec, select_grid_synthetics
from .summary import (FLAG_ISOR_LL, FLAG_ISOR_UL, FLAG_Q, FLAG_SIGMA, FLAG_SLOPE, SATURATION_SLOPE, describe_ew_selection,
                      ew_selection_flag, extract_abu_isor, isor_star_ratio, line_errors, q_available, reduced_ew, saturation_check, sigma_available, slope_available,
                      species_rejected_by_fit_quality, star_abundance_rows, use_saturated_species)

###
### ANALYSIS OF ONE LINE
###
### analyse_line computes everything for one line (nominal fit and parameter-error fits) and
### returns the results without writing files; write_line_result writes them, always in the
### order of the linelist. With NPROC > 1 analyse_line runs in parallel worker processes.
STAR = {}       # star-level data, filled for each star in the main loop
curr_path = Path.cwd()  # working directory of the run (set by run())
start_time = time.time()    # start of the run (set by run()): only newer temporary files are deleted
MAX_FAILURES = 3    # the run stops after this number of lines in a row stopped by an error
Q_WARN = 5.0        # NEW (1.6.0): a warning for the lines used with a fit-quality ratio Q above this
OUTPUTS = set()     # names of the results of the run, never deleted with the temporary files (set by run())


def analyse_line(task):
    """Analysis of one line (see _analyse_line). NEW: an unexpected error stops only this line,
    which is skipped with a message (before, it stopped the whole run, with all the stars); the
    run stops after MAX_FAILURES lines in a row stopped by an error (see run)."""
    try:
        return _analyse_line(task)
    except K2FormatError:      # K2 without the COG slope: the whole run stops (see main)
        raise
    except Exception as e:     # noqa: BLE001 -- any error of one line; KeyboardInterrupt still stops
        line = float(task[1])
        print(f'---\nLine {line:.3f}: the analysis stopped with an error ({type(e).__name__}: {e})')
        traceback.print_exc(file=sys.stdout)
        plt.close('all')
        return {'line': line, 'nelem': task[2], 'tana': task[0], 'elem': get_element_symbol(task[2], symbol_map),
                'skipped': True, 'failed': True, 'reason': f'error ({type(e).__name__}: {e})',
                'flag': 0, 'errors': None, 'Abu': 99.99}


def _norm2_window_warning(line: float, w_left: np.ndarray, w_right: np.ndarray) -> None:
    """NORM = 2: warn when all the continuum windows within +-50 A are on one side of the line,
    so that the continuum at the line is extrapolated; NEW (1.9.3) also when the nearest window is farther than
    CONT_FAR from the line."""
    if len(w_left) == 0:
        return
    for side, present in (('left', np.any(np.asarray(w_left) < line)), ('right', np.any(np.asarray(w_right) > line))):
        if not present:
            print(f'WARNING: line {line:.3f}: no continuum window within 50 A on the {side} side of the line: '
                  f'the continuum at the line is extrapolated')
    left, right = np.asarray(w_left, dtype=float), np.asarray(w_right, dtype=float)
    nearest = float(np.min(np.maximum(np.maximum(left - line, line - right), 0.0)))
    if nearest > CONT_FAR:
        print(f'WARNING: line {line:.3f}: the nearest continuum window is {nearest:.0f} A away: the continuum at the line is uncertain '
              f'(add windows near the line)')


def _analyse_line(task):
    """Analysis of one line of the linelist: nominal fit (measure_line) and, if the star has the
    parameter errors, the fits with Teff + dTeff, logg + dlogg and vt + dvt (EW > 50 mA).
    Returns a dictionary with the results; writes nothing (see write_line_result), so it can run in
    parallel workers."""
    tana, line, nelem, res, wv_l, wv_r, delta, ct_elem = task
    S = STAR
    wv, fl = S['wv'], S['fl']
    teff, logg, met, alpha, vt = S['teff'], S['logg'], S['met'], S['alpha'], S['vt']
    abu_var, name_star = S['abu_var'], S['name_star']
    T_err, g_err, v_err = S['T_err'], S['g_err'], S['v_err']
    elem = get_element_symbol(nelem, symbol_map)
    rec = {'line': line, 'nelem': nelem, 'tana': tana, 'elem': elem, 'skipped': False,
           'flag': 0, 'errors': None, 'Abu': 99.99}

    # CHECK: lines that cannot be analysed are skipped with a message (before: a crash later on)
    valid_keys = ABU_KEYS + ('ROTAT',)
    if tana not in valid_keys:
        reason = f"unknown keyword '{tana}' (valid: {', '.join(valid_keys)})"
    elif elem is None:
        reason = f'element code {nelem:.2f} not in solar_abu.txt'
    elif tana == 'ROTAT' and cfg.grid == 'y':
        reason = 'ROTAT needs synthetics from K2: not available with PATH_SYN (grid mode)'
    elif res <= 0:
        reason = 'the resolution (fourth column of the linelist) must be a positive number'
    elif tana == 'ABU2' and not any(float(entry[1]) == line for entry in S['edges_abu2']):
        reason = 'ABU2 needs 9 columns (the second pair of edges)'
    elif tana == 'ISOR' and delta <= 0:       # CHECK (1.9.3): before, K2 ignored the row of the ratio
        reason = f'the starting isotopic ratio (last column of the linelist) must be positive (found {delta:g})'
    else:
        reason = None
    if reason:
        print(f'---\nLine {line:.3f} skipped: {reason}')
        rec.update(skipped=True, reason=reason)
        return rec

    if cfg.type_norm == 2:
        mask = (S['w1_star'] >= line - 50) & (S['w1_star'] <= line + 50)
        w1, w2 = S['w1_star'][mask], S['w2_star'][mask]
        # FIX (1.9.1): before, the line was measured on the spectrum as it was, not normalized (in the
        # interactive mode the windows can be added)
        if len(w1) < 2 and cfg.inter == 'n':
            reason = f'NORM = 2 needs at least 2 continuum windows within 50 A of the line ({len(w1)} found)'
            print(f'---\nLine {line:.3f} skipped: {reason}')
            rec.update(skipped=True, reason=reason)
            return rec

        mask = (wv >= line - 50) & (wv <= line + 50)
        wave, flux = wv, fl
        _norm2_window_warning(line, w1, w2)

    elif cfg.type_norm == 1:
        w1, w2 = 0, 0
        mask = (wv >= line - 50) & (wv <= line + 50)
        wave, flux = wv[mask], fl[mask]

    elif cfg.type_norm == 0:
        w1, w2 = 0, 0
        wave, flux = wv, fl

    elif cfg.type_norm == 3:    #normalization for specific regions. Work on it
        w1, w2 = 0, 0
        mask = (wv >= line - 50) & (wv <= line + 50)
        wave, flux = wv[mask], fl[mask]

    # CALCULATION OF EDGES
    N_sig = 3
    fwhm = line / res
    sigma = fwhm / 2.35
    wind_left = line - N_sig*sigma
    wind_right = line + N_sig*sigma

    wind_l, wind_r = (wv_l, wv_r) if wv_l and wv_r else (wind_left, wind_right)

    ###
    arg_extra = {}

    if tana == 'ABU2':
        wind_l, wind_r = wv_l, wv_r

        wv_l1, wv_r1 = None, None
        # FIX (1.9.3): of the first row with this wavelength, the one analysed (before, of the last one)
        edges = [entry for entry in S['edges_abu2'] if entry[0] == 'ABU2' and float(entry[1]) == line][:1]
        for entry in edges:
            wv_r1 = float(entry[-1])
            wv_l1 = float(entry[-2])

        arg_extra['wind_l1'] = wv_l1
        arg_extra['wind_r1'] = wv_r1

    elif tana == 'ROTAT':
        # optional columns of the linelist: initial absolute abundance, +- range of the abundance,
        # minimum and maximum rotation. Without them the input.salvador values (or defaults) are used.
        for entry in [r for r in S['rows_rotat'] if float(r[1]) == line][:1]:
            arg_extra['abu_init'] = float(entry[-4])
            arg_extra['abu_span'] = float(entry[-3])
            arg_extra['rot_min'] = float(entry[-2])
            arg_extra['rot_max'] = float(entry[-1])

    # CHECK (1.9.1): a line in a gap of the spectrum is skipped (before, its synthetics were computed and
    # the result was 99.99 with the flag -3, without the reason)
    regions = [(wind_l, wind_r)] + ([(arg_extra['wind_l1'], arg_extra['wind_r1'])] if tana == 'ABU2' else [])
    if not any(np.any((wave >= left) & (wave <= right)) for left, right in regions):
        reason = f'no pixels of the spectrum in the fit region {wind_l:.3f}-{wind_r:.3f} A'
        print(f'---\nLine {line:.3f} skipped: {reason}')
        rec.update(skipped=True, reason=reason)
        return rec

    # SYNTHETIC
    if cfg.grid == 'y':
        # FIX: exact match of Teff, logg, vt, [M/H], alpha and element; one wavelength range
        names_syn, abu_syn, why = select_grid_synthetics(S['names_syn_all'], model_name_codes(teff, logg, vt, met, alpha),
                                                         strip_ion(elem), line)
        if why:
            print('---')
            print(f"No synthetic spectra for line {line}: {why}")
            rec.update(skipped=True, reason=f'grid: {why}')
            return rec

    elif cfg.grid == 'n':
        names_syn = np.array(['aaa', 'bbb'])
        abu_syn = np.array([0.0, 1.0])

    print('')
    print('------------------------------------------')
    print('LINE = %.3f [A] --- ' % (line), 'ELEM: ', elem)
    print('')

    ###
    param_kur3 = {'teff': teff, 'logg': logg, 'met': met, 'alpha': alpha, 'vt': vt, 'res': res,
    'line': line, 'nelem': nelem, 'abu_var': abu_var, 'delta': delta, 'tana': tana}

    wave_cen = np.round((np.min(wave) + np.max(wave)) / 2, 3)
    abu0_fix = define_abu0(26, alpha, met, 0.0, 'Fe')
    fixed_params = {'teff': teff, 'logg': logg, 'met': met, 'alpha': alpha, 'vt': vt, 'res': res,
    'line': wave_cen, 'nelem': '26', 'abu_var': abu_var, 'delta': 0.0, 'tana': 'ABU', 'abu0': abu0_fix}

    ####################   ABUNDANCE DETERMINATION   ####################
    results = measure_line(wave, flux, names_syn, wind_l, wind_r, elem, param_kur3, name_star, abu_syn, w1, w2, ct_elem, fixed_params, **arg_extra)
    #####################################################################

    ans = results['answer']
    rec['ans'] = ans
    if ans in ['y', 'r'] and not tana.startswith('ROTAT'):
        Abu = results['abu_fin']
        ew =  results['ew_k2']
        emc = results['abu_err_mc']
        abu0 = results['abu0']
        EP = results['EP']
        loggf = results['loggf']
        slope = results.get('slope', 99.999)
        sigma_fit = results.get('sigma_fit', 99.999)
        q_fit = results.get('q_fit', 99.99)
        # FIX (1.9.3): a line that is not in the linelists of K2 (wrong wavelength or element) is rejected. Before, the abundance of
        # whatever is in the fit region was used, without the selections, which need the EW
        if Abu != 99.99 and ans == 'y' and cfg.grid == 'n' and tana in ('ABU', 'ABU_GF', 'ABUF') and (ew == 99.99 or not np.isfinite(ew)):
            print(f'Line {line:.3f}: K2 gives no equivalent width for {elem} ({nelem:.2f}) at this wavelength: the line is not in the '
                  'linelists of linelist.xkur (wrong wavelength or element code?), or K2 failed (see above): line rejected (flag -3)')
            Abu = emc = 99.99
        rec.update(Abu=Abu, ew=ew, emc=emc, EP=EP, loggf=loggf, slope=slope, sigma_fit=sigma_fit, q_fit=q_fit,
                   ewr=reduced_ew(ew, line), isor_x=results.get('isor_x', np.nan), isor_ex=results.get('isor_ex', np.nan))

        # NEW (1.4.0): selection by the strength of the line: EWR_MIN and EWR_MAX (EWR_MAX_DEFAULT
        # for the very strong lines when EWR_MAX is not given, flag -1), the sensitivity of the
        # profile to the abundance (NEW: SIGMA_FIT_MAX, flag -5) and, if given, the slope of the
        # curve of growth (COG_SLOPE_MIN, flag -4). NEW (1.6.0): the quality of the fit (Q_MAX, flag
        # -6), after the EWR
        if Abu != 99.99 and not tana.startswith(('ROTAT', 'MOLEC', 'ABU2', 'ISOR')):
            ewr_min, ewr_max, slope_min = cfg.ew_selection()
            sigma_max, q_max = cfg.sigma_selection(), cfg.q_selection()
            flag_ew = ew_selection_flag(ew, line, slope, ewr_min, ewr_max, slope_min, sigma_fit, sigma_max, q_fit, q_max)
            if flag_ew:
                rec['flag'] = flag_ew
            if flag_ew == FLAG_Q:
                print(f'Line {line:.3f}: the best fit does not reproduce the profile (Q = {q_fit:.2f} > Q_MAX = {q_max:.2f}; '
                      'blend, bad pixels, normalization or wavelength shift? see the plot): not used for the abundances (flag -6)')
            elif q_available(q_fit) and q_fit > Q_WARN:
                print(f'Warning: line {line:.3f}: the best fit does not reproduce the profile (Q = {q_fit:.2f}): see the plot')
            if flag_ew == FLAG_SIGMA:
                print(f'Line {line:.3f}: error from the noise of the profile {sigma_fit:.3f} > SIGMA_FIT_MAX = {sigma_max:g} dex: '
                      'not used for the abundances (flag -5)')
            if sigma_max is not None and not sigma_available(sigma_fit):
                print(f'Note: line {line:.3f}: no error from the noise of the profile (SNR not measured): SIGMA_FIT_MAX not used for this line')
            if flag_ew == FLAG_SLOPE:
                print(f'Line {line:.3f}: COG slope {slope:.3f} < COG_SLOPE_MIN = {slope_min:.2f}: not used for the abundances (flag -4)')
            if slope_min is not None and ew != 99.99 and not slope_available(slope):
                print(f'Note: line {line:.3f}: K2 gave no COG slope (EW = 0 at A +- 0.1 dex): only the EWR limits are used for this line')

        if Abu != 99.99 and not (cfg.ep_min <= EP <= cfg.ep_max) and EP != 99.999 and not tana.startswith(('ROTAT', 'MOLEC', 'ABU2', 'ISOR')):
            rec['flag'] = -2

        # NEW (1.8.0): ISOR limits (fitting.isor_limit). CHANGED (1.9.0): their fraction of the minor isotope is
        # used for the ratio of the star (summary.isor_star_ratio), with its parameter errors
        if tana == 'ISOR' and results.get('limit', 'D') != 'D':
            rec['flag'] = FLAG_ISOR_LL if results['limit'] == 'LL' else FLAG_ISOR_UL

        if Abu == 99.99:    # FIX: also ISOR (before, a rejected ISOR line kept flag 0)
            rec['flag'] = -3

    elif ans in ['y', 'r'] and tana == 'ROTAT':
        rec.update(rotat=results['rot_fin'], err_rot=results['abu_err_mc'],
                   abu_rot=results['abu_rot'], err_abu_rot=results['err_abu_rot'],
                   vmac=results['vmac'], err_rot_vmac=results['err_rot_vmac'], limit=results['limit'])
        return rec      # no parameter errors for ROTAT (before, this case stopped with an error)

    elif ans == 'e':
        return rec

    ### errors due to the parameters: each parameter is varied by its error (vt only for EW > 50 mA)
    if T_err is not None and ans == 'r':
        # FIX: a line rejected in the interactive mode has the 3 error columns too (99.99), so all the
        # rows of the .fit file have the same columns (before, salvador-merge could not read them)
        rec['errors'] = (99.99, 99.99, 99.99)

    elif T_err is not None and tana == 'ISOR' and cfg.grid == 'n':
        # NEW (1.9.0): changes of the fraction of the minor isotope, also for the limits (nan: not available)
        def fraction_change(label: str, teff_p: float, logg_p: float, vt_p: float, step: float) -> float:
            if not np.isfinite(rec['isor_ex']) or step == 0:
                return 0.0 if np.isfinite(rec['isor_ex']) else np.nan
            param_p = {**param_kur3, 'teff': teff_p, 'logg': logg_p, 'vt': vt_p, 'delta': delta}
            print(f'Fraction of the minor isotope with {label}')
            try:
                return measure_line(wave, flux, names_syn, wind_l, wind_r, elem, param_p, name_star, abu_syn, w1, w2, ct_elem, fixed_params,
                                    **arg_extra, save_plot=False, isor_ratio=results['isor_best'])['isor_x'] - rec['isor_x']
            except Exception as e:     # noqa: BLE001 -- only this error is lost, not the line
                print(f'---\nThe fit with {label} stopped with an error ({type(e).__name__}: {e}): error not available\n')
                return np.nan

        rec['errors'] = (fraction_change(f'Teff + {T_err:.0f} K', int(teff + T_err), logg, vt, T_err),
                         fraction_change(f'logg + {g_err:.2f}', teff, float(logg + g_err), vt, g_err),
                         fraction_change(f'vt + {v_err:.2f}', teff, logg, float(vt + v_err), v_err))

    elif T_err is not None:
        # the reruns start from the final abundance: delta is its variation with respect to the
        # abundance of the model atmosphere. FIX: abu0 includes the initial variation of the linelist,
        # which abundance_variation adds back (as for the best fit in fitting.abu_determination).
        # Before (Abu - abu0), a line with an initial variation (e.g. +3 dex for a Li-rich star)
        # restarted from the model abundance + (Abu - abu0), 3 dex below Abu, and its errors were 99.99.
        if tana != 'ISOR':
            delta = abundance_variation(Abu, abu0, delta)
        elif tana == 'ISOR':
            delta = Abu

        def perturbed_fit(label: str, teff_p: float, logg_p: float, vt_p: float, message: str) -> float:
            """Result of the line with one parameter changed; 99.99 if it cannot be measured.
            NEW: in grid mode the synthetics with the changed parameter are taken from the grid
            (before, the nominal ones were used again, so the errors were always 0.00)."""
            param_p = {'teff': teff_p, 'logg': logg_p, 'met': met, 'alpha': alpha, 'vt': vt_p, 'res': res,
                       'line': line, 'nelem': nelem, 'abu_var': abu_var, 'delta': delta, 'tana': tana}
            names_p, abu_p = names_syn, abu_syn
            if cfg.grid == 'y':
                names_p, abu_p, why = select_grid_synthetics(S['names_syn_all'], model_name_codes(teff_p, logg_p, vt_p, met, alpha),
                                                             strip_ion(elem), line)
                if why:
                    print(f'---\nGrid ({label}): {why}: error set to 99.99\n')
                    return 99.99
            print(message)
            try:
                # FIX (1.9.1): res_fit = the resolution of the nominal fit (AUTO_RES), see measure_line
                return measure_line(wave, flux, names_p, wind_l, wind_r, elem, param_p, name_star, abu_p, w1, w2, ct_elem,
                                    fixed_params, **arg_extra, save_plot=False, res_fit=param_kur3['res'])['abu_fin']
            except Exception as e:     # noqa: BLE001 -- only this error is lost, not the line
                print(f'---\nThe fit with {label} stopped with an error ({type(e).__name__}: {e}): error set to 99.99\n')
                return 99.99

        # NEW (1.4.0): also for the lines rejected by the COG slope (flag -4): they are used for the
        # species without other lines (see summary.use_saturated_species), and for the others the
        # errors show their sensitivity to the parameters
        computed = rec['flag'] in (0, FLAG_SLOPE)

        ### +T_eff
        Abu_pT = Abu
        if Abu != 99.99 and T_err != 0 and computed:
            Abu_pT = perturbed_fit(f'Teff + {T_err:.0f} K', int(teff + T_err), logg, vt,
                                   f"Variation of Teff: \u0394T = {T_err:.0f} [K] \n")

        ### +logg: NEW (1.2.0) for every line (before: only ionized species, MOLEC, ABU2 and ISOR)
        Abu_pg = Abu
        if Abu != 99.99 and g_err != 0 and computed:
            Abu_pg = perturbed_fit(f'logg + {g_err:.2f}', teff, float(logg + g_err), vt,
                                   '---\nVariation of logg: \u0394logg = %.2f [dex] \n' % (g_err))

        ### +vt
        Abu_pv = Abu
        if ew > 50 and Abu!=99.99 and v_err != 0 and computed:
            Abu_pv = perturbed_fit(f'vt + {v_err:.2f}', teff, logg, float(vt + v_err),
                                   '---\nVariation of v_t: \u0394vt = %.2f [km/s] \n' % (v_err))

        ### FIX: signed differences (result with the parameter increased - nominal result), so that the
        ### errors of [X/Fe] can take into account species that change in the opposite way to Fe I
        ### (before: absolute values). 99.99 if the changed fit could not be measured.
        def signed_delta(abu_p: float) -> float:
            """abu_p - Abu rounded to 0.01 (+ 0.0: no '-0.00' in the files), or 99.99."""
            return round(float(abu_p - Abu), 2) + 0.0 if abu_p != 99.99 else 99.99

        rec['errors'] = (signed_delta(Abu_pT), signed_delta(Abu_pg), signed_delta(Abu_pv))

    return rec


def print_saturation_check(name_star, nelem, abu, slope, flag_line) -> None:
    """NEW: for Fe I, mean abundance of the saturated lines (COG slope < SATURATION_SLOPE) minus
    that of the other usable lines (flag 0 or -4, before the sigma-clipping), with its error (see
    summary.saturation_check). Printed only with at least two lines in each group."""
    usable = (np.asarray(nelem, dtype=float) == 26.00) & np.isin(flag_line, (0, FLAG_SLOPE))
    check = saturation_check(np.asarray(abu, dtype=float)[usable], np.asarray(slope, dtype=float)[usable])
    if check is None:
        return
    n_sat, n_other, diff, err = check
    print(f'Check ({name_star}): Fe I lines with COG slope < {SATURATION_SLOPE:.2f} ({n_sat}) minus the others ({n_other}): '
          f'{diff:+.2f} +- {err:.2f} dex')
    if abs(diff) > 2 * err:
        print('  The saturated lines give a different abundance: check the microturbulence (a too high vt gives '
              'lower abundances from them) or use COG_SLOPE_MIN to reject them.')


def write_line_result(rec, abu_file, abu_file_isor, flags, kept):
    """Write the results of one line, exactly as the former loop did."""
    kept.append(not rec['skipped'])
    if rec['skipped']:
        return
    flags.append(rec['flag'])
    ans, tana, line, nelem = rec['ans'], rec['tana'], rec['line'], rec['nelem']
    name_star = STAR['name_star']

    if ans in ['y', 'r'] and not tana.startswith('ROTAT'):
        Abu, ew, EP, loggf, emc = rec['Abu'], rec['ew'], rec['EP'], rec['loggf'], rec['emc']
        if tana != 'ISOR':
            # NEW (1.4.0): EWR and SLOPE (slope of the curve of growth from K2) after EW
            # 1.5.0: SIGFIT (error of the abundance due to the noise of the profile) after SLOPE
            # NEW (1.6.0): QFIT (fit-quality ratio) after SIGFIT
            ewr, slope, sigma = rec.get('ewr', 99.99), rec.get('slope', 99.999), rec.get('sigma_fit', 99.999)
            q_fit = rec.get('q_fit', 99.99)
            ewr_txt = '99.99' if ewr == 99.99 else f"{ewr:.2f}"
            slope_txt = f"{slope:.3f}" if slope_available(slope) else '99.999'
            sigma_txt = f"{sigma:.3f}" if sigma_available(sigma) else '99.999'
            q_txt = f"{q_fit:.2f}" if q_available(q_fit) else '99.99'
            with open(abu_file, 'a') as f:
                f.write(f"{name_star:<30}  {line:>8.3f}  {nelem:>5.2f}  {Abu:>5.2f}  {ew:>6.2f}  {ewr_txt:>6}  {slope_txt:>6}  "
                        f"{sigma_txt:>6}  {q_txt:>5}  {EP:>6.3f}  {loggf:>6.3f}  {emc:>5.2f}\n")
        elif tana == 'ISOR':
            with open(abu_file_isor, 'a') as f:
                f.write(f"{name_star:<30}  {line:>8.3f}  {nelem:>5.2f}  {_isor_txt(Abu, 5)}  {_isor_txt(emc, 5)}")
                f.write("\n" if cfg.grid == 'y' else f"  {_fraction_txt(rec['isor_x'])}  {_fraction_txt(rec['isor_ex'])}\n")   # 1.9.0

    elif ans in ['y', 'r'] and tana == 'ROTAT':
        # NEW: rotation results in their own file star_rot.fit (before, in star.fit, where the summary
        # read the rotation value as an abundance)
        abu_file_rot = name_star + '_rot.fit'
        if not os.path.exists(abu_file_rot):
            with open(abu_file_rot, 'w') as f:
                f.write('#   LIM = D (measurement), UL (upper limit), LL (lower limit: ROT = ROT_MAX)\n')
                f.write('#   VMAC = macroturbulence used in the fit [km/s]; eROTv = error of ROT due to the error of VMAC\n')
                f.write('#   (eROT: Monte Carlo error; for an upper limit ROT includes both)\n')
                f.write('#SPECTRUM                           LINE   ELEM    ROT   eROT  eROTv    ABU   eABU   VMAC  LIM\n')
        # rejected line (r): 99.99, as in the abundance files (with 0 decimals it would read 100)
        rot_txt = '99.99' if rec['rotat'] == 99.99 else f"{rec['rotat']:>5.0f}"
        # error of the rotation as an integer (km/s), rounded half up
        err_txt = '99.99' if rec['err_rot'] == 99.99 else f"{int(np.floor(rec['err_rot'] + 0.5)):>5d}"
        # absolute abundance of the rotation fit and its Monte Carlo error (0.00 if the abundance is fixed)
        err_vmac_txt = '99.99' if rec['err_rot_vmac'] == 99.99 else f"{rec['err_rot_vmac']:>5.1f}"
        abu_txt = f"{rec['abu_rot']:>5.2f}"
        err_abu_txt = f"{rec['err_abu_rot']:>5.2f}"
        with open(abu_file_rot, 'a') as f:
            f.write(f"{name_star:<30}  {line:>8.3f}  {nelem:>5.2f}  {rot_txt:>5}  {err_txt:>5}  {err_vmac_txt:>5}  {abu_txt:>5}  {err_abu_txt:>5}  "
                    f"{rec['vmac']:>5.1f}  {rec['limit']:>3}\n")

    elif ans == 'e':
        stop_run()

    if rec['errors'] is not None:
        delta_pT, delta_pg, delta_pv = rec['errors']
        new_headers = ["d_Teff", "d_logg", " d_vt"]
        # FIX: only in the file where this line was written (before: also the last row of the other file)
        if tana != 'ISOR':
            add_errors_to_file(abu_file, new_headers, len(FIT_COLS), f"{delta_pT:>5.2f}", f"{delta_pg:>5.2f}", f"{delta_pv:>5.2f}")
        elif cfg.grid == 'y':
            add_errors_to_file(abu_file_isor, new_headers, 5, _isor_txt(delta_pT, 6), _isor_txt(delta_pg, 5), _isor_txt(delta_pv, 4))
        else:       # NEW (1.9.0): changes of the fraction of the minor isotope (before: of the ratio)
            add_errors_to_file(abu_file_isor, ["dX_Teff", "dX_logg", "  dX_vt"], 7, *(_fraction_txt(d) for d in rec['errors']))


def stop_run(message: str | None = None) -> None:
    """Stop the run (exit command 'e', or too many errors): temporary files are removed."""
    cleaning_tmp_files(patterns_to_delete, directory=curr_path, newer_than=start_time, keep=OUTPUTS)
    cleanup_linelist_cut()
    if os.path.isdir(path_tmp):
        shutil.rmtree(path_tmp)
    sys.exit(message)


class FailureCounter:
    """Lines in a row stopped by an error: the run stops at MAX_FAILURES (most likely a problem
    of the installation or of the input files, e.g. K2 or linelist.xkur, that affects every line)."""

    def __init__(self) -> None:
        self.in_a_row = 0

    def update(self, rec: dict) -> None:
        """Count a failed line, reset at a line analysed; skipped lines change nothing."""
        if rec.get('failed'):
            self.in_a_row += 1
            if self.in_a_row >= MAX_FAILURES:
                stop_run(f'Error: {MAX_FAILURES} lines in a row stopped with an error: the run is stopped. '
                         'See the messages above (in parallel mode: the logs in salvador_work/); common causes: '
                         'K2 or the Kurucz codes, a wrong path in linelist.xkur, the input files.')
        elif not rec['skipped']:
            self.in_a_row = 0


def _plot_wavelength(filename: str) -> float:
    """Wavelength in the name of the plot of a line (line_<wavelength>.pdf), to sort the pages."""
    match = re.fullmatch(r'line_(.+)\.pdf', str(filename))
    try:
        return float(match[1]) if match else np.inf
    except ValueError:
        return np.inf


def _isor_txt(value: float, width: int) -> str:
    """An isotopic ratio or its error in the output files, or 99.99 (not measured). FIX: 99.99 was written with
    0 decimals, i.e. as 100, and a rejected line entered the mean isotopic ratio as 100. FIX (1.9.3): 2 decimals below 10
    (isor_text); before, always an integer: e.g. 6 +- 0 for 6.07 +- 0.21."""
    return f"{'99.99' if value == 99.99 else isor_text(value):>{width}}"


def _fraction_txt(value: float) -> str:
    """NEW (1.9.0): a fraction of the minor isotope of the _isor.fit file, 99.9999 if not available."""
    return f"{value:>7.4f}" if np.isfinite(value) else '99.9999'


def prepare_parallel_star(tasks):
    """Before starting the workers: compute the shared resources that workers would otherwise
    build at the same time: the model atmospheres and the NORM = 2 reference synthetic."""
    S = STAR
    models = [(S['teff'], S['logg'], S['met'], S['alpha'], S['vt'])]
    if S['T_err'] is not None:
        models += [(int(S['teff'] + S['T_err']), S['logg'], S['met'], S['alpha'], S['vt']),
                   (S['teff'], float(S['logg'] + S['g_err']), S['met'], S['alpha'], S['vt']),
                   (S['teff'], S['logg'], S['met'], S['alpha'], float(S['vt'] + S['v_err']))]
    if cfg.grid == 'n':     # FIX: with a grid (PATH_SYN) K2 is not needed (before: NPROC > 1 required K2)
        print('\nPreparing model atmospheres for the parallel analysis')
        ensure_models(models)

    if cfg.type_norm == 2 and cfg.grid == 'n':
        wv = S['wv']
        res0 = tasks[0][3]
        wave_cen = np.round((np.min(wv) + np.max(wv)) / 2, 3)
        abu0_fix = define_abu0(26, S['alpha'], S['met'], 0.0, 'Fe')
        fixed_params = {'teff': S['teff'], 'logg': S['logg'], 'met': S['met'], 'alpha': S['alpha'], 'vt': S['vt'], 'res': res0,
        'line': wave_cen, 'nelem': '26', 'abu_var': S['abu_var'], 'delta': 0.0, 'tana': 'ABU', 'abu0': abu0_fix}
        autok(fixed_params, 0.0, np.round(wv[-1] - wv[0], 3))


def run() -> None:
    """Analysis of all the stars of the input file (cfg.input_stars): the former main block of
    salvador.py, unchanged. The settings (cfg) must be loaded before (see main)."""
    global curr_path, start_time
    start_time = time.time()

    # CHECK: the file of the spectra (OBS) must exist (before: a Python traceback)
    if not os.path.isfile(cfg.input_stars):
        sys.exit(f'Error: OBS = {cfg.input_stars}: file not found in {Path.cwd()}')
    # CHECK: K2 is needed unless a grid of synthetics is used (before: 'k2.py: command not found'
    # and a confusing error at the first line)
    if cfg.grid == 'n' and shutil.which('k2.py') is None:
        sys.exit('Error: k2.py not found in PATH. salvador computes the synthetic spectra with K2: '
                 'install it and make sure k2.py is executable and in your PATH.')
    if cfg.grid == 'n':
        check_k2_linelist()
        check_synth_out_linelists()

    ### main block of analysis
    print("#########################################################")
    print("")
    print("   ####    #    #      #   #    #    ####    ###   ####  ")
    print("  #       # #   #      #   #   # #   #   #  #   #  #   # ")
    print("   ###   #   #  #      #   #  #   #  #   #  #   #  ####  ")
    print("      #  # # #  #       # #   # # #  #   #  #   #  #   # ")
    print("  ####   #   #  #####    #    #   #  ####    ###   #   # ")
    print("")
    print("#########################################################")

    print('')
    # NEW (1.4.0): how the lines are selected by their strength
    print('Selection of the lines: ' + describe_ew_selection(*cfg.ew_selection(), cfg.sigma_selection(), cfg.q_selection()))
    print('')

    ###
    with open('abundance_final.txt','w') as f:
        f.write('#STAR\t\t= name of the spectrum \n')
        f.write('#CODE\t\t= element code in kurucz format \n')
        f.write('#N_LIN\t\t= number of lines used to compute the mean \n')
        f.write('#ABU\t\t= abundance in the format [Fe/H] or [X/Fe] \n')
        f.write('#ERROR\t\t= total error of ABU. Sum in quadrature of of E_INT + E_PARAM \n')
        f.write('#E_INT\t\t= internal error. Sigma / sqrt(N_LIN), with Sigma at least that of Fe I for 2-3 lines, or MC error \n')
        f.write('#E_PARAM\t= atmospheric params error. Sum in quadrature of errors due to Teff, logg, and vt \n')
        f.write('#A_ABS\t\t= absolute abundance \n')
        f.write('#E_X/H\t\t= total error of abundance in [X/H] format. Sum in quadrature of of E_X/H_INT + E_X/H_PARAM \n')
        f.write('#E_X/H_INT\t= internal error. As E_INT \n')
        f.write('#E_X/H_PARAM\t= atmospheric params error. Sum in quadrature of error due to Teff, logg, and vt \n')
        f.write('#' + '-'*110 + '\n')
        f.write('#STAR                            CODE  N_LIN    ABU  ERROR  E_INT  E_PARAM     A_ABS   E_XH E_XH_INT E_XH_PARAM\n')

    ###
    with open('abundance_final_isor.txt','w') as f:
        f.write('#STAR\t\t= name of the spectrum \n')
        f.write('#CODE\t\t= element code in kurucz format \n')
        f.write('#N_LIN\t\t= number of lines used to compute the mean \n')
        f.write('#ISOR\t\t= isotopic ratio \n')
        f.write('#ERROR\t\t= total error of ISOR. Sum in quadrature of of E_INT + E_PARAM \n')
        f.write('#E_INT\t\t= internal error (scatter of the residuals of the fit and between the lines) \n')
        f.write('#E_PARAM\t= atmospheric params error. Sum in quadrature of error due to Teff, logg, and vt \n')
        f.write('#LIM\t\t= D (measured), LL (lower limit: minor isotope not detected), UL (upper limit: ratio below 1), \n')
        f.write('#\t\t  - (no line, or no constraint) \n')
        f.write('#X, E_X\t\t= fraction of the minor isotope, 1/(ISOR + 1): weighted mean of all the lines, and its total error \n')
        f.write('#' + '-'*110 + '\n')
        f.write('#STAR                            CODE  N_LIN   ISOR  ERROR  E_INT  E_PARAM  LIM        X      E_X\n')


    ### logs of the parallel workers of a previous run
    cleanup_parallel_work(keep_logs=False)

    ### READING THE LISTA STARS AND THE CORRESPONDING PARAMETERS FOR EACH STAR PRESENT IN THE LIST
    ID, ABU_FILES, LINELIST, CONT_WIND = np.genfromtxt(cfg.input_stars, comments='#', usecols=(0,7,8,9), dtype='str', unpack=True)
    TEFF, LOGG, MET, ALPHA, VT, RV = np.genfromtxt(cfg.input_stars, comments='#', usecols=(1,2,3,4,5,6), dtype='float', unpack=True)

    ### CHECK THAT ALL VARIABLES ARE ARRAYS (EVEN IF THE FILE HAS ONLY ONE ROW)
    arrays = [ID, ABU_FILES, LINELIST, CONT_WIND, TEFF, LOGG, MET, ALPHA, VT, RV]
    ID, ABU_FILES, LINELIST, CONT_WIND, TEFF, LOGG, MET, ALPHA, VT, RV = [np.atleast_1d(a) for a in arrays]

    curr_path = Path.cwd()

    ### SPEED: files that were re-read for every line are now read once
    with open(cfg.input_stars, "r") as f:
        # FIX (1.9.1): without the comments at the end of a row (before, counted as columns, so the parameter errors
        # of the star were not computed)
        stars_rows = [cols for cols in (row.split('#')[0].split() for row in f) if cols]

    # CHECK: a row with 11 or 12 columns silently had no parameter errors (they need 3 values)
    for _cols in stars_rows:
        if len(_cols) in (11, 12):
            print(f"WARNING ({cfg.input_stars}): star {_cols[0]} has {len(_cols)} columns: the errors on the parameters "
                  f"need 3 values (dTeff, dlogg, dvt, 13 columns in total), so they are NOT computed for this star")
        elif len(_cols) not in (10, 13):
            print(f"WARNING ({cfg.input_stars}): star {_cols[0]} has {len(_cols)} columns (expected 10, or 13 with the errors)")

    OUTPUTS.clear()
    OUTPUTS.update(Path(ids).stem + end for ids in ID for end in ('.fit', '_isor.fit', '_rot.fit', '.pdf'))
    # CHECK (1.9.1): before, silently
    for name, times in Counter(Path(ids).stem for ids in ID).items():
        if times > 1:
            print(f"WARNING ({cfg.input_stars}): {times} spectra with the name {name}: {name}.fit and {name}.pdf will have "
                  f"only the results of the last one")

    if cfg.grid == 'y':
        names_syn_all = np.genfromtxt(cfg.path_syn, comments='#', usecols=(0), dtype=None, encoding='utf-8', unpack=True)

    ###
    for ids, rv, cw, teff, logg, met, alpha, vt, linelist_file, abu_var, star_row in zip(ID, RV, CONT_WIND, TEFF, LOGG, MET, ALPHA, VT, LINELIST, ABU_FILES,
                                                                                         stars_rows):
        # CHECK: alpha is the K2 code of the alpha-enhancement (before: a crash in write_name_syn)
        if int(alpha) not in (1, 2, 3, 4, 5):
            print(f'Star {ids} skipped: alpha = {alpha} in {cfg.input_stars} must be 1-5 (K2 code of the alpha-enhancement)')
            continue
        # CHECK (1.9.1): before, the results were written over the spectrum
        if os.path.abspath(ids) == os.path.abspath(Path(ids).stem + '.fit'):
            print(f'Star {ids} skipped: the results would be written over the spectrum, in the same file: rename the spectrum (e.g. {Path(ids).stem}.txt)')
            continue
        if os.path.exists(path_tmp):
            shutil.rmtree(path_tmp)

        os.makedirs(path_tmp)


        plot_file = 'nomi_plot.txt'
        path_plot_file = path_tmp / plot_file
        path_plot_file.write_text('')

        ### reads the spectrum
        wv, fl = read_spec(ids)

        ### check if the spectrum is okay or not
        if wv is None or fl is None:
            print(f"Spectrum {ids} not read")
            continue

        ### correction for the radial velocity
        wv = wv / (1 + (rv / c))

        ### print of the info of the star under analysis
        print('########################################')
        print('OBSERVED SPECTRUM = ', ids)
        print('TEFF  = %.0f    [K]' % (teff))
        print('LOGG  = %.2f    [dex]' % (logg))
        print('VT    = %.2f    [km/s]' % (vt))
        print('START = %.2f [A]' % (wv[0]))
        print('END   = %.2f [A]' % (wv[-1]))
        print('------------------------------------------')

        ### READING LINELIST
        try:
            LINES, NELEM, WV_L, WV_R, DELTA = np.genfromtxt(linelist_file, comments='#', usecols=(1,2,4,5,6), dtype='float', unpack=True)
            RES = np.genfromtxt(linelist_file, comments='#', usecols=(3), dtype='float', unpack=True)
            T_ABU = np.genfromtxt(linelist_file, comments='#', usecols=(0), dtype='str', unpack=True)

            LINES = np.atleast_1d(LINES)
            NELEM = np.atleast_1d(NELEM)
            WV_L = np.atleast_1d(WV_L)
            WV_R = np.atleast_1d(WV_R)
            DELTA = np.atleast_1d(DELTA)
            # FIX (1.9.1): 45000.0 was read as -1, and the run stopped
            RES = np.array([int(r) if np.isfinite(r) else 0 for r in np.atleast_1d(RES)])
            T_ABU = np.atleast_1d(T_ABU)

            _, unique_indices = np.unique(LINES, return_index=True)
            # NEW: lines in order of wavelength (np.unique sorts), so the rows of the .fit files and
            # the pages of the PDF are in order of wavelength (before: in the order of the linelist)
            sorted_indices = unique_indices
            # CHECK: rows with the same wavelength as an earlier row are ignored (before: silently)
            for k in np.setdiff1d(np.arange(LINES.size), sorted_indices):
                print(f"WARNING ({linelist_file}): {T_ABU[k]} line {LINES[k]:.3f} has the same wavelength as an earlier row: ignored")

            LINES = LINES[sorted_indices]
            NELEM = NELEM[sorted_indices]
            WV_L = WV_L[sorted_indices]
            WV_R = WV_R[sorted_indices]
            DELTA = DELTA[sorted_indices]
            RES = RES[sorted_indices]
            T_ABU = T_ABU[sorted_indices]

        except FileNotFoundError:
            print(f"Linelist {linelist_file} does not exist")
            continue
        except ValueError as e:     # CHECK (1.9.1): before, a linelist without lines stopped the run
            print(f"Star {ids} skipped: linelist {linelist_file} without lines, or with a row that cannot be read ({e})")
            continue

        # NEW: ROTAT lines need the macroturbulence (ROT_VMAC): checked before any K2 call
        if np.any(T_ABU == 'ROTAT'):
            check_rotat_settings(teff, logg)

        ### exclusion of all the lines outside the spectrum
        index = (LINES >= min(wv)) & (LINES <= max(wv))
        lines_out = LINES[~index]
        T_ABU, LINES, NELEM, RES, WV_L, WV_R, DELTA = T_ABU[index], LINES[index], NELEM[index], RES[index], WV_L[index], WV_R[index], DELTA[index]
        if lines_out.size > 0:
            print("--- Lines excluded for being outside the spectral range ---")
            for line_val in lines_out:
                print(f"Line {line_val:.3f} outside the spectrum.")

        ### counting how many lines of each element are present. Needed for the MC. If for a given element there are less than 10 lines then the MC is computed
        counts = Counter(NELEM)
        COUNTS_ELEM = np.array([counts[c] for c in NELEM])

        ### CREATION OF FILE ABUNDANCES
        # FIX: name of the spectrum without folder and extension (before: the text before the
        # first dot, so './star.fits' or '../data/star.fits' gave '' and files named '.fit', '.pdf')
        name_star = Path(ids).stem

        abu_file = name_star+'.fit'
        with open(abu_file,'w') as f:
            f.write(fit_file_header(describe_ew_selection(*cfg.ew_selection(), cfg.sigma_selection(), cfg.q_selection())))

        # star_rot.fit is created at the first ROTAT line; remove the one of a previous run
        if os.path.exists(name_star + '_rot.fit'):
            os.remove(name_star + '_rot.fit')

        abu_file_isor = name_star+'_isor.fit'
        with open(abu_file_isor,'w') as f:
            f.write('#   FLAG =  1  (USED LINE)\n')
            f.write('#   FLAG =  0  (REJ. SIGMA-CLIPPING)\n')
            f.write('#   FLAG = -3  (REJ. ISOR, or a lower limit below 1)\n')
            # NEW (1.8.0): limits (ISOR_NSIG)
            f.write('#   FLAG = -7  (LOWER LIMIT: minor isotope not detected; ISOR = limit)\n')
            f.write('#   FLAG = -8  (UPPER LIMIT: lighter isotope not detected; ISOR = limit)\n')
            f.write('#' + '-'*39 + '\n')
            if cfg.grid == 'y':
                f.write('#SPECTRUM                           LINE   ELEM   ISOR    eMC\n')
            else:       # NEW (1.9.0)
                f.write('#   X = fraction of the minor (heavier) isotope, 1/(ratio + 1), and its error (used for the ratio of the star, also when\n')
                f.write('#       the line gives a limit); dX = its changes with the parameters; eISOR = eX / X^2; 99.9999 = not available\n')
                f.write('#SPECTRUM                           LINE   ELEM   ISOR  eISOR        X       eX\n')


        ### SPEED: per-star quantities, computed once instead of for every line ---------------
        # errors on the atmospheric parameters (rows with exactly 13 columns). FIX (1.9.1): of the row of the star
        # (before, for a spectrum present in more rows, those of the last one)
        T_err, g_err, v_err = None, None, None
        if len(star_row) == 13:
            T_err = int(float(star_row[-3]))   # FIX: '50.0' was a crash
            g_err = float(star_row[-2])
            v_err = float(star_row[-1])

        # ABU2 edges: linelist rows with exactly 9 columns
        with open(linelist_file, "r") as f:
            # FIX (1.9.1): without the comments at the end of a row (before, counted as columns: ABU2 lines
            # skipped, options of the ROTAT lines ignored)
            linelist_rows = [cols for cols in (line_row.split('#')[0].split() for line_row in f) if cols]
        # CHECK: columns of each row (7; 9 for ABU2 with the second pair of edges; 11 for ROTAT with options)
        for _cols in linelist_rows:
            _n, _key = len(_cols), _cols[0]
            if _key == 'ABU2' and _n != 9:
                print(f"WARNING ({linelist_file}): ABU2 line {_cols[1]} has {_n} columns: it needs 9 (the second pair of edges)")
            elif _n not in (7, 9, 11) or (_n == 9 and _key != 'ABU2') or (_n == 11 and _key != 'ROTAT'):
                print(f"WARNING ({linelist_file}): {_key} line {_cols[1]} has {_n} columns: the extra columns are ignored")
        edges_abu2 = [cols for cols in linelist_rows if len(cols) == 9]
        # ROTAT options: rows with 11 columns (abu_init, abu_span, rot_min, rot_max)
        rows_rotat = [cols for cols in linelist_rows if len(cols) == 11 and cols[0] == 'ROTAT']

        # continuum regions (NORM = 2): same file and same spectrum for every line, so the
        # sigma-clipping of all the regions is done once here; each line only selects +-50 A.
        if cfg.type_norm == 2:
            w1_star, w2_star = load_cw_regions(cw)
            w1_star, w2_star = find_clipped_regions(w1_star, w2_star, wv, fl)
        # ----------------------------------------------------------------------------------------

        col_names_err = ['abu_pT', 'abu_pg', 'abu_pv']
        col_names_base_isor = ['ID', 'line', 'nelem', 'abu', 'abu_mc'] + ([] if cfg.grid == 'y' else ['x', 'ex'])
        col_names_base = list(FIT_COLS)

        ### star-level data used by analyse_line (inherited by the parallel workers)
        STAR.update(wv=wv, fl=fl, teff=teff, logg=logg, met=met, alpha=alpha, vt=vt,
                    abu_var=os.path.abspath(abu_var), name_star=name_star, T_err=T_err, g_err=g_err, v_err=v_err,
                    edges_abu2=edges_abu2, rows_rotat=rows_rotat)
        if cfg.type_norm == 2:
            STAR.update(w1_star=w1_star, w2_star=w2_star)
        if cfg.grid == 'y':
            STAR.update(names_syn_all=names_syn_all)

        tasks = list(zip(T_ABU, LINES, NELEM, RES, WV_L, WV_R, DELTA, COUNTS_ELEM))
        n_workers = parallel_available(len(tasks))

        ### analysis of each line present in the linelist file
        flags, kept = [], []
        failures = FailureCounter()
        if n_workers == 1:
            for task in tasks:
                rec = analyse_line(task)
                write_line_result(rec, abu_file, abu_file_isor, flags, kept)
                failures.update(rec)
        else:
            prepare_parallel_star(tasks)
            print(f'Analysing {len(tasks)} lines with {n_workers} parallel processes (logs in {WORK_DIR.name}/)')
            pool = multiprocessing.get_context('fork').Pool(n_workers, initializer=init_parallel_worker)
            try:
                for k, rec in enumerate(pool.imap(analyse_line, tasks), 1):
                    write_line_result(rec, abu_file, abu_file_isor, flags, kept)
                    failures.update(rec)
                    if rec['skipped']:
                        print(f'[{k:>3}/{len(tasks)}] {rec["line"]:9.3f} A  skipped: {rec["reason"]}')
                    elif rec['tana'] == 'ROTAT':
                        print(f'[{k:>3}/{len(tasks)}] {rec["line"]:9.3f} A  {rec["elem"]:<5} {rec["tana"]:<6} vsini  = {rec["rotat"]:.0f} +- {np.floor(rec["err_rot"] + 0.5):.0f} km/s ({rec["limit"]}, vmac = {rec["vmac"]:.1f}), A = {rec["abu_rot"]:.2f} +- {rec["err_abu_rot"]:.2f}')
                    else:
                        print(f'[{k:>3}/{len(tasks)}] {rec["line"]:9.3f} A  {rec["elem"]:<5} {rec["tana"]:<6} result = {rec["Abu"]:.2f}')
                print('')
                pool.close()
            except BaseException:
                pool.terminate()
                print(f'Parallel analysis stopped: see the worker logs in {WORK_DIR}/')
                raise
            pool.join()
            cleanup_parallel_work()

        # lines without synthetic spectra (grid mode) are not in the .fit file
        T_ABU = T_ABU[np.array(kept, dtype=bool)] if kept else T_ABU[:0]
        flag_line_all = np.array(flags, dtype=int)

        # END OF THE ANALYSIS OF A STAR

        # SINGLE PDF WITH ALL THE PLOTS
        plot_list_file = path_tmp / plot_file
        try:
            if not plot_list_file.exists():
                print("Warning: Plot list file not found. No PDF will be created.")

            pdf_filenames = np.unique(np.genfromtxt(plot_list_file, dtype=str, defaultfmt=" "))
            # NEW: pages in order of wavelength (before: in alphabetical order of the file names)
            pdf_filenames = np.array(sorted(np.atleast_1d(pdf_filenames), key=_plot_wavelength), dtype=str)

            destination_path = curr_path / f"{name_star}.pdf"

            if pdf_filenames.size == 0:
                print("No plot files to merge.")

            elif pdf_filenames.size == 1:
                source_path = path_tmp / str(pdf_filenames[0])
                if source_path.exists():
                    shutil.move(source_path, destination_path)

            else:
                pdf_merger = PdfWriter()
                for filename in pdf_filenames:
                    source_path = path_tmp / filename
                    if source_path.exists():
                        pdf_merger.append(source_path)

                pdf_merger.write(destination_path)
                pdf_merger.close()

        finally:
            if path_tmp.is_dir():
                shutil.rmtree(path_tmp)

        ### SPLIT BETWEEN ISOR AND OTHER KEYWORDS
        mask_isor = (T_ABU == 'ISOR')
        mask_others = (T_ABU != 'ISOR') & (T_ABU != 'ROTAT')    # ROTAT lines are in star_rot.fit

        flag_line_isor = flag_line_all[mask_isor]
        flag_line = flag_line_all[mask_others]


        # CREATION OF ABUNDANCE_FINAL.TXT FROM ABU_FILE
        if check_if_has_data(abu_file, '#SPECTRUM'):
            ID, nelem, abu, abu_mc, other_nelems, df = read_fit_file(count_header_cols(abu_file), col_names_base, col_names_err, abu_file)  # FIX: column count from the file header
            flag_line = use_saturated_species(nelem, flag_line, label=name_star)      # NEW (1.4.0)
            species_rejected_by_fit_quality(nelem, flag_line, label=name_star)        # NEW (1.6.0)
            print_saturation_check(name_star, nelem, abu, df['slope'].values, flag_line)  # NEW
            param_errors = (df['abu_pT'].values, df['abu_pg'].values, df['abu_pv'].values) if 'abu_pT' in df.columns else None
            abu_mc = line_errors(abu_mc, df['sigma_fit'].values, df['q_fit'].values)       # NEW (1.9.0)
            # rows of [Fe/H] and [X/Fe] (same function as salvador-merge); without Fe I lines the
            # [M/H] of the model is used as [Fe/H]
            lines_to_write, flag_line = star_abundance_rows(ID, nelem, abu, abu_mc, flag_line, param_errors, feh_model=met)

            # Write all the generated lines to the final file in ONE operation.
            with open('abundance_final.txt', 'a+') as f:
                for line in lines_to_write:
                    f.write(line + '\n')
                f.write('#' + '-'*39 + '\n')


            # update the abu_file with the flag for the used lines
            append_flag_column(abu_file, flag_line)


            #----------------------------------------------------------- Plot Gala-like
            # Fe I abundances against wavelength, excitation potential and reduced EW (same function
            # as salvador-merge); not with a grid of synthetics (no EP)
            if cfg.grid == 'n':
                fe_diagnostic_plot(abu_file, name_star + '_tmp.pdf', ewr_range=cfg.ew_selection()[:2])

            # --- 1. File names ---
            # The file just saved
            tmp_pdf_path = Path(name_star+'_tmp.pdf')
            # The main file the temporary one is added to
            main_pdf_path = Path(name_star+'.pdf')
            # A temporary name for the output, to avoid conflicts
            output_pdf_path = Path('__merged_temp.pdf')

            # --- 2. Check that both files exist ---
            if tmp_pdf_path.exists() and main_pdf_path.exists():
                # --- 3. Merge ---
                try:
                    merger = PdfWriter()

                    merger.append(main_pdf_path)
                    merger.append(tmp_pdf_path)

                    merger.write(output_pdf_path)
                    merger.close()

                    # --- 4. Replace the main file and clean up ---
                    # Delete the original 'name_star.pdf'
                    main_pdf_path.unlink()

                    # Rename the merged file ('__merged_temp.pdf') as the main file
                    output_pdf_path.rename(main_pdf_path)

                    # Delete the temporary plot file ('name_star_tmp.pdf')
                    tmp_pdf_path.unlink()

                except Exception as e:
                    print(f"Error during merging process: {e}")
                    if output_pdf_path.exists():
                        output_pdf_path.unlink()
            elif tmp_pdf_path.exists():     # no plot of the lines: the Fe plot is the PDF of the star
                tmp_pdf_path.rename(main_pdf_path)


        else:
            os.remove(abu_file)

        #--------------------------------------------------------- abu_file_isor
        if check_if_has_data(abu_file_isor, '#SPECTRUM'):
            ID, nelem, abu, abu_mc, other_nelems, df = read_fit_file(count_header_cols(abu_file_isor), col_names_base_isor, col_names_err, abu_file_isor)   # FIX: column count from the file header

            lines_to_write = []
            # --- NEW (1.9.0): with K2, from the fractions of the minor isotope of all the lines ---
            if cfg.grid == 'n':
                fractions = {c: np.where(df[c] > 99, np.nan, df[c]) for c in ('x', 'ex', 'abu_pT', 'abu_pg', 'abu_pv') if c in df.columns}
                x_errors = [fractions[c] for c in ('abu_pT', 'abu_pg', 'abu_pv')] if 'abu_pT' in fractions else None
                for nel in other_nelems:
                    star = isor_star_ratio(nelem, fractions['x'], fractions['ex'], nel, cfg.isor_nsig, x_errors)
                    flag_line_isor[(nelem == nel) & (flag_line_isor == 0) & np.isfinite(fractions['ex'])] = 1
                    lines_to_write.append(f"{ID:<30}  {nel:>5.2f}  {star['n']:>5}  {_isor_txt(star['ratio'], 5)}  {_isor_txt(star['e_tot'], 5)}  "
                                          f"{_isor_txt(star['e_int'], 5)}  {_isor_txt(star['e_param'], 5)}  {star['lim']:>3}  "
                                          + '  '.join(_fraction_txt(star[k]) for k in ('x', 'ex')))

            # --- Grid mode, case with parameter errors ---
            elif 'abu_pT' in df.columns:
                abu_pT = df['abu_pT'].values
                abu_pg = df['abu_pg'].values
                abu_pv = df['abu_pv'].values

                for nel in other_nelems:
                    nlin, mean, sigma, flag_line_isor, s_param, s_int = extract_abu_isor(nelem, abu, abu_mc, nel, flag_line_isor, param_errors=(abu_pT,abu_pg,abu_pv))
                    lim, mean = ('D', mean) if nlin > 0 else ('-', 99.99)
                    # FIX: append moved inside the loop (before, only the last species was written)
                    # FIX (1.8.0): a missing ratio as 99.99 (_isor_txt; before, written as 100)
                    lines_to_write.append(f"{ID:<30}  {nel:>5.2f}  {nlin:>5}  {_isor_txt(mean, 5)}  {_isor_txt(sigma, 5)}  {_isor_txt(s_int, 5)}  {_isor_txt(s_param, 5)}  {lim:>3}  99.9999  99.9999")

            # --- Case without parameter errors ---
            else:
                for nel in other_nelems:
                    nlin, mean, sigma, flag_line_isor, s_param, s_int = extract_abu_isor(nelem, abu, abu_mc, nel, flag_line_isor)
                    lim, mean = ('D', mean) if nlin > 0 else ('-', 99.99)
                    # FIX: append moved inside the loop (before, only the last species was written)
                    lines_to_write.append(f"{ID:<30}  {nel:>5.2f}  {nlin:>5}  {_isor_txt(mean, 5)}  {_isor_txt(sigma, 5)}  {_isor_txt(s_int, 5)}  {_isor_txt(s_param, 5)}  {lim:>3}  99.9999  99.9999")

            # Write all the generated lines to the final file in ONE operation.
            with open('abundance_final_isor.txt', 'a+') as f:
                for line in lines_to_write:
                    f.write(line + '\n')
                f.write('#' + '-'*39 + '\n')


            # update the abu_file with the flag for the used lines
            append_flag_column(abu_file_isor, flag_line_isor)

        else:
            os.remove(abu_file_isor)


    if not check_if_has_data('abundance_final_isor.txt', '#STAR'):
        os.remove('abundance_final_isor.txt')

    if not check_if_has_data('abundance_final.txt', '#STAR'):
        os.remove('abundance_final.txt')

    ### cleaning the unnecessary files from k2
    cleaning_tmp_files(patterns_to_delete, directory=curr_path, newer_than=start_time, keep=OUTPUTS)
    cleanup_linelist_cut()


    ### calculation of the execution time
    end_time = time.time()
    elapsed_time = end_time - start_time

    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = elapsed_time % 60

    print(f"\nExecution time: {hours}h {minutes}m {seconds:.1f}s \n")

    print("Deep in the human unconscious is a")
    print("pervasive need for a logical universe")
    print("that makes sense. But the real universe")
    print("is always one step beyond logic.")


def check_installation() -> int:
    """Print the versions of Python and of the packages salvador needs, where K2 and the table of
    solar abundances are (the former 'make check'). Returns 1 if a package is missing."""
    print(f'salvador {__version__}')
    print(f'Python {sys.version.split()[0]} ({sys.executable})')
    ok = True
    for dist in ('numpy', 'scipy', 'pandas', 'matplotlib', 'astropy', 'specutils', 'PyAstronomy', 'pypdf'):
        try:
            print(f'  [OK]   {dist} {importlib.metadata.version(dist)}')
        except importlib.metadata.PackageNotFoundError:
            print(f'  [FAIL] {dist} is missing (pip install {dist})')
            ok = False
    k2 = shutil.which('k2.py')
    if k2:
        print(f'  [OK]   K2: {k2}')
    else:
        print('  [WARN] k2.py is not in the PATH: K2 is needed unless you only use a grid of synthetics (PATH_SYN)')
    print(f'  solar abundances: {solar_table_path()}')
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point of the salvador command (also: python -m salvador)."""
    parser = argparse.ArgumentParser(
        prog='salvador',
        description='Chemical abundances by spectral synthesis with the Kurucz codes (through K2). '
                    'Run it in the folder of input.salvador.')
    parser.add_argument('input', nargs='?', default='input.salvador', help='input file (default: input.salvador)')
    parser.add_argument('--version', action='version', version=f'salvador {__version__}')
    parser.add_argument('--check', action='store_true', help='check the installation (packages, K2) and exit')
    args = parser.parse_args(argv)
    if args.check:
        return check_installation()

    cfg.load(args.input)
    configure_warnings()
    select_backend(cfg.inter)
    try:
        run()
    except K2FormatError:
        stop_run(K2_FORMAT_MESSAGE)     # K2 without the slope of the curve of growth (1.4.0)
    return 0


if __name__ == '__main__':
    sys.exit(main())

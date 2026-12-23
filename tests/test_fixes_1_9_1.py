"""Tests of the fixes of salvador 1.9.1 (see CHANGELOG.md)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import astropy.io.fits as pyfits
import astropy.units as u
import numpy as np
import pytest

import salvador.k2_interface as k2i
from conftest import EXPECTED_SUBSET, KEYWORDS, SUBSET, prepare_case, prepare_subset, run_salvador, set_keyword
from salvador.config import c, init_ans, load_config
from salvador.fit_files import FIT_COLS, read_fit_file
from salvador.fitting import convolve_gauss, new_res_est
from salvador.line_analysis import fit_window
from salvador.normalization import find_clipped_regions, load_cw_regions
from salvador.spectra_io import cleaning_tmp_files, read_spec

STAR = 'M54_HR18_1500138'
ROW = '4248  0.77  -1.54  1  1.95  133.790  abu_var.txt  linelist.txt  wind_continuum_hr18.txt'
RNG = np.random.default_rng(3)


def rows(path):
    return [r.split() for r in path.read_text().splitlines() if r.strip() and not r.startswith('#')]


def results(rows_):
    """The rows of a .fit file without the name of the star and the Monte Carlo error (its seed depends on the name)."""
    return [r[1:-2] + r[-1:] for r in rows_]


def gaussian_line(wave, center, sigma, depth):
    return 1 - depth * np.exp(-(wave - center) ** 2 / (2 * sigma ** 2))


def use_star(path, name, row=ROW):
    (path / 'lista.stars').write_text(f'{name}  {row}\n')


# ------------------------------------------------------------------------- AUTO_RES
@pytest.mark.parametrize('resol', [3000, 7000, 45000])
def test_width_of_the_line_at_every_resolution(resol):
    # before: at R = 3000 (line/resol > 1 A) the first guess of the fit was outside its limits
    fwhm = 1.1 * 5500 / resol
    wave = np.arange(5500 - 3 * fwhm, 5500 + 3 * fwhm, fwhm / 8)
    res, width, center, area = new_res_est(wave, gaussian_line(wave, 5500, fwhm / 2.3548, 0.3), 5500.0, resol,
                                           wave[0], wave[-1], 'ABU')
    assert width == pytest.approx(fwhm, rel=0.02) and res == pytest.approx(5500 / fwhm, rel=0.02)
    assert center == pytest.approx(5500, abs=0.01) and area == pytest.approx(0.3 * fwhm * 1.0645, rel=0.02)


def test_width_not_measured():
    wave = np.array([5499.9, 5500.0, 5500.1])                     # 3 pixels, 4 free parameters
    res, width, _, area = new_res_est(wave, np.array([0.8, 0.7, 0.8]), 5500.0, 20000, 5499, 5501, 'ABU')
    assert res == 0 and width == pytest.approx(5500 / 20000)
    assert area == pytest.approx(0.05)                             # known all the same (before: 0)


@pytest.mark.parametrize('n_pixels', [0, 1, 2, 3])
def test_no_spline_with_fewer_than_4_pixels(monkeypatch, n_pixels):
    """1.9.2: the older scipy versions stop with an error of their own, which is not a ValueError."""
    def spline(*args, **kwargs):
        raise Exception('(m>k) failed for hidden m')
    monkeypatch.setattr('salvador.fitting.UnivariateSpline', spline)
    wave = 5500 + 0.1 * np.arange(n_pixels)
    res, width, _, _ = new_res_est(wave, np.full(n_pixels, 0.8), 5500.0, 20000, 5499, 5501, 'ABU')
    assert res == 0 and width == pytest.approx(5500 / 20000)


def test_auto_res_keeps_the_input_without_a_measure(settings, capsys):
    settings.auto_res_limit = 0.5
    wave = np.arange(5495, 5505, 0.01)
    syn = [gaussian_line(wave, 5500, 0.05, 0.3) * u.count] * 2
    args = (wave * u.AA, syn, 20000)
    region = (5500.0, 5499.0, 5501.0, 'ABU', init_ans)
    assert convolve_gauss(*args, np.nan, *region)[1] == 20000
    assert 'could not be measured' in capsys.readouterr().out
    observed = np.hypot(5500 / 24000, 0.05 * 2.3548)               # measured: R = 24000
    assert convolve_gauss(*args, observed, *region)[1] == pytest.approx(24000, rel=0.03)


def test_the_parameter_errors_use_the_resolution_of_the_line(tmp_path):
    # AUTO_RES: the resolution found for the line is used also with the other atmospheric parameters
    path = tmp_path / 'run'
    env = prepare_case(KEYWORDS / 'ABU2', path, KEYWORDS / 'ABU2' / 'expected' / 'star10uc.fit')
    set_keyword(path, 'VERBOSE', '1')
    run = run_salvador(path, env)
    assert run.returncode == 0, run.output
    assert run.output.count('Suggested res') == 1                  # the nominal fit of the ABU line only


# ------------------------------------------------------------------------- window of the synthetics
def test_window_contains_the_regions_and_the_margin():
    assert fit_window(6000, 40000, [(5999, 6001)], 5) == 5                       # WINDOW is enough
    assert fit_window(6000, 40000, [(5995, 6005)], 5) == 12                      # symmetric region: as before
    window = fit_window(7511.019, 20000, [(7500.208, 7518.076)], 16)             # before: 20, i.e. from 7501.0
    assert 7511.019 - window / 2 <= 7500.208 - 1
    assert fit_window(8542, 20000, [(8543, 8548), (8534, 8541)], 5) == 18        # ABU2, second region bluer
    sigma = 6000 / 3000 / 2.355
    assert fit_window(6000, 3000, [(6000 - 3 * sigma, 6000 + 3 * sigma)], 4) / 2 >= 6 * sigma       # low resolution


# ------------------------------------------------------------------------- limits of the search
def test_search_from_the_wrong_side(tmp_path):
    # LIMIT_ABU: up to 3 dex on both sides, also if the first synthetics are on the other side
    path = tmp_path / 'run'
    env = prepare_subset(path)
    (path / 'linelist.txt').write_text('ABU  7461.519  26.00  18000  7461.2  7461.9  0\n')
    code = ('import sys, numpy as np, astropy.units as u\n'
            'from salvador import cli, config, line_analysis as la\n'
            'calls = []\n'
            'def autok(p, delta, window):\n'
            '    calls.append(round(float(delta), 2))\n'
            '    w = np.arange(7456, 7467, 0.01)\n'
            '    return w * u.AA, (1 - 0.02 * 10 ** (0.3 * float(delta)) * np.exp(-(w - 7461.519) ** 2 / 0.005)) * u.count\n'
            'la.autok = autok\n'
            "la._calculate_line_area = lambda *a: 1e9\n"            # the observed line looks weaker than all the synthetics
            "config.cfg.load('input.salvador'); config.cfg.nproc = 1\n"
            'try: cli.run()\n'
            'except SystemExit: pass\n'
            "print('LARGEST', max(calls))\n")
    out = subprocess.run([sys.executable, '-c', code], cwd=path, env=env, capture_output=True, text=True, timeout=300)
    assert 'LARGEST 3.0' in out.stdout, out.stdout[-2000:] + out.stderr[-2000:]


# ------------------------------------------------------------------------- continuum windows
def test_small_islands_are_not_used():
    wave = np.arange(6000, 6010, 0.05)
    flux = 1 + RNG.normal(0, 0.003, wave.size)
    flux[60:80] -= 0.3
    flux[82:100] -= 0.3                                            # 2 good pixels between two lines
    left, right = find_clipped_regions([6000], [6010], wave, flux)
    pixels = [np.count_nonzero((wave >= a) & (wave <= b)) for a, b in zip(left, right)]
    assert min(pixels) >= 3 and not any(a <= wave[80] <= b for a, b in zip(left, right))
    # a window of 2 pixels (coarse sampling) is still used
    assert len(find_clipped_regions([6001.01], [6001.12], wave, flux)[0]) == 1


def test_comments_in_the_continuum_windows(tmp_path, capsys):
    (tmp_path / 'windows.txt').write_text('# left right edges\n6000 6001\n6010 6012  # good one\n')
    left, right = load_cw_regions(tmp_path / 'windows.txt')
    assert left.tolist() == [6000, 6010] and right.tolist() == [6001, 6012]
    (tmp_path / 'bad.txt').write_text('left right\n6000 6001\n')
    assert load_cw_regions(tmp_path / 'bad.txt')[0].size == 0 and 'not read' in capsys.readouterr().out


def test_lines_without_continuum_windows_are_skipped(tmp_path):
    path = tmp_path / 'run'
    env = prepare_subset(path)
    (path / 'wind_continuum_hr18.txt').write_text('7100.0 7101.0\n')
    run = run_salvador(path, env)
    assert run.returncode == 0 and 'NORM = 2 needs at least 2 continuum windows' in run.output
    assert not (path / f'{STAR}.fit').exists()


# ------------------------------------------------------------------------- spectra
def test_repeated_and_decreasing_wavelengths(tmp_path, capsys):
    wave, flux = np.arange(6000, 6001, 0.1), np.arange(10.0)
    np.savetxt(tmp_path / 'a.txt', np.c_[np.repeat(wave, 2), np.repeat(flux, 2) + np.tile([-0.5, 0.5], 10)])
    np.savetxt(tmp_path / 'b.txt', np.c_[wave, flux][::-1])
    for name in ('a.txt', 'b.txt'):
        w, f = read_spec(tmp_path / name)
        assert np.allclose(w, wave) and np.allclose(f, flux)
        assert 'not increasing' in capsys.readouterr().out


def test_cd1_1_before_cdelt1(tmp_path):
    hdu = pyfits.PrimaryHDU(np.ones(10))
    hdu.header.update(CRVAL1=6000.0, CRPIX1=1.0, CDELT1=1.0, CD1_1=0.05)
    hdu.writeto(tmp_path / 's.fits')
    assert read_spec(tmp_path / 's.fits')[0][-1] == pytest.approx(6000.45)


def test_line_in_a_gap_is_skipped(tmp_path):
    path = tmp_path / 'run'
    env = prepare_subset(path)
    wave, flux = read_spec(SUBSET / f'{STAR}.fits')
    rest = wave / (1 + 133.790 / c)
    good = (rest < 7459.5) | (rest > 7463.5)
    np.savetxt(path / 'gap.txt', np.c_[wave[good], flux[good]], fmt='%.5f %.7e')
    use_star(path, 'gap.txt')
    run = run_salvador(path, env)
    assert run.returncode == 0, run.output
    assert '7461.519' not in {r[1] for r in rows(path / 'gap.fit')} and len(rows(path / 'gap.fit')) == 4
    assert 'pixels of the spectrum in the fit region' in run.output


# ------------------------------------------------------------------------- names of the files
@pytest.mark.parametrize('name', ['M54_cl_12', '00123'])
def test_name_of_the_star(tmp_path, name):
    # before: the results of a star with _cl_ in its name were deleted, and 00123 was written as 123
    path = tmp_path / 'run'
    env = prepare_subset(path)
    shutil.copy(path / f'{STAR}.fits', path / f'{name}.fits')
    use_star(path, f'{name}.fits')
    run = run_salvador(path, env)
    assert run.returncode == 0, run.output
    assert results(rows(path / f'{name}.fit')) == results(rows(EXPECTED_SUBSET / f'{STAR}.fit'))
    assert (path / f'{name}.pdf').exists()
    assert {r[0] for r in rows(path / 'abundance_final.txt')} == {name}


def test_spectrum_is_never_overwritten(tmp_path):
    path = tmp_path / 'run'
    env = prepare_subset(path)
    np.savetxt(path / 'star.fit', np.c_[read_spec(SUBSET / f'{STAR}.fits')])
    before = (path / 'star.fit').read_bytes()
    use_star(path, 'star.fit')
    run = run_salvador(path, env)
    assert run.returncode == 0 and 'rename the spectrum' in run.output
    assert (path / 'star.fit').read_bytes() == before


def test_temporary_files_to_keep(tmp_path):
    for name in ('a_cl_1.fit', 'am100_cl_ap04.nb'):
        (tmp_path / name).write_text('')
    cleaning_tmp_files(['*_cl_*'], tmp_path, keep={'a_cl_1.fit'})
    assert [f.name for f in tmp_path.iterdir()] == ['a_cl_1.fit']


def test_numeric_name_in_the_fit_file(tmp_path):
    (tmp_path / 'a.fit').write_text('00123  5000.0  26.00  7.50  50.0  -5.0  0.8  0.05  1.0  3.0  -1.0  0.05\n')
    assert read_fit_file(12, list(FIT_COLS), ['a', 'b', 'c'], tmp_path / 'a.fit')[0] == '00123'


# ------------------------------------------------------------------------- input files
def test_comments_at_the_end_of_the_rows(tmp_path):
    path = tmp_path / 'run'
    env = prepare_case(KEYWORDS / 'ABU2', path, KEYWORDS / 'ABU2' / 'expected' / 'star10uc.fit')
    for name in ('lista.stars', 'linelist.txt'):
        file = path / name
        file.write_text(''.join(f'{r}  # a comment\n' for r in file.read_text().splitlines() if r.strip()))
    run = run_salvador(path, env)
    assert run.returncode == 0 and 'columns' not in run.output, run.output
    assert rows(path / 'star10uc.fit') == rows(KEYWORDS / 'ABU2' / 'expected' / 'star10uc.fit')


def test_spectrum_in_two_rows(tmp_path):
    # each row with its own parameter errors (before: those of the last row), and a warning
    path = tmp_path / 'run'
    env = prepare_subset(path)
    (path / 'lista.stars').write_text(f'{STAR}.fits  {ROW}\n{STAR}.fits  {ROW}  0  0  0\n')
    set_keyword(path, 'NPROC', '1')
    run = run_salvador(path, env)
    assert run.returncode == 0 and '2 spectra with the name' in run.output, run.output
    assert all(len(r) == 16 for r in rows(path / f'{STAR}.fit'))


def test_resolution_and_linelist(tmp_path):
    path = tmp_path / 'run'
    env = prepare_subset(path)
    linelist = (path / 'linelist.txt').read_text()
    (path / 'linelist.txt').write_text(linelist.replace('18000', '18000.0').replace('ABU  7555.597\t 28.00   18000.0', 'ABU  7555.597  28.00  no'))
    (path / 'empty.txt').write_text('# nothing\n')
    shutil.copy(path / f'{STAR}.fits', path / 'other.fits')
    (path / 'lista.stars').write_text(f'other.fits  {ROW.replace("linelist.txt", "empty.txt")}\n{STAR}.fits  {ROW}\n')
    run = run_salvador(path, env)
    assert run.returncode == 0 and 'other.fits skipped: linelist empty.txt' in run.output, run.output
    assert 'must be a positive number' in run.output
    expected = [r for r in rows(EXPECTED_SUBSET / f'{STAR}.fit') if r[1] != '7555.597']
    assert rows(path / f'{STAR}.fit') == expected


@pytest.mark.parametrize('key, value', [('WINDOW', '0'), ('SCLIP', '0'), ('LIMIT_ABU', '0'), ('AUTO_RES', '-5'), ('NPIX_RV', '-1'),
                                        ('EP_MIN', '12'), ('ROT_MIN', '-1'), ('ROT_MAX', '-1'), ('ROT_ABU_SPAN', '-1'), ('ROT_NMC', '-1')])
def test_values_not_valid(tmp_path, key, value):
    keys = {'OBS': 'a', 'NORM': '1', 'WINDOW': '5', 'INTER': 'n', 'SCLIP': '3'} | {key: value}
    (tmp_path / 'input.salvador').write_text(''.join(f'{k} = {v}\n' for k, v in keys.items()))
    with pytest.raises(SystemExit, match='Error: (EP_MAX|' + key + ')'):
        load_config(tmp_path / 'input.salvador')


def test_auto_res_with_a_grid(tmp_path, capsys):
    (tmp_path / 'input.salvador').write_text('OBS = a\nNORM = 1\nWINDOW = 5\nINTER = n\nSCLIP = 3\nAUTO_RES = 20\nPATH_SYN = list.txt\n')
    load_config(tmp_path / 'input.salvador')
    assert 'AUTO_RES is not used' in capsys.readouterr().out


# ------------------------------------------------------------------------- K2
def test_relative_linelists_in_the_parallel_workers(tmp_path, monkeypatch, settings):
    (tmp_path / 'atoms.dat').write_text(''.join(f'{w:11.4f} -1.000 26.00\n' for w in np.arange(600, 700, 0.5)))
    (tmp_path / 'linelist.xkur').write_text('#ATOMS\natoms.dat\n')
    worker = tmp_path / 'salvador_work' / 'worker_1'
    worker.mkdir(parents=True)
    monkeypatch.setattr(k2i, 'BASE_DIR', tmp_path)
    monkeypatch.setattr(k2i, 'K2_LINELIST', str(tmp_path / 'linelist.xkur'))
    monkeypatch.setattr(k2i, 'LINELIST_INDEX', tmp_path / 'index.json')
    monkeypatch.chdir(worker)
    linelist, created = k2i._write_trimmed_linelist(6390, 6400)
    assert len(created) == 1 and os.path.isabs(open(linelist).read().split()[1])


@pytest.mark.parametrize('left', ['.nb', '_R20000.syn'])
def test_synthetic_left_by_an_interrupted_run(tmp_path, monkeypatch, settings, left):
    # K2 (CHECKSYN 1) does not compute a synthetic if one of its files is already in the folder
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(k2i, 'SYNTH_OUT', tmp_path / 'synth_out')
    monkeypatch.setattr(k2i, 'k2_linelist', lambda w1, w2: 'linelist.xkur')
    (tmp_path / 'abu_var.txt').write_text('')
    wave = np.arange(6388, 6400, 0.01)

    def k2():
        name = next(w for w in (tmp_path / 'input.k2').read_text().split() if '_cl_' in w)
        if not Path(name + '.nb').exists() and not Path(name + '_R20000.syn').exists():
            np.savetxt(name + '.nb', np.c_[wave, np.ones(wave.size), np.ones(wave.size)])

    monkeypatch.setattr(k2i, 'run_k2', k2)
    param = {'teff': 4500, 'logg': 1.0, 'met': -1.5, 'alpha': 1, 'vt': 1.5, 'line': 6393.6, 'nelem': 26.0, 'tana': 'ABU', 'res': 20000,
             'abu_var': str(tmp_path / 'abu_var.txt'), 'delta': 0.0, 'abu0': 6.02}
    k2i.autok(param, 0.1, 5)
    file = next((tmp_path / 'synth_out').glob('*.nb'))
    file.unlink()
    (tmp_path / (file.stem + left)).write_text('# ATLAS\n')        # interrupted while K2 was writing it
    k2i.autok(param, 0.1, 5)
    assert file.exists()


def test_ew_with_the_variations_of_the_star(tmp_path, monkeypatch, settings):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(k2i, 'k2_linelist', lambda w1, w2: 'linelist.xkur')
    monkeypatch.setattr(k2i, 'run_k2', lambda: 1)
    param = {'teff': 4500, 'logg': 1.0, 'met': -1.5, 'alpha': 1, 'vt': 1.5, 'line': 6393.6, 'nelem': 26.0, 'tana': 'ABU',
             'abu_var': '/data/star.var'}
    k2i.eqw_k2(param, 0.1, 5)
    assert '/data/star.var' in (tmp_path / 'input.k2').read_text().split()


def test_names_of_negative_absolute_abundances(tmp_path, settings):
    names = []
    for value in ('0.50', '-0.50'):
        (tmp_path / 'var').write_text(f'ABS 63 {value}\n')
        names.append(k2i.write_name_syn(-2.5, 1, 4500, 1.0, 1.5, 6640, 6650, tmp_path / 'var', 'ABU', 26, 0.0))
    assert '_Eu_abs050' in names[0] and '_Eu_absm050' in names[1]          # positive: as before


# ------------------------------------------------------------------------- salvador-merge
def test_merge_does_not_judge_the_molecules(tmp_path):
    # a molecular band with Q > Q_MAX: used by salvador, and now by salvador-merge --flags recalc
    text = (KEYWORDS / 'MOLEC' / 'expected' / 'M54_LR2_1500138_norm_rvc.fit').read_text().splitlines()
    row = text[-1].split()
    row[8] = '9.00'
    (tmp_path / 'a.fit').write_text('\n'.join(text[:-1] + ['  '.join(row)]) + '\n')
    (tmp_path / 'list.txt').write_text('a.fit\nmerged.fit\n')
    args = 'list.txt --solar 1 --flags recalc --sclip 3 --ep 0 10 --ewr-min -6 --slope-min 0'.split()
    proc = subprocess.run([sys.executable, '-m', 'salvador.merge_fit', *args], cwd=tmp_path, capture_output=True, text=True,
                          env=dict(os.environ, MPLBACKEND='Agg'), timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert rows(tmp_path / 'merged.fit')[0][-1] == '1'

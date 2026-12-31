"""Tests of the changes of salvador 1.9.3: isotopic ratios below 1 and their search, position of the chi2 minimum,
continuum of NORM = 2 and 1, SNR from the pixels without lines, sigma-clipping of a few lines, lines that are not in the
linelists of K2, AUTO_RES, FITS formats, checks of input.salvador."""
import astropy.io.fits as pyfits
import numpy as np
import pytest

from conftest import EXPECTED_SUBSET, KEYWORDS, SUBSET, prepare_case, prepare_subset, run_salvador, set_keyword
from salvador.cli import _isor_txt
from salvador.config import load_config
from salvador.fitting import (ISOR_NONE, ISOR_PURE, ISOR_RATIOS, _snr_from_synthetic, isor_around, isor_fine_grid, isor_first_grid, isor_next,
                              isor_template, isor_template_ratios, isor_text)
from salvador.k2_interface import isor_code
from salvador.line_analysis import _direction_of_minimum
from salvador.normalization import merge_windows, norm1, norm2
from salvador.spectra_io import read_spec
from salvador.summary import extract_abu
from test_fixes_1_1 import grid_case

STAR = 'M54_HR18_1500138'


def rows(path):
    return [r.split() for r in path.read_text().splitlines() if r.strip() and not r.startswith('#')]


# ------------------------------------------------------------------------- ISOR
def test_isor_first_grid():
    for start in (1e-4, 0.01, 0.08, 0.5, 0.9, 1, 3, 5, 7, 12, 25, 90, 800, 9000, 10000, 50000):
        grid = isor_first_grid(start)
        assert grid.size == 3 and np.all(np.diff(grid) > 0) and grid[0] > 0
        assert start in grid
    assert list(isor_first_grid(7)) == [4, 7, 12] and list(isor_first_grid(0.08)) == [0.05, 0.08, 0.15]


@pytest.mark.parametrize('start', [0.02, 1, 5, 60])
def test_isor_search_covers_all_the_ratios(start):
    # from any start, up to the synthetics with only one of the two isotopes; before, never below 1
    down, up = [isor_first_grid(start)[0]], [isor_first_grid(start)[-1]]
    while (ratio := isor_next(down[-1], 'down')) is not None:
        down.append(ratio)
    while (ratio := isor_next(up[-1], 'up')) is not None:
        up.append(ratio)
    assert down[-1] == ISOR_PURE and up[-1] == ISOR_NONE
    assert np.all(np.diff(down) < 0) and np.all(np.diff(up) > 0) and len(down) + len(up) <= 2 * len(ISOR_RATIOS)


def test_isor_fine_grid():
    assert list(isor_fine_grid(10, 14)) == [10, 11, 12, 13, 14]
    grid = isor_fine_grid(0.05, 12)
    assert grid[0] == 0.05 and grid[-1] == 12 and np.all(np.diff(grid) > 0)
    assert {0.051, 0.11, 3.57, 11.0} <= set(grid)
    assert np.all(np.diff(isor_fine_grid(ISOR_PURE, ISOR_NONE)) > 0)


def test_isor_names_and_text():
    # the same value in the input of K2 and in the name of the synthetic; integers as before
    assert [isor_code(r) for r in (12.0, 3.5, 0.08, 1e-4, 10000)] == ['12', '3.5', '0.08', '0.0001', '10000']
    assert [isor_text(r) for r in (12.4, 9.0, 0.083, 0.5, 1234)] == ['12', '9.00', '0.083', '0.50', '1234']
    assert _isor_txt(99.99, 5) == '99.99' and _isor_txt(999, 5) == '  999' and _isor_txt(0.21, 5) == ' 0.21'
    for ratio in (ISOR_PURE, 0.08, 1, 9.99, 10, 60, 1000, ISOR_NONE):
        low, high = isor_around(ratio)
        assert 0 < low <= ratio <= high <= ISOR_NONE and low < high


def test_perturbed_fraction_below_one():
    # line of the heavier isotope proportional to its fraction x; the change of x from the change of the observed profile
    wave = np.linspace(-1, 1, 201)
    line = 0.3 * np.exp(-0.5 * (wave / 0.2) ** 2)

    def flux(ratio):
        return 1 - line / (ratio + 1)

    for ratio in (0.08, 0.5, 8.0):
        r_none, r_ref = isor_template_ratios(ratio)
        template = isor_template(flux(r_none), r_none, flux(r_ref), r_ref)
        assert template == pytest.approx(-line, abs=1e-6)       # dF/dx, whatever the pair of ratios
    assert isor_template_ratios(8.0) == (ISOR_NONE, 4)          # as before


def test_isor_start_must_be_positive(tmp_path):
    # before, K2 ignored a ratio of 0
    path = tmp_path / 'run'
    env = prepare_case(KEYWORDS / 'ISOR', path)
    linelist = path / 'linelist.txt'
    linelist.write_text('\n'.join(' '.join(r.split()[:-1] + ['0']) if r.startswith('ISOR') else r for r in linelist.read_text().splitlines()) + '\n')
    run = run_salvador(path, env, answers='y\n' * 20)
    assert 'the starting isotopic ratio (last column of the linelist) must be positive' in run.output


# ------------------------------------------------------------------------- chi2 minimum
def test_direction_from_the_position_of_the_minimum():
    x = np.linspace(0, 1, 41)
    assert _direction_of_minimum((x - 0.5) ** 2) is None
    assert _direction_of_minimum((x - 2) ** 2) == 'up' and _direction_of_minimum((x + 2) ** 2) == 'down'
    # FIX: minimum inside, chi2 decreasing or flat at one end: before, new synthetics were computed on that side
    assert _direction_of_minimum(np.r_[(x - 0.3) ** 2, 0.48, 0.47]) is None
    assert _direction_of_minimum(np.r_[0.5, 0.5, 0.5 * x[1:][::-1], 0.1]) is None


# ------------------------------------------------------------------------- continuum
WINDOWS = np.arange(6000.0, 6061.0, 4.0)


def spectrum(continuum):
    """A spectrum without lines and with this continuum, and its synthetic."""
    wave = np.arange(5998, 6066, 0.05)
    return wave, continuum(wave), np.ones(wave.size)


def test_norm2_straight_continuum():
    wave, flux, syn = spectrum(lambda w: 2.0 + 0.01 * (w - 6030))
    out = norm2(WINDOWS, WINDOWS + 0.5, wave, flux, syn)
    assert np.asarray(out)[(wave > 6000) & (wave < 6060)] == pytest.approx(1.0, abs=1e-6)


def test_norm2_noisy_window_does_not_oscillate():
    # FIX: before, a cubic through the windows: an error of 1% in one of them became up to a few % between the others
    def continuum(w):
        return np.where((w > 6028) & (w < 6028.5), 1.01, 1.0)
    wave, flux, syn = spectrum(continuum)
    out = np.asarray(norm2(WINDOWS, WINDOWS + 0.5, wave, flux, syn))
    inside = (wave > 6000) & (wave < 6060) & ~((wave > 6027.9) & (wave < 6028.6))
    assert np.max(np.abs(out[inside] - 1)) < 0.01


def test_merge_windows():
    left, right = merge_windows([10.0, 1.0, 10.0, 12.0], [11.0, 2.0, 11.0, 13.0])
    assert list(left) == [1.0, 10.0, 12.0] and list(right) == [2.0, 11.0, 13.0]
    left, right = merge_windows([1.0, 1.5], [2.0, 3.0])
    assert list(left) == [1.0] and list(right) == [3.0]


def test_norm1_uses_the_level_of_the_synthetic():
    # FIX: the continuum points of the synthetic are at 0.995-1: the observed spectrum was normalized to 1, not to their level
    wave = np.arange(6000, 6005, 0.02)
    syn = np.full(wave.size, 0.997)
    syn[100:120] = 0.6
    assert norm1(wave, 3.0 * syn, wave, syn) == pytest.approx(syn, abs=1e-4)


# ------------------------------------------------------------------------- SNR
def test_snr_without_the_lines():
    # FIX: before (NORM = 0 or 1), the lines of the window were counted as noise
    rng = np.random.default_rng(3)
    wave = np.arange(6000, 6010, 0.02)
    syn = np.ones(wave.size)
    for centre in np.arange(6000.5, 6010, 1.0):
        syn -= 0.6 * np.exp(-0.5 * ((wave - centre) / 0.06) ** 2)
    snr = [_snr_from_synthetic(wave, syn + rng.normal(0, 0.005, wave.size), wave, syn) for _ in range(100)]
    assert np.mean(snr) == pytest.approx(200, rel=0.1)
    assert np.isnan(_snr_from_synthetic(wave, syn, wave[:3] + 100, syn[:3]))


# ------------------------------------------------------------------------- sigma-clipping
def test_clipping_floor_of_a_few_lines(settings):
    # FIX: two lines that agree by chance and a third at 0.10 dex, with a scatter of Fe I of 0.10 dex: no line rejected
    abu, flags = np.array([4.50, 4.51, 4.60]), np.zeros(3, dtype=int)
    n, *_ = extract_abu(np.full(3, 28.0), abu, np.full(3, 0.02), 28.0, -1.0, flags, 0.02, sd_ref=0.10)
    assert n == 3 and list(flags) == [1, 1, 1]
    # a real outlier is still rejected
    abu, flags = np.array([4.50, 4.51, 5.20]), np.zeros(3, dtype=int)
    n, *_ = extract_abu(np.full(3, 28.0), abu, np.full(3, 0.02), 28.0, -1.0, flags, 0.02, sd_ref=0.10)
    assert n == 2 and list(flags) == [1, 1, 0]


# ------------------------------------------------------------------------- lines not in the linelists of K2
def test_line_without_ew_is_rejected(tmp_path):
    # FIX: before, the abundance of whatever is in the fit region was used
    path = tmp_path / 'run'
    env = prepare_subset(path)
    set_keyword(path, 'NPROC', '1')
    ew = tmp_path / 'ew.fit'
    ew.write_text((SUBSET / 'k2_ew.fit').read_text().replace('4.53   81.11', '4.53   99.99'))
    env['FAKE_K2_EW'] = str(ew)
    run = run_salvador(path, env)
    assert run.returncode == 0, run.output
    assert 'Line 7555.597: K2 gives no equivalent width for Ni' in run.output
    result = {row[1]: row for row in rows(path / f'{STAR}.fit')}
    assert result['7555.597'][3] == '99.99' and result['7555.597'][-1] == '-3'
    assert result['7461.519'][3] == {row[1]: row for row in rows(EXPECTED_SUBSET / f'{STAR}.fit')}['7461.519'][3]


# ------------------------------------------------------------------------- interactive mode
@pytest.mark.parametrize('answers, abu, warnings', [('y\ny\n', '0.79', 1), ('y\nr\n', '99.99', 1), ('r\n', '99.99', 0)])
def test_y_at_the_edge_of_the_synthetics_asks_again(tmp_path, answers, abu, warnings):
    # the line 7496.103 has its chi2 minimum at the lowest abundance of the grid: before, y accepted it without a message
    path = tmp_path / 'run'
    env = grid_case(path, INTER='y')
    linelist = path / 'linelist.txt'
    linelist.write_text(''.join(r for r in linelist.read_text().splitlines(keepends=True) if '7496.103' in r))
    run = run_salvador(path, env, answers=answers + 'n\n' * 5)
    assert run.output.count('the chi2 minimum is at the lowest value of the synthetic spectra') == warnings, run.output
    assert rows(path / f'{STAR}.fit')[0][3].startswith(abu)


# ------------------------------------------------------------------------- FITS formats
WAVE = 6000 + 0.02 * np.arange(1000)
FLUX = 1 - 0.5 * np.exp(-0.5 * ((WAVE - 6010) / 0.05) ** 2)


def image(flux=FLUX, **keys):
    hdu = pyfits.PrimaryHDU(flux.astype('f4'))
    for key, value in ({'CRVAL1': 6000.0, 'CDELT1': 0.02, 'CRPIX1': 1.0} | keys).items():
        if value is not None:
            hdu.header[key.replace('_', '-') if key == 'DC_FLAG' else key] = value
    return hdu


def logarithmic(base10, **keys):
    log = np.log10 if base10 else np.log
    x = np.linspace(log(6000.0), log(6019.98), 1000)
    return image(np.interp(10 ** x if base10 else np.exp(x), WAVE, FLUX), CRVAL1=x[0], CDELT1=x[1] - x[0], **keys)


def wave_log():
    """FITS standard: w = CRVAL1 exp((pixel - CRPIX1) CDELT1 / CRVAL1)."""
    step = 6000.0 * np.log(6019.98 / 6000.0) / 999
    return image(np.interp(6000 * np.exp(np.arange(1000) * step / 6000), WAVE, FLUX), CDELT1=step, CTYPE1='WAVE-LOG')


def table(wave=WAVE, unit='Angstrom', name='WAVE'):
    n = wave.size
    return pyfits.BinTableHDU.from_columns([pyfits.Column(name, f'{n}D', unit=unit, array=[wave]), pyfits.Column('FLUX', f'{n}D', array=[FLUX])])


FITS = {
    'linear': lambda: [image()],
    'no CRPIX1': lambda: [image(CRPIX1=None)],
    'nm': lambda: [image(CRVAL1=600.0, CDELT1=0.002, CUNIT1='nm')],
    'log10': lambda: [logarithmic(True, DC_FLAG=1)],
    'log10 CTYPE1': lambda: [logarithmic(True, CTYPE1='WAVE-LOG')],
    'ln': lambda: [logarithmic(False, CTYPE1='WAVE-LOG')],
    'WAVE-LOG': lambda: [wave_log()],
    'extension': lambda: [pyfits.PrimaryHDU(), pyfits.ImageHDU(FLUX, header=image().header)],
    'one row': lambda: [image(FLUX[np.newaxis, :])],
    'flux and error': lambda: [image(np.array([FLUX, 0 * FLUX + 0.01]))],
    'table': lambda: [pyfits.PrimaryHDU(), table()],
    'table nm': lambda: [pyfits.PrimaryHDU(), table(WAVE / 10, 'nm', 'wavelength')],
    'table loglam': lambda: [pyfits.PrimaryHDU(), table(np.log10(WAVE), '', 'loglam')],
}


@pytest.mark.parametrize('case', FITS)
@pytest.mark.parametrize('name', ['star.fits', 'star.fit', 'star.fits.gz'])
def test_fits_formats(tmp_path, case, name):
    pyfits.HDUList(FITS[case]()).writeto(tmp_path / name)
    wave, flux = read_spec(tmp_path / name)
    assert wave.size == flux.size == 1000
    assert (wave[0], wave[-1]) == pytest.approx((6000.0, 6019.98), abs=0.002)
    assert wave[np.argmin(flux)] == pytest.approx(6010.0, abs=0.025)


def test_fits_that_cannot_be_read(tmp_path, capsys):
    image(CRVAL1=None).writeto(tmp_path / 'a.fits')
    assert read_spec(tmp_path / 'a.fits') == (None, None)
    assert 'no image with CRVAL1 and no table' in capsys.readouterr().out
    image(CTYPE1='FREQ').writeto(tmp_path / 'b.fits')
    assert read_spec(tmp_path / 'b.fits') == (None, None)
    image(CRVAL1=600.0, CDELT1=0.002).writeto(tmp_path / 'c.fits')      # nm without CUNIT1
    read_spec(tmp_path / 'c.fits')
    assert 'they must be in A' in capsys.readouterr().out


# ------------------------------------------------------------------------- input.salvador
def test_checks_of_the_input_file(tmp_path, capsys):
    text = 'OBS = lista.stars\nNORM = 0\nWINDOW = 5\nINTER = n\nSCLIP = 3\n'
    path = tmp_path / 'input.salvador'
    path.write_text(text + 'SCLIP = 2.5\nCALC_BEST n\n')
    assert load_config(path).sclip == 2.5
    out = capsys.readouterr().out
    assert "keyword 'SCLIP' given more than once: the last value is used (2.5)" in out
    assert "the row 'CALC_BEST n' has no '='" in out
    path.write_text(text + 'EWR_MAX = nan\n')
    with pytest.raises(SystemExit, match='not a valid value'):
        load_config(path)

"""Synthetic spectra of synth_out/ that cannot be used (e.g. left truncated by an interrupted run)
are computed again instead of stopping every later run."""
import warnings

import numpy as np
import pytest

from conftest import EXPECTED_SUBSET, prepare_subset, run_salvador, set_keyword
from salvador.k2_interface import read_synthetic

STAR = 'M54_HR18_1500138'
HEADER = '# ATLAS\n# TEFF      LOGG    [M/H]\n'


def write_synthetic(path, wave, flux=None):
    flux = np.ones_like(wave) if flux is None else flux
    path.write_text(HEADER + ''.join(f'{w:.4f} {f:.5f}\n' for w, f in zip(wave, flux)))
    return path


def rows(path):
    return [r.split() for r in path.read_text().splitlines() if r.strip() and not r.startswith('#')]


def test_good_synthetic(tmp_path):
    wave = np.arange(7458.0, 7465.0 + 1e-9, 0.01)
    xs, ys, problem = read_synthetic(write_synthetic(tmp_path / 's.nb', wave), 7458, 7465)
    assert problem is None and xs.size == wave.size and ys[0] == 1.0


@pytest.mark.parametrize('content, expected', [
    ('', 'not readable'),                                             # empty
    (HEADER, 'not readable'),                                         # header only
    (HEADER + '7458.0000 1.00000\n7458.0100 0.99\n7458.02', 'points'),   # truncated in the third row
])
def test_empty_or_truncated_file(tmp_path, content, expected):
    path = tmp_path / 's.nb'
    path.write_text(content)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                                # genfromtxt: empty input file
        xs, ys, problem = read_synthetic(path, 7458, 7465)
    assert xs is None and expected in problem


def test_truncated_file_does_not_cover_the_window(tmp_path):
    # interrupted run: the file stops at 7461 A, the window is 7458-7465 A
    wave = np.arange(7458.0, 7461.0, 0.01)
    with open(write_synthetic(tmp_path / 's.nb', wave), 'a') as f:
        f.write('7461.0000 0.9')                                       # last row cut
    _, _, problem = read_synthetic(tmp_path / 's.nb', 7458, 7465)
    assert 'instead of 7458-7465 A' in problem


def test_non_numeric_and_unsorted_files(tmp_path):
    wave = np.arange(7458.0, 7465.01, 0.01)
    flux = np.ones_like(wave)
    flux[5] = np.nan
    assert read_synthetic(write_synthetic(tmp_path / 'a.nb', wave, flux), 7458, 7465)[2] == 'non-numeric values'
    assert read_synthetic(write_synthetic(tmp_path / 'b.nb', wave[::-1]), 7458, 7465)[2] == 'wavelengths not increasing'


def test_missing_file(tmp_path):
    assert 'not readable' in read_synthetic(tmp_path / 'none.nb', 7458, 7465)[2]


def test_truncated_synthetic_is_computed_again(tmp_path):
    # FIX: before, the truncated file was reused and the run stopped with 'not enough values to unpack'
    path = tmp_path / 'run'
    env = prepare_subset(path)
    set_keyword(path, 'NPROC', '1')         # the messages in the output
    assert run_salvador(path, env).returncode == 0
    damaged = sorted((path / 'synth_out').glob('*.nb'))[0]
    text = damaged.read_text()
    damaged.write_text(text[:len(text) // 3])
    run = run_salvador(path, env)
    assert run.returncode == 0, run.output
    assert f'WARNING: the synthetic spectrum synth_out/{damaged.name} cannot be used' in run.output
    assert read_synthetic(damaged, *map(int, damaged.stem.split('_')[-2:]))[2] is None
    assert rows(path / f'{STAR}.fit') == rows(EXPECTED_SUBSET / f'{STAR}.fit')

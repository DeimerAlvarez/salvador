"""Fit-quality ratio Q = rms(observed - best fit) x SNR (column QFIT), the selection Q_MAX (flag -6)
and the species left without lines by it."""
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import EXPECTED_SUBSET, prepare_subset, run_salvador, set_keyword
from salvador.config import load_config
from salvador.fit_files import fit_file_header, read_fit_table
from salvador.fitting import MISSING_Q, fit_quality
from salvador.summary import (FLAG_EW, FLAG_Q, FLAG_SIGMA, FLAG_SLOPE, describe_ew_selection, ew_selection_flag,
                              q_available, species_rejected_by_fit_quality)

STAR = 'M54_HR18_1500138'
ENV_MPL = {**os.environ, 'MPLBACKEND': 'Agg'}
MANDATORY = 'OBS = lista.stars\nNORM = 2\nWINDOW = 5\nINTER = n\nSCLIP = 3\n'


def rows(path):
    return [r.split() for r in path.read_text().splitlines() if r.strip() and not r.startswith('#')]


# ------------------------------------------------------------------ fit_quality
def test_q_of_a_good_fit_is_about_one():
    rng = np.random.default_rng(1)
    x = np.linspace(-1, 1, 400)
    model = 1 - 0.5 * np.exp(-0.5 * (x / 0.1) ** 2)
    assert fit_quality(model + rng.normal(0, 0.01, x.size), model, 100.0) == pytest.approx(1.0, rel=0.1)


def test_q_of_a_profile_not_reproduced():
    x = np.linspace(-1, 1, 400)
    model = 1 - 0.5 * np.exp(-0.5 * (x / 0.1) ** 2)
    wider = 1 - 0.40 * np.exp(-0.5 * (x / 0.13) ** 2)            # e.g. a wrong broadening
    assert fit_quality(wider, model, 100.0) > 2


@pytest.mark.parametrize('fity, snr', [(np.ones(10), np.nan), (np.ones(10), 0.0), (np.ones(2), 100.0)])
def test_q_not_available(fity, snr):
    assert fit_quality(fity, np.zeros(fity.size), snr) == MISSING_Q and not q_available(MISSING_Q)


def test_q_is_below_the_missing_value():
    assert fit_quality(np.ones(10), np.zeros(10), 1000.0) == pytest.approx(MISSING_Q - 0.01)


# ------------------------------------------------------------------ selection
@pytest.mark.parametrize('ew, sigma, q, q_max, flag', [
    (60.0, 0.03, 6.0, 5.0, FLAG_Q),           # profile not reproduced
    (60.0, 0.03, 5.0, 5.0, 0),                # at the limit: kept
    (60.0, 0.30, 6.0, 5.0, FLAG_Q),           # also insensitive: Q first (sigma_fit assumes a good fit)
    (60.0, 0.30, 2.0, 5.0, FLAG_SIGMA),
    (1000.0, 0.03, 6.0, 5.0, FLAG_EW),        # EWR first
    (60.0, 0.03, MISSING_Q, 5.0, 0),          # no Q: not judged by it
    (60.0, 0.03, 6.0, None, 0),               # Q_MAX = 0: not used
])
def test_selection_flag(ew, sigma, q, q_max, flag):
    assert ew_selection_flag(ew, 6000.0, 0.5, -6.0, -4.4, None, sigma, 0.20, q, q_max) == flag


def test_q_before_the_slope():
    assert ew_selection_flag(60.0, 6000.0, 0.2, -6.0, -4.4, 0.35, 0.03, 0.20, 6.0, 5.0) == FLAG_Q
    assert ew_selection_flag(60.0, 6000.0, 0.2, -6.0, -4.4, 0.35, 0.03, 0.20, 2.0, 5.0) == FLAG_SLOPE


def test_description_and_header():
    text = describe_ew_selection(-6.0, -4.4, None, 0.20, 5.0)
    assert text == 'EWR from -6.00 to -4.40; fit quality Q <= 5.0; profile error <= 0.20 dex (COG slope not used)'
    header = fit_file_header(text)
    assert 'FLAG = -6  (REJ. FIT QUALITY)' in header and ' QFIT ' in header


def test_species_without_lines(capsys):
    nelem = np.array([26.0, 26.0, 19.0, 28.0])
    flags = np.array([0, FLAG_Q, FLAG_Q, -1])
    assert species_rejected_by_fit_quality(nelem, flags, 's') == [19.0]          # Fe has another line
    assert 'K (19.00): all its lines rejected by the fit quality' in capsys.readouterr().out


# ------------------------------------------------------------------ input.salvador
def test_q_max_keyword(tmp_path):
    path = tmp_path / 'input.salvador'
    path.write_text(MANDATORY)
    assert load_config(path).q_selection() == 5.0                                 # default
    path.write_text(MANDATORY + 'Q_MAX = 0\n')
    assert load_config(path).q_selection() is None
    path.write_text(MANDATORY + 'Q_MAX = -1\n')
    with pytest.raises(SystemExit, match='Q_MAX cannot be negative'):
        load_config(path)


# ------------------------------------------------------------------ .fit files
def test_old_files_have_no_q(tmp_path):
    old = (EXPECTED_SUBSET / f'{STAR}.fit').read_text()
    old = old.replace('  SIGFIT   QFIT  ', '  SIGFIT  ')
    old = '\n'.join(' '.join(r.split()[:8] + r.split()[9:]) if r.startswith(STAR) else r for r in old.splitlines())
    (tmp_path / 'old.fit').write_text(old + '\n')
    df = read_fit_table(tmp_path / 'old.fit')
    assert (df.q_fit == 99.99).all() and df.sigma_fit.iloc[0] == 0.012 and df.EP.iloc[0] == 2.559


# ------------------------------------------------------------------ complete runs (stand-in for K2)
def test_lines_rejected_by_the_fit_quality(tmp_path):
    path = tmp_path / 'run'
    env = prepare_subset(path)
    set_keyword(path, 'Q_MAX', '2')
    set_keyword(path, 'NPROC', '1')         # the messages of the lines in the output
    run = run_salvador(path, env)
    assert run.returncode == 0, run.output
    assert 'fit quality Q <= 2.0' in run.output
    flags = {r[1]: (r[8], r[-1]) for r in rows(path / f'{STAR}.fit')}
    assert flags['7489.578'] == ('2.31', '-6') and flags['7555.597'] == ('2.16', '-6')        # 1.9.3: Q -0.21 to -0.02 (new continuum)
    assert flags['7461.519'] == ('1.29', '1') and flags['7711.721'] == ('1.14', '1')
    assert run.output.count('(flag -6)') == 2
    assert 'Ti (22.00): all its lines rejected by the fit quality' in run.output
    assert 'Ni (28.00): all its lines rejected by the fit quality' in run.output


def test_merge_recalculates_the_fit_quality_flag(tmp_path):
    (tmp_path / 'new.fit').write_text((EXPECTED_SUBSET / f'{STAR}.fit').read_text())
    (tmp_path / 'list.txt').write_text('new.fit\nmerged.fit\n')
    args = ['list.txt', '--solar', '1', '--flags', 'recalc', '--sclip', '3', '--ep', '0', '10', '--ewr-min', '-6',
            '--slope-min', '0']
    for q_max, flag in (('2', '-6'), ('0', '1')):
        proc = subprocess.run([sys.executable, '-m', 'salvador.merge_fit', *args, '--q-max', q_max],
                              cwd=tmp_path, capture_output=True, text=True, env=ENV_MPL, timeout=300)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        merged = {r[1]: r[-1] for r in rows(tmp_path / 'merged.fit')}
        assert merged['7489.578'] == flag and merged['7461.519'] == '1'

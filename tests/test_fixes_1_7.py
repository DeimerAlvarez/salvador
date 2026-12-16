"""Tests of the fixes of salvador 1.7.0 found by testing all the keywords (see CHANGELOG.md): solar
scale of the absolute abundances (SOLAR_REF), first grid of the ISOR lines, linelist.xkur, the
file of the spectra (OBS)."""
import numpy as np
import pytest

import salvador.k2_interface as k2i
from conftest import EXPECTED_SUBSET, prepare_subset, run_salvador, set_keyword
from salvador.elements import abu_absolute, abundance_link, define_abu0, model_abundances
from salvador.line_analysis import _isor_at_lower_bound, _isor_middle_ratio
from salvador.summary import star_abundance_rows

STAR = 'M54_HR18_1500138'


def rows(path):
    return [r.split() for r in path.read_text().splitlines() if r.strip() and not r.startswith('#')]


@pytest.fixture
def solar_ref(settings, monkeypatch):
    """Function that sets SOLAR_REF (the table of the solar reference is built again)."""
    def use(column: int) -> None:
        settings.solar_ref = column
        monkeypatch.setattr(abundance_link, '_data', None)
    return use


# ------------------------------------------------------------------------- SOLAR_REF
def test_model_abundances_do_not_depend_on_solar_ref(solar_ref):
    # FIX: the model atmospheres and the synthetics of K2 have the solar abundances of Caffau &
    # Lodders, and so the absolute abundances. Before, with SOLAR_REF = 5 A(K) was 0.08 dex lower
    solar_ref(5)
    assert abundance_link['K'] == pytest.approx(5.03) and model_abundances['K'] == pytest.approx(5.11)
    assert define_abu0(19, 1, -1.5, 0.0, 'K') == pytest.approx(5.11 - 1.5)
    assert define_abu0(12, 1, -1.5, 0.0, 'Mg') == pytest.approx(7.54 - 1.5 + 0.4)
    assert abu_absolute('Ti', 0.3, -1.5) == pytest.approx(4.93 + 0.3 - 1.5)
    assert abu_absolute('Fe', -1.5, -1.5) == pytest.approx(7.52 - 1.5)


def test_ratios_relative_to_solar_ref(solar_ref):
    solar_ref(5)
    nelem, abu = np.array([26.00, 26.00, 19.00]), np.array([6.00, 6.04, 4.25])
    rows_, _ = star_abundance_rows('s', nelem, abu, np.array([0.03, 0.03, 0.05]), np.zeros(3, dtype=int))
    fe, k = rows_[0].split(), rows_[1].split()
    assert (fe[3], fe[7]) == ('-1.48', '6.02')            # [Fe/H] = 6.02 - 7.50 (Asplund et al. 2009)
    assert (k[3], k[7]) == ('0.70', '4.25')               # [K/Fe] = 4.25 - 5.03 + 1.48


@pytest.mark.parametrize('column, feh, a_fe', [(2, '-1.50', '6.02'), (5, '-1.48', '6.02')])
def test_feh_of_the_model(solar_ref, column, feh, a_fe):
    # FIX: without Fe I lines A(Fe) is the Fe of the model, [M/H] + 7.52 (Caffau & Lodders), and
    # [Fe/H] is relative to SOLAR_REF (before: [Fe/H] = [M/H] and A(Fe) = [M/H] + the SOLAR_REF value)
    solar_ref(column)
    rows_, _ = star_abundance_rows('s', np.array([19.00]), np.array([4.25]), np.array([0.05]), np.array([0]), feh_model=-1.50)
    fe = rows_[0].split()
    assert (fe[3], fe[7]) == (feh, a_fe)


def test_solar_ref_changes_only_the_ratios(tmp_path):
    # the tutorial subset with SOLAR_REF = 5: the same fits and A(X) as with the default reference
    # (Caffau & Lodders), the ratios relative to Asplund et al. (2009). Before, A(X) changed too.
    path = tmp_path / 'run'
    env = prepare_subset(path)
    set_keyword(path, 'SOLAR_REF', '5')
    run = run_salvador(path, env)
    assert run.returncode == 0, run.output
    assert rows(path / f'{STAR}.fit') == rows(EXPECTED_SUBSET / f'{STAR}.fit')
    final = {row[1]: row for row in rows(path / 'abundance_final.txt')}
    expected = {row[1]: row for row in rows(EXPECTED_SUBSET / 'abundance_final.txt')}
    assert {code: row[7] for code, row in final.items()} == {code: row[7] for code, row in expected.items()}
    # 1.7.1: [Ti/Fe] 0.25 -> 0.26 (A(Ti) +0.01 dex, see test_keywords)
    assert {code: row[3] for code, row in final.items()} == {'26.00': '-1.35', '22.00': '0.26', '26.01': '-1.61', '28.00': '-0.34'}


# ------------------------------------------------------------------------- ISOR
@pytest.mark.parametrize('start, direction, middle', [
    (7, 1, 6),          # FIX: before 7: the grid 7, 7, 5 stopped the fit with an error
    (6, 1, 7), (10, 1, 7), (20, 1, 7), (30, 1, 20), (5, -1, 15), (7, -1, 17),     # as before
])
def test_isor_middle_ratio(start, direction, middle):
    assert _isor_middle_ratio(start, max(start - 20 * direction, 5), direction) == middle


def test_isor_first_grid_has_three_different_ratios():
    for start in range(1, 61):
        for direction in (1, -1):
            second = max(start - 20 * direction, 5)
            if second != start:         # otherwise the line cannot be between the two synthetics
                assert len({start, second, _isor_middle_ratio(start, second, direction)}) == 3


def test_isor_lower_bound():
    # FIX: no new synthetic below the ratio 1 (before: a second one with ratio 1 stopped the fit)
    assert _isor_at_lower_bound('down', np.array([1.0, 5.0, 7.0]), 'ISOR')
    assert not _isor_at_lower_bound('down', np.array([3.0, 5.0, 7.0]), 'ISOR')
    assert not _isor_at_lower_bound('up', np.array([1.0, 5.0, 7.0]), 'ISOR')
    assert not _isor_at_lower_bound('down', np.array([1.0, 1.2, 1.4]), 'ABU')


# ------------------------------------------------------------------------- linelist.xkur, OBS
def test_missing_linelist_xkur_stops_before_k2(tmp_path):
    # FIX: before, K2 computed synthetics without lines: every line was 'Out of limit' (99.99)
    path = tmp_path / 'run'
    env = prepare_subset(path)
    (path / 'linelist.xkur').unlink()
    run = run_salvador(path, env)
    assert run.returncode != 0 and 'linelist.xkur not found' in run.output
    assert run.k2_calls == [] and not (path / 'synth_out').exists()


def test_linelist_xkur_contents(tmp_path, monkeypatch, capsys):
    xkur = tmp_path / 'linelist.xkur'
    monkeypatch.setattr(k2i, 'K2_LINELIST', str(xkur))
    xkur.write_text('#ATOMS\n#MOLECULES\n')
    with pytest.raises(SystemExit, match='lists no linelist'):
        k2i.check_k2_linelist()
    xkur.write_text('#TIO\n')                       # the TiO lines of K2 itself: no file to list
    k2i.check_k2_linelist()
    atoms = tmp_path / 'atoms.dat'
    atoms.write_text('lines\n')
    xkur.write_text(f'#ATOMS\n{atoms}\n{tmp_path / "missing.dat"}\n')
    k2i.check_k2_linelist()
    assert '1 of the 2 linelists do not exist or are empty' in capsys.readouterr().out


def test_missing_obs_file_stops_with_a_message(tmp_path):
    path = tmp_path / 'run'
    env = prepare_subset(path)
    (path / 'lista.stars').unlink()
    run = run_salvador(path, env)
    assert run.returncode != 0 and 'OBS = lista.stars: file not found' in run.output
    assert 'Traceback' not in run.output

"""NEW (1.9.0): errors of the species with one, two or three lines (summary._clip_and_average, summary.line_errors)."""
import numpy as np
import pytest

from salvador.summary import FE_LINES_MIN, _clip_and_average, line_errors, star_abundance_rows

FE = 6.0 + 0.1 * np.tile([-1.0, 1.0], FE_LINES_MIN)     # Fe I lines, scatter 0.10 dex
SD_FE = np.std(FE, ddof=1)


def star(species, abu, mc, n_fe=FE.size):
    """E_XH_INT of the species in the rows of a star with n_fe Fe I lines."""
    nelem = np.concatenate([np.full(n_fe, 26.0), np.full(len(abu), species)])
    rows, flags = star_abundance_rows('s', nelem, np.concatenate([FE[:n_fe], abu]), np.concatenate([np.full(n_fe, 99.99), mc]),
                                      np.zeros(nelem.size, dtype=int), feh_model=-1.5)
    return float([r for r in rows if r.split()[1] == f'{species:.2f}'][0].split()[-2])


@pytest.mark.parametrize('species', [22.00, 26.01])
def test_two_equal_lines_have_the_scatter_of_fe(settings, species):
    assert star(species, [5.0, 5.0], [0.02, 0.02]) == pytest.approx(SD_FE / np.sqrt(2), abs=0.006)
    assert star(species, [5.0, 5.0, 5.0], [0.02] * 3) == pytest.approx(SD_FE / np.sqrt(3), abs=0.006)
    assert star(species, [5.0, 5.6], [0.02, 0.02]) == pytest.approx(0.3, abs=0.006)        # larger scatter: kept
    assert star(species, [5.0, 5.0, 5.0, 5.0], [0.02] * 4) == 0.0                         # more lines: as before
    assert star(species, [5.0], [0.02]) == 0.02                                           # one line: Monte Carlo


def test_without_enough_fe_lines_the_monte_carlo_is_the_minimum(settings):
    assert star(22.0, [5.0, 5.0], [0.06, 0.08], n_fe=FE_LINES_MIN - 1) == pytest.approx(0.05)
    assert star(22.0, [5.0, 5.0], [0.06, 99.99], n_fe=FE_LINES_MIN - 1) == 0.0            # no Monte Carlo: as before
    flags = np.zeros(2, dtype=int)
    assert _clip_and_average(np.full(2, 22.0), np.array([5.0, 5.0]), np.full(2, 0.06), 22.0, flags)['stat'] == pytest.approx(0.06 / np.sqrt(2))


def test_line_errors_without_monte_carlo():
    # Monte Carlo kept; missing: sigma_fit max(1, Q); nothing available: 99.99
    out = line_errors([0.03, 99.99, 99.99, 99.99, 99.99], [0.02, 0.02, 0.02, 0.02, 99.999], [1.5, 1.5, 0.8, 99.99, 1.0])
    assert out == pytest.approx([0.03, 0.03, 0.02, 0.02, 99.99])

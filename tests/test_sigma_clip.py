"""Sigma-clipping of the line abundances (SCLIP): one pass with the median and the MAD (1.7.2)."""
import warnings

import numpy as np
from astropy.stats import mad_std, sigma_clip

from salvador.summary import SCLIP_PASSES, _clip_and_average


def test_single_pass(settings):
    # 60 Gaussian lines at SCLIP = 2: repeated passes remove more lines than one pass (before 1.7.2,
    # up to 5 passes); salvador uses one pass
    settings.sclip = 2.0
    abu = np.random.default_rng(4).normal(7.0, 0.1, 60)    # one pass keeps 57 lines, five passes 49
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        one, five = (sigma_clip(abu, sigma=2, maxiters=n, cenfunc='median', stdfunc=mad_std).count() for n in (1, 5))
    assert SCLIP_PASSES == 1 and five < one             # the case shows the difference
    flags = np.zeros(abu.size, dtype=int)
    res = _clip_and_average(np.full(abu.size, 26.0), abu, np.zeros(abu.size), 26.0, flags)
    assert res['n'] == one and np.count_nonzero(flags == 1) == one


def test_no_clip_below_three_lines(settings):
    settings.sclip = 1.0
    flags = np.zeros(2, dtype=int)
    res = _clip_and_average(np.full(2, 26.0), np.array([7.0, 8.0]), np.zeros(2), 26.0, flags)
    assert res['n'] == 2 and list(flags) == [1, 1]

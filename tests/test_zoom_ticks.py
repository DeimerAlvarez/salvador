"""Ticks of the wavelength axis of the zoom panel (zoom_ticks): the labels do not overlap and are
inside the panel, also for the narrow fit regions of the weak lines."""
import numpy as np
import pytest

from salvador.plotting import LABEL_GAP, label_width, zoom_ticks

WIDTH_PT = 12 * 0.30 * 72          # zoom panel: 30% of a 12 inch figure


def labels(x0, x1):
    """(left, right) edges [A] of the centred labels."""
    ticks, decimals = zoom_ticks(x0, x1, WIDTH_PT)
    half = [label_width(t, decimals, 12) / 2 * (x1 - x0) / WIDTH_PT for t in ticks]
    return ticks, decimals, [(t - h, t + h) for t, h in zip(ticks, half)]


@pytest.mark.parametrize('centre', [4642.228, 6707.768, 8806.756, 15000.0])
@pytest.mark.parametrize('width', [0.08, 0.12, 0.27, 0.5, 1.12, 2.0, 3.0, 6.0])
def test_labels_do_not_overlap_and_are_inside(centre, width):
    x0, x1 = centre - width / 2, centre + width / 2
    ticks, _, edges = labels(x0, x1)
    assert ticks and all(x0 <= left and right <= x1 for left, right in edges)
    assert all(b[0] - a[1] >= (LABEL_GAP - 1) * (a[1] - a[0]) - 1e-9 for a, b in zip(edges, edges[1:]))


def test_narrow_region_of_a_weak_line():
    # FIX: Sm II 4642.228, fit region 0.25 A: before, 4642.20, 4642.25 and 4642.30 overlapped
    ticks, decimals, _ = labels(4642.09, 4642.36)
    assert ticks == [4642.2, 4642.3] and decimals == 1


def test_labels_have_the_decimals_of_the_step():
    ticks, decimals, _ = labels(5000.0, 5000.12)
    assert decimals == 2 and np.allclose(np.diff(ticks), 0.05)
    assert labels(6000.0, 6003.0)[:2] == ([6001.0, 6002.0], 0)

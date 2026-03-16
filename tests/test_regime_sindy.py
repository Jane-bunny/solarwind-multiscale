import numpy as np

from solarwind.dynamics.regime_sindy import find_regime_segments


def test_find_regime_segments_detects_contiguous_runs() -> None:
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 0])
    segments = find_regime_segments(labels, min_length=1)

    assert segments == {
        0: [(0, 2), (5, 8)],
        1: [(2, 5)],
    }


def test_find_regime_segments_ignores_noise_by_default() -> None:
    labels = np.array([0, 0, -1, -1, 1, 1, 1])
    segments = find_regime_segments(labels, min_length=1)

    assert segments == {
        0: [(0, 2)],
        1: [(4, 7)],
    }


def test_find_regime_segments_applies_minimum_length_filter() -> None:
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0])
    segments = find_regime_segments(labels, min_length=3)

    assert segments == {
        1: [(2, 5)],
        0: [(5, 9)],
    }

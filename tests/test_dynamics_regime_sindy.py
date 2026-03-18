import numpy as np
import pytest

from solarwind.dynamics.regime_sindy import find_regime_segments, fit_sindy_by_regime


def test_find_regime_segments_detects_contiguous_runs() -> None:
    """Test that contiguous runs of each regime label are returned as separate segments."""
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 0])
    segments = find_regime_segments(labels, min_length=1)

    assert segments == {
        0: [(0, 2), (5, 8)],
        1: [(2, 5)],
    }


def test_find_regime_segments_ignores_noise_by_default() -> None:
    """Test that noise labels are excluded from the returned regime segments by default."""
    labels = np.array([0, 0, -1, -1, 1, 1, 1])
    segments = find_regime_segments(labels, min_length=1)

    assert segments == {
        0: [(0, 2)],
        1: [(4, 7)],
    }


def test_find_regime_segments_applies_minimum_length_filter() -> None:
    """Test that segments shorter than the minimum accepted length are filtered out."""
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0])
    segments = find_regime_segments(labels, min_length=3)

    assert segments == {
        1: [(2, 5)],
        0: [(5, 9)],
    }


def test_fit_sindy_by_regime_rejects_empty_accepted_segment_sets() -> None:
    """Test that regime-aware fitting fails clearly when no segments survive filtering."""
    X = np.ones((10, 2))
    labels = np.zeros(10, dtype=int)

    with pytest.raises(ValueError, match="No accepted regime segments were found"):
        fit_sindy_by_regime(X, labels, min_segment_length=50)

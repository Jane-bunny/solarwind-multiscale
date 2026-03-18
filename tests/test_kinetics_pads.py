import numpy as np
import pytest

from solarwind.kinetics.pads import (
    _normalize_pad_axes,
    _select_energy_indices,
    plot_energy_resolved_pads,
    summarize_pad_shape,
)


def test_select_energy_indices_spreads_representative_bins() -> None:
    """Test that representative energy-bin selection spans the available range deterministically."""
    indices = _select_energy_indices(10, 3)

    assert indices == [0, 4, 9]


def test_select_energy_indices_rejects_invalid_arguments() -> None:
    """Test that energy-bin selection validates positive energy and panel counts."""
    with pytest.raises(ValueError, match="n_energy must be at least 1"):
        _select_energy_indices(0, 3)
    with pytest.raises(ValueError, match="max_panels must be at least 1"):
        _select_energy_indices(3, 0)


def test_normalize_pad_axes_keeps_primary_convention() -> None:
    """Test that PAD arrays already in (n_times, n_pitch, n_energy) order are preserved."""
    pad_data = np.arange(5 * 3 * 2).reshape(5, 3, 2)

    normalized = _normalize_pad_axes(pad_data)

    np.testing.assert_array_equal(normalized, pad_data)


def test_normalize_pad_axes_transposes_supported_alternate_convention() -> None:
    """Test that PAD arrays in (n_energy, n_pitch, n_times) order are transposed correctly."""
    pad_data = np.arange(2 * 3 * 5).reshape(2, 3, 5)

    normalized = _normalize_pad_axes(pad_data)

    assert normalized.shape == (5, 3, 2)
    np.testing.assert_array_equal(normalized, np.transpose(pad_data, (2, 1, 0)))


def test_normalize_pad_axes_rejects_ambiguous_shapes() -> None:
    """Test that ambiguous PAD axis orders raise a clear validation error."""
    pad_data = np.ones((4, 3, 4))

    with pytest.raises(ValueError, match="axis order is ambiguous"):
        _normalize_pad_axes(pad_data)


def test_summarize_pad_shape_reports_normalized_dimensions() -> None:
    """Test that PAD shape summaries are reported after axis normalization."""
    pad_data = np.ones((2, 3, 5))

    summary = summarize_pad_shape(pad_data)

    assert summary == {"n_times": 5, "n_pitch": 3, "n_energy": 2}


def test_plot_energy_resolved_pads_validates_time_axis_length() -> None:
    """Test that PAD plotting rejects time axes whose length does not match the time dimension."""
    pad_data = np.ones((5, 3, 2))

    with pytest.raises(ValueError, match="time_axis must be a 1D array with length n_times"):
        plot_energy_resolved_pads(pad_data, time_axis=np.arange(4))

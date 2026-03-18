import numpy as np
import pytest

from solarwind.dynamics.derivatives import compute_time_derivative


def test_compute_time_derivative_finite_difference_matches_linear_slope() -> None:
    """Test that finite-difference derivatives recover the slope of a linear signal."""
    time = np.arange(5, dtype=float)
    X = np.column_stack([2.0 * time + 1.0, -3.0 * time + 4.0])

    dXdt = compute_time_derivative(X, dt=1.0, method="finite_difference")

    expected = np.column_stack([np.full(5, 2.0), np.full(5, -3.0)])
    np.testing.assert_allclose(dXdt, expected)


def test_compute_time_derivative_savgol_preserves_shape_and_polynomial_derivative() -> None:
    """Test that Savitzky-Golay derivatives preserve shape and recover a simple polynomial slope."""
    time = np.arange(11, dtype=float)
    X = np.column_stack([time**2, 3.0 * time + 2.0])

    dXdt = compute_time_derivative(
        X,
        dt=1.0,
        method="savitzky_golay",
        window_length=5,
        polyorder=2,
    )

    expected = np.column_stack([2.0 * time, np.full(time.shape[0], 3.0)])
    assert dXdt.shape == X.shape
    np.testing.assert_allclose(dXdt, expected, atol=1e-10)


def test_compute_time_derivative_rejects_nonpositive_dt() -> None:
    """Test that nonpositive time spacing is rejected."""
    X = np.ones((5, 2))

    with pytest.raises(ValueError, match="dt must be positive"):
        compute_time_derivative(X, dt=0.0)


def test_compute_time_derivative_rejects_invalid_method() -> None:
    """Test that unsupported derivative methods raise a clear validation error."""
    X = np.ones((5, 2))

    with pytest.raises(ValueError, match="method must be 'finite_difference' or 'savitzky_golay'"):
        compute_time_derivative(X, method="invalid")


def test_compute_time_derivative_rejects_even_savgol_window() -> None:
    """Test that Savitzky-Golay derivative estimation requires an odd window length."""
    X = np.ones((5, 2))

    with pytest.raises(ValueError, match="window_length must be odd"):
        compute_time_derivative(
            X,
            method="savitzky_golay",
            window_length=4,
            polyorder=2,
        )


def test_compute_time_derivative_rejects_window_not_greater_than_polyorder() -> None:
    """Test that the Savitzky-Golay window must be larger than the polynomial order."""
    X = np.ones((5, 2))

    with pytest.raises(ValueError, match="window_length must be greater than polyorder"):
        compute_time_derivative(
            X,
            method="savitzky_golay",
            window_length=3,
            polyorder=3,
        )


def test_compute_time_derivative_rejects_window_longer_than_series() -> None:
    """Test that Savitzky-Golay windows cannot exceed the number of time samples."""
    X = np.ones((5, 2))

    with pytest.raises(ValueError, match="window_length cannot exceed the number of time samples"):
        compute_time_derivative(
            X,
            method="savitzky_golay",
            window_length=7,
            polyorder=2,
        )

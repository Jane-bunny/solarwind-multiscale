from types import SimpleNamespace

import numpy as np
import pytest

from solarwind.dynamics.equations import (
    count_active_terms,
    format_equations,
    format_equations_from_result,
    format_single_equation,
)


def test_format_single_equation_returns_zero_when_no_terms_survive() -> None:
    """Test that an all-zero coefficient vector formats to an explicit zero equation."""
    coefficients = np.array([0.0, 0.0, 0.0])

    equation = format_single_equation(
        coefficients,
        ["1", "x", "y"],
        lhs_name="x",
    )

    assert equation == "dx/dt = 0"


def test_format_single_equation_formats_bias_and_signed_terms_cleanly() -> None:
    """Test that bias terms omit '*1' and positive/negative signs format cleanly."""
    coefficients = np.array([1.5, -2.0, 0.25])

    equation = format_single_equation(
        coefficients,
        ["1", "x", "x*y"],
        lhs_name="x",
        precision=2,
    )

    assert equation == "dx/dt = 1.50 - 2.00*x + 0.25*x*y"


def test_format_equations_formats_one_equation_per_state() -> None:
    """Test that a coefficient matrix is formatted into one equation per target state."""
    Xi = np.array(
        [
            [1.0, 0.0],
            [0.5, -1.0],
        ]
    )

    equations = format_equations(
        Xi,
        state_names=["x", "y"],
        library_names=["1", "x"],
        precision=1,
    )

    assert equations == [
        "dx/dt = 1.0 + 0.5*x",
        "dy/dt = - 1.0*x",
    ]


def test_count_active_terms_counts_active_coefficients_per_equation() -> None:
    """Test that active-term counts are computed column-wise from the Xi matrix."""
    Xi = np.array(
        [
            [1.0, 0.0],
            [1e-13, -2.0],
            [0.5, 3.0],
        ]
    )

    counts = count_active_terms(Xi)

    np.testing.assert_array_equal(counts, np.array([2, 2]))


def test_format_equations_from_result_adds_header_and_scaling_note() -> None:
    """Test that fit-result formatting includes the expected header lines when requested."""
    result = SimpleNamespace(
        Xi=np.array([[1.0], [0.5]]),
        state_names=["x"],
        library_names=["1", "x"],
        scale=True,
    )

    formatted = format_equations_from_result(result, precision=1, include_header=True)

    assert "Discovered SINDy equations" in formatted
    assert "(equations expressed in scaled state coordinates)" in formatted
    assert "dx/dt = 1.0 + 0.5*x" in formatted


def test_format_equations_rejects_shape_mismatch() -> None:
    """Test that library-name mismatches raise a clear validation error."""
    Xi = np.array([[1.0], [0.5]])

    with pytest.raises(ValueError, match="library_names length must match"):
        format_equations(Xi, state_names=["x"], library_names=["1"])

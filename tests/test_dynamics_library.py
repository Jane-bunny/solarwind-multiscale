import numpy as np
import pytest

from solarwind.dynamics.library import build_polynomial_library


def test_build_polynomial_library_degree_one_returns_bias_and_linear_terms() -> None:
    """Test that a degree-1 library returns bias and linear terms in state order."""
    X = np.array([[1.0, 2.0], [3.0, 4.0]])

    Theta, names = build_polynomial_library(
        X,
        state_names=["a", "b"],
        degree=1,
    )

    expected = np.array(
        [
            [1.0, 1.0, 2.0],
            [1.0, 3.0, 4.0],
        ]
    )
    np.testing.assert_allclose(Theta, expected)
    assert names == ["1", "a", "b"]


def test_build_polynomial_library_degree_two_uses_upper_triangular_term_order() -> None:
    """Test that a degree-2 library adds self and pairwise products in upper-triangular order."""
    X = np.array([[2.0, 3.0]])

    Theta, names = build_polynomial_library(
        X,
        state_names=["x", "y"],
        degree=2,
    )

    expected = np.array([[1.0, 2.0, 3.0, 4.0, 6.0, 9.0]])
    np.testing.assert_allclose(Theta, expected)
    assert names == ["1", "x", "y", "x^2", "x*y", "y^2"]


def test_build_polynomial_library_uses_default_state_names_when_missing() -> None:
    """Test that default state names are generated when explicit names are not provided."""
    X = np.array([[1.0, 2.0]])

    _, names = build_polynomial_library(X, degree=1)

    assert names == ["1", "x0", "x1"]


def test_build_polynomial_library_rejects_invalid_degree() -> None:
    """Test that unsupported polynomial degrees raise a clear validation error."""
    X = np.array([[1.0, 2.0]])

    with pytest.raises(ValueError, match="degree currently supports only 1 or 2"):
        build_polynomial_library(X, degree=3)


def test_build_polynomial_library_rejects_mismatched_state_names() -> None:
    """Test that state name length must match the number of state variables."""
    X = np.array([[1.0, 2.0]])

    with pytest.raises(ValueError, match="state_names length must match"):
        build_polynomial_library(X, state_names=["only_one"], degree=1)

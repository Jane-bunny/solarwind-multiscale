from types import SimpleNamespace

import numpy as np

from solarwind.macro.features import _compute_macro_intermediates, build_macro_feature_matrix


def _make_processed_data():
    n = 3
    return SimpleNamespace(
        ground_moments=SimpleNamespace(
            v_rtn=np.array([[400.0, 0.0, 0.0], [410.0, 5.0, 0.0], [420.0, 10.0, 0.0]]),
            n=np.array([5.0, 6.0, 7.0]),
            p_rtn=np.array([[1e-10, 2e-10, 3e-10], [2e-10, 3e-10, 4e-10], [3e-10, 4e-10, 5e-10]]),
            tx_ty_tz_rtn=np.array([[10.0, 20.0, 30.0], [12.0, 24.0, 36.0], [14.0, 28.0, 42.0]]),
        ),
        magnetic=SimpleNamespace(
            B_RTN=np.array([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [7.0, 0.0, 0.0]]),
        ),
    )


def test_compute_macro_intermediates_returns_expected_shapes_and_keys() -> None:
    """Test that macro intermediates expose the expected reusable physical quantities."""
    data = _make_processed_data()

    intermediates = _compute_macro_intermediates(data)

    assert intermediates["v_rtn"].shape == (3, 3)
    assert intermediates["B_RTN_nT"].shape == (3, 3)
    assert intermediates["T_parallel"].shape == (3,)
    assert intermediates["T_perp"].shape == (3,)
    assert intermediates["temperature_anisotropy"].shape == (3,)
    assert intermediates["pressure_anisotropy"].shape == (3,)


def test_compute_macro_intermediates_uses_documented_anisotropy_convention() -> None:
    """Test that temperature anisotropy follows the documented T_perp / T_parallel convention."""
    data = _make_processed_data()

    intermediates = _compute_macro_intermediates(data)

    expected = intermediates["T_perp"] / intermediates["T_parallel"]
    np.testing.assert_allclose(intermediates["temperature_anisotropy"], expected)


def test_build_macro_feature_matrix_returns_expected_shape_and_feature_names() -> None:
    """Test that the macro feature builder returns a finite matrix with the documented feature order."""
    data = _make_processed_data()

    X, feature_names = build_macro_feature_matrix(data)

    assert X.shape == (3, 13)
    assert len(feature_names) == 13
    assert feature_names[:4] == [
        "v_rtn_x_over_vA",
        "v_rtn_y_over_vA",
        "v_rtn_z_over_vA",
        "v_magnitude",
    ]
    assert np.all(np.isfinite(X))


def test_build_macro_feature_matrix_can_return_intermediates() -> None:
    """Test that the feature builder optionally returns the reusable intermediates dictionary."""
    data = _make_processed_data()

    X, feature_names, intermediates = build_macro_feature_matrix(data, return_intermediates=True)

    assert X.shape == (3, 13)
    assert len(feature_names) == 13
    assert "beta_parallel" in intermediates
    assert "valid_B" in intermediates

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from solarwind.dynamics.derivatives import compute_time_derivative
from solarwind.dynamics.library import build_polynomial_library


@dataclass
class SINDyFitResult:
    """Container for a minimal SINDy fit on continuous macro plasma states."""

    Xi: np.ndarray
    state_names: list[str]
    library_names: list[str]
    X_scaled: np.ndarray
    X_dot: np.ndarray
    Theta: np.ndarray
    threshold: float
    scale: bool
    scaler_name: str | None = None
    scaler_min_: np.ndarray | None = None
    scaler_scale_: np.ndarray | None = None


def _validate_state_matrix(X: np.ndarray, *, name: str = "X") -> np.ndarray:
    """Validate a continuous state matrix for SINDy fitting."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array with shape (n_times, n_states).")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return X_arr


def _default_state_names(n_states: int) -> list[str]:
    """Return fallback state names when explicit names are not provided."""
    return [f"x{idx}" for idx in range(n_states)]


def _minmax_scale_state(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Scale each state column independently to [0, 1].

    Constant columns are mapped to zero and assigned a scale denominator of 1
    to avoid division by zero while keeping the transform well-defined.
    """
    X_arr = _validate_state_matrix(X, name="X")
    data_min = np.min(X_arr, axis=0)
    data_max = np.max(X_arr, axis=0)
    data_scale = data_max - data_min
    safe_scale = np.where(data_scale > 0, data_scale, 1.0)
    X_scaled = (X_arr - data_min) / safe_scale
    return X_scaled, data_min, safe_scale


def _stlsq(
    Theta: np.ndarray,
    X_dot: np.ndarray,
    *,
    threshold: float = 0.05,
    max_iter: int = 20,
) -> np.ndarray:
    """Fit sparse coefficients with sequential thresholded least squares."""
    Theta_arr = np.asarray(Theta, dtype=float)
    X_dot_arr = np.asarray(X_dot, dtype=float)

    if Theta_arr.ndim != 2:
        raise ValueError("Theta must be a 2D array with shape (n_times, n_terms).")
    if X_dot_arr.ndim != 2:
        raise ValueError("X_dot must be a 2D array with shape (n_times, n_states).")
    if Theta_arr.shape[0] != X_dot_arr.shape[0]:
        raise ValueError("Theta and X_dot must have the same number of rows.")
    if not np.all(np.isfinite(Theta_arr)):
        raise ValueError("Theta must contain only finite values.")
    if not np.all(np.isfinite(X_dot_arr)):
        raise ValueError("X_dot must contain only finite values.")
    if threshold < 0:
        raise ValueError("threshold must be non-negative.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    n_terms = Theta_arr.shape[1]
    n_states = X_dot_arr.shape[1]
    Xi = np.zeros((n_terms, n_states), dtype=float)

    for state_idx in range(n_states):
        target = X_dot_arr[:, state_idx]
        coeffs = np.linalg.lstsq(Theta_arr, target, rcond=None)[0]
        active: np.ndarray | None = None

        for _ in range(max_iter):
            # Threshold first, then refit only on the surviving support.
            new_active = np.abs(coeffs) >= threshold
            if not np.any(new_active):
                coeffs = np.zeros_like(coeffs)
                break

            if active is not None and np.array_equal(new_active, active):
                coeffs[~new_active] = 0.0
                break

            active = new_active
            coeffs_refit = np.zeros_like(coeffs)
            coeffs_active = np.linalg.lstsq(Theta_arr[:, active], target, rcond=None)[0]
            coeffs_refit[active] = coeffs_active
            coeffs = coeffs_refit

        if active is not None:
            coeffs[~active] = 0.0

        Xi[:, state_idx] = coeffs

    return Xi


def fit_sindy_model(
    X: np.ndarray,
    *,
    state_names: list[str] | None = None,
    dt: float = 1.0,
    derivative_method: str = "savitzky_golay",
    derivative_window_length: int = 11,
    derivative_polyorder: int = 3,
    library_degree: int = 2,
    include_bias: bool = True,
    include_linear: bool = True,
    include_quadratic: bool = True,
    scale: bool = True,
    threshold: float = 0.05,
    max_iter: int = 20,
) -> SINDyFitResult:
    """
    Fit a minimal SINDy model on continuous macro plasma state variables.

    MinMax scaling is optional and supported because it was used in the thesis
    workflow. If scaling is enabled, the discovered equations are expressed in
    scaled state coordinates.
    """
    X_arr = _validate_state_matrix(X, name="X")
    n_states = X_arr.shape[1]

    if state_names is None:
        names = _default_state_names(n_states)
    else:
        names = list(state_names)
        if len(names) != n_states:
            raise ValueError("state_names length must match the number of state variables.")

    if scale:
        X_fit, data_min, data_scale = _minmax_scale_state(X_arr)
        scaler_name = "minmax"
    else:
        X_fit = X_arr.copy()
        data_min = None
        data_scale = None
        scaler_name = None

    X_dot = compute_time_derivative(
        X_fit,
        dt=dt,
        method=derivative_method,
        window_length=derivative_window_length,
        polyorder=derivative_polyorder,
    )
    Theta, library_names = build_polynomial_library(
        X_fit,
        names,
        degree=library_degree,
        include_bias=include_bias,
        include_linear=include_linear,
        include_quadratic=include_quadratic,
    )
    Xi = _stlsq(Theta, X_dot, threshold=threshold, max_iter=max_iter)

    return SINDyFitResult(
        Xi=Xi,
        state_names=names,
        library_names=library_names,
        X_scaled=X_fit,
        X_dot=X_dot,
        Theta=Theta,
        threshold=threshold,
        scale=scale,
        scaler_name=scaler_name,
        scaler_min_=data_min,
        scaler_scale_=data_scale,
    )


def reconstruct_derivative(
    Theta: np.ndarray,
    Xi: np.ndarray,
) -> np.ndarray:
    """Reconstruct modeled derivatives as Theta @ Xi."""
    Theta_arr = np.asarray(Theta, dtype=float)
    Xi_arr = np.asarray(Xi, dtype=float)
    if Theta_arr.ndim != 2:
        raise ValueError("Theta must be a 2D array.")
    if Xi_arr.ndim != 2:
        raise ValueError("Xi must be a 2D array.")
    if Theta_arr.shape[1] != Xi_arr.shape[0]:
        raise ValueError("Theta columns must match Xi rows.")
    if not np.all(np.isfinite(Theta_arr)):
        raise ValueError("Theta must contain only finite values.")
    if not np.all(np.isfinite(Xi_arr)):
        raise ValueError("Xi must contain only finite values.")
    return Theta_arr @ Xi_arr

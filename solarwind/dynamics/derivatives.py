from __future__ import annotations

import numpy as np

try:
    from scipy.signal import savgol_filter
except ImportError:  # pragma: no cover - optional dependency path
    savgol_filter = None


def _validate_state_array(X: np.ndarray, *, name: str) -> np.ndarray:
    """Validate a continuous state array for derivative estimation."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array with shape (n_times, n_states).")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return X_arr


def compute_time_derivative(
    X: np.ndarray,
    *,
    dt: float = 1.0,
    method: str = "savitzky_golay",
    window_length: int = 11,
    polyorder: int = 3,
) -> np.ndarray:
    """
    Compute time derivatives of continuous macro plasma states for later SINDy.

    Savitzky-Golay smoothing is the recommended default for noisy spacecraft
    data because it estimates derivatives while reducing measurement noise.
    """
    X_arr = _validate_state_array(X, name="X")

    if dt <= 0:
        raise ValueError("dt must be positive.")

    if method == "finite_difference":
        return np.gradient(X_arr, dt, axis=0)

    if method != "savitzky_golay":
        raise ValueError("method must be 'finite_difference' or 'savitzky_golay'.")

    if savgol_filter is None:
        raise ImportError(
            "Savitzky-Golay derivative estimation requires SciPy. "
            "Install scipy or use method='finite_difference'."
        )
    if window_length % 2 == 0:
        raise ValueError("window_length must be odd for savitzky_golay.")
    if window_length <= polyorder:
        raise ValueError("window_length must be greater than polyorder.")
    if window_length > X_arr.shape[0]:
        raise ValueError("window_length cannot exceed the number of time samples.")

    dXdt = np.empty_like(X_arr, dtype=float)
    for state_idx in range(X_arr.shape[1]):
        dXdt[:, state_idx] = savgol_filter(
            X_arr[:, state_idx],
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=dt,
            mode="interp",
        )
    return dXdt

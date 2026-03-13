from __future__ import annotations

import numpy as np

from solarwind.macro.features import _compute_macro_intermediates


def _validate_state_matrix(X: np.ndarray, *, name: str) -> np.ndarray:
    """Validate a continuous state matrix for later dynamical modelling."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array.")
    if not np.all(np.isfinite(X_arr)):
        raise RuntimeError(f"{name} contains NaN or inf values.")
    return X_arr


def build_macro_state_thermo_magnetic(
    data,
    *,
    b_floor_T: float = 1e-12,
    return_names: bool = True,
) -> tuple[np.ndarray, list[str]] | np.ndarray:
    """
    Build the recommended thermo-magnetic macro state for later SINDy modelling.

    This state captures flow, density, field-aligned thermal structure, and
    magnetic-field components without introducing excessive redundancy.
    """
    intermediates = _compute_macro_intermediates(data, b_floor_T=b_floor_T)

    X_state = np.column_stack(
        [
            intermediates["v_rtn"][:, 0],
            intermediates["v_rtn"][:, 1],
            intermediates["v_rtn"][:, 2],
            intermediates["n_cm3"],
            intermediates["T_parallel"],
            intermediates["T_perp"],
            intermediates["B_RTN_nT"][:, 0],
            intermediates["B_RTN_nT"][:, 1],
            intermediates["B_RTN_nT"][:, 2],
        ]
    )
    X_state = _validate_state_matrix(X_state, name="thermo-magnetic macro state")

    names = [
        "v_r",
        "v_t",
        "v_n",
        "n",
        "T_parallel",
        "T_perp",
        "B_r",
        "B_t",
        "B_n",
    ]
    if return_names:
        return X_state, names
    return X_state


def build_macro_state_minimal(
    data,
    *,
    return_names: bool = True,
) -> tuple[np.ndarray, list[str]] | np.ndarray:
    """
    Build a minimal macro state for later SINDy baseline comparisons.

    This lighter state keeps only bulk flow, density, and magnetic-field
    components.
    """
    v_rtn = np.asarray(data.ground_moments.v_rtn, dtype=float)
    n_cm3 = np.asarray(data.ground_moments.n, dtype=float)
    B_RTN_nT = np.asarray(data.magnetic.B_RTN, dtype=float)

    n_times = n_cm3.shape[0]
    if n_cm3.ndim != 1:
        raise ValueError("ground_moments.n must be a 1D array.")
    if v_rtn.shape != (n_times, 3):
        raise ValueError("ground_moments.v_rtn must have shape (n_times, 3).")
    if B_RTN_nT.shape != (n_times, 3):
        raise ValueError("magnetic.B_RTN must have shape (n_times, 3).")

    X_state = np.column_stack(
        [
            v_rtn[:, 0],
            v_rtn[:, 1],
            v_rtn[:, 2],
            n_cm3,
            B_RTN_nT[:, 0],
            B_RTN_nT[:, 1],
            B_RTN_nT[:, 2],
        ]
    )
    X_state = _validate_state_matrix(X_state, name="minimal macro state")

    names = [
        "v_r",
        "v_t",
        "v_n",
        "n",
        "B_r",
        "B_t",
        "B_n",
    ]
    if return_names:
        return X_state, names
    return X_state


def build_macro_state_thesis_rich(
    data,
    *,
    return_names: bool = True,
) -> tuple[np.ndarray, list[str]] | np.ndarray:
    """
    Build a richer thesis-style macro state for comparison experiments.

    This state retains directional flow, density, pressure, temperature, and
    magnetic-field components as a higher-dimensional alternative to the
    recommended thermo-magnetic state.
    """
    v_rtn = np.asarray(data.ground_moments.v_rtn, dtype=float)
    n_cm3 = np.asarray(data.ground_moments.n, dtype=float)
    p_rtn = np.asarray(data.ground_moments.p_rtn, dtype=float)
    T_diag_eV = np.asarray(data.ground_moments.tx_ty_tz_rtn, dtype=float)
    B_RTN_nT = np.asarray(data.magnetic.B_RTN, dtype=float)

    n_times = n_cm3.shape[0]
    if n_cm3.ndim != 1:
        raise ValueError("ground_moments.n must be a 1D array.")
    if v_rtn.shape != (n_times, 3):
        raise ValueError("ground_moments.v_rtn must have shape (n_times, 3).")
    if p_rtn.shape not in {(n_times, 3), (n_times, 6)}:
        raise ValueError("ground_moments.p_rtn must have shape (n_times, 3) or (n_times, 6).")
    if T_diag_eV.shape != (n_times, 3):
        raise ValueError("ground_moments.tx_ty_tz_rtn must have shape (n_times, 3).")
    if B_RTN_nT.shape != (n_times, 3):
        raise ValueError("magnetic.B_RTN must have shape (n_times, 3).")

    X_state = np.column_stack(
        [
            v_rtn[:, 0],
            v_rtn[:, 1],
            v_rtn[:, 2],
            n_cm3,
            p_rtn[:, 0],
            p_rtn[:, 1],
            p_rtn[:, 2],
            T_diag_eV[:, 0],
            T_diag_eV[:, 1],
            T_diag_eV[:, 2],
            B_RTN_nT[:, 0],
            B_RTN_nT[:, 1],
            B_RTN_nT[:, 2],
        ]
    )
    X_state = _validate_state_matrix(X_state, name="thesis-rich macro state")

    names = [
        "v_r",
        "v_t",
        "v_n",
        "n",
        "p_r",
        "p_t",
        "p_n",
        "T_r",
        "T_t",
        "T_n",
        "B_r",
        "B_t",
        "B_n",
    ]
    if return_names:
        return X_state, names
    return X_state

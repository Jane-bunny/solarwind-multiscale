from __future__ import annotations

import numpy as np


def _validate_state_matrix(X: np.ndarray) -> np.ndarray:
    """Validate a state matrix before building a candidate library."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_times, n_states).")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")
    return X_arr


def _default_state_names(n_states: int) -> list[str]:
    """Return default state names when explicit names are not provided."""
    return [f"x{idx}" for idx in range(n_states)]


def build_polynomial_library(
    X: np.ndarray,
    state_names: list[str] | None = None,
    *,
    degree: int = 2,
    include_bias: bool = True,
    include_linear: bool = True,
    include_quadratic: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """
    Build a minimal polynomial library for sparse dynamical discovery.

    Degree-2 libraries are the recommended default baseline for initial SINDy
    experiments on macro plasma state variables.
    """
    X_arr = _validate_state_matrix(X)
    n_times, n_states = X_arr.shape

    if degree not in {1, 2}:
        raise ValueError("degree currently supports only 1 or 2.")

    if state_names is None:
        names = _default_state_names(n_states)
    else:
        names = list(state_names)
        if len(names) != n_states:
            raise ValueError("state_names length must match the number of state variables.")

    terms: list[np.ndarray] = []
    library_names: list[str] = []

    if include_bias:
        terms.append(np.ones((n_times, 1), dtype=float))
        library_names.append("1")

    if include_linear:
        for idx, name in enumerate(names):
            terms.append(X_arr[:, idx : idx + 1])
            library_names.append(name)

    if degree == 2 and include_quadratic:
        for i in range(n_states):
            for j in range(i, n_states):
                terms.append((X_arr[:, i] * X_arr[:, j])[:, None])
                if i == j:
                    library_names.append(f"{names[i]}^2")
                else:
                    library_names.append(f"{names[i]}*{names[j]}")

    if not terms:
        raise ValueError("Library configuration produced no terms.")

    Theta = np.hstack(terms)
    return Theta, library_names

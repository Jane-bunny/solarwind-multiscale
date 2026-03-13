from __future__ import annotations

import numpy as np


def format_single_equation(
    coefficients: np.ndarray,
    library_names: list[str],
    *,
    lhs_name: str,
    coef_threshold: float = 1e-12,
    precision: int = 4,
) -> str:
    """
    Format one sparse SINDy equation into a readable string.

    Formatting thresholding is independent from the threshold used during
    model fitting. If the fit used scaling, the formatted equation remains in
    scaled coordinates unless transformed back later.
    """
    coeffs = np.asarray(coefficients, dtype=float)
    if coeffs.ndim != 1:
        raise ValueError("coefficients must be a 1D array.")
    if len(library_names) != coeffs.shape[0]:
        raise ValueError("library_names length must match the coefficient vector length.")
    if precision < 0:
        raise ValueError("precision must be non-negative.")

    active_terms: list[tuple[float, str]] = []
    for coef, term_name in zip(coeffs, library_names):
        if abs(coef) > coef_threshold:
            active_terms.append((float(coef), term_name))

    lhs = f"d{lhs_name}/dt"
    if not active_terms:
        return f"{lhs} = 0"

    pieces: list[str] = []
    for idx, (coef, term_name) in enumerate(active_terms):
        abs_text = f"{abs(coef):.{precision}f}"
        if term_name == "1":
            core = abs_text
        else:
            core = f"{abs_text}*{term_name}"

        if idx == 0:
            prefix = "- " if coef < 0 else ""
        else:
            prefix = " - " if coef < 0 else " + "
        pieces.append(prefix + core)

    return f"{lhs} = {''.join(pieces)}"


def format_equations(
    Xi: np.ndarray,
    state_names: list[str],
    library_names: list[str],
    *,
    coef_threshold: float = 1e-12,
    precision: int = 4,
) -> list[str]:
    """
    Format all sparse SINDy equations from a coefficient matrix.

    These helpers are intended for readable inspection of sparse equations, not
    for symbolic manipulation.
    """
    Xi_arr = np.asarray(Xi, dtype=float)
    if Xi_arr.ndim != 2:
        raise ValueError("Xi must be a 2D array with shape (n_terms, n_states).")
    if Xi_arr.shape[0] != len(library_names):
        raise ValueError("library_names length must match the number of Xi rows.")
    if Xi_arr.shape[1] != len(state_names):
        raise ValueError("state_names length must match the number of Xi columns.")

    return [
        format_single_equation(
            Xi_arr[:, state_idx],
            library_names,
            lhs_name=state_name,
            coef_threshold=coef_threshold,
            precision=precision,
        )
        for state_idx, state_name in enumerate(state_names)
    ]


def format_equations_from_result(
    result,
    *,
    coef_threshold: float = 1e-12,
    precision: int = 4,
    include_header: bool = True,
) -> str:
    """
    Format all equations from a SINDy fit result into a multi-line string.

    If the fit used scaling, the formatted equations are expressed in scaled
    state coordinates.
    """
    equations = format_equations(
        result.Xi,
        result.state_names,
        result.library_names,
        coef_threshold=coef_threshold,
        precision=precision,
    )

    lines: list[str] = []
    if include_header:
        lines.append("Discovered SINDy equations")
        if getattr(result, "scale", False):
            lines.append("(equations expressed in scaled state coordinates)")

    lines.extend(equations)
    return "\n".join(lines)


def count_active_terms(
    Xi: np.ndarray,
    *,
    coef_threshold: float = 1e-12,
) -> np.ndarray:
    """
    Count active terms per state equation from a SINDy coefficient matrix.
    """
    Xi_arr = np.asarray(Xi, dtype=float)
    if Xi_arr.ndim != 2:
        raise ValueError("Xi must be a 2D array with shape (n_terms, n_states).")
    return np.sum(np.abs(Xi_arr) > coef_threshold, axis=0)

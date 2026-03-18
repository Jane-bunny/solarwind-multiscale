from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from solarwind.dynamics.regime_sindy import RegimeSINDyResult


def _iter_regime_entries(results: RegimeSINDyResult) -> list[tuple[int, dict[str, Any]]]:
    """Flatten regime-aware results into `(regime, entry)` pairs."""
    entries: list[tuple[int, dict[str, Any]]] = []
    for regime_label, regime_entries in results.items():
        for entry in regime_entries:
            entries.append((int(regime_label), entry))
    return entries


def segment_summary_table(results: RegimeSINDyResult) -> pd.DataFrame:
    """
    Build a one-row-per-segment summary table for regime-aware SINDy fits.

    The coefficient matrix convention is `Xi.shape == (n_library_terms, n_states)`.
    """
    if not results:
        raise ValueError("results must contain at least one accepted regime segment.")

    rows: list[dict[str, Any]] = []
    for regime_label, entry in _iter_regime_entries(results):
        Xi = np.asarray(entry["Xi"], dtype=float)
        if Xi.ndim != 2:
            raise ValueError("Each result entry must contain a 2D Xi coefficient matrix.")

        rows.append(
            {
                "regime": regime_label,
                "segment_index": int(entry["segment_index"]),
                "start": int(entry["start"]),
                "end": int(entry["end"]),
                "n_samples": int(entry["n_samples"]),
                "degree": entry.get("library_degree"),
                "n_library_terms": int(Xi.shape[0]),
                "mean_active_terms": float(entry["mean_active_terms"]),
                "max_active_terms": int(entry["max_active_terms"]),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["regime", "segment_index"], ascending=[True, True]
    ).reset_index(drop=True)


def coefficient_support_mask(Xi: np.ndarray, atol: float = 1e-12) -> np.ndarray:
    """
    Return the active-coefficient mask for a SINDy coefficient matrix.

    `Xi` is expected to have rows as library terms and columns as target state
    equations.
    """
    Xi_arr = np.asarray(Xi, dtype=float)
    if Xi_arr.ndim != 2:
        raise ValueError("Xi must be a 2D array with shape (n_terms, n_states).")
    if atol < 0:
        raise ValueError("atol must be non-negative.")
    return np.abs(Xi_arr) > atol


def regime_support_frequency(
    results: RegimeSINDyResult,
    atol: float = 1e-12,
) -> dict[int, dict[str, Any]]:
    """
    Compute per-regime support frequency matrices across accepted segments.

    For each regime, the returned `frequency` array has shape
    `(n_library_terms, n_states)` and stores the fraction of accepted segments
    where each coefficient is active.
    """
    if atol < 0:
        raise ValueError("atol must be non-negative.")
    if not results:
        raise ValueError("results must contain at least one accepted regime segment.")

    frequency_by_regime: dict[int, dict[str, Any]] = {}
    for regime_label, entries in results.items():
        if not entries:
            raise ValueError(
                f"Regime {int(regime_label)} contains no accepted segments; "
                "support frequencies cannot be computed."
            )

        first_entry = entries[0]
        Xi0 = np.asarray(first_entry["Xi"], dtype=float)
        if Xi0.ndim != 2:
            raise ValueError("Each result entry must contain a 2D Xi coefficient matrix.")

        state_names = list(first_entry.get("state_names", first_entry.get("feature_names", [])))
        model = first_entry.get("model")
        if model is not None and hasattr(model, "library_names"):
            library_names = list(model.library_names)
        else:
            library_names = [f"term_{idx}" for idx in range(Xi0.shape[0])]

        support_sum = np.zeros_like(Xi0, dtype=float)
        for entry in entries:
            Xi = np.asarray(entry["Xi"], dtype=float)
            if Xi.shape != Xi0.shape:
                raise ValueError("All Xi matrices for a regime must have the same shape.")
            support_sum += coefficient_support_mask(Xi, atol=atol)

        frequency_by_regime[int(regime_label)] = {
            "frequency": support_sum / float(len(entries)),
            "feature_names": library_names,
            "state_names": state_names,
            "n_segments": int(len(entries)),
        }

    return frequency_by_regime


def pretty_print_segment_summary(results: RegimeSINDyResult) -> None:
    """Print a concise per-segment summary for quick inspection."""
    summary = segment_summary_table(results)
    if summary.empty:
        print("No accepted regime-aware SINDy segments.")
        return

    for row in summary.itertuples(index=False):
        print(
            f"regime {row.regime}, segment {row.segment_index}: "
            f"[{row.start}, {row.end}) n={row.n_samples}, "
            f"degree={row.degree}, terms={row.n_library_terms}, "
            f"mean_active={row.mean_active_terms:.2f}, max_active={row.max_active_terms}"
        )

from __future__ import annotations

from typing import Any

import numpy as np

from solarwind.dynamics.equations import count_active_terms, format_equations_from_result
from solarwind.dynamics.sindy_model import SINDyFitResult, fit_sindy_model

RegimeSegment = tuple[int, int]
RegimeSegments = dict[int, list[RegimeSegment]]
RegimeSINDyEntry = dict[str, Any]
RegimeSINDyResult = dict[int, list[RegimeSINDyEntry]]


def _validate_labels(labels: np.ndarray) -> np.ndarray:
    """Validate a 1D regime-label array."""
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    return labels_arr


def _validate_state_matrix(X: np.ndarray) -> np.ndarray:
    """Validate a 2D state matrix for regime-aware fitting."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_times, n_states).")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")
    return X_arr


def find_regime_segments(
    labels: np.ndarray,
    *,
    ignore_noise: bool = True,
    min_length: int = 25,
    noise_label: int = -1,
) -> RegimeSegments:
    """
    Find contiguous regime segments from a 1D label array.

    Segments are returned as ``(start, end)`` with ``start`` inclusive and
    ``end`` exclusive. Only consecutive timesteps with the same label belong
    to the same segment.
    """
    labels_arr = _validate_labels(labels)
    if min_length < 1:
        raise ValueError("min_length must be at least 1.")

    segments: RegimeSegments = {}
    if labels_arr.size == 0:
        return segments

    start = 0
    current_label = labels_arr[0]
    for idx in range(1, labels_arr.size + 1):
        segment_ended = idx == labels_arr.size or labels_arr[idx] != current_label
        if not segment_ended:
            continue

        end = idx
        segment_length = end - start
        if segment_length >= min_length:
            if not (ignore_noise and int(current_label) == noise_label):
                segments.setdefault(int(current_label), []).append((start, end))

        if idx < labels_arr.size:
            start = idx
            current_label = labels_arr[idx]

    return segments


def summarize_regime_segments(
    segments_by_regime: RegimeSegments,
) -> dict[int, dict[str, Any]]:
    """Summarize accepted contiguous segments per regime."""
    summary: dict[int, dict[str, Any]] = {}
    for regime_label, segments in segments_by_regime.items():
        lengths = [end - start for start, end in segments]
        summary[int(regime_label)] = {
            "n_segments": len(segments),
            "segment_lengths": lengths,
            "total_samples": int(sum(lengths)),
        }
    return summary


def extract_state_segments(
    X: np.ndarray,
    segments_by_regime: RegimeSegments,
) -> dict[int, list[np.ndarray]]:
    """
    Extract contiguous state submatrices for accepted regime segments.

    Each returned state segment is sliced independently so disjoint runs are
    never mixed before derivative estimation or sparse fitting.
    """
    X_arr = _validate_state_matrix(X)
    extracted: dict[int, list[np.ndarray]] = {}

    for regime_label, segments in segments_by_regime.items():
        extracted[int(regime_label)] = []
        for start, end in segments:
            if not (0 <= start < end <= X_arr.shape[0]):
                raise ValueError("Segment bounds fall outside the state matrix.")
            extracted[int(regime_label)].append(X_arr[start:end, :])

    return extracted


def fit_sindy_on_segment(
    X_segment: np.ndarray,
    *,
    state_names: list[str] | None = None,
    dt: float = 1.0,
    derivative_method: str = "savitzky_golay",
    derivative_window_length: int = 11,
    derivative_polyorder: int = 3,
    library_degree: int = 1,
    include_bias: bool = True,
    include_linear: bool = True,
    include_quadratic: bool = True,
    scale: bool = True,
    threshold: float = 0.05,
    max_iter: int = 20,
) -> SINDyFitResult:
    """Fit one SINDy model on a single contiguous regime segment."""
    X_segment_arr = _validate_state_matrix(X_segment)
    return fit_sindy_model(
        X_segment_arr,
        state_names=state_names,
        dt=dt,
        derivative_method=derivative_method,
        derivative_window_length=derivative_window_length,
        derivative_polyorder=derivative_polyorder,
        library_degree=library_degree,
        include_bias=include_bias,
        include_linear=include_linear,
        include_quadratic=include_quadratic,
        scale=scale,
        threshold=threshold,
        max_iter=max_iter,
    )


def fit_sindy_by_regime(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    state_names: list[str] | None = None,
    dt: float = 1.0,
    derivative_method: str = "savitzky_golay",
    derivative_window_length: int = 11,
    derivative_polyorder: int = 3,
    library_degree: int = 1,
    include_bias: bool = True,
    include_linear: bool = True,
    include_quadratic: bool = True,
    scale: bool = True,
    threshold: float = 0.05,
    max_iter: int = 20,
    ignore_noise: bool = True,
    min_segment_length: int = 25,
    noise_label: int = -1,
    equation_coef_threshold: float = 1e-12,
    equation_precision: int = 4,
) -> RegimeSINDyResult:
    """
    Fit SINDy separately on contiguous segments of each macro regime.

    Noise points are ignored by default, and disjoint segments are never mixed
    into one derivative computation.
    """
    X_arr = _validate_state_matrix(X)
    labels_arr = _validate_labels(labels)
    if X_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError("X and labels must have the same number of timesteps.")

    segments_by_regime = find_regime_segments(
        labels_arr,
        ignore_noise=ignore_noise,
        min_length=min_segment_length,
        noise_label=noise_label,
    )
    if not segments_by_regime:
        raise ValueError(
            "No accepted regime segments were found. "
            "Check labels, ignore_noise, min_segment_length, and derivative settings."
        )

    results: RegimeSINDyResult = {}
    for regime_label, segments in segments_by_regime.items():
        regime_entries: list[RegimeSINDyEntry] = []
        for segment_index, (start, end) in enumerate(segments):
            X_segment = X_arr[start:end, :]
            model = fit_sindy_on_segment(
                X_segment,
                state_names=state_names,
                dt=dt,
                derivative_method=derivative_method,
                derivative_window_length=derivative_window_length,
                derivative_polyorder=derivative_polyorder,
                library_degree=library_degree,
                include_bias=include_bias,
                include_linear=include_linear,
                include_quadratic=include_quadratic,
                scale=scale,
                threshold=threshold,
                max_iter=max_iter,
            )
            equations = format_equations_from_result(
                model,
                coef_threshold=equation_coef_threshold,
                precision=equation_precision,
                include_header=False,
            ).splitlines()
            active_counts = count_active_terms(model.Xi)

            regime_entries.append(
                {
                    "segment_index": int(segment_index),
                    "start": int(start),
                    "end": int(end),
                    "n_samples": int(end - start),
                    "library_degree": int(library_degree),
                    "library_size": int(model.Theta.shape[1]),
                    "model": model,
                    "Xi": model.Xi,
                    "state_names": list(model.state_names),
                    "feature_names": list(model.state_names),
                    "active_terms_per_equation": active_counts,
                    "mean_active_terms": float(np.mean(active_counts)),
                    "max_active_terms": int(np.max(active_counts)),
                    "equations": equations,
                }
            )

        results[int(regime_label)] = regime_entries

    return results


def summarize_regime_fit_results(
    results: RegimeSINDyResult,
) -> list[dict[str, Any]]:
    """Flatten regime-aware fit results into a compact per-segment summary."""
    summary: list[dict[str, Any]] = []
    for regime_label, entries in results.items():
        for entry in entries:
            summary.append(
                {
                    "regime_label": int(regime_label),
                    "segment_index": int(entry["segment_index"]),
                    "start": int(entry["start"]),
                    "end": int(entry["end"]),
                    "n_samples": int(entry["n_samples"]),
                    "library_degree": int(entry["library_degree"]),
                    "library_size": int(entry["library_size"]),
                    "mean_active_terms": float(entry["mean_active_terms"]),
                    "max_active_terms": int(entry["max_active_terms"]),
                }
            )
    return summary

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover - optional dependency fallback
    linear_sum_assignment = None


def _validate_component_means(
    timestamps: np.ndarray,
    means: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned component means against the timestamp axis."""
    timestamps_arr = np.asarray(timestamps)
    means_arr = np.asarray(means, dtype=float)

    if timestamps_arr.ndim != 1:
        raise ValueError("timestamps must be a 1D array.")
    if means_arr.ndim != 3:
        raise ValueError("means must have shape (n_time, n_components, n_dims).")
    if means_arr.shape[0] != timestamps_arr.shape[0]:
        raise ValueError("timestamps length must match the time dimension of means.")

    return timestamps_arr, means_arr


def _validate_component_weights(
    timestamps: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned component weights against the timestamp axis."""
    timestamps_arr = np.asarray(timestamps)
    weights_arr = np.asarray(weights, dtype=float)

    if timestamps_arr.ndim != 1:
        raise ValueError("timestamps must be a 1D array.")
    if weights_arr.ndim != 2:
        raise ValueError("weights must have shape (n_time, n_components).")
    if weights_arr.shape[0] != timestamps_arr.shape[0]:
        raise ValueError("timestamps length must match the time dimension of weights.")

    return timestamps_arr, weights_arr


def _validate_aligned_component_arrays(
    means: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    covariances: np.ndarray | None = None,
    macro_labels: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
]:
    """Validate aligned component arrays and return normalized inputs."""
    means_arr = np.asarray(means, dtype=float)
    if means_arr.ndim != 3:
        raise ValueError("means must have shape (n_times, n_components, n_dims).")

    n_times, n_components, n_dims = means_arr.shape
    if n_dims < 1:
        raise ValueError("means must contain at least one feature dimension.")

    weights_arr: np.ndarray | None = None
    if weights is not None:
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.shape != (n_times, n_components):
            raise ValueError("weights must have shape (n_times, n_components).")

    covariances_arr: np.ndarray | None = None
    if covariances is not None:
        covariances_arr = np.asarray(covariances, dtype=float)
        if covariances_arr.shape != (n_times, n_components, n_dims, n_dims):
            raise ValueError(
                "covariances must have shape (n_times, n_components, n_dims, n_dims)."
            )

    macro_labels_arr: np.ndarray | None = None
    if macro_labels is not None:
        macro_labels_arr = np.asarray(macro_labels)
        if macro_labels_arr.shape != (n_times,):
            raise ValueError("macro_labels must have shape (n_times,).")

    if timestamps is None:
        timestamps_arr = np.arange(n_times, dtype=int)
    else:
        timestamps_arr = np.asarray(timestamps)
        if timestamps_arr.shape != (n_times,):
            raise ValueError("timestamps must have shape (n_times,).")

    return means_arr, weights_arr, covariances_arr, macro_labels_arr, timestamps_arr


def attach_series_by_timestamp_idx(
    component_df: pd.DataFrame,
    values: np.ndarray,
    *,
    column_name: str,
    n_input_timestamps: int | None = None,
) -> pd.DataFrame:
    """
    Attach a 1D time-aligned series to a component dataframe via ``timestamp_idx``.

    The ``component_df`` dataframe uses ``timestamp_idx`` as the canonical time
    axis for aligned micro components. The input ``values`` array is assumed to
    be indexed on that same original processed-data time axis, so each row in
    the dataframe receives ``values[timestamp_idx]`` under ``column_name``.
    """
    required_columns = {"timestamp_idx", "aligned_component", "is_present"}
    missing = required_columns.difference(component_df.columns)
    if missing:
        raise ValueError(f"component_df is missing required columns: {sorted(missing)}")
    if not column_name:
        raise ValueError("column_name must be a non-empty string.")

    values_arr = np.asarray(values)
    if values_arr.ndim != 1:
        raise ValueError("values must be a 1D array indexed by the canonical timestamp axis.")
    if n_input_timestamps is not None and values_arr.shape[0] != n_input_timestamps:
        raise ValueError("values length must match n_input_timestamps when it is provided.")

    timestamp_idx = np.asarray(component_df["timestamp_idx"], dtype=int)
    if timestamp_idx.ndim != 1:
        raise ValueError("component_df['timestamp_idx'] must be 1D.")
    if np.any(timestamp_idx < 0):
        raise ValueError("timestamp_idx values must be non-negative.")
    if timestamp_idx.size > 0 and np.max(timestamp_idx) >= values_arr.shape[0]:
        raise ValueError("timestamp_idx contains values outside the range of the provided series.")

    result_df = component_df.copy()
    result_df[column_name] = values_arr[timestamp_idx]
    return result_df


def _presence_mask_from_means(means: np.ndarray) -> np.ndarray:
    """Treat NaN-padded or partially invalid aligned component slots as absent."""
    means_arr = np.asarray(means, dtype=float)
    return np.all(np.isfinite(means_arr), axis=2)


def _safe_covariance_trace(covariance: np.ndarray) -> float:
    """Return covariance trace or NaN when the covariance is absent/invalid."""
    cov_arr = np.asarray(covariance, dtype=float)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1]:
        return np.nan
    if not np.all(np.isfinite(cov_arr)):
        return np.nan
    return float(np.trace(cov_arr))


def _safe_covariance_det(covariance: np.ndarray) -> float:
    """Return covariance determinant or NaN when the covariance is absent/invalid."""
    cov_arr = np.asarray(covariance, dtype=float)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1]:
        return np.nan
    if not np.all(np.isfinite(cov_arr)):
        return np.nan
    try:
        det = float(np.linalg.det(cov_arr))
    except np.linalg.LinAlgError:
        return np.nan
    if not np.isfinite(det):
        return np.nan
    return det


def _count_gaps_within_span(presence: np.ndarray) -> int:
    """Count absent timestamps between first and last presence."""
    presence_arr = np.asarray(presence, dtype=bool)
    if presence_arr.ndim != 1:
        raise ValueError("presence must be a 1D boolean array.")
    if not np.any(presence_arr):
        return 0
    present_idx = np.flatnonzero(presence_arr)
    span = presence_arr[present_idx[0] : present_idx[-1] + 1]
    return int(np.sum(~span))


def _centered_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Compute a centered rolling mean with edge-aware normalization."""
    values_arr = np.asarray(values, dtype=float)
    if values_arr.ndim != 1:
        raise ValueError("values must be a 1D array.")
    if window < 1:
        raise ValueError("window must be at least 1.")
    if window == 1:
        return values_arr.copy()

    kernel = np.ones(window, dtype=float)
    valid = np.isfinite(values_arr).astype(float)
    filled = np.where(np.isfinite(values_arr), values_arr, 0.0)
    sums = np.convolve(filled, kernel, mode="same")
    counts = np.convolve(valid, kernel, mode="same")
    smoothed = np.full(values_arr.shape, np.nan, dtype=float)
    mask = counts > 0
    smoothed[mask] = sums[mask] / counts[mask]
    return smoothed


def extract_component_timeseries(
    component_summaries: list[dict],
    valid_timestamps: list[int],
) -> dict[str, np.ndarray]:
    """
    Extract time-stacked component parameters from micro GMM summaries.

    The input summaries are expected to come from the micro pipeline, with one
    summary per valid timestamp. This helper collects the fitted component
    means, covariances, weights, and component counts into arrays suitable for
    temporal inspection. When the number of fitted components varies across
    timestamps, the returned arrays are padded with ``NaN`` up to the maximum
    component count so they can still be stacked over time.
    """
    if len(component_summaries) != len(valid_timestamps):
        raise ValueError("component_summaries and valid_timestamps must have the same length.")

    timestamps = np.asarray(valid_timestamps, dtype=int)
    if timestamps.ndim != 1:
        raise ValueError("valid_timestamps must define a 1D sequence of integers.")

    n_time = len(component_summaries)
    n_components_arr = np.zeros(n_time, dtype=int)
    max_components = 0
    n_dims: int | None = None

    parsed_summaries: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, summary in enumerate(component_summaries):
        if not isinstance(summary, dict):
            raise ValueError(f"component_summaries[{idx}] must be a dictionary.")

        means = np.asarray(summary.get("means", np.empty((0, 0))), dtype=float)
        covariances = np.asarray(summary.get("covariances", np.empty((0, 0, 0))), dtype=float)
        weights = np.asarray(summary.get("weights", np.empty((0,))), dtype=float)

        if means.ndim != 2:
            raise ValueError(
                f"component_summaries[{idx}]['means'] must have shape (n_components, n_dims)."
            )
        if covariances.ndim != 3:
            raise ValueError(
                f"component_summaries[{idx}]['covariances'] must have shape "
                "(n_components, n_dims, n_dims)."
            )
        if covariances.shape[0] != means.shape[0]:
            raise ValueError(
                f"component_summaries[{idx}] contains inconsistent component counts across arrays."
            )
        if means.shape[1] != covariances.shape[1] or covariances.shape[1] != covariances.shape[2]:
            raise ValueError(
                f"component_summaries[{idx}] contains incompatible mean/covariance dimensions."
            )
        if weights.ndim != 1:
            raise ValueError(f"component_summaries[{idx}]['weights'] must have shape (n_components,).")
        if means.shape[0] != weights.shape[0]:
            raise ValueError(
                f"component_summaries[{idx}] contains inconsistent component counts across arrays."
            )

        n_components = int(summary.get("n_components", means.shape[0]))
        if n_components != means.shape[0]:
            raise ValueError(
                f"component_summaries[{idx}]['n_components'] does not match the array shapes."
            )

        if n_dims is None:
            n_dims = int(means.shape[1])
        elif means.shape[1] != n_dims:
            raise ValueError("All component summaries must use the same mean-vector dimension.")

        n_components_arr[idx] = n_components
        max_components = max(max_components, n_components)
        parsed_summaries.append((means, covariances, weights))

    n_dims = 0 if n_dims is None else n_dims
    means_stack = np.full((n_time, max_components, n_dims), np.nan, dtype=float)
    covariances_stack = np.full((n_time, max_components, n_dims, n_dims), np.nan, dtype=float)
    weights_stack = np.full((n_time, max_components), np.nan, dtype=float)

    for idx, (means, covariances, weights) in enumerate(parsed_summaries):
        n_components = means.shape[0]
        if n_components == 0:
            continue
        means_stack[idx, :n_components, :] = means
        covariances_stack[idx, :n_components, :, :] = covariances
        weights_stack[idx, :n_components] = weights

    return {
        "timestamps": timestamps,
        "means": means_stack,
        "covariances": covariances_stack,
        "weights": weights_stack,
        "n_components": n_components_arr,
    }


def summarize_component_count_distribution(
    component_summaries: list[dict],
) -> dict[str, object]:
    """
    Summarize how many mixture components were fitted across valid timestamps.
    """
    counts: list[int] = []
    for idx, summary in enumerate(component_summaries):
        if not isinstance(summary, dict):
            raise ValueError(f"component_summaries[{idx}] must be a dictionary.")
        n_components = int(summary.get("n_components", 0))
        if n_components < 0:
            raise ValueError("n_components values must be non-negative.")
        counts.append(n_components)

    if not counts:
        return {
            "n_valid_timestamps": 0,
            "min_components": 0,
            "max_components": 0,
            "unique_components": [],
            "component_count_histogram": {},
        }

    counts_arr = np.asarray(counts, dtype=int)
    unique_counts, histogram = np.unique(counts_arr, return_counts=True)
    return {
        "n_valid_timestamps": int(counts_arr.size),
        "min_components": int(np.min(counts_arr)),
        "max_components": int(np.max(counts_arr)),
        "unique_components": unique_counts.tolist(),
        "component_count_histogram": {
            int(count): int(freq) for count, freq in zip(unique_counts, histogram)
        },
    }


def select_consistent_component_subset(
    component_timeseries: dict[str, np.ndarray],
    *,
    target_n: int | None = None,
) -> dict[str, np.ndarray | int]:
    """
    Select timestamps with a consistent fitted component count from stacked summaries.

    The input is expected to be the dictionary returned by
    ``extract_component_timeseries(...)``. When ``target_n`` is omitted, the
    maximum fitted component count present in ``n_components`` is used.
    """
    required_keys = {"timestamps", "means", "covariances", "weights", "n_components"}
    missing = required_keys.difference(component_timeseries.keys())
    if missing:
        raise ValueError(f"component_timeseries is missing required keys: {sorted(missing)}")

    timestamps = np.asarray(component_timeseries["timestamps"], dtype=int)
    means = np.asarray(component_timeseries["means"], dtype=float)
    covariances = np.asarray(component_timeseries["covariances"], dtype=float)
    weights = np.asarray(component_timeseries["weights"], dtype=float)
    n_components = np.asarray(component_timeseries["n_components"], dtype=int)

    n_time = timestamps.shape[0]
    if means.ndim != 3 or means.shape[0] != n_time:
        raise ValueError("means must have shape (n_time, n_components_max, n_dims).")
    if covariances.ndim != 4 or covariances.shape[0] != n_time:
        raise ValueError("covariances must have shape (n_time, n_components_max, n_dims, n_dims).")
    if weights.ndim != 2 or weights.shape[0] != n_time:
        raise ValueError("weights must have shape (n_time, n_components_max).")
    if n_components.shape != (n_time,):
        raise ValueError("n_components must have shape (n_time,).")

    if target_n is None:
        target_n = int(np.max(n_components)) if n_components.size > 0 else 0
    if target_n < 0:
        raise ValueError("target_n must be non-negative.")

    mask = n_components == target_n
    if n_time > 0 and not np.any(mask):
        raise ValueError(f"No timestamps were fitted with n_components == {target_n}.")

    return {
        "target_n": int(target_n),
        "mask": mask,
        "timestamps": timestamps[mask],
        "means": means[mask, :target_n, :],
        "covariances": covariances[mask, :target_n, :, :],
        "weights": weights[mask, :target_n],
        "n_components": n_components[mask],
    }


def _greedy_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    """Fallback one-to-one matching when SciPy is unavailable."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows != n_cols:
        raise ValueError("cost_matrix must be square for greedy assignment.")

    chosen_cols: set[int] = set()
    assignment = np.full(n_rows, -1, dtype=int)

    for row in range(n_rows):
        available_cols = [col for col in range(n_cols) if col not in chosen_cols]
        if not available_cols:
            raise RuntimeError("Failed to compute a complete greedy assignment.")
        best_col = min(available_cols, key=lambda col: float(cost_matrix[row, col]))
        assignment[row] = best_col
        chosen_cols.add(best_col)

    return assignment


def _component_permutation(prev_means: np.ndarray, curr_means: np.ndarray) -> np.ndarray:
    """Compute a permutation that aligns current means to the previous ordering."""
    cost_matrix = np.linalg.norm(prev_means[:, None, :] - curr_means[None, :, :], axis=2)

    if linear_sum_assignment is not None:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        permutation = np.full(prev_means.shape[0], -1, dtype=int)
        permutation[row_ind] = col_ind
        return permutation

    return _greedy_assignment(cost_matrix)


def _slot_permutation_with_missing(
    prev_means: np.ndarray,
    curr_means: np.ndarray,
) -> np.ndarray:
    """Align current components to previous slots while allowing NaN-padded absence."""
    n_components = prev_means.shape[0]
    permutation = np.full(n_components, -1, dtype=int)

    prev_present = np.all(np.isfinite(prev_means), axis=1)
    curr_present = np.all(np.isfinite(curr_means), axis=1)
    prev_idx = np.flatnonzero(prev_present)
    curr_idx = np.flatnonzero(curr_present)

    if curr_idx.size == 0:
        return permutation

    assigned_curr: set[int] = set()

    if prev_idx.size > 0:
        matched_curr_local = _component_permutation(prev_means[prev_idx], curr_means[curr_idx])
        valid_prev_mask = matched_curr_local >= 0
        if np.any(valid_prev_mask):
            matched_prev = prev_idx[valid_prev_mask]
            matched_curr = curr_idx[matched_curr_local[valid_prev_mask]]
            permutation[matched_prev] = matched_curr
            assigned_curr.update(int(idx) for idx in matched_curr)

    remaining_curr = [int(idx) for idx in curr_idx if int(idx) not in assigned_curr]
    remaining_slots = [idx for idx in range(n_components) if permutation[idx] == -1]
    for slot_idx, curr_idx_val in zip(remaining_slots, remaining_curr):
        permutation[slot_idx] = curr_idx_val

    return permutation


def align_components_by_mean(
    means: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """
    Align GMM components across timestamps to reduce label switching.

    Gaussian mixture components are not intrinsically ordered, so the same
    physical population may appear under different component indices at
    different timestamps. This helper addresses that label-switching problem
    by matching each timestamp's component means in velocity space to the
    previous aligned timestamp using one-to-one nearest assignments.
    """
    means_arr = np.asarray(means, dtype=float)
    if means_arr.ndim != 3:
        raise ValueError("means must have shape (n_time, n_components, n_dims).")

    weights_arr: np.ndarray | None = None
    if weights is not None:
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.ndim != 2:
            raise ValueError("weights must have shape (n_time, n_components).")
        if weights_arr.shape != means_arr.shape[:2]:
            raise ValueError("weights shape must match the first two dimensions of means.")

    n_time, n_components, _ = means_arr.shape
    aligned_means = means_arr.copy()
    aligned_weights = None if weights_arr is None else weights_arr.copy()
    permutations = np.tile(np.arange(n_components, dtype=int), (n_time, 1))

    for time_idx in range(1, n_time):
        permutation = _slot_permutation_with_missing(
            aligned_means[time_idx - 1],
            means_arr[time_idx],
        )
        aligned_means[time_idx] = np.full_like(aligned_means[time_idx], np.nan)
        valid_slots = permutation >= 0
        aligned_means[time_idx, valid_slots] = means_arr[time_idx, permutation[valid_slots], :]
        if aligned_weights is not None:
            aligned_weights[time_idx] = np.full_like(aligned_weights[time_idx], np.nan)
            aligned_weights[time_idx, valid_slots] = weights_arr[time_idx, permutation[valid_slots]]
        permutations[time_idx] = permutation

    return aligned_means, aligned_weights, permutations


def plot_component_mean_evolution(
    timestamps: np.ndarray,
    means: np.ndarray,
    component_index: int,
) -> tuple[Figure, Axes]:
    """
    Plot the temporal evolution of one aligned component mean in velocity space.
    """
    timestamps_arr, means_arr = _validate_component_means(timestamps, means)
    if not 0 <= component_index < means_arr.shape[1]:
        raise ValueError("component_index must be within the component dimension of means.")

    component_means = means_arr[:, component_index, :]

    fig, ax = plt.subplots(figsize=(8, 4))
    for dim_idx in range(component_means.shape[1]):
        ax.plot(timestamps_arr, component_means[:, dim_idx], label=f"mean_v{dim_idx}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Mean velocity (m/s)")
    ax.set_title(f"Mean Velocity Evolution for Component {component_index}")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_component_weight_evolution(
    timestamps: np.ndarray,
    weights: np.ndarray,
) -> tuple[Figure, Axes]:
    """
    Plot the temporal evolution of aligned mixture weights for all components.
    """
    timestamps_arr, weights_arr = _validate_component_weights(timestamps, weights)

    fig, ax = plt.subplots(figsize=(8, 4))
    for component_idx in range(weights_arr.shape[1]):
        ax.plot(
            timestamps_arr,
            weights_arr[:, component_idx],
            label=f"Component {component_idx}",
        )
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Mixture weight")
    ax.set_title("Aligned Component Weight Evolution")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_component_covariance_trace(
    timestamps: np.ndarray,
    covariances: np.ndarray,
) -> tuple[Figure, Axes]:
    """
    Plot covariance trace over time as a spread or temperature-like diagnostic.
    """
    timestamps_arr = np.asarray(timestamps)
    covariances_arr = np.asarray(covariances, dtype=float)

    if timestamps_arr.ndim != 1:
        raise ValueError("timestamps must be a 1D array.")
    if covariances_arr.ndim != 4 or covariances_arr.shape[2:] != (3, 3):
        raise ValueError("covariances must have shape (n_time, n_components, 3, 3).")
    if covariances_arr.shape[0] != timestamps_arr.shape[0]:
        raise ValueError("timestamps length must match the time dimension of covariances.")

    covariance_trace = np.trace(covariances_arr, axis1=2, axis2=3)

    fig, ax = plt.subplots(figsize=(8, 4))
    for component_idx in range(covariance_trace.shape[1]):
        ax.plot(
            timestamps_arr,
            covariance_trace[:, component_idx],
            label=f"Component {component_idx}",
        )
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Trace of covariance")
    ax.set_title("Aligned Component Covariance Trace Evolution")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_all_component_mean_evolution(
    timestamps: np.ndarray,
    means: np.ndarray,
) -> tuple[Figure, list[Axes]]:
    """
    Plot mean-velocity evolution for every aligned component in separate subplots.
    """
    timestamps_arr, means_arr = _validate_component_means(timestamps, means)
    n_components = means_arr.shape[1]

    fig, axes_arr = plt.subplots(
        n_components,
        1,
        figsize=(8, max(3 * n_components, 3)),
        sharex=True,
    )
    axes = np.atleast_1d(axes_arr).tolist()

    for component_idx, ax in enumerate(axes):
        component_means = means_arr[:, component_idx, :]
        for dim_idx in range(component_means.shape[1]):
            ax.plot(timestamps_arr, component_means[:, dim_idx], label=f"mean_v{dim_idx}")
        ax.set_ylabel("Mean velocity")
        ax.set_title(f"Component {component_idx}")
        ax.legend()

    axes[-1].set_xlabel("Timestamp")
    fig.tight_layout()
    return fig, axes


def plot_smoothed_component_weight_evolution(
    timestamps: np.ndarray,
    weights: np.ndarray,
    *,
    window: int = 25,
) -> tuple[Figure, Axes]:
    """
    Plot centered rolling means of aligned component weights over time.
    """
    timestamps_arr, weights_arr = _validate_component_weights(timestamps, weights)
    if window < 1:
        raise ValueError("window must be at least 1.")

    fig, ax = plt.subplots(figsize=(8, 4))
    for component_idx in range(weights_arr.shape[1]):
        smoothed = _centered_rolling_mean(weights_arr[:, component_idx], window)
        ax.plot(timestamps_arr, smoothed, label=f"Component {component_idx}")

    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Smoothed mixture weight")
    ax.set_title(f"Smoothed Component Weight Evolution (window={window})")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_smoothed_component_mean_evolution(
    timestamps: np.ndarray,
    means: np.ndarray,
    component_index: int,
    *,
    window: int = 25,
) -> tuple[Figure, Axes]:
    """
    Plot centered rolling means of one aligned component mean over time.
    """
    timestamps_arr, means_arr = _validate_component_means(timestamps, means)
    if not 0 <= component_index < means_arr.shape[1]:
        raise ValueError("component_index must be within the component dimension of means.")
    if window < 1:
        raise ValueError("window must be at least 1.")

    component_means = means_arr[:, component_index, :]

    fig, ax = plt.subplots(figsize=(8, 4))
    for dim_idx in range(component_means.shape[1]):
        ax.plot(
            timestamps_arr,
            _centered_rolling_mean(component_means[:, dim_idx], window),
            label=f"mean_v{dim_idx}",
        )
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Smoothed mean velocity (m/s)")
    ax.set_title(f"Smoothed Mean Velocity Evolution for Component {component_index} (window={window})")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def summarize_weak_components(
    weights: np.ndarray,
    *,
    threshold: float = 0.1,
) -> dict[int, float]:
    """
    Summarize how often each aligned component has low mixture weight.
    """
    weights_arr = np.asarray(weights, dtype=float)
    if weights_arr.ndim != 2:
        raise ValueError("weights must have shape (n_time, n_components).")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    summary: dict[int, float] = {}
    for component_idx in range(weights_arr.shape[1]):
        component_weights = weights_arr[:, component_idx]
        finite_mask = np.isfinite(component_weights)
        if not np.any(finite_mask):
            summary[component_idx] = np.nan
            continue
        weak_fraction = np.mean(component_weights[finite_mask] < threshold)
        summary[component_idx] = float(weak_fraction)

    return summary


def plot_macro_micro_alignment(
    timestamps: np.ndarray,
    micro_weights: np.ndarray,
    macro_labels: np.ndarray,
) -> tuple[Figure, list[Axes]]:
    """
    Plot aligned micro component weights with macro-regime background shading.
    """
    timestamps_arr, weights_arr = _validate_component_weights(timestamps, micro_weights)
    macro_labels_arr = np.asarray(macro_labels)

    if macro_labels_arr.ndim != 1:
        raise ValueError("macro_labels must be a 1D array.")
    if macro_labels_arr.shape[0] != timestamps_arr.shape[0]:
        raise ValueError("macro_labels length must match timestamps.")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    cmap = plt.get_cmap("tab20")

    if timestamps_arr.size > 0:
        segment_start = 0
        seen_labels: set[int] = set()
        for idx in range(1, len(timestamps_arr) + 1):
            segment_ended = (
                idx == len(timestamps_arr)
                or macro_labels_arr[idx] != macro_labels_arr[segment_start]
            )
            if not segment_ended:
                continue

            label = int(macro_labels_arr[segment_start])
            x0 = timestamps_arr[segment_start] - 0.5
            x1 = timestamps_arr[idx - 1] + 0.5
            shade_label = None if label in seen_labels else f"Regime {label}"
            ax.axvspan(
                x0,
                x1,
                color=cmap(label % 20) if label >= 0 else "0.85",
                alpha=0.18 if label >= 0 else 0.25,
                label=shade_label,
            )
            seen_labels.add(label)
            segment_start = idx

    for component_idx in range(weights_arr.shape[1]):
        ax.plot(
            timestamps_arr,
            weights_arr[:, component_idx],
            linewidth=2,
            linestyle="-",
            alpha=0.9,
            label=f"Component {component_idx}",
        )

    ax.set_xlabel("Time Index")
    ax.set_ylabel("Mixture weight")
    ax.set_title("Aligned Micro Component Weights with Macro Regime Shading")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", ncol=2)

    fig.tight_layout()
    return fig, [ax]


def build_aligned_component_dataframe(
    means: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    covariances: np.ndarray | None = None,
    macro_labels: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    weak_weight_threshold: float | None = None,
) -> pd.DataFrame:
    """
    Build a tidy dataframe with one row per timestamp and aligned component.

    The input arrays are assumed to follow the aligned-component convention
    used by this module: shape ``(n_times, n_components_max, ...)`` with
    NaN-padded rows marking component absence at a timestamp.

    ``timestamp_idx`` is the canonical analysis index and should remain tied to
    the original processed-data time axis. The optional ``timestamp`` column is
    a display or external-label column and should not be treated as the primary
    join key for macro-micro comparisons.
    """
    if weak_weight_threshold is not None and not 0.0 <= weak_weight_threshold <= 1.0:
        raise ValueError("weak_weight_threshold must be between 0 and 1 when provided.")

    means_arr, weights_arr, covariances_arr, macro_labels_arr, timestamps_arr = (
        _validate_aligned_component_arrays(
            means,
            weights=weights,
            covariances=covariances,
            macro_labels=macro_labels,
            timestamps=timestamps,
        )
    )

    n_times, n_components, n_dims = means_arr.shape
    presence_mask = _presence_mask_from_means(means_arr)

    data: dict[str, np.ndarray] = {
        "timestamp_idx": np.repeat(np.arange(n_times, dtype=int), n_components),
        "timestamp": np.repeat(timestamps_arr, n_components),
        "aligned_component": np.tile(np.arange(n_components, dtype=int), n_times),
        "is_present": presence_mask.reshape(-1),
    }

    for dim_idx in range(n_dims):
        data[f"mean_v{dim_idx}"] = means_arr[:, :, dim_idx].reshape(-1)

    mean_sq_sum = np.sum(means_arr**2, axis=2)
    speed = np.full((n_times, n_components), np.nan, dtype=float)
    speed[presence_mask] = np.sqrt(mean_sq_sum[presence_mask])
    data["speed"] = speed.reshape(-1)

    if weights_arr is not None:
        data["weight"] = weights_arr.reshape(-1)
        if weak_weight_threshold is not None:
            weak_arr = np.full((n_times, n_components), pd.NA, dtype=object)
            valid_mask = presence_mask & np.isfinite(weights_arr)
            weak_arr[valid_mask] = weights_arr[valid_mask] < weak_weight_threshold
            data["is_weak"] = weak_arr.reshape(-1)

    if covariances_arr is not None:
        cov_trace = np.full((n_times, n_components), np.nan, dtype=float)
        cov_det = np.full((n_times, n_components), np.nan, dtype=float)
        cov_diag = {
            f"cov_{dim_idx}{dim_idx}": np.full((n_times, n_components), np.nan, dtype=float)
            for dim_idx in range(n_dims)
        }

        for time_idx in range(n_times):
            for component_idx in range(n_components):
                if not presence_mask[time_idx, component_idx]:
                    continue
                covariance = covariances_arr[time_idx, component_idx]
                cov_trace[time_idx, component_idx] = _safe_covariance_trace(covariance)
                cov_det[time_idx, component_idx] = _safe_covariance_det(covariance)
                if np.all(np.isfinite(covariance)):
                    for dim_idx in range(n_dims):
                        cov_diag[f"cov_{dim_idx}{dim_idx}"][time_idx, component_idx] = covariance[
                            dim_idx, dim_idx
                        ]

        data["cov_trace"] = cov_trace.reshape(-1)
        data["cov_det"] = cov_det.reshape(-1)
        for col_name, values in cov_diag.items():
            data[col_name] = values.reshape(-1)

    if macro_labels_arr is not None:
        data["macro_label"] = np.repeat(macro_labels_arr, n_components)

    component_df = pd.DataFrame(data)
    if "is_weak" in component_df.columns:
        component_df["is_weak"] = component_df["is_weak"].astype("boolean")
    component_df = component_df.sort_values(
        ["timestamp_idx", "aligned_component"],
        kind="stable",
    ).reset_index(drop=True)
    return component_df


def summarize_component_presence(component_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize aligned-component presence over time from a tidy component dataframe.
    """
    required_columns = {"timestamp_idx", "aligned_component", "is_present"}
    missing = required_columns.difference(component_df.columns)
    if missing:
        raise ValueError(f"component_df is missing required columns: {sorted(missing)}")

    n_unique_timestamps = int(pd.Index(component_df["timestamp_idx"]).nunique())
    summaries: list[dict[str, float | int]] = []

    for component_idx, group in component_df.groupby("aligned_component", sort=True):
        group_sorted = group.sort_values("timestamp_idx", kind="stable")
        presence = group_sorted["is_present"].fillna(False).astype(bool).to_numpy()
        timestamp_idx = group_sorted["timestamp_idx"].to_numpy()

        n_present = int(np.sum(presence))
        n_absent = int(presence.size - n_present)

        if n_present > 0:
            first_idx = int(timestamp_idx[presence][0])
            last_idx = int(timestamp_idx[presence][-1])
            n_gaps = _count_gaps_within_span(presence)
        else:
            first_idx = np.nan
            last_idx = np.nan
            n_gaps = 0

        summaries.append(
            {
                "aligned_component": int(component_idx),
                "n_present": n_present,
                "n_absent": n_absent,
                "presence_fraction": float(n_present / n_unique_timestamps) if n_unique_timestamps > 0 else np.nan,
                "first_timestamp_idx": first_idx,
                "last_timestamp_idx": last_idx,
                "n_gaps_within_span": int(n_gaps),
            }
        )

    return pd.DataFrame(summaries).sort_values("aligned_component", kind="stable").reset_index(drop=True)


def summarize_component_lifetimes(
    component_df: pd.DataFrame,
    *,
    weight_col: str = "weight",
    weak_col: str = "is_weak",
) -> pd.DataFrame:
    """
    Summarize aligned-component lifetimes, persistence, and typical strength.
    """
    required_columns = {"timestamp_idx", "aligned_component", "is_present", "speed"}
    missing = required_columns.difference(component_df.columns)
    if missing:
        raise ValueError(f"component_df is missing required columns: {sorted(missing)}")

    presence_df = summarize_component_presence(component_df)
    n_unique_timestamps = int(pd.Index(component_df["timestamp_idx"]).nunique())
    summaries: list[dict[str, float | int]] = []

    for component_idx, group in component_df.groupby("aligned_component", sort=True):
        group_sorted = group.sort_values("timestamp_idx", kind="stable")
        present_group = group_sorted[group_sorted["is_present"].fillna(False).astype(bool)]

        row: dict[str, float | int] = {
            "aligned_component": int(component_idx),
            "first_timestamp_idx": np.nan,
            "last_timestamp_idx": np.nan,
            "n_present": 0,
            "duration": np.nan,
            "presence_fraction": np.nan,
            "n_gaps_within_span": 0,
            "mean_speed": np.nan,
        }

        presence_row = presence_df[presence_df["aligned_component"] == component_idx].iloc[0]
        row["n_present"] = int(presence_row["n_present"])
        row["presence_fraction"] = float(presence_row["presence_fraction"])
        row["n_gaps_within_span"] = int(presence_row["n_gaps_within_span"])

        if row["n_present"] > 0:
            row["first_timestamp_idx"] = int(presence_row["first_timestamp_idx"])
            row["last_timestamp_idx"] = int(presence_row["last_timestamp_idx"])
            row["duration"] = int(row["last_timestamp_idx"] - row["first_timestamp_idx"] + 1)
            row["mean_speed"] = float(present_group["speed"].mean())

        if weight_col in group_sorted.columns:
            weights_present = present_group[weight_col].dropna()
            row["mean_weight"] = float(weights_present.mean()) if not weights_present.empty else np.nan
            row["median_weight"] = float(weights_present.median()) if not weights_present.empty else np.nan

        if weak_col in group_sorted.columns:
            weak_present = present_group[weak_col].dropna()
            row["weak_fraction"] = float(weak_present.mean()) if not weak_present.empty else np.nan

        if "cov_trace" in group_sorted.columns:
            cov_trace_present = present_group["cov_trace"].dropna()
            row["mean_cov_trace"] = (
                float(cov_trace_present.mean()) if not cov_trace_present.empty else np.nan
            )

        summaries.append(row)

    summary_df = pd.DataFrame(summaries)
    sort_columns = ["n_present"]
    ascending = [False]
    if "mean_weight" in summary_df.columns:
        sort_columns.append("mean_weight")
        ascending.append(False)
    sort_columns.append("aligned_component")
    ascending.append(True)

    return summary_df.sort_values(sort_columns, ascending=ascending, kind="stable").reset_index(drop=True)


def plot_component_presence(component_df: pd.DataFrame) -> tuple[Figure, Axes]:
    """
    Plot aligned-component presence over time as a simple binary raster.
    """
    required_columns = {"timestamp_idx", "aligned_component", "is_present"}
    missing = required_columns.difference(component_df.columns)
    if missing:
        raise ValueError(f"component_df is missing required columns: {sorted(missing)}")

    presence_table = (
        component_df.sort_values(["aligned_component", "timestamp_idx"], kind="stable")
        .pivot(index="aligned_component", columns="timestamp_idx", values="is_present")
        .astype(float)
    )

    fig, ax = plt.subplots(figsize=(8, 3 + 0.6 * max(len(presence_table.index), 1)))
    image = ax.imshow(
        presence_table.to_numpy(),
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
    )
    fig.colorbar(image, ax=ax, label="Presence")
    ax.set_xlabel("Timestamp index")
    ax.set_ylabel("Aligned component")
    ax.set_title("Aligned Component Presence")
    ax.set_yticks(np.arange(len(presence_table.index)))
    ax.set_yticklabels(presence_table.index.to_list())
    fig.tight_layout()
    return fig, ax


def summarize_alignment_transitions(
    component_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize adjacent-timestamp changes in aligned components.

    This is a lightweight diagnostic for detecting unstable component
    alignment across time by tracking births, deaths, and jumps in aligned
    component properties between consecutive observed ``timestamp_idx`` values
    in the dataframe.
    """
    required_columns = {
        "timestamp_idx",
        "aligned_component",
        "is_present",
        "speed",
    }
    missing = required_columns.difference(component_df.columns)
    if missing:
        raise ValueError(f"component_df is missing required columns: {sorted(missing)}")
    mean_columns = sorted(
        [col for col in component_df.columns if col.startswith("mean_v")],
        key=lambda col: int(col.replace("mean_v", "")),
    )
    if not mean_columns:
        raise ValueError("component_df must contain mean_v* columns.")

    working_df = component_df.sort_values(
        ["timestamp_idx", "aligned_component"],
        kind="stable",
    ).reset_index(drop=True)

    timestamps = np.sort(working_df["timestamp_idx"].unique())
    transition_rows: list[dict[str, float | bool | int]] = []
    has_weight = "weight" in working_df.columns
    has_cov_trace = "cov_trace" in working_df.columns

    for time_idx, next_time_idx in zip(timestamps[:-1], timestamps[1:]):
        current_df = working_df[working_df["timestamp_idx"] == time_idx]
        next_df = working_df[working_df["timestamp_idx"] == next_time_idx]

        merged = current_df.merge(
            next_df,
            on="aligned_component",
            how="outer",
            suffixes=("_t", "_t1"),
        )

        for row in merged.itertuples(index=False):
            present_t = bool(getattr(row, "is_present_t", False)) if pd.notna(getattr(row, "is_present_t", np.nan)) else False
            present_t1 = bool(getattr(row, "is_present_t1", False)) if pd.notna(getattr(row, "is_present_t1", np.nan)) else False

            mean_velocity_jump = np.nan
            speed_jump = np.nan
            weight_jump = np.nan
            cov_trace_jump = np.nan

            if present_t and present_t1:
                mean_t = np.asarray(
                    [getattr(row, f"{col}_t", np.nan) for col in mean_columns],
                    dtype=float,
                )
                mean_t1 = np.asarray(
                    [getattr(row, f"{col}_t1", np.nan) for col in mean_columns],
                    dtype=float,
                )
                if np.all(np.isfinite(mean_t)) and np.all(np.isfinite(mean_t1)):
                    mean_velocity_jump = float(np.linalg.norm(mean_t1 - mean_t))

                if pd.notna(row.speed_t) and pd.notna(row.speed_t1):
                    speed_jump = float(abs(row.speed_t1 - row.speed_t))

                if has_weight:
                    weight_t = getattr(row, "weight_t", np.nan)
                    weight_t1 = getattr(row, "weight_t1", np.nan)
                    if pd.notna(weight_t) and pd.notna(weight_t1):
                        weight_jump = float(abs(weight_t1 - weight_t))

                if has_cov_trace:
                    cov_trace_t = getattr(row, "cov_trace_t", np.nan)
                    cov_trace_t1 = getattr(row, "cov_trace_t1", np.nan)
                    if pd.notna(cov_trace_t) and pd.notna(cov_trace_t1):
                        cov_trace_jump = float(abs(cov_trace_t1 - cov_trace_t))

            transition_rows.append(
                {
                    "timestamp_idx": int(time_idx),
                    "aligned_component": int(row.aligned_component),
                    "present_t": present_t,
                    "present_t1": present_t1,
                    "birth": bool((not present_t) and present_t1),
                    "death": bool(present_t and (not present_t1)),
                    "mean_velocity_jump": mean_velocity_jump,
                    "speed_jump": speed_jump,
                    "weight_jump": weight_jump,
                    "cov_trace_jump": cov_trace_jump,
                }
            )

    return pd.DataFrame(transition_rows).sort_values(
        ["timestamp_idx", "aligned_component"],
        kind="stable",
    ).reset_index(drop=True)

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _normalize_series(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D series to the unit interval while preserving NaNs."""
    values_arr = np.asarray(values, dtype=float)
    normalized = np.full(values_arr.shape, np.nan, dtype=float)
    finite_mask = np.isfinite(values_arr)
    if not np.any(finite_mask):
        return normalized

    finite_values = values_arr[finite_mask]
    vmin = float(np.min(finite_values))
    vmax = float(np.max(finite_values))
    if np.isclose(vmin, vmax):
        normalized[finite_mask] = 1.0
        return normalized

    normalized[finite_mask] = (finite_values - vmin) / (vmax - vmin)
    return normalized


def _select_series_column(component_df: pd.DataFrame, base_col: str) -> str:
    """Prefer a smoothed column when present, otherwise use the base column."""
    for candidate in (f"{base_col}_smoothed", f"smoothed_{base_col}"):
        if candidate in component_df.columns:
            return candidate
    return base_col


def attach_physical_context(
    component_df: pd.DataFrame,
    *,
    temperature: np.ndarray | None = None,
    density: np.ndarray | None = None,
    b_magnitude: np.ndarray | None = None,
    solar_wind_speed: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Attach physical plasma variables to an aligned component dataframe by timestamp.
    """
    required_columns = {"timestamp_idx", "aligned_component", "is_present"}
    missing = required_columns.difference(component_df.columns)
    if missing:
        raise ValueError(f"component_df is missing required columns: {sorted(missing)}")

    result_df = component_df.copy()
    unique_timestamp_idx = pd.Index(result_df["timestamp_idx"]).unique()
    n_times = len(unique_timestamp_idx)

    if timestamps is not None:
        timestamps_arr = np.asarray(timestamps)
        if timestamps_arr.shape != (n_times,):
            raise ValueError("timestamps must have length equal to the number of unique timestamps.")

    def _attach_column(values: np.ndarray | None, column_name: str) -> None:
        if values is None:
            return
        values_arr = np.asarray(values, dtype=float)
        if values_arr.shape != (n_times,):
            raise ValueError(
                f"{column_name} must have length equal to the number of unique timestamps."
            )
        mapping = dict(zip(unique_timestamp_idx.to_numpy(), values_arr))
        result_df[column_name] = result_df["timestamp_idx"].map(mapping)

    _attach_column(temperature, "temperature")
    _attach_column(density, "density")
    _attach_column(b_magnitude, "b_magnitude")
    _attach_column(solar_wind_speed, "solar_wind_speed")

    return result_df


def _plot_component_weight_vs_variable(
    component_df: pd.DataFrame,
    *,
    variable_col: str,
    title: str | None = None,
    xlabel: str | None = None,
    alpha: float = 0.9,
) -> tuple[Figure, list[Axes]]:
    """
    Plot aligned component weights and one physical variable over time.
    """
    required_columns = {"timestamp_idx", "aligned_component", "is_present", "weight", variable_col}
    missing = required_columns.difference(component_df.columns)
    if missing:
        raise ValueError(f"component_df is missing required columns: {sorted(missing)}")

    if alpha <= 0.0 or alpha > 1.0:
        raise ValueError("alpha must be in the interval (0, 1].")

    weight_col = _select_series_column(component_df, "weight")
    reference_col = _select_series_column(component_df, variable_col)

    working_df = component_df.sort_values(
        ["aligned_component", "timestamp_idx"],
        kind="stable",
    ).copy()
    component_ids = sorted(pd.Index(working_df["aligned_component"]).unique())

    fig, axes_arr = plt.subplots(
        len(component_ids),
        1,
        figsize=(10, 2.5 * len(component_ids)),
        sharex=True,
    )
    axes = np.atleast_1d(axes_arr).tolist()

    for ax, component_id in zip(axes, component_ids):
        group = working_df[working_df["aligned_component"] == component_id].copy()

        population_series = group[weight_col].where(
            group["is_present"].fillna(False).astype(bool) & group[weight_col].notna()
        )
        reference_series = group[reference_col].where(group[reference_col].notna())

        population_norm = _normalize_series(population_series.to_numpy(dtype=float))
        reference_norm = _normalize_series(reference_series.to_numpy(dtype=float))

        weight_label = (
            f"Smoothed Cluster {int(component_id)} Population"
            if weight_col != "weight"
            else f"Cluster {int(component_id)} Population"
        )
        reference_label = (
            f"Smoothed {xlabel or variable_col} Normal"
            if reference_col != variable_col
            else f"{xlabel or variable_col} Normal"
        )

        ax.plot(
            group["timestamp_idx"],
            population_norm,
            linewidth=2,
            linestyle="-",
            alpha=0.9,
            label=weight_label,
        )
        ax.plot(
            group["timestamp_idx"],
            reference_norm,
            linewidth=2,
            linestyle="--",
            alpha=0.8,
            label=reference_label,
        )
        ax.set_title(f"Cluster {int(component_id)} vs. {xlabel or variable_col} Over Time")
        ax.set_ylabel("Norm. Value")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()

    axes[-1].set_xlabel("Time Index")
    fig.tight_layout()
    return fig, axes


def plot_component_weight_vs_temperature(
    component_df: pd.DataFrame,
    *,
    alpha: float = 0.9,
) -> tuple[Figure, list[Axes]]:
    """
    Plot aligned component weights against plasma temperature.
    """
    if "temperature" not in component_df.columns:
        raise ValueError("component_df must contain a 'temperature' column.")
    return _plot_component_weight_vs_variable(
        component_df,
        variable_col="temperature",
        title="Component Weight vs Temperature",
        xlabel="Temperature",
        alpha=alpha,
    )


def plot_component_weight_vs_density(
    component_df: pd.DataFrame,
    *,
    alpha: float = 0.9,
) -> tuple[Figure, list[Axes]]:
    """
    Plot aligned component weights against plasma density.
    """
    if "density" not in component_df.columns:
        raise ValueError("component_df must contain a 'density' column.")
    return _plot_component_weight_vs_variable(
        component_df,
        variable_col="density",
        title="Component Weight vs Density",
        xlabel="Density",
        alpha=alpha,
    )


def plot_component_weight_vs_bfield(
    component_df: pd.DataFrame,
    *,
    alpha: float = 0.9,
) -> tuple[Figure, list[Axes]]:
    """
    Plot aligned component weights against magnetic-field magnitude.
    """
    if "b_magnitude" not in component_df.columns:
        raise ValueError("component_df must contain a 'b_magnitude' column.")
    return _plot_component_weight_vs_variable(
        component_df,
        variable_col="b_magnitude",
        title="Component Weight vs Magnetic Field Magnitude",
        xlabel="Magnetic",
        alpha=alpha,
    )


def plot_component_weight_vs_solar_wind_speed(
    component_df: pd.DataFrame,
    *,
    alpha: float = 0.9,
) -> tuple[Figure, list[Axes]]:
    """
    Plot aligned component weights against solar-wind bulk speed.
    """
    if "solar_wind_speed" not in component_df.columns:
        raise ValueError("component_df must contain a 'solar_wind_speed' column.")
    return _plot_component_weight_vs_variable(
        component_df,
        variable_col="solar_wind_speed",
        title="Component Weight vs Solar Wind Speed",
        xlabel="Solar Wind Speed",
        alpha=alpha,
    )


def summarize_component_weight_by_variable_bins(
    component_df: pd.DataFrame,
    *,
    variable_col: str,
    bins: int = 10,
) -> pd.DataFrame:
    """
    Summarize mean aligned-component weight in equal-width bins of one variable.
    """
    required_columns = {"aligned_component", "is_present", "weight", variable_col}
    missing = required_columns.difference(component_df.columns)
    if missing:
        raise ValueError(f"component_df is missing required columns: {sorted(missing)}")
    if bins < 1:
        raise ValueError("bins must be at least 1.")

    valid_df = component_df[
        component_df["is_present"].fillna(False).astype(bool)
        & component_df["weight"].notna()
        & component_df[variable_col].notna()
    ].copy()

    if valid_df.empty:
        return pd.DataFrame(
            columns=[
                "aligned_component",
                "bin_left",
                "bin_right",
                "bin_center",
                "mean_weight",
                "count",
            ]
        )

    bin_edges = np.linspace(valid_df[variable_col].min(), valid_df[variable_col].max(), bins + 1)
    if np.allclose(bin_edges[0], bin_edges[-1]):
        bin_edges[-1] = bin_edges[-1] + 1.0

    valid_df["variable_bin"] = pd.cut(
        valid_df[variable_col],
        bins=bin_edges,
        include_lowest=True,
        right=True,
    )

    summary_df = (
        valid_df.groupby(["aligned_component", "variable_bin"], observed=True)["weight"]
        .agg(mean_weight="mean", count="count")
        .reset_index()
    )

    bin_left = np.asarray(
        [float(interval.left) for interval in summary_df["variable_bin"]],
        dtype=float,
    )
    bin_right = np.asarray(
        [float(interval.right) for interval in summary_df["variable_bin"]],
        dtype=float,
    )
    summary_df["bin_left"] = bin_left
    summary_df["bin_right"] = bin_right
    summary_df["bin_center"] = 0.5 * (bin_left + bin_right)

    return summary_df[
        ["aligned_component", "bin_left", "bin_right", "bin_center", "mean_weight", "count"]
    ].sort_values(["aligned_component", "bin_left"], kind="stable").reset_index(drop=True)

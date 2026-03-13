import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _validate_1d_series(
    values: np.ndarray,
    *,
    name: str,
    timestamps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a 1D time series and optional matching timestamp axis."""
    values_arr = np.asarray(values, dtype=float)
    if values_arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array.")

    if timestamps is None:
        timestamps_arr = np.arange(values_arr.shape[0], dtype=int)
    else:
        timestamps_arr = np.asarray(timestamps)
        if timestamps_arr.ndim != 1:
            raise ValueError("timestamps must be a 1D array.")
        if timestamps_arr.shape[0] != values_arr.shape[0]:
            raise ValueError("timestamps length must match the input series length.")

    return values_arr, timestamps_arr


def summarize_feature_diagnostics(X, feature_names, constant_threshold=1e-12):
    """Summarize feature ranges and flag nearly constant macro features."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array-like object.")
    if len(feature_names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match number of columns in X.")
    if constant_threshold < 0:
        raise ValueError("constant_threshold must be non-negative.")

    return pd.DataFrame(
        {
            "feature": list(feature_names),
            "min": np.nanmin(X_arr, axis=0),
            "max": np.nanmax(X_arr, axis=0),
            "mean": np.nanmean(X_arr, axis=0),
            "std": np.nanstd(X_arr, axis=0),
            "is_nearly_constant": np.nanstd(X_arr, axis=0) < constant_threshold,
        }
    )


def plot_feature_correlation(X, feature_names):
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array-like object.")
    if len(feature_names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match number of columns in X.")

    corr = np.corrcoef(X_arr, rowvar=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, label="correlation")

    ax.set_xticks(range(len(feature_names)), feature_names, rotation=90)
    ax.set_yticks(range(len(feature_names)), feature_names)
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()
    return fig, ax, corr


def plot_pca_projection(X):
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array-like object.")

    X_scaled = StandardScaler().fit_transform(X_arr)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(X_pca[:, 0], X_pca[:, 1], s=8, alpha=0.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA projection of feature space")
    return fig, ax, X_pca, pca.explained_variance_ratio_


def plot_k_distance(X, k=10):
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array-like object.")
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be an integer >= 1.")
    if k > X_arr.shape[0]:
        raise ValueError("k cannot be larger than number of samples.")

    X_scaled = StandardScaler().fit_transform(X_arr)

    nbrs = NearestNeighbors(n_neighbors=k)
    nbrs.fit(X_scaled)
    distances, _ = nbrs.kneighbors(X_scaled)
    k_dist = np.sort(distances[:, k - 1])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_dist)
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel(f"{k}-NN distance")
    ax.set_title("k-distance plot")
    return fig, ax, k_dist


def plot_temperature_anisotropy_timeseries(
    anisotropy: np.ndarray,
    *,
    timestamps: np.ndarray | None = None,
    ax: Axes | None = None,
    title: str = "Temperature Anisotropy Over Time",
) -> tuple[Figure, Axes]:
    """Plot temperature anisotropy ``T_perp / T_parallel`` over time."""
    anisotropy_arr, timestamps_arr = _validate_1d_series(
        anisotropy,
        name="anisotropy",
        timestamps=timestamps,
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    ax.plot(timestamps_arr, anisotropy_arr, linewidth=1.5)
    ax.axhline(1.0, linestyle="--", linewidth=1, alpha=0.7, color="gray")
    ax.set_xlabel("Time index")
    ax.set_ylabel(r"$T_\perp / T_\parallel$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_pressure_anisotropy_timeseries(
    anisotropy: np.ndarray,
    *,
    timestamps: np.ndarray | None = None,
    ax: Axes | None = None,
    title: str = "Pressure Anisotropy Over Time",
) -> tuple[Figure, Axes]:
    """Plot pressure anisotropy ``P_perp / P_parallel`` over time."""
    anisotropy_arr, timestamps_arr = _validate_1d_series(
        anisotropy,
        name="anisotropy",
        timestamps=timestamps,
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    ax.plot(timestamps_arr, anisotropy_arr, linewidth=1.5)
    ax.axhline(1.0, linestyle="--", linewidth=1, alpha=0.7, color="gray")
    ax.set_xlabel("Time index")
    ax.set_ylabel(r"$P_\perp / P_\parallel$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_instability_plane(
    temperature_anisotropy: np.ndarray,
    beta_parallel: np.ndarray,
    *,
    reference_indices: list[int] | None = None,
    reference_colors: list[str] | None = None,
    reference_labels: list[str] | None = None,
    ax: Axes | None = None,
    title: str = "Plasma Instability Plane",
) -> tuple[Figure, Axes]:
    """Plot temperature anisotropy versus parallel plasma beta with guide curves."""
    anisotropy_arr, _ = _validate_1d_series(temperature_anisotropy, name="temperature_anisotropy")
    beta_parallel_arr, _ = _validate_1d_series(beta_parallel, name="beta_parallel")
    if anisotropy_arr.shape[0] != beta_parallel_arr.shape[0]:
        raise ValueError("temperature_anisotropy and beta_parallel must have the same length.")

    valid_mask = (
        np.isfinite(anisotropy_arr)
        & np.isfinite(beta_parallel_arr)
        & (anisotropy_arr > 0)
        & (beta_parallel_arr > 0)
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure

    ax.scatter(
        anisotropy_arr[valid_mask],
        beta_parallel_arr[valid_mask],
        s=10,
        alpha=0.6,
        label="Plasma data",
        zorder=3,
    )

    anisotropy_range = np.linspace(0.1, 10.0, 300)
    growth_1e_1 = 1.0 / (0.45 * (anisotropy_range - 1.0) + 1.0)
    growth_1e_2 = 1.0 / (0.65 * (anisotropy_range - 1.0) + 1.0)
    growth_1e_3 = 1.0 / (0.80 * (anisotropy_range - 1.0) + 1.0)

    ax.plot(
        anisotropy_range,
        growth_1e_1,
        linestyle="--",
        color="black",
        label=r"$\gamma/\Omega_i \sim 10^{-1}$",
        zorder=2,
    )
    ax.plot(
        anisotropy_range,
        growth_1e_2,
        linestyle="--",
        color="gray",
        label=r"$\gamma/\Omega_i \sim 10^{-2}$",
        zorder=2,
    )
    ax.plot(
        anisotropy_range,
        growth_1e_3,
        linestyle="--",
        color="darkgray",
        label=r"$\gamma/\Omega_i \sim 10^{-3}$",
        zorder=2,
    )

    if reference_indices is not None:
        ref_idx = np.asarray(reference_indices, dtype=int)
        if ref_idx.ndim != 1:
            raise ValueError("reference_indices must be a 1D sequence of integers.")
        if reference_colors is None:
            reference_colors = ["red", "gold"]
        if reference_labels is None:
            reference_labels = [f"Reference Point {idx + 1}" for idx in range(ref_idx.size)]
        if len(reference_colors) < ref_idx.size:
            raise ValueError("reference_colors must provide at least one color per reference index.")
        if len(reference_labels) < ref_idx.size:
            raise ValueError("reference_labels must provide at least one label per reference index.")
        ref_valid = (
            (ref_idx >= 0)
            & (ref_idx < anisotropy_arr.shape[0])
            & valid_mask[ref_idx]
        )
        for plot_idx, source_idx in enumerate(ref_idx[ref_valid]):
            ax.scatter(
                anisotropy_arr[source_idx],
                beta_parallel_arr[source_idx],
                color=reference_colors[plot_idx],
                s=80,
                edgecolor="black",
                linewidths=0.5,
                alpha=0.9,
                label=reference_labels[plot_idx],
                zorder=4,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    if np.any(valid_mask):
        ax.set_xlim(0.1, 10.0)
        ax.set_ylim(0.01, 10.0)

    ax.set_xlabel(r"$T_{\perp i} / T_{\parallel i}$")
    ax.set_ylabel(r"$\beta_{\parallel i}$")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.8)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig, ax

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _validate_X_labels(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return ``X`` and ``labels`` as numpy arrays."""
    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)

    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    if X_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError("labels length must match number of rows in X.")
    return X_arr, labels_arr


def _compute_counts(labels: np.ndarray) -> dict[int, int]:
    """Return per-label counts as Python-native ints."""
    unique_labels, counts = np.unique(labels, return_counts=True)
    return {int(label): int(count) for label, count in zip(unique_labels, counts)}


def plot_cluster_pca(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    scale: bool = True,
) -> tuple[Figure, Axes, np.ndarray, list[float]]:
    """
    Plot a 2D PCA projection of clustered samples.

    Noise points (label ``-1``) are displayed in gray.
    """
    X_arr, labels_arr = _validate_X_labels(X, labels)
    X_eval = StandardScaler().fit_transform(X_arr) if scale else X_arr

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_eval)
    explained_variance_ratio = [float(v) for v in pca.explained_variance_ratio_.tolist()]

    unique_labels = np.unique(labels_arr)
    non_noise_labels = [int(lbl) for lbl in unique_labels if int(lbl) != -1]
    cmap = plt.get_cmap("tab20")
    denom = max(len(non_noise_labels), 1)

    fig, ax = plt.subplots(figsize=(7, 6))
    for idx, cluster_id in enumerate(non_noise_labels):
        mask = labels_arr == cluster_id
        color = cmap(idx / denom)
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=10,
            alpha=0.8,
            color=color,
            label=f"cluster {cluster_id}",
        )

    if np.any(labels_arr == -1):
        noise_mask = labels_arr == -1
        ax.scatter(
            X_pca[noise_mask, 0],
            X_pca[noise_mask, 1],
            s=10,
            alpha=0.65,
            color="gray",
            label="noise (-1)",
        )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Cluster PCA Projection")
    ax.legend(loc="best", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig, ax, X_pca, explained_variance_ratio


def plot_cluster_feature_profiles(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    *,
    standardize: bool = False,
    statistic: str = "mean",
) -> tuple[Figure, Axes, dict[int, dict[str, float]]]:
    """
    Plot cluster feature profiles, excluding noise points.
    """
    X_arr, labels_arr = _validate_X_labels(X, labels)
    if len(feature_names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match number of columns in X.")
    if statistic not in {"mean", "median"}:
        raise ValueError("statistic must be either 'mean' or 'median'.")

    X_eval = StandardScaler().fit_transform(X_arr) if standardize else X_arr

    cluster_ids = [int(lbl) for lbl in np.unique(labels_arr) if int(lbl) != -1]
    cluster_profiles_dict: dict[int, dict[str, float]] = {}

    fig, ax = plt.subplots(figsize=(max(8, len(feature_names) * 0.6), 5))
    x_positions = np.arange(len(feature_names))

    for cluster_id in cluster_ids:
        mask = labels_arr == cluster_id
        profile = (
            np.mean(X_eval[mask], axis=0)
            if statistic == "mean"
            else np.median(X_eval[mask], axis=0)
        )
        profile_py = [float(v) for v in profile.tolist()]
        cluster_profiles_dict[cluster_id] = {
            feature_name: profile_val
            for feature_name, profile_val in zip(feature_names, profile_py)
        }
        ax.plot(
            x_positions,
            profile_py,
            marker="o",
            linewidth=1.5,
            label=f"cluster {cluster_id}",
        )

    if not cluster_ids:
        ax.text(
            0.5,
            0.5,
            "No non-noise clusters to display.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xticks(x_positions, feature_names, rotation=45, ha="right")
    ax.set_xlabel("Feature")
    y_mode = "Standardized" if standardize else "Raw"
    stat_label = "Mean" if statistic == "mean" else "Median"
    ax.set_ylabel(f"{stat_label} Value")
    ax.set_title(f"Cluster Feature Profiles ({y_mode} {stat_label}, Noise Excluded)")
    if cluster_ids:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig, ax, cluster_profiles_dict


def plot_cluster_size_distribution(labels: np.ndarray) -> tuple[Figure, Axes, dict[int, int]]:
    """
    Plot the number of samples per cluster label, including noise when present.
    """
    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")

    counts_dict = _compute_counts(labels_arr)
    sorted_labels = sorted(counts_dict.keys())
    counts = [counts_dict[label] for label in sorted_labels]
    colors = ["gray" if label == -1 else "C0" for label in sorted_labels]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(label) for label in sorted_labels], counts, color=colors)
    ax.set_xlabel("Cluster Label")
    ax.set_ylabel("Sample Count")
    ax.set_title("Cluster Size Distribution")
    fig.tight_layout()
    return fig, ax, counts_dict


def plot_cluster_probabilities(
    probabilities: np.ndarray,
    labels: np.ndarray | None = None,
) -> tuple[Figure, Axes]:
    """
    Plot histogram(s) of HDBSCAN membership probabilities.

    If ``labels`` is provided, per-label histograms are overlaid.
    """
    probs_arr = np.asarray(probabilities, dtype=float)
    if probs_arr.ndim != 1:
        raise ValueError("probabilities must be a 1D array.")

    labels_arr: np.ndarray | None = None
    if labels is not None:
        labels_arr = np.asarray(labels, dtype=int)
        if labels_arr.ndim != 1:
            raise ValueError("labels must be a 1D array.")
        if labels_arr.shape[0] != probs_arr.shape[0]:
            raise ValueError("labels length must match probabilities length.")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(probs_arr, bins=30, alpha=0.45, color="C0", label="all samples")

    if labels_arr is not None:
        for cluster_id in sorted(int(v) for v in np.unique(labels_arr)):
            mask = labels_arr == cluster_id
            cluster_probs = probs_arr[mask]
            if cluster_probs.size == 0:
                continue
            color: Any = "gray" if cluster_id == -1 else None
            label_name = "noise (-1)" if cluster_id == -1 else f"cluster {cluster_id}"
            ax.hist(
                cluster_probs,
                bins=30,
                alpha=0.35,
                label=label_name,
                color=color,
            )

    ax.set_xlabel("Membership Probability")
    ax.set_ylabel("Count")
    ax.set_title("Cluster Membership Probabilities")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_cluster_time_series(
    labels: np.ndarray,
    time: np.ndarray | None = None,
) -> tuple[Figure, Axes]:
    """
    Plot cluster labels as a time series scatter plot.

    If ``time`` is not provided, sample index is used on the x-axis.
    Noise points (label ``-1``) are displayed in gray, while non-noise
    cluster labels use ``tab20`` colors.
    """
    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")

    if time is None:
        x_values = np.arange(labels_arr.shape[0])
        x_label = "Sample Index"
    else:
        time_arr = np.asarray(time)
        if time_arr.ndim != 1:
            raise ValueError("time must be a 1D array.")
        if time_arr.shape[0] != labels_arr.shape[0]:
            raise ValueError("time length must match labels length.")
        x_values = time_arr
        x_label = "Time"

    unique_labels = np.unique(labels_arr)
    non_noise_labels = [int(lbl) for lbl in unique_labels if int(lbl) != -1]
    cmap = plt.get_cmap("tab20")
    denom = max(len(non_noise_labels), 1)

    fig, ax = plt.subplots(figsize=(9, 4))
    for idx, cluster_id in enumerate(non_noise_labels):
        mask = labels_arr == cluster_id
        color = cmap(idx / denom)
        ax.scatter(
            x_values[mask],
            labels_arr[mask],
            s=10,
            alpha=0.85,
            color=color,
            label=f"cluster {cluster_id}",
        )

    if np.any(labels_arr == -1):
        noise_mask = labels_arr == -1
        ax.scatter(
            x_values[noise_mask],
            labels_arr[noise_mask],
            s=10,
            alpha=0.75,
            color="gray",
            label="noise (-1)",
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Cluster Label")
    ax.set_title("Cluster Labels Over Time")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_feature_scatter_by_cluster(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    feature_x: str,
    feature_y: str,
) -> tuple[Figure, Axes]:
    """
    Plot samples in a two-feature space colored by cluster label.

    Noise points (label ``-1``) are displayed in gray.
    """
    X_arr, labels_arr = _validate_X_labels(X, labels)
    if len(feature_names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match number of columns in X.")
    if feature_x not in feature_names:
        raise ValueError(f"feature_x must be one of feature_names: {feature_x!r}")
    if feature_y not in feature_names:
        raise ValueError(f"feature_y must be one of feature_names: {feature_y!r}")

    x_idx = feature_names.index(feature_x)
    y_idx = feature_names.index(feature_y)

    unique_labels = np.unique(labels_arr)
    non_noise_labels = [int(lbl) for lbl in unique_labels if int(lbl) != -1]
    cmap = plt.get_cmap("tab20")
    denom = max(len(non_noise_labels), 1)

    fig, ax = plt.subplots(figsize=(7, 6))
    for idx, cluster_id in enumerate(non_noise_labels):
        mask = labels_arr == cluster_id
        color = cmap(idx / denom)
        ax.scatter(
            X_arr[mask, x_idx],
            X_arr[mask, y_idx],
            s=20,
            alpha=0.8,
            color=color,
            label=f"cluster {cluster_id}",
        )

    if np.any(labels_arr == -1):
        noise_mask = labels_arr == -1
        ax.scatter(
            X_arr[noise_mask, x_idx],
            X_arr[noise_mask, y_idx],
            s=20,
            alpha=0.7,
            color="gray",
            label="noise (-1)",
        )

    ax.set_xlabel(feature_x)
    ax.set_ylabel(feature_y)
    ax.set_title(f"Cluster Scatter: {feature_x} vs {feature_y}")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig, ax
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import davies_bouldin_score, silhouette_score


def compute_noise_fraction(labels: np.ndarray) -> float:
    """
    Return the fraction of samples labeled as HDBSCAN noise (``-1``).
    """
    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    if labels_arr.size == 0:
        return 0.0
    return float(np.mean(labels_arr == -1))


def compute_cluster_counts(labels: np.ndarray) -> dict[int, int]:
    """
    Return sample counts for each cluster label, including noise label ``-1``.
    """
    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")

    unique_labels, counts = np.unique(labels_arr, return_counts=True)
    return {int(label): int(count) for label, count in zip(unique_labels, counts)}


def _select_non_noise(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``X`` and ``labels`` restricted to non-noise samples."""
    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)

    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    if X_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError("labels length must match number of rows in X.")

    mask = labels_arr != -1
    return X_arr[mask], labels_arr[mask]


def compute_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute silhouette score after excluding noise points (label ``-1``).

    ``X`` is assumed to already be in the same feature space used for clustering
    (for example, scaled if the clustering model was fit on scaled features).

    Returns ``np.nan`` when fewer than two clusters remain.
    """
    X_valid, labels_valid = _select_non_noise(X, labels)
    n_clusters = int(np.unique(labels_valid).size)
    if n_clusters < 2:
        return float(np.nan)
    return float(silhouette_score(X_valid, labels_valid))


def compute_davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Davies-Bouldin index after excluding noise points (label ``-1``).

    ``X`` is assumed to already be in the same feature space used for clustering
    (for example, scaled if the clustering model was fit on scaled features).

    Returns ``np.nan`` when fewer than two clusters remain.
    """
    X_valid, labels_valid = _select_non_noise(X, labels)
    n_clusters = int(np.unique(labels_valid).size)
    if n_clusters < 2:
        return float(np.nan)
    return float(davies_bouldin_score(X_valid, labels_valid))


def compute_cluster_persistence(clusterer: Any) -> dict[str, Any]:
    """
    Extract persistence values from a fitted HDBSCAN model.

    Returns a dictionary containing mean, max, and raw persistence values.
    """
    persistence_raw = getattr(clusterer, "cluster_persistence_", None)
    if persistence_raw is None:
        persistence_values: list[float] = []
    else:
        persistence_arr = np.asarray(persistence_raw, dtype=float)
        persistence_values = [float(v) for v in persistence_arr.tolist()]

    if persistence_values:
        persistence_np = np.asarray(persistence_values, dtype=float)
        mean_persistence = float(np.mean(persistence_np))
        max_persistence = float(np.max(persistence_np))
    else:
        mean_persistence = float(np.nan)
        max_persistence = float(np.nan)

    return {
        "mean_persistence": mean_persistence,
        "max_persistence": max_persistence,
        "persistence_values": persistence_values,
    }


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    clusterer: Any,
    scaler: Any = None,
) -> dict[str, float | int]:
    """
    Compute core numerical validation metrics for macro clustering output.

    Silhouette and Davies-Bouldin should be computed in the same feature space
    used for clustering. If ``scaler`` is provided, this function evaluates on
    ``scaler.transform(X)``; otherwise it evaluates on ``X`` directly.
    """
    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    if X_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError("labels length must match number of rows in X.")

    non_noise_labels = np.unique(labels_arr[labels_arr != -1])
    n_clusters = int(non_noise_labels.size)
    noise_fraction = compute_noise_fraction(labels_arr)
    X_eval = scaler.transform(X_arr) if scaler is not None else X_arr
    silhouette = compute_silhouette(X_eval, labels_arr)
    davies_bouldin = compute_davies_bouldin(X_eval, labels_arr)
    persistence = compute_cluster_persistence(clusterer)

    return {
        "n_samples": int(X_arr.shape[0]),
        "n_clusters": n_clusters,
        "noise_fraction": float(noise_fraction),
        "silhouette": float(silhouette),
        "davies_bouldin": float(davies_bouldin),
        "mean_persistence": float(persistence["mean_persistence"]),
        "max_persistence": float(persistence["max_persistence"]),
    }

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    import hdbscan as _hdbscan_mod
    HDBSCANType = _hdbscan_mod.HDBSCAN
else:
    HDBSCANType = Any


@dataclass(frozen=True)
class MacroClusteringConfig:
    """Configuration for macro-regime clustering with HDBSCAN."""

    min_cluster_size: int = 80
    min_samples: int = 10
    cluster_selection_epsilon: float = 0.5
    metric: str = "euclidean"
    cluster_selection_method: str = "eom"
    scale: bool = True
    random_state: int | None = 42


@dataclass
class MacroClusteringModel:
    """
    Container for fitted macro clustering artifacts and outputs.

    The ``labels`` and ``probabilities`` arrays are indexed on the original
    processed-data time axis used to build the macro feature matrix. This
    project uses ``timestamp_idx`` to refer to that canonical time index.
    """

    config: MacroClusteringConfig
    feature_names: list[str]
    scaler: StandardScaler | None
    clusterer: HDBSCANType
    labels: np.ndarray
    probabilities: np.ndarray
    n_input_timestamps: int | None = None
    time_axis_name: str = "timestamp_idx"
    time_axis_description: str = "Original processed-data time index used to build the macro feature matrix."


def _require_hdbscan() -> Any:
    """Import and return the ``hdbscan`` module with a clear install hint on failure."""
    try:
        import hdbscan
    except ImportError as exc:
        raise ImportError(
            "hdbscan is required for macro clustering. Install it with "
            "`pip install hdbscan`."
        ) from exc
    return hdbscan


def fit_macro_hdbscan(
    X: np.ndarray, feature_names: list[str], config: MacroClusteringConfig
) -> MacroClusteringModel:
    """
    Fit an HDBSCAN model for macro regime clustering.

    Parameters
    ----------
    X
        Feature matrix of shape (n_samples, n_features).
    feature_names
        Names corresponding to feature columns.
    config
        Clustering configuration.

    Returns
    -------
    MacroClusteringModel
        Fitted model including labels, probabilities, scaler, clusterer,
        and metadata describing the canonical macro time axis.
    """
    hdbscan = _require_hdbscan()

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
    if len(feature_names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match number of columns in X.")
    if config.min_cluster_size < 2:
        raise ValueError("min_cluster_size must be >= 2.")
    if config.min_samples < 1:
        raise ValueError("min_samples must be >= 1.")

    scaler: StandardScaler | None = None
    X_fit = X_arr
    if config.scale:
        scaler = StandardScaler()
        X_fit = scaler.fit_transform(X_arr)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=config.min_cluster_size,
        min_samples=config.min_samples,
        metric=config.metric,
        cluster_selection_method=config.cluster_selection_method,
        cluster_selection_epsilon=config.cluster_selection_epsilon,
        gen_min_span_tree=True,
        prediction_data=True,
    )

    labels = clusterer.fit_predict(X_fit)
    probabilities = np.asarray(clusterer.probabilities_, dtype=float)

    return MacroClusteringModel(
        config=config,
        feature_names=list(feature_names),
        scaler=scaler,
        clusterer=clusterer,
        labels=np.asarray(labels, dtype=int),
        probabilities=probabilities,
        n_input_timestamps=int(X_arr.shape[0]),
    )


def get_cluster_counts(labels: np.ndarray) -> dict[int, int]:
    """
    Count samples per label.

    Includes noise label ``-1`` when present.
    """
    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")

    unique_labels, counts = np.unique(labels_arr, return_counts=True)
    return {int(label): int(count) for label, count in zip(unique_labels, counts)}


def get_noise_fraction(labels: np.ndarray) -> float:
    """
    Compute the fraction of samples labeled as HDBSCAN noise (``-1``).
    """
    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    if labels_arr.size == 0:
        return 0.0
    return float(np.mean(labels_arr == -1))


def save_macro_model(model: MacroClusteringModel, path: Path) -> None:
    """
    Save a fitted macro clustering model to disk via joblib.

    Parameters
    ----------
    model
        Fitted macro clustering model.
    path
        Destination file path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)


def load_macro_model(path: Path) -> MacroClusteringModel:
    """
    Load a saved macro clustering model from disk.

    Parameters
    ----------
    path
        File path produced by :func:`save_macro_model`.

    Returns
    -------
    MacroClusteringModel
        Loaded model instance.
    """
    model = joblib.load(Path(path))
    if not isinstance(model, MacroClusteringModel):
        raise TypeError("Loaded object is not a MacroClusteringModel.")
    return model


def summarize_clusters(
    X: np.ndarray, labels: np.ndarray, feature_names: list[str]
) -> dict[str, Any]:
    """
    Summarize cluster assignments and feature statistics per cluster.

    Noise points are those labeled ``-1`` by HDBSCAN.
    """
    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)

    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    if X_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError("labels length must match number of rows in X.")
    if len(feature_names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match number of columns in X.")

    n_samples, n_features = X_arr.shape
    unique_labels = np.unique(labels_arr)
    cluster_ids = unique_labels[unique_labels != -1]
    n_clusters = int(cluster_ids.size)
    noise_fraction = get_noise_fraction(labels_arr)

    cluster_sizes_all = get_cluster_counts(labels_arr)
    cluster_sizes: dict[int, int] = {
        int(cluster_id): int(cluster_sizes_all[int(cluster_id)])
        for cluster_id in cluster_ids
    }
    per_cluster_feature_stats: dict[int, dict[str, dict[str, float]]] = {}

    for cluster_id in cluster_ids:
        mask = labels_arr == cluster_id
        X_cluster = X_arr[mask]

        means = np.mean(X_cluster, axis=0)
        stds = np.std(X_cluster, axis=0)
        feature_stats: dict[str, dict[str, float]] = {}
        for fname, mean_val, std_val in zip(feature_names, means, stds):
            feature_stats[fname] = {
                "mean": float(mean_val),
                "std": float(std_val),
            }
        per_cluster_feature_stats[int(cluster_id)] = feature_stats

    return {
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "n_clusters": n_clusters,
        "noise_fraction": noise_fraction,
        "cluster_sizes": cluster_sizes,
        "cluster_feature_stats": per_cluster_feature_stats,
    }

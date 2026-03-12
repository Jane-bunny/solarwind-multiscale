import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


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

    # Standardize features before distance-based diagnostics.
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

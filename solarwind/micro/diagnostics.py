from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure


def _validate_velocity_samples(
    X: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate velocity-space samples and optional phase-space-density weights."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[1] != 3:
        raise ValueError("X must be a 2D array with shape (n_samples, 3).")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")

    weights_arr: np.ndarray | None = None
    if weights is not None:
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.ndim != 1:
            raise ValueError("weights must be a 1D array.")
        if weights_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("weights length must match number of rows in X.")
        if not np.all(np.isfinite(weights_arr)):
            raise ValueError("weights must contain only finite values.")

    return X_arr, weights_arr


def plot_vdf_velocity_scatter(
    X: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[Figure, Axes]:
    """
    Plot the velocity-space distribution of particles extracted from a VDF.

    The input samples are Cartesian velocity vectors ``(v_x, v_y, v_z)`` in
    meters per second. When phase-space density weights are provided, they are
    used to color the scatter points to highlight dense regions of the VDF.
    A logarithmic color scale is used when the positive weights span a large
    dynamic range.
    """
    X_arr, weights_arr = _validate_velocity_samples(X, weights)

    fig, ax = plt.subplots(figsize=(6, 6))
    if weights_arr is None:
        ax.scatter(X_arr[:, 0], X_arr[:, 1], s=8, alpha=0.7)
    else:
        scatter_kwargs: dict[str, object] = {
            "c": weights_arr,
            "s": 10,
            "alpha": 0.8,
            "cmap": "viridis",
        }
        positive_weights = weights_arr[weights_arr > 0]
        if positive_weights.size > 0:
            weight_ratio = float(np.max(positive_weights) / np.min(positive_weights))
            if weight_ratio >= 100.0:
                scatter_kwargs["norm"] = LogNorm(
                    vmin=float(np.min(positive_weights)),
                    vmax=float(np.max(positive_weights)),
                )

        scatter = ax.scatter(X_arr[:, 0], X_arr[:, 1], **scatter_kwargs)
        fig.colorbar(scatter, ax=ax, label="Phase-space density")

    ax.set_xlabel("v_x (m/s)")
    ax.set_ylabel("v_y (m/s)")
    ax.set_title("Velocity Distribution Function (VDF)")
    fig.tight_layout()
    return fig, ax


def plot_vdf_speed_distribution(
    X: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[Figure, Axes]:
    """
    Plot the distribution of particle speeds derived from VDF velocity samples.

    Particle speeds are computed from the Cartesian velocity components
    ``sqrt(v_x^2 + v_y^2 + v_z^2)``. Optional phase-space density weights can
    be supplied to form a weighted histogram.
    """
    X_arr, weights_arr = _validate_velocity_samples(X, weights)
    speeds = np.linalg.norm(X_arr, axis=1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(speeds, bins=30, weights=weights_arr, alpha=0.75, color="C0")
    ax.set_xlabel("Speed (m/s)")
    ax.set_ylabel("Counts")
    ax.set_title("Particle Speed Distribution")
    fig.tight_layout()
    return fig, ax


def plot_vdf_velocity_projection(X: np.ndarray) -> tuple[Figure, Axes]:
    """
    Plot a velocity-space projection in the ``v_x``-``v_z`` plane.

    This projection is useful for checking symmetry and anisotropy in a VDF
    before fitting Gaussian mixture components in velocity space.
    """
    X_arr, _ = _validate_velocity_samples(X)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(X_arr[:, 0], X_arr[:, 2], s=6, alpha=0.65)
    ax.set_xlabel("v_x (m/s)")
    ax.set_ylabel("v_z (m/s)")
    ax.set_title("Velocity Projection (vx\u2013vz)")
    fig.tight_layout()
    return fig, ax

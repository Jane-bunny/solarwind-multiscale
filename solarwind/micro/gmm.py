from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture


def fit_vdf_gmm(
    X: np.ndarray,
    weights: np.ndarray,
    *,
    max_components: int = 4,
    random_state: int = 0,
) -> GaussianMixture | None:
    """
    Fit a Gaussian mixture model to weighted velocity-space samples.

    In solar wind VDF analysis, Gaussian mixture components can represent
    distinct particle populations in velocity space, such as core, beam,
    or suprathermal populations. The model is fitted to velocity samples
    derived from a VDF, with sample weights corresponding to the measured
    phase-space density in each populated bin.
    """
    X_arr = np.asarray(X, dtype=float)
    weights_arr = np.asarray(weights, dtype=float)

    if X_arr.ndim != 2 or X_arr.shape[1] != 3:
        raise ValueError("X must be a 2D array with shape (n_samples, 3).")
    if weights_arr.ndim != 1:
        raise ValueError("weights must be a 1D array.")
    if X_arr.shape[0] != weights_arr.shape[0]:
        raise ValueError("weights length must match number of rows in X.")
    if max_components < 1:
        raise ValueError("max_components must be at least 1.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")
    if not np.all(np.isfinite(weights_arr)):
        raise ValueError("weights must contain only finite values.")
    if np.any(weights_arr < 0):
        raise ValueError("weights must be non-negative.")

    if X_arr.shape[0] < 2:
        return None

    n_components = min(max_components, X_arr.shape[0])
    positive_mask = weights_arr > 0
    if not np.any(positive_mask):
        return None
    weights_positive = weights_arr[positive_mask]
    min_weight = np.min(weights_positive)
    weights_scaled = np.round(weights_positive / min_weight).astype(int)
    weights_scaled = np.maximum(weights_scaled, 1)
    weights_scaled = np.minimum(weights_scaled, 1000)

    # Expand weighted samples because this GaussianMixture implementation does not support sample_weight.
    X_expanded = np.repeat(X_arr[positive_mask], weights_scaled, axis=0)

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        reg_covar=1e-3,
        n_init=10,
        random_state=random_state,
    )
    gmm.fit(X_expanded)
    return gmm


def predict_species(gmm: GaussianMixture | None, X: np.ndarray) -> np.ndarray:
    """
    Assign velocity samples to Gaussian components representing populations.

    Each Gaussian component can be interpreted as a candidate particle
    population in velocity space. Typical solar wind VDFs may include
    multiple overlapping populations, and the fitted GMM provides a
    component label for each input sample.
    """
    if gmm is None:
        return np.asarray([], dtype=int)

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[1] != 3:
        raise ValueError("X must be a 2D array with shape (n_samples, 3).")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")
    return gmm.predict(X_arr)


def gmm_component_summary(
    gmm: GaussianMixture | None,
) -> dict[str, int | np.ndarray]:
    """
    Extract a compact summary of a fitted velocity-space mixture model.

    The returned parameters describe the Gaussian components that model
    weighted solar wind particle populations in velocity space.
    """
    if gmm is None:
        return {}

    return {
        "n_components": int(gmm.n_components),
        "means": np.asarray(gmm.means_, dtype=float),
        "covariances": np.asarray(gmm.covariances_, dtype=float),
        "weights": np.asarray(gmm.weights_, dtype=float),
    }

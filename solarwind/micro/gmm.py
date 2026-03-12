from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture


def fit_vdf_gmm(
    X: np.ndarray,
    weights: np.ndarray,
    *,
    max_components: int = 4,
    random_state: int = 0,
    max_repeat_factor: int = 100,
    n_init: int = 3,
) -> GaussianMixture | None:
    """
    Fit a Gaussian mixture model to weighted velocity-space samples.

    In solar wind VDF analysis, Gaussian mixture components can represent
    distinct particle populations in velocity space, such as core, beam,
    or suprathermal populations. The model is fitted to velocity samples
    derived from a VDF, with sample weights corresponding to the measured
    phase-space density in each populated bin. Expanded-data fitting is
    used because ``GaussianMixture`` in the current environment does not
    support ``sample_weight``. The ``max_repeat_factor`` parameter limits
    pathological dataset expansion when high-weight bins are present.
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
    if max_repeat_factor < 1:
        raise ValueError("max_repeat_factor must be at least 1.")
    if n_init < 1:
        raise ValueError("n_init must be at least 1.")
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
    weights_scaled = np.minimum(weights_scaled, max_repeat_factor)

    # Expand weighted samples because this GaussianMixture implementation does not support sample_weight.
    X_expanded = np.repeat(X_arr[positive_mask], weights_scaled, axis=0)

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        reg_covar=1e-3,
        n_init=n_init,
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


def save_micro_results(
    results: dict,
    path: str | Path,
) -> Path:
    """
    Save micro-scale GMM outputs to disk with joblib.

    This helper persists pipeline outputs such as ``valid_timestamps``,
    ``labels``, ``component_summaries``, and optionally fitted GMM models,
    so the micro-scale analysis stage can be reloaded without rerunning
    the full VDF processing workflow. When absent, canonical time-axis
    metadata are added with the convention that ``valid_timestamps`` are
    expressed on the original processed-data ``timestamp_idx`` axis.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_to_save = dict(results)
    results_to_save.setdefault("time_axis_name", "timestamp_idx")
    results_to_save.setdefault(
        "time_axis_description",
        "Original processed-data time index corresponding to valid_timestamps.",
    )
    if "valid_timestamps" in results_to_save and "n_input_timestamps" not in results_to_save:
        valid_timestamps = np.asarray(results_to_save["valid_timestamps"], dtype=int)
        if valid_timestamps.size > 0:
            results_to_save["n_input_timestamps"] = int(np.max(valid_timestamps) + 1)
    joblib.dump(results_to_save, out_path)
    return out_path.resolve()


def load_micro_results(
    path: str | Path,
) -> dict:
    """
    Load previously saved micro-scale GMM outputs from disk.

    This helper restores joblib-serialized micro analysis results, including
    saved labels, component summaries, valid timestamps, and any fitted
    models stored alongside them.
    """
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Micro results file not found: {in_path}")
    results = joblib.load(in_path)
    if not isinstance(results, dict):
        raise TypeError("Loaded micro results object is not a dictionary.")
    results.setdefault("time_axis_name", "timestamp_idx")
    results.setdefault(
        "time_axis_description",
        "Original processed-data time index corresponding to valid_timestamps.",
    )
    return results

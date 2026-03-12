from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture

from solarwind.micro.gmm import (
    fit_vdf_gmm,
    gmm_component_summary,
    predict_species,
)
from solarwind.micro.vdf import (
    extract_valid_vdf_slice,
    vdf_to_velocity_samples,
)


def run_micro_pipeline(
    vdf: np.ndarray,
    start_elevation: np.ndarray,
    nb_elevation: np.ndarray,
    start_energy: np.ndarray,
    nb_energy: np.ndarray,
    full_el_centers: np.ndarray,
    energy_level: np.ndarray,
    az_centers: np.ndarray,
    *,
    max_components: int = 4,
    random_state: int = 0,
) -> dict[str, list]:
    """
    Run the micro-scale VDF modelling workflow over all timestamps.

    This pipeline applies the validated single-timestamp micro workflow
    across the full VDF time series. At each timestamp, the valid elevation
    and energy subranges may differ, so the timestamp-specific VDF slice is
    extracted from the full instrument grid before converting populated bins
    into velocity-space samples and fitting a Gaussian mixture model.

    The returned output includes only timestamps that produce non-empty
    velocity samples. Timestamps with no populated velocity-space bins are
    skipped and are not represented by placeholder entries in the result.

    Global array coercion and dataset-wide dimension checks are performed
    once at pipeline entry so the per-timestamp slicing helper can remain
    lightweight inside the main loop.

    Time-axis convention
    --------------------
    ``time_idx`` and the returned ``valid_timestamps`` are always expressed on
    the original processed-data time axis of the input ``vdf`` array. Downstream
    code should treat these indices as the canonical ``timestamp_idx`` basis for
    joins against macro labels or other time-aligned plasma variables.
    """
    vdf_arr = np.asarray(vdf, dtype=float)
    start_el_arr = np.asarray(start_elevation, dtype=int)
    nb_el_arr = np.asarray(nb_elevation, dtype=int)
    start_en_arr = np.asarray(start_energy, dtype=int)
    nb_en_arr = np.asarray(nb_energy, dtype=int)
    full_el_arr = np.asarray(full_el_centers, dtype=float)
    energy_arr = np.asarray(energy_level, dtype=float)
    az_arr = np.asarray(az_centers, dtype=float)

    if vdf_arr.ndim != 4:
        raise ValueError(
            "vdf must be a 4D array with shape (n_time, n_azimuth, n_elevation, n_energy)."
        )
    if start_el_arr.ndim != 1:
        raise ValueError("start_elevation must be a 1D array.")
    if nb_el_arr.ndim != 1:
        raise ValueError("nb_elevation must be a 1D array.")
    if start_en_arr.ndim != 1:
        raise ValueError("start_energy must be a 1D array.")
    if nb_en_arr.ndim != 1:
        raise ValueError("nb_energy must be a 1D array.")
    if full_el_arr.ndim != 1:
        raise ValueError("full_el_centers must be a 1D array.")
    if energy_arr.ndim != 1:
        raise ValueError("energy_level must be a 1D array.")
    if az_arr.ndim != 1:
        raise ValueError("az_centers must be a 1D array.")

    n_time, n_azimuth, n_elevation, n_energy = vdf_arr.shape
    if start_el_arr.shape[0] != n_time:
        raise ValueError("start_elevation length must match the time dimension of vdf.")
    if nb_el_arr.shape[0] != n_time:
        raise ValueError("nb_elevation length must match the time dimension of vdf.")
    if start_en_arr.shape[0] != n_time:
        raise ValueError("start_energy length must match the time dimension of vdf.")
    if nb_en_arr.shape[0] != n_time:
        raise ValueError("nb_energy length must match the time dimension of vdf.")
    if az_arr.shape[0] != n_azimuth:
        raise ValueError("az_centers length must match the azimuth dimension of vdf.")
    if full_el_arr.shape[0] != n_elevation:
        raise ValueError("full_el_centers length must match the elevation dimension of vdf.")
    if energy_arr.shape[0] != n_energy:
        raise ValueError("energy_level length must match the energy dimension of vdf.")
    if max_components < 1:
        raise ValueError("max_components must be at least 1.")

    velocity_samples: list[np.ndarray] = []
    sample_weights: list[np.ndarray] = []
    species_labels: list[np.ndarray] = []
    gmm_models: list[GaussianMixture | None] = []
    component_summaries: list[dict] = []
    valid_timestamps: list[int] = []

    for time_idx in range(n_time):
        vdf_valid, az_valid, elevation_valid, energy_valid = extract_valid_vdf_slice(
            vdf_arr,
            time_idx,
            start_el_arr,
            nb_el_arr,
            start_en_arr,
            nb_en_arr,
            full_el_arr,
            energy_arr,
            az_arr,
        )

        X, weights = vdf_to_velocity_samples(
            vdf_valid,
            az_valid,
            elevation_valid,
            energy_valid,
        )

        if X.size == 0:
            continue

        gmm = fit_vdf_gmm(
            X,
            weights,
            max_components=max_components,
            random_state=random_state,
        )
        if gmm is None:
            continue
        labels = predict_species(gmm, X)
        summary = gmm_component_summary(gmm)

        velocity_samples.append(X)
        sample_weights.append(weights)
        species_labels.append(labels)
        gmm_models.append(gmm)
        component_summaries.append(summary)
        valid_timestamps.append(time_idx)

    return {
        "velocity_samples": velocity_samples,
        "sample_weights": sample_weights,
        "labels": species_labels,
        "gmm_models": gmm_models,
        "component_summaries": component_summaries,
        "valid_timestamps": valid_timestamps,
        "n_input_timestamps": n_time,
        "time_axis_name": "timestamp_idx",
        "time_axis_description": "Original processed-data time index of the input VDF array.",
    }

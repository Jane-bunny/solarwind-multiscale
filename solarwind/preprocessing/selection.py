from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np


def select_primary_vdf_epochs(
    vdf_dataset: Any,
    *,
    info_value: int = 3,
    unrecovered_value: float = 0.0,
    cutoff_timestamp: datetime | None = None,
) -> dict[str, np.ndarray]:
    """
    Select the VDF timestamps used as the primary processed-data time axis.

    The primary epoch axis is defined by valid VDF samples with:
    `Info == info_value`, `unrecovered_count == unrecovered_value`, and
    optionally `Epoch <= cutoff_timestamp`.
    """
    epoch_data = np.asarray(vdf_dataset["Epoch"][:])
    info_data = np.asarray(vdf_dataset["Info"][:])
    unrecovered_count = np.asarray(vdf_dataset["unrecovered_count"][:], dtype=float)

    if epoch_data.ndim != 1 or info_data.ndim != 1 or unrecovered_count.ndim != 1:
        raise ValueError("VDF Epoch, Info, and unrecovered_count must be 1D arrays.")
    if not (epoch_data.shape[0] == info_data.shape[0] == unrecovered_count.shape[0]):
        raise ValueError("VDF quality arrays must share the same time dimension.")

    condition = (info_data == info_value) & (unrecovered_count == unrecovered_value)
    if cutoff_timestamp is not None:
        condition &= epoch_data <= cutoff_timestamp

    indices = np.where(condition)[0]
    epochs = epoch_data[indices]
    if epochs.size == 0:
        raise ValueError("No VDF epochs matched the selection criteria.")

    return {"indices": indices, "epochs": epochs}


def extract_vdf_variables(
    vdf_dataset: Any,
    selected_indices: np.ndarray,
    *,
    variable_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """
    Extract the VDF variables used by the downstream processed-data contract.
    """
    if variable_names is None:
        variable_names = [
            "nb_CEM",
            "nb_K",
            "nb_elevation",
            "nb_energy",
            "quality_factor",
            "start_CEM",
            "start_elevation",
            "start_energy",
            "total_count",
            "vdf",
        ]

    indices = np.asarray(selected_indices, dtype=int)
    if indices.ndim != 1:
        raise ValueError("selected_indices must be a 1D integer array.")

    extracted: dict[str, np.ndarray] = {
        "filtered_epochs": np.asarray(vdf_dataset["Epoch"][:])[indices],
    }
    for var_name in variable_names:
        var_data = np.asarray(vdf_dataset[var_name][:])
        extracted[var_name] = var_data[indices]

    return extracted

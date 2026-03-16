from __future__ import annotations

from typing import Any

import numpy as np


def _match_primary_epochs(filtered_epochs: np.ndarray, primary_epochs: np.ndarray) -> np.ndarray:
    """Return indices that align filtered epochs exactly to the primary epoch axis."""
    lookup = {epoch: idx for idx, epoch in enumerate(filtered_epochs.tolist())}

    matched_indices: list[int] = []
    missing_epochs: list[object] = []
    for epoch in primary_epochs.tolist():
        if epoch not in lookup:
            missing_epochs.append(epoch)
        else:
            matched_indices.append(lookup[epoch])

    if missing_epochs:
        raise ValueError(
            f"Failed exact epoch alignment for {len(missing_epochs)} primary timestamps."
        )

    return np.asarray(matched_indices, dtype=int)


def align_exact_epochs(
    dataset: Any,
    *,
    epoch_key: str,
    primary_epochs: np.ndarray,
    variable_names: list[str],
    info_value: int | None = None,
    unrecovered_value: float | None = None,
) -> dict[str, np.ndarray]:
    """
    Filter and align dataset variables to the primary epoch axis by exact match.
    """
    epoch_data = np.asarray(dataset[epoch_key][:])
    if epoch_data.ndim != 1:
        raise ValueError(f"{epoch_key} must be a 1D epoch array.")

    condition = np.ones(epoch_data.shape[0], dtype=bool)
    if info_value is not None:
        if "Info" not in dataset:
            raise ValueError("Dataset does not contain an 'Info' field.")
        condition &= np.asarray(dataset["Info"][:]) == info_value
    if unrecovered_value is not None:
        if "unrecovered_count" not in dataset:
            raise ValueError("Dataset does not contain an 'unrecovered_count' field.")
        condition &= np.asarray(dataset["unrecovered_count"][:], dtype=float) == unrecovered_value

    filtered_indices = np.where(condition)[0]
    filtered_epochs = epoch_data[filtered_indices]
    aligned_indices = _match_primary_epochs(filtered_epochs, np.asarray(primary_epochs))

    aligned: dict[str, np.ndarray] = {
        "epochs": filtered_epochs[aligned_indices],
    }
    for variable_name in variable_names:
        var_data = np.asarray(dataset[variable_name][:])
        aligned[variable_name] = var_data[filtered_indices][aligned_indices]

    return aligned


def align_magnetic_nearest(
    dataset: Any,
    *,
    primary_epochs: np.ndarray,
    epoch_key: str = "EPOCH",
    field_key: str = "B_RTN",
    quality_key: str = "QUALITY_FLAG",
    quality_value: int = 3,
) -> dict[str, np.ndarray]:
    """
    Align magnetic burst data to the primary epoch axis by nearest timestamp.
    """
    magnetic_epochs = np.asarray(dataset[epoch_key][:])
    magnetic_field = np.asarray(dataset[field_key][:], dtype=float)
    quality_flags = np.asarray(dataset[quality_key][:])

    if magnetic_epochs.ndim != 1:
        raise ValueError(f"{epoch_key} must be a 1D epoch array.")
    if magnetic_field.ndim != 2 or magnetic_field.shape[1] != 3:
        raise ValueError(f"{field_key} must have shape (n_times, 3).")
    if quality_flags.ndim != 1 or quality_flags.shape[0] != magnetic_epochs.shape[0]:
        raise ValueError(f"{quality_key} must be a 1D array aligned with {epoch_key}.")

    filtered_indices = np.where(quality_flags == quality_value)[0]
    if filtered_indices.size == 0:
        raise ValueError("No magnetic samples matched the requested quality value.")

    filtered_epochs = magnetic_epochs[filtered_indices]
    filtered_field = magnetic_field[filtered_indices]

    aligned_epochs: list[object] = []
    aligned_field: list[np.ndarray] = []
    for epoch in np.asarray(primary_epochs).tolist():
        closest_idx = int(np.argmin(np.abs(filtered_epochs - epoch)))
        aligned_epochs.append(filtered_epochs[closest_idx])
        aligned_field.append(filtered_field[closest_idx])

    return {
        "epochs": np.asarray(aligned_epochs),
        "B_RTN": np.asarray(aligned_field, dtype=float),
    }

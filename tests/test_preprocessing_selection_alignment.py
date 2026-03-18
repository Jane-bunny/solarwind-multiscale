from datetime import datetime, timedelta

import numpy as np

from solarwind.preprocessing.alignment import (
    align_exact_epochs,
    align_magnetic_nearest,
)
from solarwind.preprocessing.selection import (
    extract_vdf_variables,
    select_primary_vdf_epochs,
)


def test_select_primary_vdf_epochs_applies_quality_and_cutoff() -> None:
    """Test that VDF epoch selection applies both quality flags and the cutoff timestamp."""
    base = datetime(2020, 7, 14, 12, 30, 0)
    dataset = {
        "Epoch": np.array([base + timedelta(seconds=i) for i in range(5)], dtype=object),
        "Info": np.array([3, 3, 2, 3, 3]),
        "unrecovered_count": np.array([0.0, 0.0, 0.0, 1.0, 0.0]),
    }

    selected = select_primary_vdf_epochs(
        dataset,
        cutoff_timestamp=base + timedelta(seconds=3),
    )

    assert selected["indices"].tolist() == [0, 1]
    assert selected["epochs"].shape == (2,)


def test_extract_vdf_variables_keeps_selected_rows() -> None:
    """Test that VDF extraction returns only the rows selected on the primary time axis."""
    dataset = {
        "Epoch": np.array([1, 2, 3, 4]),
        "nb_CEM": np.array([10, 11, 12, 13]),
        "nb_K": np.array([20, 21, 22, 23]),
        "nb_elevation": np.array([30, 31, 32, 33]),
        "nb_energy": np.array([40, 41, 42, 43]),
        "quality_factor": np.array([50, 51, 52, 53]),
        "start_CEM": np.array([60, 61, 62, 63]),
        "start_elevation": np.array([70, 71, 72, 73]),
        "start_energy": np.array([80, 81, 82, 83]),
        "total_count": np.array([90, 91, 92, 93]),
        "vdf": np.arange(4 * 2 * 2 * 2).reshape(4, 2, 2, 2),
    }

    extracted = extract_vdf_variables(dataset, np.array([1, 3]))

    assert extracted["filtered_epochs"].tolist() == [2, 4]
    assert extracted["vdf"].shape[0] == 2


def test_align_exact_epochs_matches_primary_axis() -> None:
    """Test that exact epoch alignment preserves the requested primary timestamps and rows."""
    base = datetime(2020, 7, 14, 12, 30, 0)
    epochs = np.array([base + timedelta(seconds=i) for i in range(4)], dtype=object)
    dataset = {
        "Epoch": epochs,
        "Info": np.array([3, 3, 3, 3]),
        "unrecovered_count": np.array([0.0, 0.0, 0.0, 0.0]),
        "eflux": np.arange(8).reshape(4, 2),
    }

    aligned = align_exact_epochs(
        dataset,
        epoch_key="Epoch",
        primary_epochs=epochs[[1, 3]],
        variable_names=["eflux"],
        info_value=3,
        unrecovered_value=0.0,
    )

    assert aligned["epochs"].tolist() == epochs[[1, 3]].tolist()
    np.testing.assert_array_equal(aligned["eflux"], dataset["eflux"][[1, 3]])


def test_align_magnetic_nearest_uses_closest_timestamps() -> None:
    """Test that magnetic alignment chooses the nearest available magnetic sample for each epoch."""
    base = datetime(2020, 7, 14, 12, 30, 0)
    magnetic_epochs = np.array(
        [
            base + timedelta(milliseconds=0),
            base + timedelta(milliseconds=10),
            base + timedelta(milliseconds=30),
        ],
        dtype=object,
    )
    dataset = {
        "EPOCH": magnetic_epochs,
        "B_RTN": np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        "QUALITY_FLAG": np.array([3, 3, 3]),
    }
    primary_epochs = np.array(
        [
            base + timedelta(milliseconds=8),
            base + timedelta(milliseconds=28),
        ],
        dtype=object,
    )

    aligned = align_magnetic_nearest(dataset, primary_epochs=primary_epochs)

    np.testing.assert_array_equal(aligned["B_RTN"], np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]))

from datetime import datetime
from types import SimpleNamespace

import h5py
import numpy as np

from solarwind.io.h5_loader import load_processed_h5, struct_array_to_datetime
from solarwind.preprocessing.h5_writer import datetime_to_struct_array


def test_struct_array_to_datetime_converts_structured_components() -> None:
    """Test that structured datetime components are converted to numpy datetime64 values."""
    structured = np.array(
        [(2020, 7, 14, 12, 30, 0, 123456)],
        dtype=[
            ("year", "i4"),
            ("month", "i4"),
            ("day", "i4"),
            ("hour", "i4"),
            ("minute", "i4"),
            ("second", "i4"),
            ("microsecond", "i4"),
        ],
    )

    converted = struct_array_to_datetime(structured)

    assert converted.dtype == np.dtype("datetime64[us]")
    assert converted[0] == np.datetime64("2020-07-14T12:30:00.123456")


def test_struct_array_to_datetime_preserves_datetime64_input() -> None:
    """Test that datetime64 input is preserved and normalized to microsecond precision."""
    values = np.array(["2020-07-14T12:30:00.000001"], dtype="datetime64[us]")

    converted = struct_array_to_datetime(values)

    assert converted.dtype == np.dtype("datetime64[us]")
    np.testing.assert_array_equal(converted, values)


def test_struct_array_to_datetime_converts_string_input() -> None:
    """Test that ISO datetime strings are converted directly to datetime64 values."""
    values = np.array(["2020-07-14T12:30:00.000001"], dtype="U26")

    converted = struct_array_to_datetime(values)

    assert converted[0] == np.datetime64("2020-07-14T12:30:00.000001")


def test_load_processed_h5_reads_expected_groups_and_shapes(tmp_path) -> None:
    """Test that the processed HDF5 loader reconstructs the expected structured data object."""
    epochs = np.array(
        [
            datetime(2020, 7, 14, 12, 30, 0),
            datetime(2020, 7, 14, 12, 30, 1),
        ],
        dtype=object,
    )
    h5_path = tmp_path / "processed_test.h5"

    with h5py.File(h5_path, "w") as hdf:
        hdf.create_dataset("vdf/filtered_epochs", data=datetime_to_struct_array(epochs))
        hdf.create_dataset("vdf/vdf", data=np.ones((2, 2, 2, 2)))
        hdf.create_dataset("vdf/total_count", data=np.array([10, 11]))
        hdf.create_dataset("vdf/quality_factor", data=np.array([1.0, 1.0]))
        hdf.create_dataset("vdf/nb_CEM", data=np.array([2, 2]))
        hdf.create_dataset("vdf/nb_K", data=np.array([3, 3]))
        hdf.create_dataset("vdf/nb_elevation", data=np.array([4, 4]))
        hdf.create_dataset("vdf/nb_energy", data=np.array([5, 5]))
        hdf.create_dataset("vdf/start_CEM", data=np.array([0, 0]))
        hdf.create_dataset("vdf/start_elevation", data=np.array([0, 0]))
        hdf.create_dataset("vdf/start_energy", data=np.array([0, 0]))

        hdf.create_dataset("ground_moments/epochs", data=datetime_to_struct_array(epochs))
        hdf.create_dataset("ground_moments/info", data=np.array([3, 3]))
        hdf.create_dataset("ground_moments/n", data=np.array([5.0, 6.0]))
        hdf.create_dataset("ground_moments/t", data=np.array([10.0, 11.0]))
        hdf.create_dataset("ground_moments/p_rtn", data=np.ones((2, 3)))
        hdf.create_dataset("ground_moments/p_srf", data=np.ones((2, 3)))
        hdf.create_dataset("ground_moments/tx_ty_tz_rtn", data=np.ones((2, 3)))
        hdf.create_dataset("ground_moments/tx_ty_tz_srf", data=np.ones((2, 3)))
        hdf.create_dataset("ground_moments/v_rtn", data=np.ones((2, 3)))
        hdf.create_dataset("ground_moments/v_solo_rtn", data=np.ones((2, 3)))
        hdf.create_dataset("ground_moments/v_srf", data=np.ones((2, 3)))
        hdf.create_dataset("ground_moments/total_count", data=np.array([12, 13]))
        hdf.create_dataset("ground_moments/unrecovered_count", data=np.array([0.0, 0.0]))

        hdf.create_dataset("magnetic/epochs", data=datetime_to_struct_array(epochs))
        hdf.create_dataset("magnetic/B_RTN", data=np.ones((2, 3)))

        hdf.create_dataset("energy_flux/epochs", data=datetime_to_struct_array(epochs))
        hdf.create_dataset("energy_flux/eflux", data=np.ones((2, 4)))
        hdf.create_dataset("energy_flux/energy_level", data=np.array([1.0, 2.0, 3.0, 4.0]))

    data = load_processed_h5(h5_path)

    assert data.vdf.vdf.shape == (2, 2, 2, 2)
    assert data.energy_flux.eflux.shape == (2, 4)
    assert data.ground_moments.v_rtn.shape == (2, 3)
    assert data.magnetic.B_RTN.shape == (2, 3)
    assert data.vdf.epochs.dtype == np.dtype("datetime64[us]")

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import h5py
import numpy as np


def datetime_to_struct_array(datetimes: np.ndarray) -> np.ndarray:
    """
    Convert datetime-like values to the structured representation used in HDF5.
    """
    values = np.asarray(datetimes)
    if values.ndim != 1:
        raise ValueError("datetimes must be a 1D array.")

    structured = []
    for value in values.tolist():
        if isinstance(value, np.datetime64):
            micros = value.astype("datetime64[us]").astype("int64")
            dt = datetime.utcfromtimestamp(micros / 1_000_000.0)
        else:
            dt = value
        structured.append(
            (
                dt.year,
                dt.month,
                dt.day,
                dt.hour,
                dt.minute,
                dt.second,
                dt.microsecond,
            )
        )

    return np.array(
        structured,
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


def write_processed_h5(
    output_path: str | Path,
    *,
    vdf_data: dict[str, np.ndarray],
    energy_flux_data: dict[str, np.ndarray],
    ground_moments_data: dict[str, np.ndarray],
    magnetic_data: dict[str, np.ndarray],
) -> None:
    """
    Write the processed HDF5 file expected by the current `load_processed_h5`.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as hdf:
        hdf.create_dataset("vdf/filtered_epochs", data=datetime_to_struct_array(vdf_data["filtered_epochs"]))
        hdf.create_dataset("vdf/nb_CEM", data=vdf_data["nb_CEM"])
        hdf.create_dataset("vdf/nb_K", data=vdf_data["nb_K"])
        hdf.create_dataset("vdf/nb_elevation", data=vdf_data["nb_elevation"])
        hdf.create_dataset("vdf/nb_energy", data=vdf_data["nb_energy"])
        hdf.create_dataset("vdf/quality_factor", data=vdf_data["quality_factor"])
        hdf.create_dataset("vdf/start_CEM", data=vdf_data["start_CEM"])
        hdf.create_dataset("vdf/start_elevation", data=vdf_data["start_elevation"])
        hdf.create_dataset("vdf/start_energy", data=vdf_data["start_energy"])
        hdf.create_dataset("vdf/total_count", data=vdf_data["total_count"])
        hdf.create_dataset("vdf/vdf", data=vdf_data["vdf"])

        hdf.create_dataset("energy_flux/epochs", data=datetime_to_struct_array(energy_flux_data["epochs"]))
        hdf.create_dataset("energy_flux/eflux", data=energy_flux_data["eflux"])
        hdf.create_dataset("energy_flux/energy_level", data=energy_flux_data["energy_level"])

        hdf.create_dataset("ground_moments/epochs", data=datetime_to_struct_array(ground_moments_data["epochs"]))
        hdf.create_dataset("ground_moments/info", data=ground_moments_data["Info"])
        hdf.create_dataset("ground_moments/n", data=ground_moments_data["N"])
        hdf.create_dataset("ground_moments/p_rtn", data=ground_moments_data["P_RTN"])
        hdf.create_dataset("ground_moments/p_srf", data=ground_moments_data["P_SRF"])
        hdf.create_dataset("ground_moments/t", data=ground_moments_data["T"])
        hdf.create_dataset("ground_moments/tx_ty_tz_rtn", data=ground_moments_data["TxTyTz_RTN"])
        hdf.create_dataset("ground_moments/tx_ty_tz_srf", data=ground_moments_data["TxTyTz_SRF"])
        hdf.create_dataset("ground_moments/v_rtn", data=ground_moments_data["V_RTN"])
        hdf.create_dataset("ground_moments/v_solo_rtn", data=ground_moments_data["V_SOLO_RTN"])
        hdf.create_dataset("ground_moments/v_srf", data=ground_moments_data["V_SRF"])
        hdf.create_dataset("ground_moments/total_count", data=ground_moments_data["total_count"])
        hdf.create_dataset("ground_moments/unrecovered_count", data=ground_moments_data["unrecovered_count"])

        hdf.create_dataset("magnetic/epochs", data=datetime_to_struct_array(magnetic_data["epochs"]))
        hdf.create_dataset("magnetic/B_RTN", data=magnetic_data["B_RTN"])

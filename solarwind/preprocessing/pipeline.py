from __future__ import annotations

from datetime import datetime
from pathlib import Path

from solarwind.preprocessing.alignment import (
    align_exact_epochs,
    align_magnetic_nearest,
)
from solarwind.preprocessing.cdf_loader import load_required_cdfs
from solarwind.preprocessing.h5_writer import write_processed_h5
from solarwind.preprocessing.selection import (
    extract_vdf_variables,
    select_primary_vdf_epochs,
)


DEFAULT_BURST_CUTOFF_TIMESTAMP = datetime(2020, 7, 14, 12, 39, 38)


def preprocess_burst_interval(
    raw_data_dir: str | Path,
    output_path: str | Path,
    *,
    cutoff_timestamp: datetime | None = DEFAULT_BURST_CUTOFF_TIMESTAMP,
    filenames: dict[str, str] | None = None,
) -> Path:
    """
    Build the current processed HDF5 from the minimal raw CDF inputs.

    This preprocessing path is intentionally limited to the variables used by
    the current macro, micro, kinetics, and dynamics layers.
    """
    datasets = load_required_cdfs(raw_data_dir, filenames=filenames)

    selected = select_primary_vdf_epochs(
        datasets["vdf"],
        info_value=3,
        unrecovered_value=0.0,
        cutoff_timestamp=cutoff_timestamp,
    )
    primary_epochs = selected["epochs"]

    vdf_data = extract_vdf_variables(datasets["vdf"], selected["indices"])

    energy_flux_data = align_exact_epochs(
        datasets["energy_flux"],
        epoch_key="Epoch",
        primary_epochs=primary_epochs,
        variable_names=["eflux"],
        info_value=3,
        unrecovered_value=0.0,
    )
    energy_flux_data["energy_level"] = datasets["energy_flux"]["Energy"][:]

    ground_moments_data = align_exact_epochs(
        datasets["ground_moments"],
        epoch_key="Epoch",
        primary_epochs=primary_epochs,
        variable_names=[
            "Info",
            "N",
            "P_RTN",
            "P_SRF",
            "T",
            "TxTyTz_RTN",
            "TxTyTz_SRF",
            "V_RTN",
            "V_SOLO_RTN",
            "V_SRF",
            "total_count",
            "unrecovered_count",
        ],
        info_value=3,
        unrecovered_value=0.0,
    )

    magnetic_data = align_magnetic_nearest(
        datasets["magnetic_burst"],
        primary_epochs=primary_epochs,
        epoch_key="EPOCH",
        field_key="B_RTN",
        quality_key="QUALITY_FLAG",
        quality_value=3,
    )

    write_processed_h5(
        output_path,
        vdf_data=vdf_data,
        energy_flux_data=energy_flux_data,
        ground_moments_data=ground_moments_data,
        magnetic_data=magnetic_data,
    )
    return Path(output_path)

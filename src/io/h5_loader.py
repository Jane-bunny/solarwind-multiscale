import h5py
from pathlib import Path
import numpy as np
from datetime import datetime

def struct_array_to_datetime(struct_array: np.ndarray) -> np.ndarray:
    """
    Convert a structured array with datetime components (year, month, day, hour, minute, second, microsecond)
    to numpy datetime64[us].
    """
    # If already datetime64, keep
    if np.issubdtype(struct_array.dtype, np.datetime64):
        return struct_array.astype("datetime64[us]")

    # If ISO string/bytes, convert directly
    if struct_array.dtype.kind in {"S", "U"}:
        if struct_array.dtype.kind == "S":
            s = np.char.decode(struct_array, "utf-8")
        else:
            s = struct_array
        return s.astype("datetime64[us]")

    # Structured components → python datetime → numpy datetime64
    dt_list = [
        datetime(
            int(row["year"]),
            int(row["month"]),
            int(row["day"]),
            int(row["hour"]),
            int(row["minute"]),
            int(row["second"]),
            int(row["microsecond"]),
        )
        for row in struct_array
    ]
    return np.array(dt_list, dtype="datetime64[us]")


def inspect_h5(h5_path: str | Path) -> None:
    """
    Quick inspection: prints keys and a few shapes + time ranges.
    """
    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)

    with h5py.File(h5_path, "r") as hdf:
        print("Top-level groups:", list(hdf.keys()))

        # VDF epochs
        vdf_epochs_struct = hdf["vdf/filtered_epochs"][:]
        vdf_epochs = struct_array_to_datetime(vdf_epochs_struct)
        print("VDF epochs:", vdf_epochs.min(), "→", vdf_epochs.max(), "n=", vdf_epochs.size)

        # Ground moments epochs
        gm_epochs_struct = hdf["ground_moments/epochs"][:]
        gm_epochs = struct_array_to_datetime(gm_epochs_struct)
        print("Ground moments epochs:", gm_epochs.min(), "→", gm_epochs.max(), "n=", gm_epochs.size)

        # A couple shapes
        vdf = hdf["vdf/vdf"]
        v_rtn = hdf["ground_moments/v_rtn"]
        B_RTN = hdf["magnetic/B_RTN"]

        print("vdf shape:", vdf.shape, "dtype:", vdf.dtype)
        print("v_rtn shape:", v_rtn.shape, "dtype:", v_rtn.dtype)
        print("B_RTN shape:", B_RTN.shape, "dtype:", B_RTN.dtype)
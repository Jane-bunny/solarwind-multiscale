import h5py
from pathlib import Path
import numpy as np
from datetime import datetime
from dataclasses import dataclass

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
    
@dataclass(frozen=True)
class VDFData:
    epochs: np.ndarray
    vdf: np.ndarray
    total_count: np.ndarray
    quality_factor: np.ndarray
    nb_CEM: np.ndarray
    nb_K: np.ndarray
    nb_elevation: np.ndarray
    nb_energy: np.ndarray
    start_CEM: np.ndarray
    start_elevation: np.ndarray
    start_energy: np.ndarray

@dataclass(frozen=True)
class GroundMomentsData:
    epochs: np.ndarray
    info: np.ndarray
    n: np.ndarray
    t: np.ndarray
    p_rtn: np.ndarray
    p_srf: np.ndarray
    tx_ty_tz_rtn: np.ndarray
    tx_ty_tz_srf: np.ndarray
    v_rtn: np.ndarray
    v_solo_rtn: np.ndarray
    v_srf: np.ndarray
    total_count: np.ndarray
    unrecovered_count: np.ndarray

@dataclass(frozen=True)
class MagneticData:
    epochs: np.ndarray
    B_RTN: np.ndarray

@dataclass(frozen=True)
class EnergyFluxData:
    epochs: np.ndarray
    eflux: np.ndarray

@dataclass(frozen=True)
class ProcessedData:
    vdf: VDFData
    energy_flux: EnergyFluxData
    ground_moments: GroundMomentsData
    magnetic: MagneticData

    def summary(self) -> str:
        def span(t: np.ndarray) -> str:
            return f"{t.min()} → {t.max()} (n={t.size})"

        return "\n".join(
            [
                "ProcessedData summary",
                f"  VDF: {span(self.vdf.epochs)} | vdf shape={self.vdf.vdf.shape}",
                f"  Energy flux: {span(self.energy_flux.epochs)} | eflux shape={self.energy_flux.eflux.shape}",
                f"  Ground moments: {span(self.ground_moments.epochs)} | v_rtn shape={self.ground_moments.v_rtn.shape}",
                f"  Magnetic: {span(self.magnetic.epochs)} | B_RTN shape={self.magnetic.B_RTN.shape}",
            ]
        )

def load_processed_h5(h5_path: str | Path) -> ProcessedData:
    """
    Load the processed Solar Orbiter HDF5 into a structured object.
    (First pass: vdf + ground_moments + magnetic)
    """
    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)

    with h5py.File(h5_path, "r") as hdf:
        # VDF
        vdf_epochs = struct_array_to_datetime(hdf["vdf/filtered_epochs"][:])
        vdf_data = VDFData(
            epochs=vdf_epochs,
            vdf=hdf["vdf/vdf"][:],
            total_count=hdf["vdf/total_count"][:],
            quality_factor=hdf["vdf/quality_factor"][:],
            nb_CEM=hdf["vdf/nb_CEM"][:],
            nb_K=hdf["vdf/nb_K"][:],
            nb_elevation=hdf["vdf/nb_elevation"][:],
            nb_energy=hdf["vdf/nb_energy"][:],
            start_CEM=hdf["vdf/start_CEM"][:],
            start_elevation=hdf["vdf/start_elevation"][:],
            start_energy=hdf["vdf/start_energy"][:],
        )
    
        # Ground moments
        gm_epochs = struct_array_to_datetime(hdf["ground_moments/epochs"][:])
        gm_data = GroundMomentsData(
            epochs=gm_epochs,
            info=hdf["ground_moments/info"][:],
            n=hdf["ground_moments/n"][:],
            t=hdf["ground_moments/t"][:],
            p_rtn=hdf["ground_moments/p_rtn"][:],
            p_srf=hdf["ground_moments/p_srf"][:],
            tx_ty_tz_rtn=hdf["ground_moments/tx_ty_tz_rtn"][:],
            tx_ty_tz_srf=hdf["ground_moments/tx_ty_tz_srf"][:],
            v_rtn=hdf["ground_moments/v_rtn"][:],
            v_solo_rtn=hdf["ground_moments/v_solo_rtn"][:],
            v_srf=hdf["ground_moments/v_srf"][:],
            total_count=hdf["ground_moments/total_count"][:],
            unrecovered_count=hdf["ground_moments/unrecovered_count"][:],
        )

        # Magnetic
        mag_epochs = struct_array_to_datetime(hdf["magnetic/epochs"][:])
        mag_data = MagneticData(
            epochs=mag_epochs,
            B_RTN=hdf["magnetic/B_RTN"][:],
        )
        # Energy flux
        eflux_epochs = struct_array_to_datetime(hdf["energy_flux/epochs"][:])
        eflux_data = EnergyFluxData(
            epochs=eflux_epochs,
            eflux=hdf["energy_flux/eflux"][:],
        )

    return ProcessedData(
        vdf=vdf_data,
        energy_flux=eflux_data,
        ground_moments=gm_data,
        magnetic=mag_data,
    )
from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _select_energy_indices(n_energy: int, max_panels: int) -> list[int]:
    """Select representative energy bins across the available range."""
    if n_energy < 1:
        raise ValueError("n_energy must be at least 1.")
    if max_panels < 1:
        raise ValueError("max_panels must be at least 1.")

    n_selected = min(n_energy, max_panels)
    if n_selected == 1:
        return [0]

    indices = np.linspace(0, n_energy - 1, n_selected)
    return np.unique(np.round(indices).astype(int)).tolist()


def _normalize_pad_axes(pad_data: np.ndarray) -> np.ndarray:
    """
    Normalize PAD data to shape (n_times, n_pitch, n_energy).

    PADs are kinetic diagnostics that show particle distributions relative to
    the magnetic field. This helper accepts the explicit convention
    ``(n_times, n_pitch, n_energy)`` and also allows ``(n_energy, n_pitch,
    n_times)`` when that ordering can be conservatively inferred from the first
    axis being smaller than the last axis.
    """
    pad_arr = np.asarray(pad_data, dtype=float)
    if pad_arr.ndim != 3:
        raise ValueError("pad_data must be a 3D array.")

    n0, _, n2 = pad_arr.shape
    if n0 > n2:
        return pad_arr
    if n0 < n2:
        return np.transpose(pad_arr, (2, 1, 0))
    raise ValueError(
        "pad_data axis order is ambiguous. Provide data with shape "
        "(n_times, n_pitch, n_energy)."
    )


def summarize_pad_shape(pad_data: np.ndarray) -> dict[str, int]:
    """
    Summarize PAD array dimensions after normalization.

    PAD interpretation for the highest-energy channels may depend on
    instrument limitations and should be handled outside this module.
    """
    pad_arr = _normalize_pad_axes(pad_data)
    n_times, n_pitch, n_energy = pad_arr.shape
    return {
        "n_times": int(n_times),
        "n_pitch": int(n_pitch),
        "n_energy": int(n_energy),
    }


def plot_energy_resolved_pads(
    pad_data: np.ndarray,
    *,
    energy_values: np.ndarray | None = None,
    energy_indices: list[int] | None = None,
    pitch_angles: np.ndarray | None = None,
    time_axis: np.ndarray | None = None,
    max_panels: int = 3,
    cmap: str = "inferno",
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[Figure, list[Axes]]:
    """
    Plot energy-resolved PAD heatmaps over time.

    PADs are kinetic diagnostics showing how particle intensity varies with
    pitch angle relative to the magnetic field. Interpretation of the highest
    energy channels may depend on instrument limitations and should be handled
    outside this plotting utility.
    """
    pad_arr = _normalize_pad_axes(pad_data)
    n_times, n_pitch, n_energy = pad_arr.shape

    if max_panels < 1:
        raise ValueError("max_panels must be at least 1.")

    if energy_values is not None:
        energy_values_arr = np.asarray(energy_values, dtype=float)
        if energy_values_arr.ndim != 1 or energy_values_arr.shape[0] != n_energy:
            raise ValueError("energy_values must be a 1D array with length n_energy.")
    else:
        energy_values_arr = None

    if pitch_angles is not None:
        pitch_angles_arr = np.asarray(pitch_angles, dtype=float)
        if pitch_angles_arr.ndim != 1 or pitch_angles_arr.shape[0] != n_pitch:
            raise ValueError("pitch_angles must be a 1D array with length n_pitch.")
    else:
        pitch_angles_arr = np.arange(n_pitch, dtype=float)

    if time_axis is not None:
        time_axis_arr = np.asarray(time_axis)
        if time_axis_arr.ndim != 1 or time_axis_arr.shape[0] != n_times:
            raise ValueError("time_axis must be a 1D array with length n_times.")
    else:
        time_axis_arr = np.arange(n_times, dtype=int)

    if energy_indices is None:
        selected_indices = _select_energy_indices(n_energy, max_panels)
    else:
        selected_indices = [int(idx) for idx in energy_indices]
        if not selected_indices:
            raise ValueError("energy_indices must contain at least one index.")
        if any(idx < 0 or idx >= n_energy for idx in selected_indices):
            raise ValueError("energy_indices contains values outside the energy axis range.")

    fig, axes_arr = plt.subplots(
        len(selected_indices),
        1,
        figsize=(9, max(3.0 * len(selected_indices), 3.0)),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes_arr).tolist()
    image = None

    time_is_datetime = np.issubdtype(np.asarray(time_axis_arr).dtype, np.datetime64)
    if not time_is_datetime and len(time_axis_arr) > 0:
        sample = np.asarray(time_axis_arr).reshape(-1)[0]
        time_is_datetime = hasattr(sample, "year") and hasattr(sample, "month")

    if time_is_datetime:
        time_plot = mdates.date2num(np.asarray(time_axis_arr).astype("datetime64[us]").astype(object))
    else:
        time_plot = np.asarray(time_axis_arr, dtype=float)

    x_min = float(np.min(time_plot))
    x_max = float(np.max(time_plot))
    y_min = float(np.min(pitch_angles_arr))
    y_max = float(np.max(pitch_angles_arr))

    for ax, energy_idx in zip(axes, selected_indices):
        image = ax.imshow(
            pad_arr[:, :, energy_idx].T,
            aspect="auto",
            origin="lower",
            extent=[x_min, x_max, y_min, y_max],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        title = f"PADs at Energy Bin {energy_idx}"
        if energy_values_arr is not None:
            title += f" (~{energy_values_arr[energy_idx]:.1f} eV)"
        ax.set_title(title)
        ax.set_ylabel("Pitch Angle (°)")
        ax.set_yticks(pitch_angles_arr)
        ax.set_yticklabels([f"{int(angle)}°" for angle in pitch_angles_arr])

    if time_is_datetime:
        axes[-1].xaxis_date()
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axes[-1].xaxis.get_major_locator()))
        axes[-1].set_xlabel("Time")
    else:
        axes[-1].set_xlabel("Time Steps")
    if image is not None:
        fig.colorbar(image, ax=axes, label="PAD Intensity", location="right", pad=0.02)
    fig.suptitle("Energy-Resolved PADs Over Time")
    return fig, axes

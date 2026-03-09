from __future__ import annotations

from typing import Tuple

import numpy as np


m_p = 1.6726219e-27
EV_TO_J = 1.602176634e-19


def energy_to_speed(e_eV: float | np.ndarray, mass: float = m_p) -> np.ndarray:
    """
    Convert particle energy in electron-volts to speed in meters per second.

    The conversion uses the non-relativistic kinetic energy relation
    ``E = (1 / 2) m v^2``. Energies provided in electron-volts are first
    converted to Joules and then mapped to speeds.
    """
    energy_arr = np.asarray(e_eV, dtype=float)
    return np.sqrt(2.0 * energy_arr * EV_TO_J / mass)


def extract_valid_vdf_slice(
    vdf: np.ndarray,
    time_idx: int,
    start_elevation: np.ndarray,
    nb_elevation: np.ndarray,
    start_energy: np.ndarray,
    nb_energy: np.ndarray,
    full_el_centers: np.ndarray,
    energy_level: np.ndarray,
    az_centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract the valid VDF subrange for a single timestamp using instrument metadata.

    Solar Orbiter VDF data are stored on a full instrument grid with shape
    ``(timestamp, azimuth, elevation, energy)``, but the valid elevation and
    energy bins can vary at each timestamp. The metadata arrays
    ``start_elevation``, ``nb_elevation``, ``start_energy``, and ``nb_energy``
    specify the active subrange of the full elevation and energy axes for a
    given time index. This helper applies those dynamic bin selections and
    returns a timestamp-specific VDF slice together with the matching azimuth,
    elevation, and energy coordinate arrays.

    The returned arrays are compatible with ``vdf_to_velocity_samples()``,
    which expects a 3D VDF slice with shape
    ``(n_azimuth, n_elevation, n_energy)`` and matching coordinate arrays.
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
    if not 0 <= time_idx < vdf_arr.shape[0]:
        raise ValueError("time_idx must be within the time dimension of vdf.")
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

    se = int(start_el_arr[time_idx])
    ne = int(nb_el_arr[time_idx])
    s_en = int(start_en_arr[time_idx])
    n_en = int(nb_en_arr[time_idx])

    if se < 0 or ne < 0 or s_en < 0 or n_en < 0:
        raise ValueError("Dynamic elevation and energy metadata must be non-negative.")
    if se + ne > n_elevation:
        raise ValueError("Valid elevation range exceeds the elevation dimension of vdf.")
    if s_en + n_en > n_energy:
        raise ValueError("Valid energy range exceeds the energy dimension of vdf.")

    valid_el_indices = np.arange(se, se + ne, dtype=int)
    valid_energy_indices = np.arange(s_en, s_en + n_en, dtype=int)

    vdf_at_time = vdf_arr[time_idx]
    vdf_valid = vdf_at_time[:, valid_el_indices, :][:, :, valid_energy_indices]
    elevation_centers = full_el_arr[valid_el_indices]
    energy_centers = energy_arr[valid_energy_indices]
    return vdf_valid, az_arr, elevation_centers, energy_centers


def vdf_to_velocity_samples(
    vdf_slice: np.ndarray,
    az_centers: np.ndarray,
    elevation_centers: np.ndarray,
    energy_centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a VDF slice into Cartesian velocity samples and weights.

    A velocity distribution function (VDF) bin represents particle phase-space
    density at a discrete azimuth, elevation, and energy. This routine converts
    each populated bin from instrument coordinates into a velocity-space sample.
    Energy bins are mapped to particle speed using the non-relativistic kinetic
    energy relation, and the resulting spherical coordinates are transformed to
    Cartesian velocity components ``(vx, vy, vz)``.

    The spherical-angle convention used here is:
    ``phi = azimuth`` and ``theta = 40 degrees - elevation``.
    The Cartesian components are then
    ``vx = v sin(theta) cos(phi)``,
    ``vy = v sin(theta) sin(phi)``, and
    ``vz = v cos(theta)``.
    Only bins with strictly positive phase-space density are retained.
    """
    vdf_arr = np.asarray(vdf_slice, dtype=float)
    az_arr = np.asarray(az_centers, dtype=float)
    elevation_arr = np.asarray(elevation_centers, dtype=float)
    energy_arr = np.asarray(energy_centers, dtype=float)

    if vdf_arr.ndim != 3:
        raise ValueError(
            "vdf_slice must be a 3D array with shape (n_azimuth, n_elevation, n_energy)."
        )
    if vdf_arr.shape[0] != az_arr.shape[0]:
        raise ValueError("az_centers length must match the azimuth dimension of vdf_slice.")
    if vdf_arr.shape[1] != elevation_arr.shape[0]:
        raise ValueError("elevation_centers length must match the elevation dimension of vdf_slice.")
    if vdf_arr.shape[2] != energy_arr.shape[0]:
        raise ValueError("energy_centers length must match the energy dimension of vdf_slice.")

    samples: list[Tuple[float, float, float]] = []
    weights: list[float] = []

    speeds = energy_to_speed(energy_arr)

    for az_idx, azimuth_deg in enumerate(az_arr):
        phi = np.deg2rad(azimuth_deg)
        cos_phi = float(np.cos(phi))
        sin_phi = float(np.sin(phi))

        for elevation_idx, elevation_deg in enumerate(elevation_arr):
            theta = np.deg2rad(40.0 - elevation_deg)
            sin_theta = float(np.sin(theta))
            cos_theta = float(np.cos(theta))

            for energy_idx, speed in enumerate(speeds):
                f_val = float(vdf_arr[az_idx, elevation_idx, energy_idx])
                if f_val <= 0.0:
                    continue

                vx = float(speed * sin_theta * cos_phi)
                vy = float(speed * sin_theta * sin_phi)
                vz = float(speed * cos_theta)
                samples.append((vx, vy, vz))
                weights.append(f_val)

    X = np.asarray(samples, dtype=float)
    weights_arr = np.asarray(weights, dtype=float)

    if X.size == 0:
        X = np.empty((0, 3), dtype=float)
        weights_arr = np.empty((0,), dtype=float)

    return X, weights_arr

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

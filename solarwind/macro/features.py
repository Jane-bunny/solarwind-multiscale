import numpy as np

# Physical constants (SI)
k_B = 1.380649e-23
mu_0 = 4.0e-7 * np.pi
m_p = 1.6726219e-27

EV_TO_K = 11604.525  # 1 eV ~ 11604.525 K


def _safe_log10(x: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    return np.log10(np.maximum(x, eps))


def _compute_macro_intermediates(
    data,
    *,
    b_floor_T: float = 1e-12,
) -> dict[str, np.ndarray]:
    """
    Compute reusable macro-scale plasma quantities from processed data.

    The temperature anisotropy convention used here is ``T_perp / T_parallel``.
    Pressure anisotropy follows the same convention using thermal pressures
    derived from the diagonal temperature moments.
    """
    v_rtn = np.asarray(data.ground_moments.v_rtn, dtype=float)            # km/s
    n_cm3 = np.asarray(data.ground_moments.n, dtype=float)                # cm^-3
    p_rtn = np.asarray(data.ground_moments.p_rtn, dtype=float)            # J/cm^3
    B_RTN_nT = np.asarray(data.magnetic.B_RTN, dtype=float)               # nT
    T_diag_eV = np.asarray(data.ground_moments.tx_ty_tz_rtn, dtype=float) # eV

    N = n_cm3.shape[0]
    if n_cm3.ndim != 1:
        raise ValueError("ground_moments.n must be a 1D array.")
    if v_rtn.shape != (N, 3) or B_RTN_nT.shape != (N, 3) or T_diag_eV.shape != (N, 3):
        raise ValueError("Unexpected shapes in ProcessedData for macro features.")
    if p_rtn.shape not in {(N, 3), (N, 6)}:
        raise ValueError(f"Unexpected p_rtn shape {p_rtn.shape}; expected (N,3) or (N,6)")

    v_SI = v_rtn * 1e3
    B_SI = B_RTN_nT * 1e-9
    n_SI = n_cm3 * 1e6
    T_diag_K = T_diag_eV * EV_TO_K

    b_magnitude = np.linalg.norm(B_SI, axis=1)
    v_magnitude = np.linalg.norm(v_SI, axis=1)

    rho = n_SI * m_p
    vA = b_magnitude / np.sqrt(mu_0 * rho)
    vA_safe = np.where(vA > 0, vA, np.nan)

    tr = T_diag_K[:, 0]
    tt = T_diag_K[:, 1]
    tn = T_diag_K[:, 2]
    t_trace_iso = (tr + tt + tn) / 3.0

    p_trace_cm3 = p_rtn[:, 0] + p_rtn[:, 1] + p_rtn[:, 2]
    p_trace_iso = (p_trace_cm3 * 1e6) / 3.0

    valid_B = b_magnitude >= b_floor_T
    b_hat = np.zeros_like(B_SI)
    b_hat[valid_B] = B_SI[valid_B] / b_magnitude[valid_B, None]

    T_parallel = (b_hat[:, 0] ** 2) * tr + (b_hat[:, 1] ** 2) * tt + (b_hat[:, 2] ** 2) * tn
    T_perp = 0.5 * ((tr + tt + tn) - T_parallel)
    T_parallel[~valid_B] = np.nan
    T_perp[~valid_B] = np.nan
    T_iso = (2.0 * T_perp + T_parallel) / 3.0

    P_parallel = n_SI * k_B * T_parallel
    P_perp = n_SI * k_B * T_perp
    P_thermal = n_SI * k_B * T_iso
    P_mag = (b_magnitude**2) / (2.0 * mu_0)
    beta_plasma = P_thermal / np.where(P_mag > 0, P_mag, np.nan)
    beta_parallel = P_parallel / np.where(P_mag > 0, P_mag, np.nan)

    temperature_anisotropy = T_perp / np.where(T_parallel > 0, T_parallel, np.nan)
    pressure_anisotropy = P_perp / np.where(P_parallel > 0, P_parallel, np.nan)

    T_ratio = np.where(T_perp > 0, T_parallel / T_perp, np.nan)
    gamma_eff = 1 + 2 / (3 * (1 + 1 / T_ratio))
    gamma_eff[np.isnan(gamma_eff)] = 5 / 3

    c_s = np.sqrt(gamma_eff * k_B * T_iso / m_p)
    c_ms = np.sqrt(c_s**2 + vA**2)
    M_ms = v_magnitude / np.where(c_ms > 0, c_ms, np.nan)

    return {
        "v_rtn": v_rtn,
        "v_SI": v_SI,
        "n_cm3": n_cm3,
        "n_SI": n_SI,
        "B_RTN_nT": B_RTN_nT,
        "B_SI": B_SI,
        "T_diag_eV": T_diag_eV,
        "T_diag_K": T_diag_K,
        "b_magnitude": b_magnitude,
        "v_magnitude": v_magnitude,
        "vA": vA,
        "vA_safe": vA_safe,
        "T_parallel": T_parallel,
        "T_perp": T_perp,
        "T_iso": T_iso,
        "beta_plasma": beta_plasma,
        "beta_parallel": beta_parallel,
        "gamma_eff": gamma_eff,
        "M_ms": M_ms,
        "t_trace_iso": t_trace_iso,
        "p_trace_iso": p_trace_iso,
        "temperature_anisotropy": temperature_anisotropy,
        "pressure_anisotropy": pressure_anisotropy,
        "valid_B": valid_B,
    }


def build_macro_feature_matrix(
    data,
    *,
    b_floor_T: float = 1e-12,
    temp_scale_K: float = 1e5,
    return_intermediates: bool = False,
):
    """
    Thesis-faithful macro feature builder (HDBSCAN input).

    Conventions:
    - B_RTN: nT in file -> Tesla (B_SI)
    - n: cm^-3 in file (ground_moments_n)
    - v_rtn: km/s in file -> m/s (v_SI)
    - p_rtn: J/cm^3 in file -> J/m^3 (P_SI)
    - tx_ty_tz_rtn: eV diagonal temps -> Kelvin (T_diag_K)
    """
    intermediates = _compute_macro_intermediates(data, b_floor_T=b_floor_T)

    v_rtn_x_over_vA = intermediates["v_SI"][:, 0] / intermediates["vA_safe"]
    v_rtn_y_over_vA = intermediates["v_SI"][:, 1] / intermediates["vA_safe"]
    v_rtn_z_over_vA = intermediates["v_SI"][:, 2] / intermediates["vA_safe"]

    log10_density = _safe_log10(intermediates["n_cm3"])
    log10_pressure = _safe_log10(intermediates["p_trace_iso"])
    log10_temperature = _safe_log10(intermediates["t_trace_iso"])
    log10_B = _safe_log10(intermediates["b_magnitude"])
    log10_beta = _safe_log10(intermediates["beta_plasma"])

    T_parallel_scaled = intermediates["T_parallel"] / temp_scale_K
    T_perp_scaled = intermediates["T_perp"] / temp_scale_K

    X = np.column_stack(
        [
            v_rtn_x_over_vA,
            v_rtn_y_over_vA,
            v_rtn_z_over_vA,
            intermediates["v_magnitude"],
            log10_density,
            log10_temperature,
            log10_pressure,
            log10_B,
            intermediates["vA"],
            T_parallel_scaled,
            T_perp_scaled,
            log10_beta,
            intermediates["M_ms"],
        ]
    )

    if np.isnan(X).any() or np.isinf(X).any():
        raise RuntimeError("Feature matrix contains NaN or inf values.")

    feature_names = [
        "v_rtn_x_over_vA",
        "v_rtn_y_over_vA",
        "v_rtn_z_over_vA",
        "v_magnitude",
        "log10_density",
        "log10_temperature",
        "log10_pressure",
        "log10_B",
        "vA",
        "T_parallel_scaled",
        "T_perp_scaled",
        "log10_beta",
        "M_ms",
    ]

    if return_intermediates:
        return X, feature_names, intermediates
    return X, feature_names

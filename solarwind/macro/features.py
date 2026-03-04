import numpy as np

# Physical constants (SI)
k_B = 1.380649e-23
mu_0 = 4.0e-7 * np.pi
m_p = 1.6726219e-27

EV_TO_K = 11604.525  # 1 eV ~ 11604.525 K


def _safe_log10(x: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    return np.log10(np.maximum(x, eps))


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
    v_rtn = data.ground_moments.v_rtn.astype(float)              # km/s
    n_cm3 = data.ground_moments.n.astype(float)                  # cm^-3
    p_rtn = data.ground_moments.p_rtn.astype(float)              # J/cm^3 (vector)
    B_RTN_nT = data.magnetic.B_RTN.astype(float)                 # nT
    T_diag_eV = data.ground_moments.tx_ty_tz_rtn.astype(float)   # eV (diag temps)

    N = n_cm3.shape[0]
    if v_rtn.shape != (N, 3) or B_RTN_nT.shape != (N, 3) or T_diag_eV.shape != (N, 3):
        raise ValueError("Unexpected shapes in ProcessedData for macro features.")

    # Unit conversions
    v_SI = v_rtn * 1e3              # m/s
    B_SI = B_RTN_nT * 1e-9          # T
    n_SI = n_cm3 * 1e6              # m^-3
    T_diag_K = T_diag_eV * EV_TO_K  # K

    # Magnitudes
    b_magnitude = np.linalg.norm(B_SI, axis=1)   # Tesla
    v_magnitude = np.linalg.norm(v_SI, axis=1)   # m/s

    # Alfven speed
    rho = n_SI * m_p
    vA = b_magnitude / np.sqrt(mu_0 * rho)       # m/s
    vA_safe = np.where(vA > 0, vA, np.nan)

    # Dimensionless components
    v_rtn_x_over_vA = v_SI[:, 0] / vA_safe
    v_rtn_y_over_vA = v_SI[:, 1] / vA_safe
    v_rtn_z_over_vA = v_SI[:, 2] / vA_safe

    # Diagonal temps
    tr = T_diag_K[:, 0]
    tt = T_diag_K[:, 1]
    tn = T_diag_K[:, 2]

    # Trace-isotropized temperature for log feature (as in your code)
    t_trace = tr + tt + tn
    t_trace_iso = t_trace / 3.0

    # Pressure: p_rtn is in J/cm^3 and can be (N,3) diag or (N,6) Voigt tensor
    p_rtn = np.asarray(p_rtn, dtype=float)

    if p_rtn.shape == (N, 3):
        # diagonal components
        p_trace_cm3 = p_rtn[:, 0] + p_rtn[:, 1] + p_rtn[:, 2]
    elif p_rtn.shape == (N, 6):
        # Voigt: [Pxx, Pyy, Pzz, Pxy, Pxz, Pyz] → trace uses only first three
        p_trace_cm3 = p_rtn[:, 0] + p_rtn[:, 1] + p_rtn[:, 2]
    else:
        raise ValueError(f"Unexpected p_rtn shape {p_rtn.shape}; expected (N,3) or (N,6)")

    # Convert J/cm^3 → J/m^3 for the trace, then isotropize
    p_trace = p_trace_cm3 * 1e6
    p_trace_iso = p_trace / 3.0


    # B-projected parallel/perp temperatures (for anisotropy + scaled features)
    valid_B = b_magnitude >= b_floor_T
    b_hat = np.zeros_like(B_SI)
    b_hat[valid_B] = B_SI[valid_B] / b_magnitude[valid_B, None]

    T_parallel = (b_hat[:, 0] ** 2) * tr + (b_hat[:, 1] ** 2) * tt + (b_hat[:, 2] ** 2) * tn
    trace_T = tr + tt + tn
    T_perp = 0.5 * (trace_T - T_parallel)

    T_parallel[~valid_B] = np.nan
    T_perp[~valid_B] = np.nan

    T_iso = (2.0 * T_perp + T_parallel) / 3.0

    # Plasma beta (uses T_iso per your earlier block)
    P_thermal = n_SI * k_B * T_iso
    P_mag = (b_magnitude ** 2) / (2.0 * mu_0)
    beta_plasma = P_thermal / np.where(P_mag > 0, P_mag, np.nan)

    # gamma_eff from anisotropy (your correction)
    T_ratio = np.where(T_perp > 0, T_parallel / T_perp, np.nan)
    gamma_eff = 1 + 2 / (3 * (1 + 1 / T_ratio))
    gamma_eff[np.isnan(gamma_eff)] = 5 / 3

    # Magnetosonic Mach number
    c_s = np.sqrt(gamma_eff * k_B * T_iso / m_p)
    c_ms = np.sqrt(c_s ** 2 + vA ** 2)
    v_plasma = v_magnitude
    M_ms = v_plasma / np.where(c_ms > 0, c_ms, np.nan)

    # Log features (exact)
    log10_density = _safe_log10(n_cm3)
    log10_pressure = _safe_log10(p_trace_iso)
    log10_temperature = _safe_log10(t_trace_iso)
    log10_B = _safe_log10(b_magnitude)
    log10_beta = _safe_log10(beta_plasma)

    # Scaled temperatures (exact scaling)
    T_parallel_scaled = T_parallel / temp_scale_K
    T_perp_scaled = T_perp / temp_scale_K

    # Assemble in your final list order
    X = np.column_stack(
        [
            v_rtn_x_over_vA,
            v_rtn_y_over_vA,
            v_rtn_z_over_vA,
            v_magnitude,
            log10_density,
            log10_temperature,
            log10_pressure,
            log10_B,
            vA,
            T_parallel_scaled,
            T_perp_scaled,
            log10_beta,
            M_ms,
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

    intermediates = {
        "vA": vA,
        "b_magnitude": b_magnitude,
        "t_trace_iso": t_trace_iso,
        "p_trace_iso": p_trace_iso,
        "T_parallel": T_parallel,
        "T_perp": T_perp,
        "T_iso": T_iso,
        "beta_plasma": beta_plasma,
        "gamma_eff": gamma_eff,
        "M_ms": M_ms,
    }

    if return_intermediates:
        return X, feature_names, intermediates
    return X, feature_names
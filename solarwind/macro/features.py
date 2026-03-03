import numpy as np

def build_macro_feature_matrix(data):
    """
    Build macro-scale feature matrix from processed data.

    Parameters
    ----------
    data : ProcessedData
        Output of load_processed_h5()

    Returns
    -------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features)
    feature_names : list[str]
        Names of features in order
    """

    # --- Extract core arrays ---
    v_rtn = data.ground_moments.v_rtn        # (n, 3)
    n = data.ground_moments.n                # (n,)
    T = data.ground_moments.t                # (n,)
    p_rtn = data.ground_moments.p_rtn        # (n, 3)
    B_RTN = data.magnetic.B_RTN              # (n, 3)

    # --- Basic derived quantities ---
    v_mag = np.linalg.norm(v_rtn, axis=1)
    B_mag = np.linalg.norm(B_RTN, axis=1)

    # Avoid log of zero
    eps = 1e-12
    log_n = np.log(n + eps)
    log_T = np.log(T + eps)
    log_B = np.log(B_mag + eps)

    # Plasma beta (simplified scalar form)
    # beta ~ (2 * mu0 * n kT) / B^2
    # We approximate relative behavior using:
    beta = (n * T) / (B_mag**2 + eps)

    # --- Stack features ---
    X = np.column_stack([
        v_mag,
        log_n,
        log_T,
        log_B,
        beta
    ])

    feature_names = [
        "v_mag",
        "log_density",
        "log_temperature",
        "log_B",
        "beta"
    ]

    return X, feature_names
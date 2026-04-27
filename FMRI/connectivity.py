import numpy as np


def multivariate_autocorrelation(X, lag, normalize=True, eps=1e-12):
    """
    Compute full lagged cross-correlation matrices for lags 0..lag.

    Parameters
    ----------
    X : ndarray of shape (T, F)
        Multivariate time series.
    lag : int
        Maximum lag.
    normalize : bool
        If True, return correlation matrices.
        If False, return lagged covariance matrices.
    eps : float
        Small number for numerical stability.

    Returns
    -------
    acf : ndarray of shape (lag + 1, F, F)
        acf[k, i, j] = correlation between feature i at time t
        and feature j at time t+k.
    """
    X = np.asarray(X)

    if X.ndim != 2:
        raise ValueError("X must have shape (T, F).")

    T, F = X.shape

    if lag < 0:
        raise ValueError("lag must be non-negative.")

    if lag >= T:
        raise ValueError("lag must be smaller than the number of timesteps.")

    Xc = X - np.mean(X, axis=0, keepdims=True)
    var = np.mean(Xc ** 2, axis=0)

    if np.any(var == 0):
        raise ValueError("At least one feature has zero variance.")

    acf = np.zeros((lag + 1, F, F))

    for k in range(lag + 1):
        x1 = Xc[:T - k]   # (T-k, F)
        x2 = Xc[k:]       # (T-k, F)

        cov_k = (x1.T @ x2) / (T - k)   # (F, F)

        if normalize:
            denom = np.sqrt(np.outer(var, var)) + eps
            acf[k] = cov_k / denom
        else:
            acf[k] = cov_k

    return acf


def autocorrelation_distribution_score(X, Xhat_list, lag, eps=1e-8):
    """
    Compare the true process lagged cross-correlation matrices to a distribution
    of generated lagged cross-correlation matrices.

    Parameters
    ----------
    X : ndarray of shape (T, F)
        True/reference process.
    Xhat_list : list of ndarray
        Generated autonomous processes, each of shape (T_i, F).
    lag : int
        Maximum lag.
    eps : float
        Small regularization added to ensemble std and cosine denominator.

    Returns
    -------
    results : dict
        Dictionary containing:
        - 'acf_true' : true lagged correlation matrices, shape (lag+1, F, F)
        - 'acf_mean' : ensemble mean matrices, shape (lag+1, F, F)
        - 'acf_std' : ensemble std matrices, shape (lag+1, F, F)
        - 'z_acf' : z-score array, shape (lag+1, F, F)
        - 'rms_z' : RMS z-score over all entries
        - 'mean_abs_z' : mean absolute z-score
        - 'coverage_68' : fraction inside 16th-84th percentile
        - 'coverage_95' : fraction inside 2.5th-97.5th percentile
        - 'CS' : cosine similarity per lag, shape (lag+1,)
    """
    X = np.asarray(X)
    Xhat_list = list(Xhat_list)

    if X.ndim != 2:
        raise ValueError("X must have shape (T, F).")

    if len(Xhat_list) == 0:
        raise ValueError("Xhat_list must contain at least one generated process.")

    acf_true = multivariate_autocorrelation(X, lag)   # (lag+1, F, F)

    acf_hats = []
    for Xhat in Xhat_list:
        Xhat = np.asarray(Xhat)

        if Xhat.ndim != 2:
            raise ValueError("Each Xhat must have shape (T_hat, F).")

        if Xhat.shape[1] != X.shape[1]:
            raise ValueError(
                f"Each Xhat must have {X.shape[1]} features, got {Xhat.shape[1]}."
            )

        acf_hats.append(multivariate_autocorrelation(Xhat, lag))

    acf_hats = np.asarray(acf_hats)   # (M, lag+1, F, F)

    acf_mean = np.mean(acf_hats, axis=0)   # (lag+1, F, F)
    acf_std = np.std(acf_hats, axis=0)     # (lag+1, F, F)
    z_acf = (acf_true - acf_mean) / (acf_std + eps)

    # cosine similarity per lag
    # flatten each F x F matrix into a vector
    true_flat = acf_true.reshape(acf_true.shape[0], -1)   # (lag+1, F*F)
    mean_flat = acf_mean.reshape(acf_mean.shape[0], -1)   # (lag+1, F*F)

    numerator = np.sum(true_flat * mean_flat, axis=1)
    denominator = (
        np.linalg.norm(true_flat, axis=1) *
        np.linalg.norm(mean_flat, axis=1) + eps
    )
    cosine_similarity = numerator / denominator   # (lag+1,)

    q16 = np.percentile(acf_hats, 16.0, axis=0)
    q84 = np.percentile(acf_hats, 84.0, axis=0)
    q025 = np.percentile(acf_hats, 2.5, axis=0)
    q975 = np.percentile(acf_hats, 97.5, axis=0)

    inside_68 = (acf_true >= q16) & (acf_true <= q84)
    inside_95 = (acf_true >= q025) & (acf_true <= q975)

    results = {
        "cf_true": acf_true,
        "cf_mean": acf_mean,
        "cf_std": acf_std,
        "z_cf": z_acf,
        "rms_z": np.sqrt(np.mean(z_acf ** 2)),
        "mean_abs_z": np.mean(np.abs(z_acf)),
        "coverage_68": np.mean(inside_68),
        "coverage_95": np.mean(inside_95),
        "CS": cosine_similarity,
        "mean_CS": np.mean(cosine_similarity),
    }

    return results
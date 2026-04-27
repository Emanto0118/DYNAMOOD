import numpy as np
import matplotlib.pyplot as plt
import os


def functional_connectivities(process, auto, savepath, plot = True, dpi=300):
    """
    Compute and plot functional connectivity matrices for two multivariate
    time series.

    Functional connectivity is defined here as the Pearson correlation
    matrix across features, computed over time.

    Parameters
    ----------
    process : ndarray of shape (T, F)
        Reference multivariate time series.
    auto : ndarray of shape (T_auto, F)
        Autonomous multivariate time series.
    savepath : str
        Path where the figure is saved.
    dpi : int
        DPI used when saving the figure.

    Returns
    -------
    FC_process : ndarray of shape (F, F)
        Functional connectivity matrix of `process`.
    FC_auto : ndarray of shape (F, F)
        Functional connectivity matrix of `auto`.
    """
    process = np.asarray(process)
    auto = np.asarray(auto)

    if process.ndim != 2:
        raise ValueError("process must have shape (T, F).")

    if auto.ndim != 2:
        raise ValueError("auto must have shape (T_auto, F).")

    if process.shape[1] != auto.shape[1]:
        raise ValueError(
            "process and auto must have the same number of features. "
            f"Got {process.shape[1]} and {auto.shape[1]}."
        )

    if process.shape[0] < 2:
        raise ValueError("process must contain at least 2 timesteps.")

    if auto.shape[0] < 2:
        raise ValueError("auto must contain at least 2 timesteps.")

    FC_process = np.corrcoef(process, rowvar=False)
    FC_auto = np.corrcoef(auto, rowvar=False)

    savefile = os.path.join(savepath, "FC.png")

    if plot:
        vmin = min(np.min(FC_process), np.min(FC_auto))
        vmax = max(np.max(FC_process), np.max(FC_auto))

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

        im0 = axes[0].imshow(FC_process, vmin=vmin, vmax=vmax, aspect="auto")
        axes[0].set_title("Functional connectivity: process")
        axes[0].set_xlabel("Feature")
        axes[0].set_ylabel("Feature")

        im1 = axes[1].imshow(FC_auto, vmin=vmin, vmax=vmax, aspect="auto")
        axes[1].set_title("Functional connectivity: auto")
        axes[1].set_xlabel("Feature")
        axes[1].set_ylabel("Feature")

        cbar = fig.colorbar(im1, ax=axes, location="right", shrink=0.9, pad=0.02)
        cbar.set_label("Correlation")

        fig.savefig(savefile, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return FC_process, FC_auto


def fc_distribution_score(process_fc, auto_fcs, eps=1e-8, use_upper_triangle=True):
    """
    Compare a true FC matrix against a distribution of generated FC matrices.

    Parameters
    ----------
    process_fc : ndarray of shape (F, F)
        True/reference functional connectivity.
    auto_fcs : ndarray of shape (M, F, F) or list of M arrays of shape (F, F)
        Generated FC matrices from multiple autonomous runs.
    eps : float
        Small regularization added to ensemble std to avoid division by zero.
    use_upper_triangle : bool
        If True, use only the strict upper triangle i < j.

    Returns
    -------
    results : dict
        Dictionary containing:
        - 'mean_fc' : ensemble mean FC
        - 'std_fc' : ensemble std FC
        - 'z_fc' : z-score matrix
        - 'rms_z' : RMS z-score
        - 'mean_abs_z' : mean absolute z-score
        - 'coverage_68' : fraction inside 16th-84th percentile
        - 'coverage_95' : fraction inside 2.5th-97.5th percentile
    """
    auto_fcs = np.asarray(auto_fcs)

    if auto_fcs.ndim != 3:
        raise ValueError("auto_fcs must have shape (M, F, F).")

    M, F1, F2 = auto_fcs.shape

    if process_fc.shape != (F1, F2):
        raise ValueError(
            f"process_fc must have shape {(F1, F2)}, got {process_fc.shape}."
        )

    mean_fc = np.mean(auto_fcs, axis=0)
    std_fc = np.std(auto_fcs, axis=0)
    z_fc = (process_fc - mean_fc) / (std_fc + eps)

    q16 = np.percentile(auto_fcs, 16.0, axis=0)
    q84 = np.percentile(auto_fcs, 84.0, axis=0)
    q025 = np.percentile(auto_fcs, 2.5, axis=0)
    q975 = np.percentile(auto_fcs, 97.5, axis=0)

    if use_upper_triangle:
        mask = np.triu(np.ones((F1, F2), dtype=bool), k=1)
    else:
        mask = np.ones((F1, F2), dtype=bool)

    z_vals = z_fc[mask]
    true_vals = process_fc[mask]

    inside_68 = (true_vals >= q16[mask]) & (true_vals <= q84[mask])
    inside_95 = (true_vals >= q025[mask]) & (true_vals <= q975[mask])

    results = {
        "mean_fc": mean_fc,
        "std_fc": std_fc,
        "z_fc": z_fc,
        "rms_z": np.sqrt(np.mean(z_vals ** 2)),
        "mean_abs_z": np.mean(np.abs(z_vals)),
        "coverage_68": np.mean(inside_68),
        "coverage_95": np.mean(inside_95),
    }

    return results


def lagged_functional_connectivities(X, max_lag=10):
    """
    Compute lagged correlation matrices from lag 0 to max_lag.

    Parameters
    ----------
    X : array-like, shape (T, N)
        Multivariate time series:
        T = number of time points
        N = number of variables / regions / channels
    max_lag : int
        Maximum lag to compute

    Returns
    -------
    FC : ndarray, shape (max_lag + 1, N, N)
        FC[lag, i, j] = corr(X[:-lag, i], X[lag:, j]) for lag > 0
        FC[0] is the standard zero-lag correlation matrix.
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must have shape (T, N)")

    T, N = X.shape
    if T <= max_lag:
        raise ValueError("Number of time points must be greater than max_lag")

    FC = np.empty((max_lag + 1, N, N), dtype=float)

    for lag in range(max_lag + 1):
        if lag == 0:
            A = X
            B = X
        else:
            A = X[:-lag]
            B = X[lag:]

        # center
        A0 = A - A.mean(axis=0, keepdims=True)
        B0 = B - B.mean(axis=0, keepdims=True)

        # std
        Astd = A0.std(axis=0, ddof=1)
        Bstd = B0.std(axis=0, ddof=1)

        # covariance / correlation
        cov = (A0.T @ B0) / (A.shape[0] - 1)
        denom = np.outer(Astd, Bstd)

        with np.errstate(divide="ignore", invalid="ignore"):
            C = cov / denom

        C[~np.isfinite(C)] = 0.0
        FC[lag] = C

    return FC


def functional_connectivities_rmse(process_full, auto_full, max_lag=10):
    """
    Compute lagged FC matrices for process_full and auto_full, then RMSE between them.

    Parameters
    ----------
    process_full : array-like, shape (T, N)
    auto_full : array-like, shape (T, N)
    max_lag : int

    Returns
    -------
    FC_process : ndarray, shape (max_lag + 1, N, N)
    FC_auto : ndarray, shape (max_lag + 1, N, N)
    FC_rmse : float
    """
    FC_process = lagged_functional_connectivities(process_full, max_lag=max_lag)
    FC_auto = lagged_functional_connectivities(auto_full, max_lag=max_lag)

    v1 = FC_process.ravel()
    v2 = FC_auto.ravel()
    FC_cosine_similarity = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    FC_rmse = np.sqrt(np.mean((FC_process - FC_auto) ** 2))
    return FC_rmse, FC_cosine_similarity
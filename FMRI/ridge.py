import numpy as np


def ridge_regression(X, R, lam):
    """
    Compute the ridge-regression readout matrix Wout projecting R onto X.

    Parameters
    ----------
    X : ndarray of shape (T, F)
        Target time series.
    R : ndarray of shape (T, N)
        Reservoir state history.
    lam : float
        Ridge regularization parameter.

    Returns
    -------
    Wout : ndarray of shape (F, N)
        Readout matrix such that X_hat = R @ Wout.T
    """
    T_x, F = X.shape
    T_r, N = R.shape

    if T_x != T_r:
        raise ValueError(f"X and R must have the same number of timesteps, got {T_x} and {T_r}.")

    if lam < 0:
        raise ValueError("lam must be non-negative.")

    A = R.T @ R + lam * np.eye(N)
    B = R.T @ X

    Wout = np.linalg.solve(A, B).T

    return Wout
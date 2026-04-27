import numpy as np
import matplotlib.pyplot as plt
import os

def residual_autocorrelation(residuals, lag, plot=True, ax=None, savepath=None, dpi=300):
    """
    Compute and plot residual autocorrelation up to lags [-lag, +lag]
    separately for each dimension.

    Parameters
    ----------
    residuals : ndarray of shape (T,) or (T, F)
        Residual time series.
    lag : int
        Maximum lag to compute on each side.
    plot : bool
        Whether to create the plot.
    ax : matplotlib.axes.Axes or None
        Axis to plot on. If None and plot=True, a new figure is created.
    savepath : str or None
        If provided and plot=True, save the figure to this path.
    dpi : int
        DPI used when saving the figure.

    Returns
    -------
    lags : ndarray of shape (2 * lag + 1,)
        Lags from -lag to +lag.
    acf : ndarray of shape (2 * lag + 1, F)
        Autocorrelation values for each dimension.
    """
    residuals = np.asarray(residuals)

    if residuals.ndim == 1:
        residuals = residuals[:, None]
    elif residuals.ndim != 2:
        raise ValueError("residuals must have shape (T,) or (T, F).")

    T, F = residuals.shape

    if lag < 0:
        raise ValueError("lag must be non-negative.")

    if lag >= T:
        raise ValueError("lag must be smaller than the number of timesteps.")

    # Center each feature
    residuals_centered = residuals - np.mean(residuals, axis=0, keepdims=True)

    # Variance per feature
    var = np.mean(residuals_centered ** 2, axis=0)
    if np.any(var == 0):
        raise ValueError("At least one residual feature has zero variance.")

    lags = np.arange(-lag, lag + 1)
    acf = np.zeros((len(lags), F))

    for i, k in enumerate(lags):
        if k >= 0:
            x1 = residuals_centered[:T - k]
            x2 = residuals_centered[k:]
        else:
            kk = -k
            x1 = residuals_centered[kk:]
            x2 = residuals_centered[:T - kk]

        acf[i] = np.mean(x1 * x2, axis=0) / var

    savefile = os.path.join(savepath, "residual_autocorr.png")

    if plot:
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            fig = ax.figure

        for f in range(F):
            ax.plot(lags, acf[:, f], marker="o", label=f"dim {f}")

        ax.axhline(0.0, linewidth=0.8)
        ax.axvline(0.0, linewidth=0.8)
        ax.set_xlabel("Lag")
        ax.set_ylabel("Autocorrelation")
        ax.set_title("Residual autocorrelation by dimension")
        fig.tight_layout()
        fig.savefig(savefile, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return lags, acf
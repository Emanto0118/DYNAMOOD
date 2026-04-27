import numpy as np
import matplotlib.pyplot as plt
import os


def plot_residual_acf(residuals, lag, plot=True, ax=None, save_folder=None, dpi=300):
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


    save_path = os.path.join(save_folder, "residual_autocorr.png")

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
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return lags, acf



def plot_poles(
    poles,
    importance,
    save_folder=None,
    ax=None,
    show_unit_circle=True,
    normalize_importance=True,
    dt=None,
):
    """
    Plot discrete poles in the complex plane, colored by importance.
    If dt is provided, also plot the corresponding continuous-time poles
    sigma = log(poles) / dt in a separate figure.

    Parameters
    ----------
    poles : ndarray
        Complex discrete-time poles.
    importance : ndarray
        Importance of each pole.
    save_folder : str or None
        Folder where figures are saved. If None, figures are not saved.
    ax : matplotlib.axes.Axes or None
        Axis to plot on for the discrete poles. If None, a new figure is created.
    show_unit_circle : bool
        Whether to draw the unit circle for the discrete poles.
    normalize_importance : bool
        Whether to normalize importances to [0, 1].
    dt : float or None
        Sampling interval. If provided, also plots continuous poles.

    Returns
    -------
    out : dict
        Contains:
        - "fig_discrete", "ax_discrete"
        - "fig_continuous", "ax_continuous" if dt is not None
        - "poles_discrete"
        - "poles_continuous" if dt is not None
        - "importance"
    """
    poles = np.asarray(poles)
    importance = np.asarray(importance, dtype=float)

    if normalize_importance:
        max_imp = np.max(importance)
        if max_imp > 0:
            imp_plot = importance / max_imp
        else:
            imp_plot = importance.copy()
    else:
        imp_plot = importance.copy()

    sizes = 30 + 20 * imp_plot
    alphas = 0.15 + 0.85 * imp_plot

    cmap = plt.cm.viridis
    colors = cmap(imp_plot)
    colors[:, 3] = alphas

    norm = plt.Normalize(vmin=np.min(imp_plot), vmax=np.max(imp_plot))
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])

    if save_folder is not None:
        os.makedirs(save_folder, exist_ok=True)

    # -------- discrete poles --------
    created_fig = ax is None
    if ax is None:
        fig_d, ax_d = plt.subplots(figsize=(6, 6))
    else:
        ax_d = ax
        fig_d = ax.figure

    ax_d.scatter(
        poles.real,
        poles.imag,
        s=sizes,
        c=colors,
    )

    if show_unit_circle:
        theta = np.linspace(0, 2 * np.pi, 400)
        ax_d.plot(np.cos(theta), np.sin(theta), "--", linewidth=1)

    ax_d.axhline(0.0, linewidth=0.8)
    ax_d.axvline(0.0, linewidth=0.8)
    ax_d.set_xlabel("Re(pole)")
    ax_d.set_ylabel("Im(pole)")
    ax_d.set_title("Discrete autonomous poles")
    ax_d.set_aspect("equal", adjustable="box")
    fig_d.colorbar(
        sm,
        ax=ax_d,
        label="Normalized importance" if normalize_importance else "Importance",
    )

    if save_folder is not None:
        fig_d.savefig(os.path.join(save_folder, "poles_discrete.png"), bbox_inches="tight")

    if created_fig:
        plt.close(fig_d)

    out = {
        "fig_discrete": fig_d,
        "ax_discrete": ax_d,
        "poles_discrete": poles,
        "importance": importance,
    }

    # -------- continuous poles --------
    if dt is not None:
        sigma = np.log(poles) / dt

        fig_c, ax_c = plt.subplots(figsize=(6, 6))
        ax_c.scatter(
            sigma.real,
            sigma.imag,
            s=sizes,
            c=colors,
        )

        ax_c.axhline(0.0, linewidth=0.8)
        ax_c.axvline(0.0, linewidth=0.8)
        ax_c.set_xlabel("Re(sigma)")
        ax_c.set_ylabel("Im(sigma)")
        ax_c.set_title("Continuous-time poles")
        fig_c.colorbar(
            sm,
            ax=ax_c,
            label="Normalized importance" if normalize_importance else "Importance",
        )

        if save_folder is not None:
            fig_c.savefig(os.path.join(save_folder, "poles_continuous.png"), bbox_inches="tight")

        plt.close(fig_c)

        out["fig_continuous"] = fig_c
        out["ax_continuous"] = ax_c
        out["poles_continuous"] = sigma

    return out


def plot_cfs(results, save_folder, prefix="cf"):
    """
    Plot lag-by-lag heatmap comparisons between the true cross-correlation
    matrices and the ensemble mean cross-correlation matrices.

    Parameters
    ----------
    results : dict
        Reliability dictionary containing at least:
        - 'cf_true' : ndarray, shape (L, F, F)
        - 'cf_mean' : ndarray, shape (L, F, F)
    save_folder : str
        Folder where figures will be saved.
    prefix : str
        Prefix for saved filenames.

    Saves
    -----
    For each lag k, saves:
        {save_folder}/{prefix}_lag_{k:02d}.png

    Each figure contains:
        - true CF heatmap
        - mean CF heatmap
        - difference heatmap (mean - true)
    """
    os.makedirs(save_folder, exist_ok=True)

    cf_true = np.asarray(results["cf_true"])
    cf_mean = np.asarray(results["cf_mean"])

    if cf_true.shape != cf_mean.shape:
        raise ValueError(
            f"'cf_true' and 'cf_mean' must have the same shape, "
            f"got {cf_true.shape} and {cf_mean.shape}."
        )

    if cf_true.ndim != 3:
        raise ValueError(
            f"'cf_true' and 'cf_mean' must have shape (L, F, F), got {cf_true.shape}."
        )

    n_lags = cf_true.shape[0]

    for k in range(n_lags):
        true_k = cf_true[k]
        mean_k = cf_mean[k]
        diff_k = mean_k - true_k

        shared_min = min(np.min(true_k), np.min(mean_k))
        shared_max = max(np.max(true_k), np.max(mean_k))
        diff_abs = np.max(np.abs(diff_k))
        diff_vmin, diff_vmax = -diff_abs, diff_abs

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        im0 = axes[0].imshow(true_k, vmin=shared_min, vmax=shared_max, aspect="auto")
        axes[0].set_title(f"True CF, lag={k}")
        axes[0].set_xlabel("Feature")
        axes[0].set_ylabel("Feature")

        im1 = axes[1].imshow(mean_k, vmin=shared_min, vmax=shared_max, aspect="auto")
        axes[1].set_title(f"Mean CF, lag={k}")
        axes[1].set_xlabel("Feature")
        axes[1].set_ylabel("Feature")

        im2 = axes[2].imshow(diff_k, vmin=diff_vmin, vmax=diff_vmax, aspect="auto")
        axes[2].set_title(f"Difference (mean - true), lag={k}")
        axes[2].set_xlabel("Feature")
        axes[2].set_ylabel("Feature")

        fig.colorbar(im0, ax=axes[0], shrink=0.85, label="CF value")
        fig.colorbar(im1, ax=axes[1], shrink=0.85, label="CF value")
        fig.colorbar(im2, ax=axes[2], shrink=0.85, label="Difference")

        fig.suptitle(
            f"Lag {k} comparison | "
            f"Mean |z|={results.get('mean_abs_z', np.nan):.3f}, "
            f"CS={results.get('CS', [np.nan] * n_lags)[k]:.3f}"
        )

        fig.tight_layout()
        fig.savefig(
            os.path.join(save_folder, f"{prefix}_lag_{k:02d}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


def plot_trajectories(
    X_unpcaed,
    X_hat_unpcaed,
    auto_clean,
    X_hat_list,
    save_folder,
    true_test=None,
    n_dims=10,
    seed=0,
    prefix="trajectories",
    ribbon_percentiles=(10, 90),
):
    """
    Plot training and testing trajectories for a random subset of dimensions.

    Three figures are produced for the same randomly selected dimensions:

    1) Noisy autonomous ensemble:
       - true training trajectory
       - model training trajectory
       - all autonomous noisy test trajectories
       - optional true test trajectory

    2) Clean autonomous rollout:
       - true training trajectory
       - model training trajectory
       - one clean autonomous test trajectory
       - no true test trajectory is shown

    3) Noisy autonomous ribbon:
       - true training trajectory
       - model training trajectory
       - autonomous noisy test summarized as a ribbon
       - optional true test trajectory

    Parameters
    ----------
    X_unpcaed : ndarray of shape (T_train_model, P)
        True training data in original space, aligned with X_hat_unpcaed.
    X_hat_unpcaed : ndarray of shape (T_train_model, P)
        Model prediction on the training segment.
    auto_clean : ndarray of shape (T_test, P)
        One clean autonomous rollout in original space.
    X_hat_list : list of ndarray, each of shape (T_test, P)
        Ensemble of noisy autonomous rollouts in original space.
    save_folder : str
        Directory where the plots will be saved.
    true_test : ndarray of shape (T_test, P), optional
        True test trajectory to compare against the autonomous noisy rollouts.
    n_dims : int
        Number of randomly selected dimensions to plot.
    seed : int
        Random seed for reproducible dimension selection.
    prefix : str
        Prefix for output filenames.
    ribbon_percentiles : tuple(float, float)
        Lower and upper percentiles used for the ribbon, e.g. (10, 90).

    Saves
    -----
    {save_folder}/{prefix}_noisy.png
    {save_folder}/{prefix}_clean.png
    {save_folder}/{prefix}_ribbon.png
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(save_folder, exist_ok=True)

    X_unpcaed = np.asarray(X_unpcaed)
    X_hat_unpcaed = np.asarray(X_hat_unpcaed)
    auto_clean = np.asarray(auto_clean)
    X_hat_list = [np.asarray(x) for x in X_hat_list]

    if X_unpcaed.ndim != 2 or X_hat_unpcaed.ndim != 2:
        raise ValueError("X_unpcaed and X_hat_unpcaed must both have shape (T, P).")

    if auto_clean.ndim != 2:
        raise ValueError("auto_clean must have shape (T_test, P).")

    if len(X_hat_list) == 0:
        raise ValueError("X_hat_list must contain at least one trajectory.")

    P = X_unpcaed.shape[1]

    if X_hat_unpcaed.shape[1] != P:
        raise ValueError("X_hat_unpcaed must have the same number of dimensions as X_unpcaed.")

    if auto_clean.shape[1] != P:
        raise ValueError("auto_clean must have the same number of dimensions as X_unpcaed.")

    for i, x in enumerate(X_hat_list):
        if x.ndim != 2 or x.shape[1] != P:
            raise ValueError(
                f"Each element of X_hat_list must have shape (T_test, {P}). "
                f"Element {i} has shape {x.shape}."
            )

    if true_test is not None:
        true_test = np.asarray(true_test)
        if true_test.ndim != 2 or true_test.shape[1] != P:
            raise ValueError(f"true_test must have shape (T_test, {P}).")

    T_train_true = X_unpcaed.shape[0]
    T_train_model = X_hat_unpcaed.shape[0]

    if T_train_true != T_train_model:
        raise ValueError(
            f"Training true/model lengths must match for overlay plotting, "
            f"got {T_train_true} and {T_train_model}."
        )

    T_test = auto_clean.shape[0]
    for i, x in enumerate(X_hat_list):
        if x.shape[0] != T_test:
            raise ValueError(
                f"All autonomous trajectories must have same length as auto_clean ({T_test}). "
                f"Element {i} has length {x.shape[0]}."
            )

    if true_test is not None and true_test.shape[0] != T_test:
        raise ValueError(
            f"true_test must have same test length as auto_clean ({T_test}), "
            f"got {true_test.shape[0]}."
        )

    lo_pct, hi_pct = ribbon_percentiles
    if not (0 <= lo_pct < hi_pct <= 100):
        raise ValueError("ribbon_percentiles must satisfy 0 <= low < high <= 100.")

    n_dims = min(n_dims, P)
    rng = np.random.default_rng(seed)
    dims = np.sort(rng.choice(P, size=n_dims, replace=False))

    train_t = np.arange(T_train_true)
    test_t = np.arange(T_train_true, T_train_true + T_test)

    # Stack ensemble: shape (N_runs, T_test, P)
    X_hat_stack = np.stack(X_hat_list, axis=0)

    # Ribbon summaries across ensemble
    ribbon_lo = np.percentile(X_hat_stack, lo_pct, axis=0)   # (T_test, P)
    ribbon_hi = np.percentile(X_hat_stack, hi_pct, axis=0)   # (T_test, P)
    ribbon_med = np.median(X_hat_stack, axis=0)              # (T_test, P)
    ribbon_mean = np.mean(X_hat_stack, axis=0)               # (T_test, P)

    # -------- Figure 1: noisy ensemble + true test --------
    fig1, axes1 = plt.subplots(n_dims, 1, figsize=(14, 2.5 * n_dims), sharex=True)
    if n_dims == 1:
        axes1 = [axes1]

    for ax, d in zip(axes1, dims):
        ax.plot(train_t, X_unpcaed[:, d], label="true train", linewidth=2)
        ax.plot(train_t, X_hat_unpcaed[:, d], label="model train", linewidth=2, linestyle="--")

        for j, x_auto in enumerate(X_hat_list):
            label = "autonomous noisy" if j == 0 else None
            ax.plot(test_t, x_auto[:, d], alpha=0.35, linewidth=1, label=label)

        if true_test is not None:
            ax.plot(test_t, true_test[:, d], linewidth=2, linestyle=":", label="true test")

        ax.axvline(T_train_true - 0.5, linestyle="--", linewidth=1)
        ax.set_ylabel(f"dim {d}")
        ax.grid(alpha=0.25)

    axes1[0].set_title("Training fit + autonomous noisy test ensemble")
    axes1[-1].set_xlabel("time step")

    handles, labels = axes1[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig1.legend(by_label.values(), by_label.keys(), loc="upper right")
    fig1.tight_layout()
    fig1.savefig(
        os.path.join(save_folder, f"{prefix}_noisy.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig1)

    # -------- Figure 2: clean autonomous rollout only --------
    fig2, axes2 = plt.subplots(n_dims, 1, figsize=(14, 2.5 * n_dims), sharex=True)
    if n_dims == 1:
        axes2 = [axes2]

    for ax, d in zip(axes2, dims):
        ax.plot(train_t, X_unpcaed[:, d], label="true train", linewidth=2)
        ax.plot(train_t, X_hat_unpcaed[:, d], label="model train", linewidth=2, linestyle="--")
        ax.plot(test_t, auto_clean[:, d], label="autonomous clean", linewidth=2)

        ax.axvline(T_train_true - 0.5, linestyle="--", linewidth=1)
        ax.set_ylabel(f"dim {d}")
        ax.grid(alpha=0.25)

    axes2[0].set_title("Training fit + autonomous clean continuation")
    axes2[-1].set_xlabel("time step")

    handles, labels = axes2[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig2.legend(by_label.values(), by_label.keys(), loc="upper right")
    fig2.tight_layout()
    fig2.savefig(
        os.path.join(save_folder, f"{prefix}_clean.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig2)

    # -------- Figure 3: noisy ribbon + true test --------
    fig3, axes3 = plt.subplots(n_dims, 1, figsize=(14, 2.5 * n_dims), sharex=True)
    if n_dims == 1:
        axes3 = [axes3]

    for ax, d in zip(axes3, dims):
        ax.plot(train_t, X_unpcaed[:, d], label="true train", linewidth=2)
        ax.plot(train_t, X_hat_unpcaed[:, d], label="model train", linewidth=2, linestyle="--")

        ax.fill_between(
            test_t,
            ribbon_lo[:, d],
            ribbon_hi[:, d],
            alpha=0.3,
            label=f"autonomous ribbon ({lo_pct}-{hi_pct}%)",
        )
        ax.plot(test_t, ribbon_med[:, d], linewidth=2, label="autonomous median")
        ax.plot(test_t, ribbon_mean[:, d], linewidth=2, linestyle="--", label="autonomous mean")

        if true_test is not None:
            ax.plot(test_t, true_test[:, d], linewidth=2, linestyle=":", label="true test")

        ax.axvline(T_train_true - 0.5, linestyle="--", linewidth=1)
        ax.set_ylabel(f"dim {d}")
        ax.grid(alpha=0.25)

    axes3[0].set_title("Training fit + autonomous noisy ribbon")
    axes3[-1].set_xlabel("time step")

    handles, labels = axes3[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig3.legend(by_label.values(), by_label.keys(), loc="upper right")
    fig3.tight_layout()
    fig3.savefig(
        os.path.join(save_folder, f"{prefix}_ribbon.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig3)
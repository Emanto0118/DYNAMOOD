import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.stats import gaussian_kde


def _to_1d_importance(importance, n_poles):
    """
    Convert importance to one scalar per pole.

    Supported shapes:
    - (N,)
    - (M, N)  -> average over first axis
    - (N, M)  -> average over second axis
    """
    imp = np.asarray(importance, dtype=float)

    if imp.ndim == 1:
        if imp.shape[0] != n_poles:
            raise ValueError(
                f"1D importance has length {imp.shape[0]}, expected {n_poles}."
            )
        w = imp

    elif imp.ndim == 2:
        if imp.shape[0] == n_poles:
            w = np.mean(np.abs(imp), axis=1)
        elif imp.shape[1] == n_poles:
            w = np.mean(np.abs(imp), axis=0)
        else:
            raise ValueError(
                f"2D importance shape {imp.shape} incompatible with n_poles={n_poles}."
            )
    else:
        raise ValueError(f"Unsupported importance ndim={imp.ndim}.")

    w = np.abs(w)
    return w


def load_discrete_poles_and_weights(
    results_path,
    dt,
    stable_only=False,
    min_importance_quantile=None,
    top_k_results=None,
):
    """
    Load saved DISCRETE poles and importance weights.

    Parameters
    ----------
    results_path : str
        Path to pickle file containing results.
    dt : float
        Discrete time step used to convert discrete poles lambda to
        continuous poles sigma = log(lambda) / dt.
    stable_only : bool
        If True, keep only poles with |lambda| < 1.
    min_importance_quantile : float or None
        If not None, keep only poles whose importance is above this quantile
        *within each result*. Example: 0.9 keeps the top 10% most important poles
        from each result.
    top_k_results : int or None
        If not None, only read the first top_k_results entries from the pickle file.

    Returns
    -------
    lam_all : ndarray
        All discrete poles.
    sigma_all : ndarray
        Continuous poles computed from discrete poles.
    weight_all : ndarray
        Normalized importance weights.
    """
    with open(results_path, "rb") as f:
        results = pickle.load(f)

    if top_k_results is not None:
        results = results[:top_k_results]

    lam_list = []
    sigma_list = []
    weight_list = []

    for i, res in enumerate(results):
        if "poles" not in res:
            print(f"[skip] entry {i}: missing 'poles'")
            continue
        if "importance" not in res:
            print(f"[skip] entry {i}: missing 'importance'")
            continue

        lam = np.asarray(res["poles"]).ravel().astype(complex)
        if lam.size == 0:
            print(f"[skip] entry {i}: empty poles")
            continue

        try:
            w = _to_1d_importance(res["importance"], lam.size)
        except Exception as e:
            print(f"[skip] entry {i}: bad importance format: {e}")
            continue

        mask = np.isfinite(np.real(lam)) & np.isfinite(np.imag(lam)) & np.isfinite(w)
        lam = lam[mask]
        w = w[mask]

        if lam.size == 0:
            print(f"[skip] entry {i}: no finite poles")
            continue

        if stable_only:
            stable_mask = np.abs(lam) < 1.0
            lam = lam[stable_mask]
            w = w[stable_mask]

            if lam.size == 0:
                print(f"[skip] entry {i}: no stable poles")
                continue

        if min_importance_quantile is not None:
            thr = np.quantile(w, min_importance_quantile)
            keep = w >= thr
            lam = lam[keep]
            w = w[keep]

            if lam.size == 0:
                print(f"[skip] entry {i}: no poles above importance threshold")
                continue

        # Discrete -> continuous
        # Principal complex logarithm
        sigma = np.log(lam) / dt

        sigma_mask = np.isfinite(np.real(sigma)) & np.isfinite(np.imag(sigma))
        lam = lam[sigma_mask]
        sigma = sigma[sigma_mask]
        w = w[sigma_mask]

        if lam.size == 0:
            print(f"[skip] entry {i}: invalid continuous poles after log")
            continue

        lam_list.append(lam)
        sigma_list.append(sigma)
        weight_list.append(w)

    if len(lam_list) == 0:
        raise ValueError("No valid poles found in results.")

    lam_all = np.concatenate(lam_list)
    sigma_all = np.concatenate(sigma_list)
    weight_all = np.concatenate(weight_list)

    # Normalize weights globally
    if np.sum(weight_all) > 0:
        weight_all = weight_all / np.sum(weight_all)
    else:
        weight_all = np.ones_like(weight_all) / len(weight_all)

    return lam_all, sigma_all, weight_all


def _compute_kde_on_grid(z, weights, gridsize=300, bw_method="scott", pad_frac=0.08):
    """
    Compute weighted KDE over complex points z on a rectangular grid.
    """
    x = np.real(z)
    y = np.imag(z)

    xy = np.vstack([x, y])
    kde = gaussian_kde(xy, weights=weights, bw_method=bw_method)

    x_range = max(1e-12, x.max() - x.min())
    y_range = max(1e-12, y.max() - y.min())

    xpad = pad_frac * x_range
    ypad = pad_frac * y_range

    xmin, xmax = x.min() - xpad, x.max() + xpad
    ymin, ymax = y.min() - ypad, y.max() + ypad

    xx, yy = np.meshgrid(
        np.linspace(xmin, xmax, gridsize),
        np.linspace(ymin, ymax, gridsize),
    )
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

    point_density = kde(xy)

    return {
        "x": x,
        "y": y,
        "xx": xx,
        "yy": yy,
        "zz": zz,
        "kde": kde,
        "point_density": point_density,
        "extent": [xmin, xmax, ymin, ymax],
    }


def _plot_weighted_kde_panel(
    ax,
    z,
    weights,
    title,
    gridsize=300,
    bw_method="scott",
    cmap="magma",
    point_size=8,
    point_alpha=0.45,
    kde_sharpen_gamma=2.5,
    draw_unit_circle=False,
):
    """
    Plot weighted KDE background + weighted points.

    kde_sharpen_gamma > 1 makes low densities darker faster and high densities
    stand out more sharply.
    """
    out = _compute_kde_on_grid(
        z=z,
        weights=weights,
        gridsize=gridsize,
        bw_method=bw_method,
    )

    norm = PowerNorm(gamma=kde_sharpen_gamma, vmin=np.min(out["zz"]), vmax=np.max(out["zz"]))

    im = ax.imshow(
        out["zz"],
        origin="lower",
        extent=out["extent"],
        aspect="auto",
        cmap=cmap,
        norm=norm,
    )

    # Plot denser / more important points on top
    order = np.argsort(out["point_density"])
    sizes = point_size + 1.0 * (weights / np.max(weights))

    ax.scatter(
        out["x"][order],
        out["y"][order],
        c=out["point_density"][order],
        cmap=cmap,
        norm=norm,
        s=sizes[order],
        alpha=point_alpha,
        edgecolors="none",
    )

    ax.set_title(title)
    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")
    ax.axhline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.65)
    ax.axvline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.65)
    ax.grid(alpha=0.15)

    if draw_unit_circle:
        theta = np.linspace(0, 2 * np.pi, 500)
        ax.plot(np.cos(theta), np.sin(theta), "w--", linewidth=1.0, alpha=0.85)

    return im


def plot_weighted_pole_kde(
    results_path,
    dt,
    savepath=None,
    stable_only=False,
    min_importance_quantile=None,
    top_k_results=None,
    bw_method="scott",
    gridsize=300,
    cmap="magma",
    kde_sharpen_gamma=2.5,
    point_alpha=0.45,
    point_size=8,
    figsize=(13, 6),
    show=True,
):
    """
    Plot KDEs of discrete and continuous poles weighted by importance.

    Parameters
    ----------
    results_path : str
        Path to pickle file.
    dt : float
        Time step for converting discrete poles to continuous poles.
    savepath : str or None
        If not None, save figure there.
    stable_only : bool
        If True, keep only discrete poles with |lambda| < 1.
    min_importance_quantile : float or None
        Optional within-result importance filtering. Example 0.9 keeps top 10%.
    top_k_results : int or None
        Only use the first K result entries.
    bw_method : str or float
        KDE bandwidth.
    gridsize : int
        KDE grid resolution.
    cmap : str
        Colormap.
    kde_sharpen_gamma : float
        >1 makes coloring sharper: low densities become darker faster.
    point_alpha : float
        Scatter alpha.
    point_size : float
        Base scatter size.
    figsize : tuple
        Figure size.
    show : bool
        Whether to show the plot.
    """
    lam_all, sigma_all, weight_all = load_discrete_poles_and_weights(
        results_path=results_path,
        dt=dt,
        stable_only=stable_only,
        min_importance_quantile=min_importance_quantile,
        top_k_results=top_k_results,
    )

    # Optional quick sanity prints
    print("Discrete poles:")
    print(f"  count = {len(lam_all)}")
    print(f"  max |lambda| = {np.max(np.abs(lam_all)):.6g}")
    print(f"  min |lambda| = {np.min(np.abs(lam_all)):.6g}")

    print("Continuous poles:")
    print(f"  count = {len(sigma_all)}")
    print(f"  max Re(sigma) = {np.max(np.real(sigma_all)):.6g}")
    print(f"  min Re(sigma) = {np.min(np.real(sigma_all)):.6g}")

    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)

    im0 = _plot_weighted_kde_panel(
        ax=axes[0],
        z=lam_all,
        weights=weight_all,
        title="Discrete poles (importance-weighted KDE)",
        gridsize=gridsize,
        bw_method=bw_method,
        cmap=cmap,
        point_size=point_size,
        point_alpha=point_alpha,
        kde_sharpen_gamma=kde_sharpen_gamma,
        draw_unit_circle=True,
    )

    im1 = _plot_weighted_kde_panel(
        ax=axes[1],
        z=sigma_all,
        weights=weight_all,
        title="Continuous poles (importance-weighted KDE)",
        gridsize=gridsize,
        bw_method=bw_method,
        cmap=cmap,
        point_size=point_size,
        point_alpha=point_alpha,
        kde_sharpen_gamma=kde_sharpen_gamma,
        draw_unit_circle=False,
    )

    cbar0 = fig.colorbar(im0, ax=axes[0], shrink=0.9)
    cbar0.set_label("Weighted KDE density")

    cbar1 = fig.colorbar(im1, ax=axes[1], shrink=0.9)
    cbar1.set_label("Weighted KDE density")

    if savepath is not None:
        os.makedirs(os.path.dirname(savepath) or ".", exist_ok=True)
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    # Example
    subject_ID = "1009623"
    folder_ID = "merged_resist"

    results_path = f"results/{subject_ID}_{folder_ID}/top_results.pkl"
    savepath = f"results/{subject_ID}_{folder_ID}/poles_kde.png"

    plot_weighted_pole_kde(
        results_path=results_path,
        dt=0.7,
        savepath=savepath,
        stable_only=False,               # set True if you want only |lambda|<1
        min_importance_quantile=0.8,     # e.g. keep top 20% importance within each result
        top_k_results=None,              # or an int if you want to limit results used
        bw_method="scott",               # or a float like 0.15, 0.2, 0.3
        gridsize=320,
        cmap="magma",
        kde_sharpen_gamma=10.0,           # bigger -> darker faster / sharper contrast
        point_alpha=0.45,
        point_size=2,
        figsize=(13, 6),
        show=False,
    )
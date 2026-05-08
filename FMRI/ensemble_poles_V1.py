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

    return np.abs(w)


def weighted_quantile(values, quantiles, sample_weight=None):
    """
    Weighted quantiles of a 1D array.
    """
    values = np.asarray(values, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)

    if sample_weight is None:
        sample_weight = np.ones_like(values, dtype=float)
    else:
        sample_weight = np.asarray(sample_weight, dtype=float)

    sorter = np.argsort(values)
    values = values[sorter]
    sample_weight = sample_weight[sorter]

    weighted_cdf = np.cumsum(sample_weight)
    weighted_cdf = weighted_cdf / weighted_cdf[-1]

    return np.interp(quantiles, weighted_cdf, values)


def load_discrete_poles_and_weights(
    results_path,
    dt,
    stable_only=False,
    min_importance_quantile=None,
    min_importance=0.1,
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
        within each result. Example: 0.9 keeps the top 10% most important poles.
    min_importance : float or None
        If not None, keep only poles with importance >= min_importance.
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

        if min_importance is not None:
            keep = w >= min_importance
            lam = lam[keep]
            w = w[keep]

            if lam.size == 0:
                print(f"[skip] entry {i}: no poles above min_importance={min_importance}")
                continue

        if min_importance_quantile is not None:
            thr = np.quantile(w, min_importance_quantile)
            keep = w >= thr
            lam = lam[keep]
            w = w[keep]

            if lam.size == 0:
                print(f"[skip] entry {i}: no poles above importance quantile={min_importance_quantile}")
                continue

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

    if np.sum(weight_all) > 0:
        weight_all = weight_all / np.sum(weight_all)
    else:
        weight_all = np.ones_like(weight_all) / len(weight_all)

    return lam_all, sigma_all, weight_all


def _compute_kde_on_grid(
    z,
    weights,
    gridsize=300,
    pad_frac=0.08,
    xlim=None,
    ylim=None,
    bandwidth_x=None,
    bandwidth_y=None,
):
    """
    Compute weighted anisotropic KDE over complex points z on a rectangular grid.

    Parameters
    ----------
    z : ndarray of complex
        Pole locations.
    weights : ndarray
        Nonnegative weights.
    gridsize : int
        Grid resolution.
    pad_frac : float
        Padding fraction for automatic limits.
    xlim, ylim : tuple or None
        Plot limits. If None, inferred from data.
    bandwidth_x : float or None
        Gaussian kernel width along x.
        Smaller -> faster decay in x.
    bandwidth_y : float or None
        Gaussian kernel width along y.
        Smaller -> faster decay in y.

    Returns
    -------
    dict with fields:
        x, y, zz, point_density, extent
    """
    x = np.real(z)
    y = np.imag(z)
    weights = np.asarray(weights, dtype=float)

    if xlim is None:
        x_range = max(1e-12, x.max() - x.min())
        xpad = pad_frac * x_range
        xmin, xmax = x.min() - xpad, x.max() + xpad
    else:
        xmin, xmax = xlim

    if ylim is None:
        y_range = max(1e-12, y.max() - y.min())
        ypad = pad_frac * y_range
        ymin, ymax = y.min() - ypad, y.max() + ypad
    else:
        ymin, ymax = ylim

    xx, yy = np.meshgrid(
        np.linspace(xmin, xmax, gridsize),
        np.linspace(ymin, ymax, gridsize),
    )

    # Reasonable defaults from data spread if not provided
    if bandwidth_x is None:
        bandwidth_x = 0.08 * max(1e-12, x.max() - x.min())
    if bandwidth_y is None:
        bandwidth_y = 0.08 * max(1e-12, y.max() - y.min())

    if bandwidth_x <= 0 or bandwidth_y <= 0:
        raise ValueError("bandwidth_x and bandwidth_y must be > 0.")

    # Grid density
    zz = np.zeros_like(xx, dtype=float)
    for xi, yi, wi in zip(x, y, weights):
        zz += wi * np.exp(
            -0.5 * (
                ((xx - xi) / bandwidth_x) ** 2
                + ((yy - yi) / bandwidth_y) ** 2
            )
        )

    # Optional normalization
    zz /= (2 * np.pi * bandwidth_x * bandwidth_y)

    # Density at point locations (for coloring scatter consistently)
    point_density = np.zeros_like(x, dtype=float)
    for i, (xi, yi) in enumerate(zip(x, y)):
        point_density[i] = np.sum(
            weights * np.exp(
                -0.5 * (
                    ((xi - x) / bandwidth_x) ** 2
                    + ((yi - y) / bandwidth_y) ** 2
                )
            )
        )
    point_density /= (2 * np.pi * bandwidth_x * bandwidth_y)

    return {
        "x": x,
        "y": y,
        "zz": zz,
        "point_density": point_density,
        "extent": [xmin, xmax, ymin, ymax],
    }


def _plot_weighted_kde_panel(
    ax,
    z,
    weights,
    title,
    gridsize=300,
    cmap="magma",
    point_size=8,
    point_alpha=0.45,
    kde_sharpen_gamma=2.5,
    draw_unit_circle=False,
    xlim=None,
    ylim=None,
    variable_point_size=False,
    bandwidth_x=None,
    bandwidth_y=None,
):
    out = _compute_kde_on_grid(
        z=z,
        weights=weights,
        gridsize=gridsize,
        xlim=xlim,
        ylim=ylim,
        bandwidth_x=bandwidth_x,
        bandwidth_y=bandwidth_y,
    )

    norm = PowerNorm(
        gamma=kde_sharpen_gamma,
        vmin=np.min(out["zz"]),
        vmax=np.max(out["zz"]),
    )

    im = ax.imshow(
        out["zz"],
        origin="lower",
        extent=out["extent"],
        aspect="equal",
        cmap=cmap,
        norm=norm,
    )

    order = np.argsort(out["point_density"])

    if variable_point_size:
        sizes = point_size + 10.0 * (weights / np.max(weights))
    else:
        sizes = np.full_like(weights, point_size, dtype=float)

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

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    return im


def _weighted_zoom_limits(z, weights, q_low=0.01, q_high=0.99, pad_frac=0.15):
    """
    Compute weighted zoom limits from weighted quantiles.
    """
    x = np.real(z)
    y = np.imag(z)

    x0, x1 = weighted_quantile(x, [q_low, q_high], sample_weight=weights)
    y0, y1 = weighted_quantile(y, [q_low, q_high], sample_weight=weights)

    xpad = pad_frac * max(1e-12, x1 - x0)
    ypad = pad_frac * max(1e-12, y1 - y0)

    return (x0 - xpad, x1 + xpad), (y0 - ypad, y1 + ypad)


def plot_weighted_pole_kde(
    results_path,
    dt,
    savepath=None,
    stable_only=False,
    min_importance_quantile=None,
    min_importance = 0.1,
    top_k_results=None,
    bw_method="scott",
    gridsize=300,
    cmap="magma",
    kde_sharpen_gamma=2.5,
    point_alpha=0.45,
    point_size=8,
    figsize=(13, 6),
    show=True,
    save_zoom=True,
    zoom_quantiles=(0.01, 0.99),
    zoom_pad_frac=0.15,
    variable_point_size=False,
):
    """
    Plot KDEs of discrete and continuous poles weighted by importance.

    Saves:
    - main plot at savepath
    - zoomed plot at savepath with suffix _zoom before extension
    """
    lam_all, sigma_all, weight_all = load_discrete_poles_and_weights(
        results_path=results_path,
        dt=dt,
        stable_only=stable_only,
        min_importance = min_importance,
        min_importance_quantile=min_importance_quantile,
        top_k_results=top_k_results,
    )

    print("Discrete poles:")
    print(f"  count = {len(lam_all)}")
    print(f"  max |lambda| = {np.max(np.abs(lam_all)):.6g}")
    print(f"  min |lambda| = {np.min(np.abs(lam_all)):.6g}")

    print("Continuous poles:")
    print(f"  count = {len(sigma_all)}")
    print(f"  max Re(sigma) = {np.max(np.real(sigma_all)):.6g}")
    print(f"  min Re(sigma) = {np.min(np.real(sigma_all)):.6g}")

    # Main figure
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)

    im0 = _plot_weighted_kde_panel(
        ax=axes[0],
        z=lam_all,
        weights=weight_all,
        title="Discrete poles (importance-weighted KDE)",
        gridsize=gridsize,
        cmap=cmap,
        point_size=point_size,
        point_alpha=point_alpha,
        kde_sharpen_gamma=kde_sharpen_gamma,
        draw_unit_circle=False,
        variable_point_size=variable_point_size,
        bandwidth_x=0.05,   # tighter in x
        bandwidth_y=0.08,   # broader in y
    )

    im1 = _plot_weighted_kde_panel(
        ax=axes[1],
        z=sigma_all,
        weights=weight_all,
        title="Continuous poles (importance-weighted KDE)",
        gridsize=gridsize,
        cmap=cmap,
        point_size=point_size,
        point_alpha=point_alpha,
        kde_sharpen_gamma=kde_sharpen_gamma,
        draw_unit_circle=False,
        variable_point_size=variable_point_size,
        bandwidth_x=0.05,   # tighter in x
        bandwidth_y=0.08,   # broader in y
    )

    cbar0 = fig.colorbar(im0, ax=axes[0], shrink=0.9)
    cbar0.set_label("Weighted KDE density")

    cbar1 = fig.colorbar(im1, ax=axes[1], shrink=0.9)
    cbar1.set_label("Weighted KDE density")

    if savepath is not None:
        os.makedirs(os.path.dirname(savepath) or ".", exist_ok=True)
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
        print(f"Saved plot to: {savepath}")

    if show:
        plt.show()

    plt.close(fig)

    # Zoomed figure
    if save_zoom:
        lam_xlim, lam_ylim = _weighted_zoom_limits(
            lam_all,
            weight_all,
            q_low=zoom_quantiles[0],
            q_high=zoom_quantiles[1],
            pad_frac=zoom_pad_frac,
        )
        sig_xlim, sig_ylim = _weighted_zoom_limits(
            sigma_all,
            weight_all,
            q_low=zoom_quantiles[0],
            q_high=zoom_quantiles[1],
            pad_frac=zoom_pad_frac,
        )

        figz, axesz = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)


        im0z = _plot_weighted_kde_panel(
            ax=axesz[0],
            z=lam_all,
            weights=weight_all,
            title="Discrete poles (zoomed)",
            gridsize=gridsize,
            cmap=cmap,
            point_size=point_size,
            point_alpha=point_alpha,
            kde_sharpen_gamma=kde_sharpen_gamma,
            draw_unit_circle=False,
            xlim=lam_xlim,
            ylim=lam_ylim,
            variable_point_size=variable_point_size,
            bandwidth_x=0.05,   # tighter in x
            bandwidth_y=0.08,   # broader in y
        )

        im1z = _plot_weighted_kde_panel(
            ax=axesz[1],
            z=sigma_all,
            weights=weight_all,
            title="Continuous poles (zoomed)",
            gridsize=gridsize,
            cmap=cmap,
            point_size=point_size,
            point_alpha=point_alpha,
            kde_sharpen_gamma=kde_sharpen_gamma,
            draw_unit_circle=False,
            xlim=sig_xlim,
            ylim=sig_ylim,
            variable_point_size=variable_point_size,
            bandwidth_x=0.05,   # tighter in x
            bandwidth_y=0.08,   # broader in y
        )

        cbar0z = figz.colorbar(im0z, ax=axesz[0], shrink=0.9)
        cbar0z.set_label("Weighted KDE density")

        cbar1z = figz.colorbar(im1z, ax=axesz[1], shrink=0.9)
        cbar1z.set_label("Weighted KDE density")

        if savepath is not None:
            root, ext = os.path.splitext(savepath)
            zoom_savepath = f"{root}_zoom{ext}"
            figz.savefig(zoom_savepath, dpi=300, bbox_inches="tight")
            print(f"Saved zoomed plot to: {zoom_savepath}")

        if show:
            plt.show()

        plt.close(figz)


if __name__ == "__main__":
    import os
    import re

    folder_ID = "merged_resist"
    results_root = "results"

    pattern = re.compile(rf"^(?P<subject>.+)_{re.escape(folder_ID)}$")

    subject_folders = []
    for entry in sorted(os.listdir(results_root)):
        full_path = os.path.join(results_root, entry)
        if os.path.isdir(full_path) and pattern.match(entry):
            subject_folders.append(entry)

    print(f"Found {len(subject_folders)} subject folders.")

    for entry in subject_folders:
        subject_ID = pattern.match(entry).group("subject")
        save_folder = os.path.join(results_root, entry)
        results_path = os.path.join(save_folder, "top_results.pkl")
        savepath = os.path.join(save_folder, "poles_kde.png")

        if not os.path.exists(results_path):
            print(f"[skip] {subject_ID}: missing {results_path}")
            continue

        print(f"[run] {subject_ID}")

        try:
            plot_weighted_pole_kde(
                results_path=results_path,
                dt=0.7,
                savepath=savepath,
                stable_only=False,
                min_importance_quantile=0.8,
                top_k_results=None,
                bw_method="scott",
                gridsize=320,
                cmap="magma",
                kde_sharpen_gamma=0.5,
                point_alpha=0.45,
                min_importance=0.1,
                point_size=2,
                figsize=(13, 6),
                show=False,
                save_zoom=True,
                zoom_quantiles=(0.1, 0.90),
                zoom_pad_frac=0.15,
                variable_point_size=False,
            )
            print(f"[done] {subject_ID}")
        except Exception as e:
            print(f"[fail] {subject_ID}: {e}")
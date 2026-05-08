import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.stats import gaussian_kde


def _to_1d_importance(importance, n_poles):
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


def prepare_weighted_poles(
    poles,
    importance,
    dt=0.7,
    min_importance=0.1,
    pole_space="continuous",
):
    """
    Convert poles + importance into weighted 2D points.

    Parameters
    ----------
    poles : array-like of complex
    importance : array-like
    dt : float
    min_importance : float or None
        Keep only poles with importance >= min_importance.
        If None, keep all poles.
    pole_space : {"continuous", "discrete"}
    """
    poles = np.asarray(poles).ravel().astype(complex)
    w = _to_1d_importance(importance, len(poles))

    mask = np.isfinite(np.real(poles)) & np.isfinite(np.imag(poles)) & np.isfinite(w)
    poles = poles[mask]
    w = w[mask]

    if len(poles) == 0:
        raise ValueError("No valid poles after finite filtering.")

    if min_importance is not None:
        keep = w >= float(min_importance)
        poles = poles[keep]
        w = w[keep]

    if len(poles) == 0:
        raise ValueError("No poles left after min_importance filtering.")

    if pole_space == "continuous":
        poles = np.log(poles) / dt
    elif pole_space == "discrete":
        pass
    else:
        raise ValueError("pole_space must be 'continuous' or 'discrete'")

    mask = np.isfinite(np.real(poles)) & np.isfinite(np.imag(poles)) & np.isfinite(w)
    poles = poles[mask]
    w = w[mask]

    if len(poles) == 0:
        raise ValueError("No valid poles after pole-space conversion.")

    if np.sum(w) <= 0:
        w = np.ones_like(w) / len(w)
    else:
        w = w / np.sum(w)

    pts = np.column_stack([np.real(poles), np.imag(poles)])
    return pts, w


def _compute_kde_on_grid(points, weights, gridsize=300, bw_method="scott", pad_frac=0.08):
    x = points[:, 0]
    y = points[:, 1]

    kde = gaussian_kde(
        np.vstack([x, y]),
        weights=weights,
        bw_method=bw_method,
    )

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
    point_density = kde(np.vstack([x, y]))

    return {
        "x": x,
        "y": y,
        "xx": xx,
        "yy": yy,
        "zz": zz,
        "point_density": point_density,
        "extent": [xmin, xmax, ymin, ymax],
    }


def _plot_weighted_kde_panel(
    ax,
    points,
    weights,
    title,
    gridsize=300,
    bw_method="scott",
    cmap="magma",
    point_size=8,
    point_alpha=0.35,
    kde_sharpen_gamma=2.5,
    xlim=None,
    ylim=None,
):
    out = _compute_kde_on_grid(
        points=points,
        weights=weights,
        gridsize=gridsize,
        bw_method=bw_method,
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
        aspect="auto",
        cmap=cmap,
        norm=norm,
    )

    order = np.argsort(out["point_density"])
    ax.scatter(
        out["x"][order],
        out["y"][order],
        c=out["point_density"][order],
        cmap=cmap,
        norm=norm,
        s=point_size,
        alpha=point_alpha,
        edgecolors="none",
    )

    ax.set_title(title)
    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")
    ax.axhline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.grid(alpha=0.15)

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    return im


def collect_top_run_poles(
    subject_payload,
    dt=0.7,
    min_importance=0.1,
    pole_space="continuous",
    symmetrize=False,
):
    """
    Aggregate poles from subject_payload["top_runs"] into one weighted cloud.
    """
    top_runs = subject_payload.get("top_runs", [])
    if len(top_runs) == 0:
        raise ValueError("No top_runs found in payload.")

    all_points = []
    all_weights = []

    for run in top_runs:
        pts, w = prepare_weighted_poles(
            poles=run["poles"],
            importance=run["importance"],
            dt=dt,
            min_importance=min_importance,
            pole_space=pole_space,
        )
        all_points.append(pts)
        all_weights.append(w)

    points = np.vstack(all_points)
    weights = np.concatenate(all_weights)

    weights = np.asarray(weights, dtype=float)
    weights = np.clip(weights, 0.0, None)
    if np.sum(weights) <= 0:
        weights = np.ones_like(weights) / len(weights)
    else:
        weights = weights / np.sum(weights)

    if symmetrize:
        mirrored = points.copy()
        mirrored[:, 1] *= -1.0
        points = np.vstack([points, mirrored])
        weights = np.concatenate([weights, weights])
        weights = weights / np.sum(weights)

    return points, weights


def load_refit_payload(path):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return payload


def plot_kde_from_refit_payload(
    payload_path,
    savepath=None,
    pole_space="continuous",
    min_importance=0.1,
    bw_method="scott",
    gridsize=300,
    cmap="magma",
    kde_sharpen_gamma=2.5,
    point_alpha=0.35,
    point_size=8,
    symmetrize=False,
    save_zoom=True,
    zoom_quantiles=(0.1, 0.9),
    zoom_pad_frac=0.12,
    show=False,
):
    payload = load_refit_payload(payload_path)

    dt = payload["used_hyperparameters"]["dt"]
    subject_id = payload.get("subject_id", "unknown_subject")

    points, weights = collect_top_run_poles(
        subject_payload=payload,
        dt=dt,
        min_importance=min_importance,
        pole_space=pole_space,
        symmetrize=symmetrize,
    )

    if savepath is None:
        base_dir = os.path.dirname(payload_path)
        savepath = os.path.join(base_dir, f"top10_poles_kde_{pole_space}.png")

    os.makedirs(os.path.dirname(savepath) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    im = _plot_weighted_kde_panel(
        ax=ax,
        points=points,
        weights=weights,
        title=f"{subject_id} top-10 poles KDE ({pole_space})",
        gridsize=gridsize,
        bw_method=bw_method,
        cmap=cmap,
        point_size=point_size,
        point_alpha=point_alpha,
        kde_sharpen_gamma=kde_sharpen_gamma,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Weighted KDE density")

    fig.savefig(savepath, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    if save_zoom:
        x = points[:, 0]
        y = points[:, 1]

        xq0, xq1 = np.quantile(x, zoom_quantiles)
        yq0, yq1 = np.quantile(y, zoom_quantiles)

        xr = max(1e-12, xq1 - xq0)
        yr = max(1e-12, yq1 - yq0)

        xlim = (xq0 - zoom_pad_frac * xr, xq1 + zoom_pad_frac * xr)
        ylim = (yq0 - zoom_pad_frac * yr, yq1 + zoom_pad_frac * yr)

        zoom_path = savepath.replace(".png", "_zoom.png")

        figz, axz = plt.subplots(figsize=(8, 6), constrained_layout=True)
        imz = _plot_weighted_kde_panel(
            ax=axz,
            points=points,
            weights=weights,
            title=f"{subject_id} top-10 poles KDE zoom ({pole_space})",
            gridsize=gridsize,
            bw_method=bw_method,
            cmap=cmap,
            point_size=point_size,
            point_alpha=point_alpha,
            kde_sharpen_gamma=kde_sharpen_gamma,
            xlim=xlim,
            ylim=ylim,
        )

        cbarz = figz.colorbar(imz, ax=axz, shrink=0.9)
        cbarz.set_label("Weighted KDE density")

        figz.savefig(zoom_path, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(figz)

    return savepath


def redo_all_kdes_from_refit(
    refit_root="results_HP_refit",
    folder_ID="merged_resist",
    payload_filename="refit_top10_analysis.pkl",
    pole_space="continuous",
    min_importance=0.1,
    bw_method="scott",
    gridsize=300,
    cmap="magma",
    kde_sharpen_gamma=2.5,
    point_alpha=0.35,
    point_size=8,
    symmetrize=False,
    save_zoom=True,
):
    """
    Scan results_HP_refit and recreate KDE plots for every subject payload found.
    """
    if not os.path.isdir(refit_root):
        raise ValueError(f"Folder not found: {refit_root}")

    suffix = f"_{folder_ID}"
    n_done = 0

    for entry in sorted(os.listdir(refit_root)):
        full_dir = os.path.join(refit_root, entry)

        if not os.path.isdir(full_dir):
            continue
        if not entry.endswith(suffix):
            continue

        payload_path = os.path.join(full_dir, payload_filename)
        if not os.path.exists(payload_path):
            print(f"[skip] missing {payload_filename} in {full_dir}")
            continue

        try:
            print(f"[redo KDE] {entry}")
            plot_kde_from_refit_payload(
                payload_path=payload_path,
                savepath=None,
                pole_space=pole_space,
                min_importance=min_importance,
                bw_method=bw_method,
                gridsize=gridsize,
                cmap=cmap,
                kde_sharpen_gamma=kde_sharpen_gamma,
                point_alpha=point_alpha,
                point_size=point_size,
                symmetrize=symmetrize,
                save_zoom=save_zoom,
                show=False,
            )
            n_done += 1
        except Exception as e:
            print(f"[failed] {entry}: {e}")

    print(f"Done. Recreated KDE plots for {n_done} subjects.")


if __name__ == "__main__":
    redo_all_kdes_from_refit(
        refit_root="results_HP_refit",
        folder_ID="merged_resist",
        payload_filename="refit_top10_analysis.pkl",
        pole_space="continuous",   # change to "discrete" if wanted
        min_importance=0.1,        # default threshold
        bw_method="scott",         # or a float like 0.15
        gridsize=320,
        cmap="magma",
        kde_sharpen_gamma=10.0,
        point_alpha=0.35,
        point_size=8,
        symmetrize=False,          # True if you want mirror-symmetrized KDE
        save_zoom=True,
    )
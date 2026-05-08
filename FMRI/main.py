import os
import pickle
import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.stats import gaussian_kde

from read_csv import read_and_preprocess_data
from reservoir import generate_reservoir, reservoir_dynamics, autonomous_dynamics
from residues_and_poles import compute_residues_and_importance
from ridge import ridge_regression
from connectivity import autocorrelation_distribution_score, trajectory_reliability_score


# =========================
# KDE / pole helpers
# =========================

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
        "zz": zz,
        "point_density": point_density,
        "extent": [xmin, xmax, ymin, ymax],
    }


def collect_top_run_poles(
    top_runs,
    dt=0.7,
    min_importance=0.1,
    pole_space="continuous",
    symmetrize=False,
):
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


def plot_weighted_kde(
    top_runs,
    dt,
    savepath,
    pole_space="continuous",
    min_importance=0.1,
    bw_method="scott",
    gridsize=320,
    cmap="magma",
    kde_sharpen_gamma=8.0,
    point_alpha=0.35,
    point_size=8,
    symmetrize=False,
    save_zoom=True,
    zoom_quantiles=(0.1, 0.9),
    zoom_pad_frac=0.12,
):
    points, weights = collect_top_run_poles(
        top_runs=top_runs,
        dt=dt,
        min_importance=min_importance,
        pole_space=pole_space,
        symmetrize=symmetrize,
    )

    out = _compute_kde_on_grid(points, weights, gridsize=gridsize, bw_method=bw_method)

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)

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

    ax.axhline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")
    ax.set_title(f"Top-10 stable reservoirs KDE ({pole_space})")
    ax.grid(alpha=0.15)

    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Weighted KDE density")

    os.makedirs(os.path.dirname(savepath) or ".", exist_ok=True)
    fig.savefig(savepath, dpi=300, bbox_inches="tight")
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

        figz, axz = plt.subplots(figsize=(8, 6), constrained_layout=True)
        imz = axz.imshow(
            out["zz"],
            origin="lower",
            extent=out["extent"],
            aspect="auto",
            cmap=cmap,
            norm=norm,
        )
        axz.scatter(
            out["x"][order],
            out["y"][order],
            c=out["point_density"][order],
            cmap=cmap,
            norm=norm,
            s=point_size,
            alpha=point_alpha,
            edgecolors="none",
        )
        axz.axhline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
        axz.axvline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
        axz.set_xlim(xlim)
        axz.set_ylim(ylim)
        axz.set_xlabel("Real part")
        axz.set_ylabel("Imaginary part")
        axz.set_title(f"Top-10 stable reservoirs KDE zoom ({pole_space})")
        axz.grid(alpha=0.15)
        cbarz = figz.colorbar(imz, ax=axz, shrink=0.9)
        cbarz.set_label("Weighted KDE density")
        zoom_path = savepath.replace(".png", "_zoom.png")
        figz.savefig(zoom_path, dpi=300, bbox_inches="tight")
        plt.close(figz)


# =========================
# Subject preprocessing
# =========================

def preload_subjects(
    folder_ID="merged_resist",
    subject_ids=None,
    demean_and_detrend=False,
    variance_threshold=None,
):
    if not os.path.isdir(folder_ID):
        raise ValueError(f"Folder not found: {folder_ID}")

    if subject_ids is None:
        subject_ids = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(folder_ID)
            if f.endswith(".csv")
        )

    preloaded = {}
    for i, subject_ID in enumerate(subject_ids, start=1):
        print(f"[preload {i}/{len(subject_ids)}] {subject_ID}")

        kwargs = {
            "folder_ID": folder_ID,
            "subject_ID": subject_ID,
            "demean_and_detrend": demean_and_detrend,
        }
        if variance_threshold is not None:
            kwargs["variance_threshold"] = variance_threshold

        data, _, p_data, labels, pca, _ = read_and_preprocess_data(**kwargs)

        preloaded[subject_ID] = {
            "p_data": p_data,
            "pca": pca,
            "n_pcs": int(pca.n_components_),
        }

    return preloaded


# =========================
# Reservoir evaluation
# =========================

def run_single_reservoir_preloaded(
    subject_ID,
    preloaded,
    folder_ID="merged_resist",
    ridge=5.0,
    transient=15,
    spectral_radius=0.5,
    win_std=0.1,
    N=300,
    timescale=0.8,
    lag=10,
    n_processes=20,
    dt=0.7,
    train_length=430,
    seed=None,
):
    p_data = preloaded["p_data"]
    pca = preloaded["pca"]
    n_pcs = preloaded["n_pcs"]

    train = p_data[:train_length]
    input_dim = p_data.shape[1]

    reservoir = generate_reservoir(
        N=N,
        input_dim=input_dim,
        spectral_radius=spectral_radius,
        win_std=win_std,
        seed=seed,
    )

    if seed is not None:
        np.random.seed(seed)

    R, X, reservoir = reservoir_dynamics(train, reservoir, timescale, transient)
    R = R[:-1]
    X = X[1:]

    reservoir["Wout"] = ridge_regression(X, R, ridge)
    reservoir["timescale"] = timescale

    poles, _, importance = compute_residues_and_importance(reservoir)
    continuous_poles = np.log(poles) / dt
    max_real_cont = float(np.max(np.real(continuous_poles)))
    stable = bool(max_real_cont <= 0.0)

    Xhat = R @ reservoir["Wout"].T
    noise_std = np.std(X - Xhat, axis=0)

    process = pca.inverse_transform(X)
    X_hat_list = []

    for _ in range(n_processes):
        X_auto_noisy, _, _, _ = autonomous_dynamics(
            reservoir,
            steps=train_length,
            noise_std=noise_std,
        )
        auto = pca.inverse_transform(X_auto_noisy)
        X_hat_list.append(auto)

    cf_reliability = autocorrelation_distribution_score(process, X_hat_list, lag=lag)
    mean_cs = float(cf_reliability["mean_CS"])

    return {
        "subject_ID": subject_ID,
        "n_pcs": n_pcs,
        "seed": seed,
        "stable": stable,
        "mean_CS": mean_cs,
        "CS": np.asarray(cf_reliability["CS"], dtype=float),
        "poles": np.asarray(poles),
        "importance": np.asarray(importance),
        "max_real_continuous_pole": max_real_cont,
        "hyperparameters": {
            "ridge": float(ridge),
            "spectral_radius": float(spectral_radius),
            "N": int(N),
            "timescale": float(timescale),
            "transient": int(transient),
            "win_std": float(win_std),
            "lag": int(lag),
            "n_processes": int(n_processes),
            "dt": float(dt),
            "train_length": int(train_length),
            "folder_ID": folder_ID,
        },
    }


# =========================
# Config / path helpers
# =========================

def config_to_name(ridge, spectral_radius, N, timescale):
    return (
        f"ridge_{ridge:.6g}__"
        f"sr_{spectral_radius:.6g}__"
        f"N_{int(N)}__"
        f"ts_{timescale:.6g}"
    )


def save_subject_payload(subject_dir, payload):
    os.makedirs(subject_dir, exist_ok=True)
    with open(os.path.join(subject_dir, "top10_stable_reservoirs.pkl"), "wb") as f:
        pickle.dump(payload, f)


# =========================
# Main workflow
# =========================

def evaluate_one_config_all_subjects(
    subject_ids,
    preloaded_all,
    folder_ID="merged_resist",
    output_root="results_new",
    ridge=5.0,
    transient=15,
    spectral_radius=0.5,
    win_std=0.1,
    N=300,
    timescale=0.8,
    lag=10,
    n_processes=20,
    dt=0.7,
    train_length=430,
    n_reservoirs=100,
    top_k_keep=10,
    min_importance=0.1,
    pole_space="continuous",
    bw_method="scott",
    gridsize=320,
    cmap="magma",
    kde_sharpen_gamma=8.0,
    point_alpha=0.35,
    point_size=8,
    symmetrize=False,
    base_seed=0,
):
    """
    Returns
    -------
    success : bool
        False means this config was aborted because at least one subject had
        < top_k_keep stable reservoirs.
    summary : dict
    """
    cfg_name = config_to_name(ridge, spectral_radius, N, timescale)
    cfg_dir = os.path.join(output_root, cfg_name)
    os.makedirs(cfg_dir, exist_ok=True)

    config_summary = {
        "config_name": cfg_name,
        "hyperparameters": {
            "ridge": float(ridge),
            "spectral_radius": float(spectral_radius),
            "N": int(N),
            "timescale": float(timescale),
            "transient": int(transient),
            "win_std": float(win_std),
            "lag": int(lag),
            "n_processes": int(n_processes),
            "dt": float(dt),
            "train_length": int(train_length),
            "n_reservoirs": int(n_reservoirs),
            "top_k_keep": int(top_k_keep),
            "folder_ID": folder_ID,
        },
        "subject_ids": list(subject_ids),
        "subjects_completed": [],
        "aborted_on_subject": None,
        "status": "running",
    }

    for i, subject_ID in enumerate(subject_ids, start=1):
        print(f"\n[{cfg_name}] subject {i}/{len(subject_ids)}: {subject_ID}")

        runs = []
        for k in range(n_reservoirs):
            seed = None if base_seed is None else base_seed + k

            res = run_single_reservoir_preloaded(
                subject_ID=subject_ID,
                preloaded=preloaded_all[subject_ID],
                folder_ID=folder_ID,
                ridge=ridge,
                transient=transient,
                spectral_radius=spectral_radius,
                win_std=win_std,
                N=N,
                timescale=timescale,
                lag=lag,
                n_processes=n_processes,
                dt=dt,
                train_length=train_length,
                seed=seed,
            )
            runs.append(res)
            print(
                f"  reservoir {k+1:03d}/{n_reservoirs} | "
                f"stable={res['stable']} | "
                f"mean_CS={res['mean_CS']:.6f} | "
                f"maxRe={res['max_real_continuous_pole']:.6f}"
            )

        stable_runs = [r for r in runs if r["stable"]]

        if len(stable_runs) < top_k_keep:
            print(
                f"ABORT config {cfg_name}: subject {subject_ID} has only "
                f"{len(stable_runs)} stable reservoirs (< {top_k_keep})"
            )
            config_summary["aborted_on_subject"] = subject_ID
            config_summary["status"] = "aborted_not_enough_stable"
            with open(os.path.join(cfg_dir, "config_summary.pkl"), "wb") as f:
                pickle.dump(config_summary, f)
            return False, config_summary

        stable_runs.sort(key=lambda r: r["mean_CS"], reverse=True)
        top_runs = stable_runs[:top_k_keep]

        subject_dir = os.path.join(cfg_dir, f"{subject_ID}_{folder_ID}")
        os.makedirs(subject_dir, exist_ok=True)

        # histogram
        plt.figure(figsize=(7, 5))
        plt.hist([r["mean_CS"] for r in runs], bins=20)
        plt.xlabel("Mean CS")
        plt.ylabel("Count")
        plt.title(f"{subject_ID}: histogram of mean CS (all {n_reservoirs} reservoirs)")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(subject_dir, "hist_mean_CS.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # KDE plots
        plot_weighted_kde(
            top_runs=top_runs,
            dt=dt,
            savepath=os.path.join(subject_dir, f"top10_poles_kde_{pole_space}.png"),
            pole_space=pole_space,
            min_importance=min_importance,
            bw_method=bw_method,
            gridsize=gridsize,
            cmap=cmap,
            kde_sharpen_gamma=kde_sharpen_gamma,
            point_alpha=point_alpha,
            point_size=point_size,
            symmetrize=symmetrize,
            save_zoom=True,
        )

        # save metrics + top runs
        payload = {
            "subject_ID": subject_ID,
            "folder_ID": folder_ID,
            "config_name": cfg_name,
            "hyperparameters": config_summary["hyperparameters"],
            "n_reservoirs_total": n_reservoirs,
            "n_stable": len(stable_runs),
            "top_k_keep": top_k_keep,
            "all_mean_CS": np.array([r["mean_CS"] for r in runs], dtype=float),
            "stable_mean_CS": np.array([r["mean_CS"] for r in stable_runs], dtype=float),
            "top_runs": top_runs,
        }
        save_subject_payload(subject_dir, payload)

        config_summary["subjects_completed"].append(subject_ID)

    config_summary["status"] = "completed"
    with open(os.path.join(cfg_dir, "config_summary.pkl"), "wb") as f:
        pickle.dump(config_summary, f)

    return True, config_summary


def run_many_hyperparameter_combos(
    folder_ID="merged_resist",
    output_root="results_new",
    ridge_values=None,
    spectral_radius_values=None,
    N_values=None,
    timescale_values=None,
    transient=15,
    win_std=0.1,
    lag=10,
    n_processes=20,
    dt=0.7,
    train_length=430,
    n_subjects=20,
    subject_seed=0,
    demean_and_detrend=False,
    variance_threshold=None,
    n_reservoirs=100,
    top_k_keep=10,
    min_importance=0.1,
    pole_space="continuous",
    bw_method="scott",
    gridsize=320,
    cmap="magma",
    kde_sharpen_gamma=8.0,
    point_alpha=0.35,
    point_size=8,
    symmetrize=False,
    base_seed=0,
    skip_completed=True,
):
    if ridge_values is None:
        ridge_values = np.logspace(-5, 2, 8)
    if spectral_radius_values is None:
        spectral_radius_values = np.linspace(0.5, 0.9, 5)
    if N_values is None:
        N_values = [200, 300, 500]
    if timescale_values is None:
        timescale_values = [0.6, 0.8, 1.0]

    if not os.path.isdir(folder_ID):
        raise ValueError(f"Folder not found: {folder_ID}")

    all_subject_ids = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(folder_ID)
        if f.endswith(".csv")
    )
    if len(all_subject_ids) == 0:
        raise ValueError(f"No .csv files found in {folder_ID}")

    rng = np.random.default_rng(subject_seed)
    n_pick = min(n_subjects, len(all_subject_ids))
    subject_ids = sorted(rng.choice(all_subject_ids, size=n_pick, replace=False).tolist())

    print("Selected subjects:")
    for s in subject_ids:
        print(" ", s)

    preloaded_all = preload_subjects(
        folder_ID=folder_ID,
        subject_ids=subject_ids,
        demean_and_detrend=demean_and_detrend,
        variance_threshold=variance_threshold,
    )

    combos = list(itertools.product(
        ridge_values,
        spectral_radius_values,
        N_values,
        timescale_values,
    ))

    os.makedirs(output_root, exist_ok=True)

    master = {
        "folder_ID": folder_ID,
        "selected_subject_ids": subject_ids,
        "n_subjects": len(subject_ids),
        "subject_seed": subject_seed,
        "results": [],
    }

    for idx, (ridge, spectral_radius, N, timescale) in enumerate(combos, start=1):
        cfg_name = config_to_name(ridge, spectral_radius, N, timescale)
        cfg_dir = os.path.join(output_root, cfg_name)
        summary_path = os.path.join(cfg_dir, "config_summary.pkl")

        if skip_completed and os.path.exists(summary_path):
            print(f"\n[{idx}/{len(combos)}] Skipping completed/seen config: {cfg_name}")
            try:
                with open(summary_path, "rb") as f:
                    summary = pickle.load(f)
                master["results"].append(summary)
            except Exception:
                pass
            continue

        print(f"\n[{idx}/{len(combos)}] Running config: {cfg_name}")

        success, summary = evaluate_one_config_all_subjects(
            subject_ids=subject_ids,
            preloaded_all=preloaded_all,
            folder_ID=folder_ID,
            output_root=output_root,
            ridge=float(ridge),
            transient=transient,
            spectral_radius=float(spectral_radius),
            win_std=win_std,
            N=int(N),
            timescale=float(timescale),
            lag=lag,
            n_processes=n_processes,
            dt=dt,
            train_length=train_length,
            n_reservoirs=n_reservoirs,
            top_k_keep=top_k_keep,
            min_importance=min_importance,
            pole_space=pole_space,
            bw_method=bw_method,
            gridsize=gridsize,
            cmap=cmap,
            kde_sharpen_gamma=kde_sharpen_gamma,
            point_alpha=point_alpha,
            point_size=point_size,
            symmetrize=symmetrize,
            base_seed=base_seed,
        )
        master["results"].append(summary)

        with open(os.path.join(output_root, "master_summary.pkl"), "wb") as f:
            pickle.dump(master, f)

    return master


if __name__ == "__main__":
    master = run_many_hyperparameter_combos(
        folder_ID="merged_resist",
        output_root="results_new",
        ridge_values=np.logspace(-5, 1, 7),
        spectral_radius_values=np.linspace(0.5, 0.9, 5),
        N_values=[200, 300, 500],
        timescale_values=[0.6, 0.8, 1.0],
        transient=15,
        win_std=0.1,
        lag=10,
        n_processes=20,
        dt=0.7,
        train_length=430,
        n_subjects=20,
        subject_seed=0,
        demean_and_detrend=False,
        variance_threshold=None,
        n_reservoirs=100,
        top_k_keep=10,
        min_importance=0.1,
        pole_space="continuous",
        bw_method="scott",
        gridsize=320,
        cmap="magma",
        kde_sharpen_gamma=10.0,
        point_alpha=0.35,
        point_size=8,
        symmetrize=False,
        base_seed=0,
        skip_completed=True,
    )
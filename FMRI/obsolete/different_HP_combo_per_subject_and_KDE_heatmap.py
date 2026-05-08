import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.colors import PowerNorm

from read_csv import read_and_preprocess_data
from reservoir import generate_reservoir, reservoir_dynamics, autonomous_dynamics
from residues_and_poles import compute_residues_and_importance
from ridge import ridge_regression
from connectivity import autocorrelation_distribution_score
from wass import prepare_weighted_poles, weighted_wasserstein_2d


def load_best_hyperparameters_for_subject(
    subject_id,
    folder_ID="merged_resist",
    results_root="results_HP",
    ranking_key="top_by_CS_mean",
):
    """
    Read the saved top-results file for one subject and return the best
    hyperparameter dictionary according to `ranking_key`.

    Default:
        ranking_key = "top_by_CS_mean"
    """
    pkl_path = os.path.join(
        results_root,
        f"{subject_id}_{folder_ID}",
        "top_results_no_wass.pkl",
    )

    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Missing file: {pkl_path}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    top_list = data.get(ranking_key, [])
    if len(top_list) == 0:
        raise ValueError(f"No entries found for {ranking_key} in {pkl_path}")

    best_entry = top_list[0]
    hp = best_entry["hyperparameters"].copy()
    return hp, best_entry


def run_single_reservoir_for_subject(
    folder_ID,
    subject_ID,
    ridge,
    transient,
    spectral_radius,
    win_std,
    N,
    timescale,
    lag,
    n_processes,
    dt,
    train_length,
    demean_and_detrend=False,
    variance_threshold=None,
    seed=None,
):
    """
    Run one reservoir initialization for one subject with fixed hyperparameters.

    Returns a compact dict containing:
    - mean_CS
    - CS vector
    - poles
    - importance
    - max real continuous pole
    """
    kwargs = {
        "folder_ID": folder_ID,
        "subject_ID": subject_ID,
        "demean_and_detrend": demean_and_detrend,
    }
    if variance_threshold is not None:
        kwargs["variance_threshold"] = variance_threshold

    data, _, p_data, labels, pca, _ = read_and_preprocess_data(**kwargs)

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
    poles_max_real_continuous = float(np.max(np.real(continuous_poles)))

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

    return {
        "seed": seed,
        "mean_CS": float(cf_reliability["mean_CS"]),
        "CS": np.asarray(cf_reliability["CS"], dtype=float),
        "poles": np.asarray(poles),
        "importance": np.asarray(importance),
        "poles_max_real_continuous": poles_max_real_continuous,
    }


def plot_cs_histogram(cs_values, savepath, bins=20):
    plt.figure(figsize=(7, 5))
    plt.hist(cs_values, bins=bins)
    plt.xlabel("Mean CS")
    plt.ylabel("Count")
    plt.title("Histogram of reservoir mean CS")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()


def _collect_poles_for_kde(top_results, dt, top_k_poles_for_wass=None):
    """
    Aggregate poles + weights from several reservoir runs for KDE plotting.
    """
    all_points = []
    all_weights = []

    for r in top_results:
        pts, w = prepare_weighted_poles(
            poles=r["poles"],
            importance=r["importance"],
            dt=dt,
            top_k=None,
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

    return points, weights


def plot_weighted_pole_kde(
    top_results,
    dt,
    savepath,
    top_k_poles_for_wass=10,
    gridsize=250,
    bw_method="scott",
    cmap="magma",
    gamma=2.5,
    point_alpha=0.4,
    point_size=8,
):
    """
    KDE plot in continuous pole space, weighted by importance.
    """
    points, weights = _collect_poles_for_kde(
        top_results=top_results,
        dt=dt,
        top_k_poles_for_wass=top_k_poles_for_wass,
    )

    x = points[:, 0]
    y = points[:, 1]

    kde = gaussian_kde(
        np.vstack([x, y]),
        weights=weights,
        bw_method=bw_method,
    )

    x_range = max(1e-12, x.max() - x.min())
    y_range = max(1e-12, y.max() - y.min())
    xpad = 0.08 * x_range
    ypad = 0.08 * y_range

    xmin, xmax = x.min() - xpad, x.max() + xpad
    ymin, ymax = y.min() - ypad, y.max() + ypad

    xx, yy = np.meshgrid(
        np.linspace(xmin, xmax, gridsize),
        np.linspace(ymin, ymax, gridsize),
    )
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    point_density = kde(np.vstack([x, y]))

    fig, ax = plt.subplots(figsize=(8, 6))

    norm = PowerNorm(gamma=gamma, vmin=np.min(zz), vmax=np.max(zz))
    im = ax.imshow(
        zz,
        origin="lower",
        extent=[xmin, xmax, ymin, ymax],
        aspect="auto",
        cmap=cmap,
        norm=norm,
    )

    order = np.argsort(point_density)
    ax.scatter(
        x[order],
        y[order],
        c=point_density[order],
        cmap=cmap,
        norm=norm,
        s=point_size,
        alpha=point_alpha,
        edgecolors="none",
    )

    ax.axhline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0.0, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Re(continuous pole)")
    ax.set_ylabel("Im(continuous pole)")
    ax.set_title("Importance-weighted KDE of top-10 reservoir poles")
    ax.grid(alpha=0.15)

    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Weighted KDE density")

    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()


def compute_top10_wasserstein(top_results, dt, top_k_poles_for_wass=10):
    """
    Compute pairwise Wasserstein distances between the top-10 reservoirs'
    weighted pole clouds.

    Returns:
    - full symmetric distance matrix
    - upper-triangle distances as 1D array
    """
    prepared = []
    for r in top_results:
        pts, w = prepare_weighted_poles(
            poles=r["poles"],
            importance=r["importance"],
            dt=dt,
            top_k=top_k_poles_for_wass,
        )
        prepared.append((pts, w))

    n = len(prepared)
    D = np.full((n, n), np.nan, dtype=float)

    for i in range(n):
        D[i, i] = 0.0
        for j in range(i + 1, n):
            pts1, w1 = prepared[i]
            pts2, w2 = prepared[j]
            d = weighted_wasserstein_2d(pts1, w1, pts2, w2)
            D[i, j] = d
            D[j, i] = d

    tri = D[np.triu_indices(n, k=1)]
    return D, tri


def process_one_subject(
    subject_id,
    folder_ID="merged_resist",
    results_root="results_HP",
    output_root="results_HP_refit",
    ranking_key="top_by_CS_mean",
    n_reservoirs=100,
    top_k_keep=10,
    top_k_poles_for_wass=10,
):
    """
    For one subject:
    1. read best hyperparameters from saved results
    2. fit 100 reservoirs with those hyperparameters
    3. keep top 10 by mean CS
    4. plot histogram of all 100 mean CS
    5. plot weighted KDE of poles for the top 10
    6. compute Wasserstein distances between top-10 reservoir pole clouds
    7. save everything
    """
    hp, best_entry = load_best_hyperparameters_for_subject(
        subject_id=subject_id,
        folder_ID=folder_ID,
        results_root=results_root,
        ranking_key=ranking_key,
    )

    subject_outdir = os.path.join(output_root, f"{subject_id}_{folder_ID}")
    os.makedirs(subject_outdir, exist_ok=True)

    print(f"\n=== {subject_id} ===")
    print(
        "Using best hyperparameters: "
        f"ridge={hp['ridge']}, spectral_radius={hp['spectral_radius']}, "
        f"N={hp['N']}, timescale={hp['timescale']}"
    )

    all_runs = []
    for k in range(n_reservoirs):
        seed = k
        res = run_single_reservoir_for_subject(

            folder_ID=folder_ID,
            subject_ID=subject_id,
            ridge=hp["ridge"],
            transient=hp["transient"],
            spectral_radius=hp["spectral_radius"],
            win_std=hp["win_std"],
            N=hp["N"],
            timescale=hp["timescale"],
            lag=hp["lag"],
            n_processes=hp["n_processes"],
            dt=hp["dt"],
            train_length=hp["train_length"],
            demean_and_detrend=hp.get("demean_and_detrend", True),
            variance_threshold=hp.get("variance_threshold", None),
            seed=seed,

        )
        all_runs.append(res)
        print(
            f"  reservoir {k+1:03d}/{n_reservoirs} | "
            f"mean_CS={res['mean_CS']:.6f} | "
            f"max Re(cont pole)={res['poles_max_real_continuous']:.6f}"
        )

    all_runs.sort(key=lambda r: r["mean_CS"], reverse=True)
    top_runs = all_runs[:top_k_keep]

    # Histogram
    hist_path = os.path.join(subject_outdir, "hist_mean_CS.png")
    plot_cs_histogram(
        cs_values=[r["mean_CS"] for r in all_runs],
        savepath=hist_path,
        bins=20,
    )

    # KDE
    kde_path = os.path.join(subject_outdir, "top10_poles_kde.png")
    plot_weighted_pole_kde(
        top_results=top_runs,
        dt=hp["dt"],
        savepath=kde_path,
        top_k_poles_for_wass=top_k_poles_for_wass,
    )

    # Wasserstein
    D, tri = compute_top10_wasserstein(
        top_results=top_runs,
        dt=hp["dt"],
        top_k_poles_for_wass=top_k_poles_for_wass,
    )

    payload = {
        "subject_id": subject_id,
        "folder_ID": folder_ID,
        "ranking_key": ranking_key,
        "best_hyperparameters_source_entry": best_entry,
        "used_hyperparameters": hp,
        "n_reservoirs_total": n_reservoirs,
        "top_k_keep": top_k_keep,
        "top_k_poles_for_wass": top_k_poles_for_wass,
        "all_mean_CS": np.array([r["mean_CS"] for r in all_runs], dtype=float),
        "top_runs": top_runs,
        "wasserstein_matrix_top10": D,
        "wasserstein_upper_triangle_top10": tri,
        "wasserstein_mean_top10": float(np.mean(tri)) if len(tri) > 0 else np.nan,
        "wasserstein_median_top10": float(np.median(tri)) if len(tri) > 0 else np.nan,
    }

    save_path = os.path.join(subject_outdir, "refit_top10_analysis.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved histogram to: {hist_path}")
    print(f"Saved KDE plot to: {kde_path}")
    print(f"Saved analysis to: {save_path}")
    print(
        f"Wasserstein top-10 mean = {payload['wasserstein_mean_top10']:.6f}, "
        f"median = {payload['wasserstein_median_top10']:.6f}"
    )

    return payload


def process_all_existing_subjects(
    folder_ID="merged_resist",
    results_root="results_HP",
    output_root="results_HP_refit",
    ranking_key="top_by_CS_mean",
    n_reservoirs=100,
    top_k_keep=10,
    top_k_poles_for_wass=10,
):
    """
    Scan all existing subject folders in results_root and run the refit analysis.
    """
    suffix = f"_{folder_ID}"
    if not os.path.isdir(results_root):
        raise ValueError(f"Missing folder: {results_root}")

    subject_ids = []
    for entry in sorted(os.listdir(results_root)):
        full = os.path.join(results_root, entry)
        if os.path.isdir(full) and entry.endswith(suffix):
            subject_ids.append(entry[: -len(suffix)])

    if len(subject_ids) == 0:
        raise ValueError(f"No subject folders found in {results_root} for {folder_ID}")

    all_payloads = {}
    for i, subject_id in enumerate(subject_ids, start=1):
        print(f"\n##### Subject {i}/{len(subject_ids)}: {subject_id} #####")
        try:
            payload = process_one_subject(
                subject_id=subject_id,
                folder_ID=folder_ID,
                results_root=results_root,
                output_root=output_root,
                ranking_key=ranking_key,
                n_reservoirs=n_reservoirs,
                top_k_keep=top_k_keep,
                top_k_poles_for_wass=top_k_poles_for_wass,
            )
            all_payloads[subject_id] = payload
        except Exception as e:
            print(f"Failed for {subject_id}: {e}")
            all_payloads[subject_id] = {"error": str(e)}

    master_path = os.path.join(output_root, f"all_refit_top10_analysis_{folder_ID}.pkl")
    os.makedirs(output_root, exist_ok=True)
    with open(master_path, "wb") as f:
        pickle.dump(all_payloads, f)

    print(f"\nSaved master file to: {master_path}")
    return all_payloads


if __name__ == "__main__":
    all_payloads = process_all_existing_subjects(
        folder_ID="merged_resist",
        results_root="results_HP",
        output_root="results_HP_refit",
        ranking_key="top_by_CS_mean",   # change to stable ranking if you want
        n_reservoirs=100,
        top_k_keep=10,
        top_k_poles_for_wass=10,
    )
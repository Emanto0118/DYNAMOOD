import itertools
import pickle
import numpy as np
import matplotlib.pyplot as plt

from read_csv import read_and_preprocess_data
from reservoir import reservoir_dynamics, generate_reservoir, autonomous_dynamics
from ridge import ridge_regression
from lyapunov import compute_largest_lyapunov_exponent


def lagged_correlation_tensor(X, max_lag=10):
    """
    Compute lagged correlation tensor:
        C[i, j, lag] = corr(X[:-lag, i], X[lag:, j]) for lag > 0
        C[i, j, 0]   = corr(X[:, i], X[:, j])

    Parameters
    ----------
    X : ndarray of shape (T, F)
        Time series.
    max_lag : int
        Maximum lag.

    Returns
    -------
    C : ndarray of shape (F, F, max_lag + 1)
        Lagged correlation tensor.
    """
    T, F = X.shape
    C = np.zeros((F, F, max_lag + 1), dtype=float)

    for lag in range(max_lag + 1):
        if lag == 0:
            X1 = X
            X2 = X
        else:
            X1 = X[:-lag]
            X2 = X[lag:]

        X1c = X1 - X1.mean(axis=0, keepdims=True)
        X2c = X2 - X2.mean(axis=0, keepdims=True)

        std1 = X1c.std(axis=0, ddof=0)
        std2 = X2c.std(axis=0, ddof=0)

        cov = (X1c.T @ X2c) / X1c.shape[0]
        denom = np.outer(std1, std2)

        with np.errstate(divide="ignore", invalid="ignore"):
            C[:, :, lag] = np.where(denom > 0, cov / denom, 0.0)

    return C


def lagged_correlation_zscore(real_tensor, ensemble_tensors, eps=1e-8):
    """
    Compare a real lagged-correlation tensor to an ensemble.

    Parameters
    ----------
    real_tensor : ndarray of shape (F, F, L)
    ensemble_tensors : list of ndarray
        Each element has shape (F, F, L)

    Returns
    -------
    result : dict
        Contains z-scores and summary metrics.
    """
    ensemble = np.stack(ensemble_tensors, axis=0)  # (K, F, F, L)

    mean = ensemble.mean(axis=0)
    std = ensemble.std(axis=0, ddof=0)

    z = (real_tensor - mean) / (std + eps)

    return {
        "mean": mean,
        "std": std,
        "z": z,
        "rms_z": float(np.sqrt(np.mean(z**2))),
        "mean_abs_z": float(np.mean(np.abs(z))),
        "coverage_68": float(np.mean(np.abs(z) <= 1.0)),
        "coverage_95": float(np.mean(np.abs(z) <= 2.0)),
    }


def main_one_subject(
    folder_ID="merged_resist",
    subject_ID="1009623",
    ridge=5.0,
    transient=15,
    spectral_radius=0.5,
    win_std=0.1,
    N=300,
    timescale=0.8,
    train_length=350,
    n_processes=100,
    max_lag=10,
    activation="tanh",
    seed=None,
):
    """
    Fit one nonlinear reservoir model and score it using the lagged-correlation
    tensor z-score over lags 0..max_lag.

    Returns
    -------
    result : dict
    """
    rng = np.random.default_rng(seed)

    data, p_data, labels, pca = read_and_preprocess_data(folder_ID, subject_ID)

    if train_length >= len(p_data):
        raise ValueError("train_length must be smaller than number of samples.")

    train = p_data[:train_length]
    input_dim = train.shape[1]

    reservoir = generate_reservoir(
        N=N,
        input_dim=input_dim,
        spectral_radius=spectral_radius,
        win_std=win_std,
        seed=seed,
    )

    R, X, reservoir = reservoir_dynamics(
        X=train,
        reservoir=reservoir,
        timescale=timescale,
        transient=transient,
        activation=activation,
    )

    R_train = R[:-1]
    X_target = X[1:]

    if len(R_train) == 0 or len(X_target) == 0:
        raise ValueError("No training samples left after transient.")

    reservoir["Wout"] = ridge_regression(X_target, R_train, ridge)
    reservoir["timescale"] = timescale

    Xhat = R_train @ reservoir["Wout"].T
    residuals = X_target - Xhat
    noise_std = np.std(residuals, axis=0)

    # Real process in original feature space
    process = pca.inverse_transform(train)
    real_tensor = lagged_correlation_tensor(process, max_lag=max_lag)

    auto_tensors = []
    auto_series = []

    for i in range(n_processes):
        proc_seed = None if seed is None else int(rng.integers(0, 2**32 - 1))
        np.random.seed(proc_seed)

        X_auto_noisy, R_auto_noisy, X_auto_clean, R_auto_clean = autonomous_dynamics(
            reservoir=reservoir,
            steps=train_length,
            noise_std=noise_std,
        )

        auto = pca.inverse_transform(X_auto_noisy)
        auto_series.append(auto)
        auto_tensors.append(lagged_correlation_tensor(auto, max_lag=max_lag))

    zscore_result = lagged_correlation_zscore(real_tensor, auto_tensors)

    result = {
        "subject_ID": subject_ID,
        "folder_ID": folder_ID,
        "ridge": float(ridge),
        "spectral_radius": float(spectral_radius),
        "win_std": float(win_std),
        "N": int(N),
        "timescale": float(timescale),
        "train_length": int(train_length),
        "transient": int(transient),
        "n_processes": int(n_processes),
        "max_lag": int(max_lag),
        "activation": activation,
        "seed": seed,
        "score": zscore_result["rms_z"],
        "zscore_result": zscore_result,
        "real_tensor": real_tensor,
        "auto_tensors": auto_tensors,
        "auto_series": auto_series,
        "reservoir": reservoir,
        "noise_std": noise_std,
        "residuals": residuals,
        "X_target": X_target,
        "Xhat": Xhat,
        "pca": pca,
        "labels": labels,
    }

    print("Lagged-correlation RMS z-score:", zscore_result["rms_z"])
    print("Mean |z|:", zscore_result["mean_abs_z"])
    print("68% coverage:", zscore_result["coverage_68"])
    print("95% coverage:", zscore_result["coverage_95"])

    return result


def plot_best_lag_summary(best_result, savepath="results/best_lagged_summary.png"):
    """
    Plot simple summaries for the best model:
    - real lag-0 correlation
    - ensemble mean lag-0 correlation
    - z-score map at lag 0
    """
    real_tensor = best_result["real_tensor"]
    mean_tensor = best_result["zscore_result"]["mean"]
    z_tensor = best_result["zscore_result"]["z"]

    real_fc = real_tensor[:, :, 0]
    mean_fc = mean_tensor[:, :, 0]
    z_fc = z_tensor[:, :, 0]

    vmin = min(np.min(real_fc), np.min(mean_fc))
    vmax = max(np.max(real_fc), np.max(mean_fc))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    im0 = axes[0].imshow(real_fc, vmin=vmin, vmax=vmax, aspect="auto")
    axes[0].set_title("Real lag-0 correlation")
    axes[0].set_xlabel("Feature")
    axes[0].set_ylabel("Feature")

    im1 = axes[1].imshow(mean_fc, vmin=vmin, vmax=vmax, aspect="auto")
    axes[1].set_title("Ensemble mean lag-0 correlation")
    axes[1].set_xlabel("Feature")
    axes[1].set_ylabel("Feature")

    im2 = axes[2].imshow(z_fc, aspect="auto")
    axes[2].set_title("Lag-0 z-score")
    axes[2].set_xlabel("Feature")
    axes[2].set_ylabel("Feature")

    fig.colorbar(im1, ax=axes[:2], shrink=0.9, label="Correlation")
    fig.colorbar(im2, ax=axes[2], shrink=0.9, label="z-score")

    fig.suptitle(
        f"Best model: ridge={best_result['ridge']:.3e}, "
        f"radius={best_result['spectral_radius']:.3f}, "
        f"N={best_result['N']}, "
        f"timescale={best_result['timescale']:.3f}, "
        f"RMS z={best_result['score']:.3f}"
    )

    fig.tight_layout()
    fig.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def find_best_hyperparameters(
    folder_ID="merged_resist",
    subject_ID="1009623",
    transient=15,
    win_std=0.1,
    n_processes=100,
    train_length=350,
    max_lag=10,
    ridge_values=None,
    spectral_radius_values=None,
    N_values=None,
    timescale_values=None,
    activation_values=None,
    base_seed=1384,
    save_best_path="results/best_model.pkl",
):
    """
    Grid search using RMS z-score of lagged-correlation tensors as objective.
    Lower is better.
    """
    if ridge_values is None:
        ridge_values = np.logspace(-10, 2, 3)
    if spectral_radius_values is None:
        spectral_radius_values = np.linspace(0.7, 0.9, 2)
    if N_values is None:
        N_values = np.array([200], dtype=int)
    if timescale_values is None:
        timescale_values = np.linspace(0.8, 1.0, 2)
    if activation_values is None:
        activation_values = ["tanh"]

    all_results = []
    best_result = None
    best_score = np.inf

    grid = itertools.product(
        ridge_values,
        spectral_radius_values,
        N_values,
        timescale_values,
        activation_values,
    )

    for idx, (ridge, spectral_radius, N, timescale, activation) in enumerate(grid):
        seed = None if base_seed is None else base_seed + idx

        try:
            result = main_one_subject(
                folder_ID=folder_ID,
                subject_ID=subject_ID,
                ridge=float(ridge),
                transient=transient,
                spectral_radius=float(spectral_radius),
                win_std=win_std,
                N=int(N),
                timescale=float(timescale),
                train_length=train_length,
                n_processes=n_processes,
                max_lag=max_lag,
                activation=activation,
                seed=seed,
            )

            all_results.append({
                "ridge": result["ridge"],
                "spectral_radius": result["spectral_radius"],
                "N": result["N"],
                "timescale": result["timescale"],
                "activation": result["activation"],
                "score": result["score"],
                "coverage_68": result["zscore_result"]["coverage_68"],
                "coverage_95": result["zscore_result"]["coverage_95"],
                "mean_abs_z": result["zscore_result"]["mean_abs_z"],
            })

            print(
                f"ridge={ridge:.3e}, "
                f"radius={spectral_radius:.3f}, "
                f"N={N}, "
                f"timescale={timescale:.3f}, "
                f"activation={activation}, "
                f"RMS z={result['score']:.6f}"
            )

            if result["score"] < best_score:
                best_score = result["score"]
                best_result = result

        except Exception as e:
            print(
                f"Failed for ridge={ridge:.3e}, "
                f"radius={spectral_radius:.3f}, "
                f"N={N}, "
                f"timescale={timescale:.3f}, "
                f"activation={activation}: {e}"
            )
            all_results.append({
                "ridge": float(ridge),
                "spectral_radius": float(spectral_radius),
                "N": int(N),
                "timescale": float(timescale),
                "activation": activation,
                "score": np.inf,
                "error": str(e),
            })

    if best_result is not None:
        plot_best_lag_summary(best_result)

        with open(save_best_path, "wb") as f:
            pickle.dump(best_result, f)

        with open("results/all_results.pkl", "wb") as f:
            pickle.dump(all_results, f)

    best_reservoir = best_result["reservoir"]
    lle = compute_largest_lyapunov_exponent(best_reservoir, n_steps=10000, burn_in=1000)
    print("Largest Lyapunov exponent:", lle)

    return best_result, all_results, lle


if __name__ == "__main__":
    best_result, all_results = find_best_hyperparameters(folder_ID = "merged_resist", subject_ID = "1123029")
    print(best_result["score"] if best_result is not None else "No valid model found.")
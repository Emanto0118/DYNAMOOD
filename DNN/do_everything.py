# global_analysis.py

from pathlib import Path
import itertools
import pickle
import numpy as np

from read_csv import read_and_preprocess_data
from reservoir import generate_reservoir, reservoir_dynamics, autonomous_dynamics
from ridge import ridge_regression
from lyapunov import compute_largest_lyapunov_exponent
# replace with the actual module name where compute_largest_lyapunov_exponent lives


def get_subject_ids(folder):
    folder = Path(folder)
    return sorted(p.stem for p in folder.glob("*.csv"))


def lagged_correlation_tensor(X, max_lag=10):
    """
    C[i, j, lag] = corr(X[:-lag, i], X[lag:, j]) for lag > 0
    C[i, j, 0]   = corr(X[:, i], X[:, j])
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
    ensemble = np.stack(ensemble_tensors, axis=0)
    mean = ensemble.mean(axis=0)
    std = ensemble.std(axis=0, ddof=0)

    z = (real_tensor - mean) / (std + eps)

    return {
        "mean": mean,
        "std": std,
        "z": z,
        "rms_z": float(np.sqrt(np.mean(z ** 2))),
        "mean_abs_z": float(np.mean(np.abs(z))),
        "coverage_68": float(np.mean(np.abs(z) <= 1.0)),
        "coverage_95": float(np.mean(np.abs(z) <= 2.0)),
    }


def fit_one_reservoir_for_subject(
    folder_ID,
    subject_ID,
    ridge,
    transient,
    spectral_radius,
    win_std,
    N,
    timescale,
    train_length,
    activation,
    seed,
):
    """
    Fit one random reservoir realization for one subject.
    """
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

    return {
        "reservoir": reservoir,
        "pca": pca,
        "train": train,
        "noise_std": noise_std,
        "residuals": residuals,
        "X_target": X_target,
        "Xhat": Xhat,
        "labels": labels,
    }


def evaluate_subject_with_hparams(
    folder_ID,
    subject_ID,
    ridge,
    transient,
    spectral_radius,
    win_std,
    N,
    timescale,
    train_length,
    activation="tanh",
    n_model_samples=5,
    n_processes=30,
    max_lag=10,
    base_seed=1234,
):
    """
    Evaluate one hyperparameter setting on one subject by averaging over
    several random reservoir realizations.

    Returns
    -------
    subject_result : dict
    """
    real_fit = fit_one_reservoir_for_subject(
        folder_ID=folder_ID,
        subject_ID=subject_ID,
        ridge=ridge,
        transient=transient,
        spectral_radius=spectral_radius,
        win_std=win_std,
        N=N,
        timescale=timescale,
        train_length=train_length,
        activation=activation,
        seed=base_seed,
    )

    process = real_fit["pca"].inverse_transform(real_fit["train"])
    real_tensor = lagged_correlation_tensor(process, max_lag=max_lag)

    model_scores = []
    model_results = []

    rng = np.random.default_rng(base_seed)

    for m in range(n_model_samples):
        model_seed = int(rng.integers(0, 2**32 - 1))

        fit = fit_one_reservoir_for_subject(
            folder_ID=folder_ID,
            subject_ID=subject_ID,
            ridge=ridge,
            transient=transient,
            spectral_radius=spectral_radius,
            win_std=win_std,
            N=N,
            timescale=timescale,
            train_length=train_length,
            activation=activation,
            seed=model_seed,
        )

        auto_tensors = []

        for k in range(n_processes):
            np.random.seed(int(rng.integers(0, 2**32 - 1)))

            X_auto_noisy, _, _, _ = autonomous_dynamics(
                reservoir=fit["reservoir"],
                steps=train_length,
                noise_std=fit["noise_std"],
            )

            auto = fit["pca"].inverse_transform(X_auto_noisy)
            auto_tensors.append(lagged_correlation_tensor(auto, max_lag=max_lag))

        zscore_result = lagged_correlation_zscore(real_tensor, auto_tensors)
        model_scores.append(zscore_result["rms_z"])

        model_results.append({
            "seed": model_seed,
            "score": zscore_result["rms_z"],
            "zscore_result": zscore_result,
            "reservoir": fit["reservoir"],
            "noise_std": fit["noise_std"],
        })

    return {
        "subject_ID": subject_ID,
        "folder_ID": folder_ID,
        "mean_score": float(np.mean(model_scores)),
        "median_score": float(np.median(model_scores)),
        "model_scores": model_scores,
        "best_model_index": int(np.argmin(model_scores)),
        "best_model_result": model_results[int(np.argmin(model_scores))],
        "all_model_results": model_results,
        "real_tensor": real_tensor,
        "hyperparameters": {
            "ridge": ridge,
            "transient": transient,
            "spectral_radius": spectral_radius,
            "win_std": win_std,
            "N": N,
            "timescale": timescale,
            "train_length": train_length,
            "activation": activation,
        },
    }


def select_global_hyperparameters(
    folders=("merged_respond", "merged_resist"),
    ridge_values=(1e-10, 1e-8, 1e-5, 1e-4, 1e-3, 1.0),
    spectral_radius_values=(0.7, 0.9),
    N_values=(200, 300, 400),
    timescale_values=(0.8, 1.0),
    activation_values=("tanh",),
    transient=15,
    win_std=0.1,
    train_length=380,
    n_model_samples=3,
    n_processes=20,
    max_lag=10,
    base_seed=1234,
    aggregation="median",
):
    """
    Select one global hyperparameter set across all subjects.
    """
    subject_jobs = []
    for folder in folders:
        for subject_id in get_subject_ids(folder):
            subject_jobs.append((folder, subject_id))

    all_grid_results = []
    best_grid_result = None
    best_global_score = np.inf

    grid = itertools.product(
        ridge_values,
        spectral_radius_values,
        N_values,
        timescale_values,
        activation_values,
    )

    for grid_idx, (ridge, spectral_radius, N, timescale, activation) in enumerate(grid):
        print(
            f"\nTesting global hparams: ridge={ridge}, radius={spectral_radius}, "
            f"N={N}, timescale={timescale}, activation={activation}"
        )

        subject_scores = []
        subject_results = []

        for subj_idx, (folder_ID, subject_ID) in enumerate(subject_jobs):
            seed = base_seed + 10000 * grid_idx + subj_idx

            try:
                res = evaluate_subject_with_hparams(
                    folder_ID=folder_ID,
                    subject_ID=subject_ID,
                    ridge=float(ridge),
                    transient=transient,
                    spectral_radius=float(spectral_radius),
                    win_std=float(win_std),
                    N=int(N),
                    timescale=float(timescale),
                    train_length=int(train_length),
                    activation=activation,
                    n_model_samples=n_model_samples,
                    n_processes=n_processes,
                    max_lag=max_lag,
                    base_seed=seed,
                )

                subject_results.append(res)
                subject_scores.append(res["mean_score"])

                print(
                    f"  {folder_ID}/{subject_ID}: "
                    f"mean_score={res['mean_score']:.4f}, "
                    f"median_score={res['median_score']:.4f}"
                )

            except Exception as e:
                print(f"  FAILED {folder_ID}/{subject_ID}: {e}")
                subject_results.append({
                    "folder_ID": folder_ID,
                    "subject_ID": subject_ID,
                    "error": str(e),
                })
                subject_scores.append(np.inf)

        finite_scores = [s for s in subject_scores if np.isfinite(s)]
        if len(finite_scores) == 0:
            global_score = np.inf
        elif aggregation == "median":
            global_score = float(np.median(finite_scores))
        else:
            global_score = float(np.mean(finite_scores))

        grid_result = {
            "hyperparameters": {
                "ridge": float(ridge),
                "transient": int(transient),
                "spectral_radius": float(spectral_radius),
                "win_std": float(win_std),
                "N": int(N),
                "timescale": float(timescale),
                "train_length": int(train_length),
                "activation": activation,
            },
            "subject_scores": subject_scores,
            "subject_results": subject_results,
            "global_score": global_score,
        }

        all_grid_results.append(grid_result)

        print(f"  --> global_score={global_score:.4f}")

        if global_score < best_global_score:
            best_global_score = global_score
            best_grid_result = grid_result

    return best_grid_result, all_grid_results


def analyze_all_subjects_fixed_hparams(
    folders=("merged_respond", "merged_resist"),
    fixed_hparams=None,
    n_random_reservoirs=20,
    transient=15,
    win_std=0.1,
    train_length=350,
    base_seed=9999,
    lle_steps=5000,
    lle_burn_in=500,
):
    """
    With hyperparameters fixed, vary only random reservoir realizations and
    collect LLE distributions per subject.
    """
    if fixed_hparams is None:
        raise ValueError("fixed_hparams must be provided.")

    results = []
    rng = np.random.default_rng(base_seed)

    for folder in folders:
        for subject_id in get_subject_ids(folder):
            subject_lles = []
            subject_scores = []

            for k in range(n_random_reservoirs):
                seed = int(rng.integers(0, 2**32 - 1))

                try:
                    fit = fit_one_reservoir_for_subject(
                        folder_ID=folder,
                        subject_ID=subject_id,
                        ridge=fixed_hparams["ridge"],
                        transient=transient,
                        spectral_radius=fixed_hparams["spectral_radius"],
                        win_std=win_std,
                        N=fixed_hparams["N"],
                        timescale=fixed_hparams["timescale"],
                        train_length=train_length,
                        activation=fixed_hparams["activation"],
                        seed=seed,
                    )

                    lle = compute_largest_lyapunov_exponent(
                        fit["reservoir"],
                        n_steps=lle_steps,
                        burn_in=lle_burn_in,
                    )

                    subject_lles.append(float(lle))

                except Exception as e:
                    print(f"FAILED LLE {folder}/{subject_id} seed={seed}: {e}")

            if len(subject_lles) == 0:
                summary = {
                    "folder": folder,
                    "subject_id": subject_id,
                    "lles": [],
                    "mean_lle": np.nan,
                    "median_lle": np.nan,
                    "std_lle": np.nan,
                }
            else:
                summary = {
                    "folder": folder,
                    "subject_id": subject_id,
                    "lles": subject_lles,
                    "mean_lle": float(np.mean(subject_lles)),
                    "median_lle": float(np.median(subject_lles)),
                    "std_lle": float(np.std(subject_lles)),
                    "frac_positive": float(np.mean(np.array(subject_lles) > 0)),
                }

            print(
                f"{folder}/{subject_id}: "
                f"mean_lle={summary['mean_lle']}, "
                f"median_lle={summary['median_lle']}, "
                f"n={len(subject_lles)}"
            )

            results.append(summary)

    return results


if __name__ == "__main__":
    best_grid_result, all_grid_results = select_global_hyperparameters()

    with open("best_global_hparams.pkl", "wb") as f:
        pickle.dump(best_grid_result, f)

    fixed_hparams = best_grid_result["hyperparameters"]

    final_results = analyze_all_subjects_fixed_hparams(
        fixed_hparams=fixed_hparams,
        n_random_reservoirs=20,
    )

    with open("fixed_hparams_lle_results.pkl", "wb") as f:
        pickle.dump(final_results, f)
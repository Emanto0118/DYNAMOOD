from read_csv import read_and_preprocess_data
from reservoir import reservoir_dynamics, generate_reservoir, autonomous_dynamics
from residues_and_poles import compute_residues_and_importance
from ridge import ridge_regression
from connectivity import autocorrelation_distribution_score
import numpy as np
from plot import plot_poles, plot_cfs, plot_trajectories, plot_residual_acf
import os
import pickle


def update_top_results(top_results, result, top_k=10):
    """
    Keep only the top_k results seen so far.
    """
    top_results.append(result)
    top_results.sort(key=lambda x: x["score"], reverse=True)
    del top_results[top_k:]
    return top_results


def save_top_results(top_results, filepath):
    """
    Save only the current top-results list.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(top_results, f)


def main_one_subject(
    folder_ID="merged_resist",
    subject_ID="1009623",
    ridge=5.0,
    transient=15,
    spectral_radius=0.5,
    win_std=0.1,
    N=300,
    timescale=0.8,
    lag=10,
    n_processes=20,
    dt=0.7,
    train_length=350,
    best_score=None,
    demean_and_detrend=False,
):
    data, _, p_data, labels, pca, _ = read_and_preprocess_data(
        folder_ID, subject_ID, demean_and_detrend=demean_and_detrend
    )
    train = p_data[:train_length]
    test = p_data[train_length:]
    test_size = test.shape[0]

    input_dim = p_data.shape[1]
    reservoir = generate_reservoir(N, input_dim, spectral_radius, win_std)
    R, X, reservoir = reservoir_dynamics(train, reservoir, timescale, transient)
    R = R[:-1]
    X = X[1:]

    reservoir["Wout"] = ridge_regression(X, R, ridge)
    reservoir["timescale"] = timescale
    poles, _, importance = compute_residues_and_importance(reservoir)

    Xhat = R @ reservoir["Wout"].T
    residuals = X - Xhat

    noise_std = np.std(X - Xhat, axis=0)
    X_hat_list = []
    X_partial_list = []

    process = pca.inverse_transform(train)
    X_unpcaed = pca.inverse_transform(X)
    X_hat_unpcaed = pca.inverse_transform(Xhat)
    test_unpcaed = pca.inverse_transform(test)

    auto_clean = None

    for _ in range(n_processes):
        X_auto_noisy, R_auto_noisy, X_auto_clean, R_auto_clean = autonomous_dynamics(
            reservoir, steps=train_length, noise_std=noise_std
        )

        auto = pca.inverse_transform(X_auto_noisy)
        auto_clean = pca.inverse_transform(X_auto_clean)
        X_hat_list.append(auto)
        X_partial_list.append(auto[:test_size])

    cf_reliability = autocorrelation_distribution_score(process, X_hat_list, lag=lag)
    save_folder = f"results/{subject_ID}_{folder_ID}"

    print("ACF RMS z-score:", cf_reliability["rms_z"])
    print("ACF Mean |z|:", cf_reliability["mean_abs_z"])
    print("ACF 68% coverage:", cf_reliability["coverage_68"])
    print("ACF 95% coverage:", cf_reliability["coverage_95"])
    print("Similarities:", cf_reliability["CS"])

    score = cf_reliability["mean_CS"]

    if best_score is None or score > best_score:
        plot_poles(poles, importance, save_folder=save_folder, dt=dt)
        plot_cfs(cf_reliability, save_folder=save_folder)
        plot_trajectories(
            X_unpcaed=X_unpcaed,
            X_hat_unpcaed=X_hat_unpcaed,
            auto_clean=auto_clean[:test_size],
            X_hat_list=X_partial_list,
            true_test=test_unpcaed,
            save_folder=save_folder,
        )
        plot_residual_acf(residuals, lag, save_folder=save_folder)

    return {
        "ridge": float(ridge),
        "spectral_radius": float(spectral_radius),
        "N": int(N),
        "timescale": float(timescale),
        "score": float(score),
        "cf_reliability": cf_reliability,
        "reservoir": reservoir,
        "poles": poles,
        "importance": importance,
        "noise_std": noise_std,
    }


def find_best_hyperparameters(
    folder_ID="merged_resist",
    subject_ID="1009623",
    transient=15,
    win_std=0.1,
    lag=10,
    n_processes=50,
    train_length=350,
    dt=0.7,
    ridge_values=None,
    spectral_radius_values=None,
    N_values=None,
    timescale_values=None,
    demean_and_detrend=False,
    top_k=10,
):
    """
    Grid search.
    Keeps only the current top_k results seen so far.
    """
    if ridge_values is None:
        ridge_values = np.logspace(-8, 2, 12)
    else:
        ridge_values = np.array(ridge_values, dtype=float)

    if spectral_radius_values is None:
        spectral_radius_values = np.linspace(0.6, 0.9, 3)
    else:
        spectral_radius_values = np.array(spectral_radius_values, dtype=float)

    if N_values is None:
        N_values = np.array([100, 200, 300, 400, 500], dtype=int)
    else:
        N_values = np.array(N_values, dtype=int)

    if timescale_values is None:
        timescale_values = np.linspace(0.6, 1.0, 4)
    else:
        timescale_values = np.array(timescale_values, dtype=float)

    results_dir = f"results/{subject_ID}_{folder_ID}"
    results_path = os.path.join(results_dir, "top_results.pkl")
    os.makedirs(results_dir, exist_ok=True)

    if os.path.exists(results_path):
        os.remove(results_path)
        print(f"Deleted previous results file: {results_path}")

    top_results = []
    best_score = -np.inf

    for ridge in ridge_values:
        for spectral_radius in spectral_radius_values:
            for N in N_values:
                for timescale in timescale_values:
                    try:
                        result = main_one_subject(
                            folder_ID=folder_ID,
                            subject_ID=subject_ID,
                            ridge=float(ridge),
                            transient=transient,
                            spectral_radius=float(spectral_radius),
                            win_std=win_std,
                            dt=dt,
                            train_length=train_length,
                            n_processes=n_processes,
                            N=int(N),
                            timescale=float(timescale),
                            lag=lag,
                            best_score=best_score,
                            demean_and_detrend=demean_and_detrend,
                        )

                        print(
                            f"ridge={ridge:.3e}, "
                            f"spectral_radius={spectral_radius:.3f}, "
                            f"N={N}, "
                            f"timescale={timescale:.3f}, "
                            f"Mean CF={result['score']:.6e}, "
                            f"coverage95={result['cf_reliability']['coverage_95']:.3f}"
                        )

                        top_results = update_top_results(top_results, result, top_k=top_k)
                        save_top_results(top_results, results_path)

                        best_score = top_results[0]["score"]

                    except Exception as e:
                        print(
                            f"Failed for ridge={ridge:.3e}, "
                            f"spectral_radius={spectral_radius:.3f}, "
                            f"N={N}, "
                            f"timescale={timescale:.3f}: {e}"
                        )

    return top_results


if __name__ == "__main__":
    top_results = find_best_hyperparameters(
        demean_and_detrend=True,
        top_k=10,
    )

    print("Top results:")
    for i, r in enumerate(top_results, start=1):
        print(i, r["score"], r["ridge"], r["spectral_radius"], r["N"], r["timescale"])











import os
import pickle
import itertools
import numpy as np

from read_csv import read_and_preprocess_data
from reservoir import reservoir_dynamics, generate_reservoir, autonomous_dynamics
from residues_and_poles import compute_residues_and_importance
from ridge import ridge_regression
from connectivity import autocorrelation_distribution_score, trajectory_reliability_score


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

    subject_data = {}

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

        subject_data[subject_ID] = {
            "p_data": p_data,
            "pca": pca,
            "n_pcs": int(pca.n_components_),
        }

    return subject_data


def _summarize_repeat_subset(cs_list, rmse_list, poles_max_list, lag):
    """
    Build summary stats from a subset of reservoir repeats.
    """
    cs_list = [np.asarray(x, dtype=float) for x in cs_list]
    rmse_arr = np.asarray(rmse_list, dtype=float)
    poles_arr = np.asarray(poles_max_list, dtype=float)

    if len(cs_list) > 0:
        cs_distribution = np.stack(cs_list, axis=0)
        cs_mean = np.mean(cs_distribution, axis=0)
        mean_cs_over_lags = float(np.nanmean(cs_mean))
    else:
        cs_distribution = np.empty((0, lag), dtype=float)
        cs_mean = np.full(lag, np.nan)
        mean_cs_over_lags = np.nan

    if len(rmse_arr) > 0:
        trajectory_rmse_mean = float(np.mean(rmse_arr))
    else:
        trajectory_rmse_mean = np.nan

    if len(poles_arr) > 0:
        poles_max_mean = float(np.mean(poles_arr))
    else:
        poles_max_mean = np.nan

    return {
        "trajectory_rmse_mean": trajectory_rmse_mean,
        "trajectory_rmse_distribution": rmse_arr,
        "CS_mean": cs_mean,
        "CS_mean_over_lags": mean_cs_over_lags,
        "CS_distribution": cs_distribution,
        "poles_max_real_continuous_mean": poles_max_mean,
        "poles_max_real_continuous_distribution": poles_arr,
        "n_kept": int(len(rmse_arr)),
    }


def evaluate_preloaded_subject_one_config(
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
    train_length=350,
    N_res=20,
    base_seed=0,
):
    p_data = preloaded["p_data"]
    pca = preloaded["pca"]
    n_pcs = preloaded["n_pcs"]

    train = p_data[:train_length]
    test = p_data[train_length:]
    test_size = test.shape[0]
    input_dim = p_data.shape[1]

    true_test = pca.inverse_transform(test)

    all_cs = []
    all_rmse = []
    all_poles_max = []

    stable_cs = []
    stable_rmse = []
    stable_poles_max = []

    for res_idx in range(N_res):
        seed = None if base_seed is None else base_seed + res_idx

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
                steps=test_size,
                noise_std=noise_std,
            )
            auto = pca.inverse_transform(X_auto_noisy)
            X_hat_list.append(auto)

        cf_reliability = autocorrelation_distribution_score(process, X_hat_list, lag=lag)
        traj_reliability = trajectory_reliability_score(true_test, X_hat_list)

        cs_vec = np.asarray(cf_reliability["CS"], dtype=float)
        rmse_val = float(traj_reliability["rmse_mean"])

        # All repeats
        all_cs.append(cs_vec)
        all_rmse.append(rmse_val)
        all_poles_max.append(poles_max_real_continuous)

        # Stable-only repeats
        if poles_max_real_continuous <= 0.0:
            stable_cs.append(cs_vec)
            stable_rmse.append(rmse_val)
            stable_poles_max.append(poles_max_real_continuous)

    summary_all = _summarize_repeat_subset(
        cs_list=all_cs,
        rmse_list=all_rmse,
        poles_max_list=all_poles_max,
        lag=lag,
    )

    summary_stable = _summarize_repeat_subset(
        cs_list=stable_cs,
        rmse_list=stable_rmse,
        poles_max_list=stable_poles_max,
        lag=lag,
    )

    return {
        "subject_ID": subject_ID,
        "n_pcs": n_pcs,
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
            "N_res": int(N_res),
            "base_seed": base_seed,
            "folder_ID": folder_ID,
        },
        "n_res_total": int(N_res),
        "n_res_stable": int(summary_stable["n_kept"]),
        # Original metrics
        "trajectory_rmse_mean": summary_all["trajectory_rmse_mean"],
        "trajectory_rmse_distribution": summary_all["trajectory_rmse_distribution"],
        "CS_mean": summary_all["CS_mean"],
        "CS_mean_over_lags": summary_all["CS_mean_over_lags"],
        "CS_distribution": summary_all["CS_distribution"],
        "poles_max_real_continuous_mean": summary_all["poles_max_real_continuous_mean"],
        "poles_max_real_continuous_distribution": summary_all["poles_max_real_continuous_distribution"],
        # Stable-only metrics
        "trajectory_rmse_mean_stab": summary_stable["trajectory_rmse_mean"],
        "trajectory_rmse_distribution_stab": summary_stable["trajectory_rmse_distribution"],
        "CS_mean_stab": summary_stable["CS_mean"],
        "mean_CS_stab": summary_stable["CS_mean_over_lags"],
        "CS_distribution_stab": summary_stable["CS_distribution"],
        "poles_max_real_continuous_mean_stab": summary_stable["poles_max_real_continuous_mean"],
        "poles_max_real_continuous_distribution_stab": summary_stable["poles_max_real_continuous_distribution"],
    }


def _result_record(eval_result):
    hp = eval_result["hyperparameters"]
    return {
        "subject_ID": eval_result["subject_ID"],
        "n_pcs": eval_result["n_pcs"],
        "n_res_total": eval_result["n_res_total"],
        "n_res_stable": eval_result["n_res_stable"],
        "hyperparameters": {
            "ridge": hp["ridge"],
            "spectral_radius": hp["spectral_radius"],
            "N": hp["N"],
            "timescale": hp["timescale"],
            "transient": hp["transient"],
            "win_std": hp["win_std"],
            "lag": hp["lag"],
            "n_processes": hp["n_processes"],
            "dt": hp["dt"],
            "train_length": hp["train_length"],
            "N_res": hp["N_res"],
            "base_seed": hp["base_seed"],
            "folder_ID": hp["folder_ID"],
        },
        # All repeats
        "trajectory_rmse_mean": eval_result["trajectory_rmse_mean"],
        "CS_mean_over_lags": eval_result["CS_mean_over_lags"],
        "CS_mean": eval_result["CS_mean"],
        "poles_max_real_continuous_mean": eval_result["poles_max_real_continuous_mean"],
        # Stable-only repeats
        "trajectory_rmse_mean_stab": eval_result["trajectory_rmse_mean_stab"],
        "mean_CS_stab": eval_result["mean_CS_stab"],
        "CS_mean_stab": eval_result["CS_mean_stab"],
        "poles_max_real_continuous_mean_stab": eval_result["poles_max_real_continuous_mean_stab"],
    }


def _top_k_by_metric(records, metric, top_k=10, higher_is_better=False):
    valid = [r for r in records if np.isfinite(r[metric])]
    valid.sort(key=lambda r: r[metric], reverse=higher_is_better)
    return valid[:top_k]


def evaluate_one_subject_all_hyperparameters_fast(
    subject_ID,
    preloaded,
    folder_ID="merged_resist",
    output_dir="results",
    ridge_values=None,
    spectral_radius_values=None,
    N_values=None,
    timescale_values=None,
    transient=15,
    win_std=0.1,
    lag=10,
    n_processes=20,
    dt=0.7,
    train_length=350,
    N_res=20,
    base_seed=0,
    top_k_results=10,
    skip_if_exists=True,
):
    if ridge_values is None:
        ridge_values = np.logspace(-5, 2, 8)
    if spectral_radius_values is None:
        spectral_radius_values = np.linspace(0.5, 0.9, 5)
    if N_values is None:
        N_values = [200, 300, 500]
    if timescale_values is None:
        timescale_values = [0.6, 0.8, 1.0]

    subject_output_dir = os.path.join(output_dir, f"{subject_ID}_{folder_ID}")
    os.makedirs(subject_output_dir, exist_ok=True)
    output_path = os.path.join(subject_output_dir, "top_results_no_wass.pkl")

    if skip_if_exists and os.path.exists(output_path):
        print(f"Skipping {subject_ID}: found existing {output_path}")
        with open(output_path, "rb") as f:
            return pickle.load(f)

    combinations_grid = list(itertools.product(
        ridge_values,
        spectral_radius_values,
        N_values,
        timescale_values,
    ))

    all_records = []
    total = len(combinations_grid)

    for idx, (ridge, spectral_radius, N, timescale) in enumerate(combinations_grid, start=1):
        print(
            f"[{subject_ID}] config {idx}/{total} | "
            f"ridge={ridge}, spectral_radius={spectral_radius}, N={N}, timescale={timescale}"
        )

        try:
            res = evaluate_preloaded_subject_one_config(
                subject_ID=subject_ID,
                preloaded=preloaded,
                folder_ID=folder_ID,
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
                N_res=N_res,
                base_seed=base_seed,
            )

            print(
                f"    -> ALL  : RMSE = {res['trajectory_rmse_mean']:.6f} | "
                f"mean CS = {res['CS_mean_over_lags']:.6f} | "
                f"max Re(pole) = {res['poles_max_real_continuous_mean']:.6f}"
            )
            print(
                f"       STAB : kept {res['n_res_stable']}/{res['n_res_total']} | "
                f"RMSE = {res['trajectory_rmse_mean_stab']:.6f} | "
                f"mean CS = {res['mean_CS_stab']:.6f} | "
                f"max Re(pole) = {res['poles_max_real_continuous_mean_stab']:.6f}"
            )
            print(f"       CS all  by lag = {np.array2string(res['CS_mean'], precision=4)}")
            print(f"       CS stab by lag = {np.array2string(res['CS_mean_stab'], precision=4)}")

            all_records.append(_result_record(res))

        except Exception as e:
            print(f"  Failed config for {subject_ID}: {e}")

    payload = {
        "subject_ID": subject_ID,
        "folder_ID": folder_ID,
        "top_k_results": top_k_results,

        # Original top-k
        "top_by_CS_mean": _top_k_by_metric(
            all_records, "CS_mean_over_lags",
            top_k=top_k_results, higher_is_better=True
        ),
        "top_by_trajectory_rmse": _top_k_by_metric(
            all_records, "trajectory_rmse_mean",
            top_k=top_k_results, higher_is_better=False
        ),

        # Stable-only top-k
        "top_by_mean_CS_stab": _top_k_by_metric(
            all_records, "mean_CS_stab",
            top_k=top_k_results, higher_is_better=True
        ),
        "top_by_trajectory_rmse_stab": _top_k_by_metric(
            all_records, "trajectory_rmse_mean_stab",
            top_k=top_k_results, higher_is_better=False
        ),
    }

    with open(output_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved top results for {subject_ID} to {output_path}")
    return payload


def run_all_subjects_subjectwise_fast(
    folder_ID="merged_resist",
    output_dir="results_HP",
    ridge_values=None,
    spectral_radius_values=None,
    N_values=None,
    timescale_values=None,
    transient=15,
    win_std=0.1,
    lag=10,
    n_processes=20,
    dt=0.7,
    train_length=350,
    demean_and_detrend=False,
    variance_threshold=None,
    N_res=20,
    base_seed=0,
    top_k_results=10,
    skip_if_exists=True,
    subject_ids=None,
):
    if not os.path.isdir(folder_ID):
        raise ValueError(f"Folder not found: {folder_ID}")

    if subject_ids is None:
        all_subject_ids = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(folder_ID)
            if f.endswith(".csv")
        )
        rng = np.random.default_rng(0)
        n_pick = min(40, len(all_subject_ids))
        subject_ids = sorted(rng.choice(all_subject_ids, size=n_pick, replace=False).tolist())

    if len(subject_ids) == 0:
        raise ValueError(f"No .csv files found in {folder_ID}")

    preloaded_all = preload_subjects(
        folder_ID=folder_ID,
        subject_ids=subject_ids,
        demean_and_detrend=demean_and_detrend,
        variance_threshold=variance_threshold,
    )

    all_subject_payloads = {}

    for i, subject_ID in enumerate(subject_ids, start=1):
        print(f"\n=== Subject {i}/{len(subject_ids)}: {subject_ID} ===")

        try:
            payload = evaluate_one_subject_all_hyperparameters_fast(
                subject_ID=subject_ID,
                preloaded=preloaded_all[subject_ID],
                folder_ID=folder_ID,
                output_dir=output_dir,
                ridge_values=ridge_values,
                spectral_radius_values=spectral_radius_values,
                N_values=N_values,
                timescale_values=timescale_values,
                transient=transient,
                win_std=win_std,
                lag=lag,
                n_processes=n_processes,
                dt=dt,
                train_length=train_length,
                N_res=N_res,
                base_seed=base_seed,
                top_k_results=top_k_results,
                skip_if_exists=skip_if_exists,
            )
            all_subject_payloads[subject_ID] = payload

        except Exception as e:
            all_subject_payloads[subject_ID] = {"error": str(e)}
            print(f"Failed subject {subject_ID}: {e}")

    master_path = os.path.join(output_dir, f"all_subject_top_results_{folder_ID}_no_wass.pkl")
    with open(master_path, "wb") as f:
        pickle.dump(all_subject_payloads, f)

    print(f"\nSaved master summary to {master_path}")
    return all_subject_payloads


if __name__ == "__main__":
    all_results = run_all_subjects_subjectwise_fast(
        folder_ID="merged_resist",
        output_dir="results_HP",
        ridge_values=np.logspace(-5, 2, 8),
        spectral_radius_values=np.linspace(0.5, 0.9, 5),
        N_values=[200, 300, 500],
        timescale_values=[0.6, 0.8, 1.0],
        transient=15,
        win_std=0.1,
        lag=10,
        n_processes=20,
        dt=0.7,
        train_length=430,
        demean_and_detrend=False,
        variance_threshold=None,
        N_res=20,
        base_seed=0,
        top_k_results=10,
        skip_if_exists=True,
    )

    print("\nFinished.")
    print(f"Subjects processed: {len(all_results)}")
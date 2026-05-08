import os
import pickle
import numpy as np

from read_csv import read_and_preprocess_data
from reservoir import generate_reservoir, reservoir_dynamics, autonomous_dynamics
from residues_and_poles import compute_residues_and_importance
from ridge import ridge_regression
from connectivity import autocorrelation_distribution_score, trajectory_reliability_score


# =========================================================
# PART 1: find the 10 best hyperparameter configurations
# from results_new
# =========================================================

def find_top_hyperparameter_configs(
    results_root="results_new",
    folder_ID="merged_resist",
    min_stable_required=90,
    top_k=10,
):
    if not os.path.isdir(results_root):
        raise ValueError(f"Results folder not found: {results_root}")

    out = []

    for entry in sorted(os.listdir(results_root)):
        cfg_dir = os.path.join(results_root, entry)
        if not os.path.isdir(cfg_dir):
            continue

        summary_path = os.path.join(cfg_dir, "config_summary.pkl")
        if not os.path.exists(summary_path):
            continue

        with open(summary_path, "rb") as f:
            cfg_summary = pickle.load(f)

        completed_subjects = cfg_summary.get("subjects_completed", [])
        if len(completed_subjects) == 0:
            continue

        hp = cfg_summary["hyperparameters"]

        subject_cs_means = []
        subject_n_stable = []
        ok = True

        for subject_ID in completed_subjects:
            subject_dir = os.path.join(cfg_dir, f"{subject_ID}_{folder_ID}")
            payload_path = os.path.join(subject_dir, "top10_stable_reservoirs.pkl")

            if not os.path.exists(payload_path):
                ok = False
                break

            with open(payload_path, "rb") as f:
                payload = pickle.load(f)

            n_stable = int(payload.get("n_stable", 0))
            subject_n_stable.append(n_stable)

            if n_stable < min_stable_required:
                ok = False
                break

            top_runs = payload.get("top_runs", [])
            if len(top_runs) == 0:
                ok = False
                break

            cs_vals = np.array([r["mean_CS"] for r in top_runs], dtype=float)
            subject_cs_means.append(float(np.mean(cs_vals)))

        if not ok or len(subject_cs_means) == 0:
            continue

        out.append({
            "config_name": entry,
            "hyperparameters": hp,
            "mean_top10_cs": float(np.mean(subject_cs_means)),
            "mean_n_stable": float(np.mean(subject_n_stable)),
            "n_completed_subjects": len(completed_subjects),
            "subject_ids": completed_subjects,
        })

    out.sort(key=lambda x: x["mean_top10_cs"], reverse=True)
    return out[:top_k]


# =========================================================
# PART 2: preload a fixed subject subset
# =========================================================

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


# =========================================================
# PART 3: residual energy metric
# =========================================================

def train_residual_energy_metric(residuals, eps=1e-12):
    residuals = np.asarray(residuals, dtype=float)
    if residuals.ndim != 2:
        raise ValueError("residuals must have shape (T, P)")

    per_dim_std = np.std(residuals, axis=0, ddof=0)
    per_dim_std = np.maximum(per_dim_std, eps)

    z = residuals / per_dim_std[None, :]
    energy_t = np.sum(z ** 2, axis=1)

    mean_e = float(np.mean(energy_t))
    std_e = float(np.std(energy_t))
    cv_e = std_e / mean_e if mean_e > 0 else np.nan

    return {
        "normalized_energy_mean": mean_e,
        "normalized_energy_std": std_e,
        "normalized_energy_cv": float(cv_e),
        "normalized_energy_per_time": energy_t,
        "per_dim_residual_std": per_dim_std,
    }


# =========================================================
# PART 4: run one reservoir and save all requested metrics
# =========================================================

def run_single_reservoir_full(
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
    test_steps=20,
    seed=None,
):
    p_data = preloaded["p_data"]
    pca = preloaded["pca"]
    n_pcs = preloaded["n_pcs"]

    if train_length >= len(p_data):
        raise ValueError(
            f"train_length={train_length} must be smaller than available length={len(p_data)}"
        )

    train = p_data[:train_length]
    test = p_data[train_length:train_length + test_steps]
    if len(test) < test_steps:
        raise ValueError(
            f"Not enough test points for subject {subject_ID}: "
            f"requested {test_steps}, got {len(test)}"
        )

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
    residuals = X - Xhat
    noise_std = np.std(residuals, axis=0)

    residual_energy = train_residual_energy_metric(residuals)

    process = pca.inverse_transform(X)
    true_test = pca.inverse_transform(test)

    X_hat_list = []
    for _ in range(n_processes):
        X_auto_noisy, _, _, _ = autonomous_dynamics(
            reservoir,
            steps=test_steps,
            noise_std=noise_std,
        )
        auto = pca.inverse_transform(X_auto_noisy)
        X_hat_list.append(auto)

    cf_reliability = autocorrelation_distribution_score(
        process,
        X_hat_list,
        lag=lag,
    )
    traj_reliability = trajectory_reliability_score(
        true_test,
        X_hat_list,
    )

    cs_vec = np.asarray(cf_reliability["CS"], dtype=float)
    mean_cs = float(np.mean(cs_vec))

    return {
        "subject_ID": subject_ID,
        "n_pcs": n_pcs,
        "seed": seed,
        "stable": stable,
        "mean_CS": float(mean_cs),
        "CS_by_lag": np.asarray(cs_vec, dtype=np.float32),
        "trajectory_rmse_mean": float(traj_reliability["rmse_mean"]),
        "trajectory_metrics": {
            "rmse_mean": float(traj_reliability["rmse_mean"]),
            "rmse_median": float(traj_reliability["rmse_median"]),
            "best_sample_rmse": float(traj_reliability["best_sample_rmse"]),
            "mean_sample_rmse": float(traj_reliability["mean_sample_rmse"]),
            "coverage": float(traj_reliability["coverage"]),
            "mean_band_width": float(traj_reliability["mean_band_width"]),
            "mean_outside_distance": float(traj_reliability["mean_outside_distance"]),
            "cosine_mean": float(traj_reliability["cosine_mean"]),
        },
        "continuous_poles": np.asarray(continuous_poles, dtype=np.complex64),
        "importance": np.asarray(importance, dtype=np.float32),
        "max_real_continuous_pole": float(max_real_cont),
        "noise_std": np.asarray(noise_std, dtype=np.float32),
        "residual_energy_metric": {
            "normalized_energy_mean": float(residual_energy["normalized_energy_mean"]),
            "normalized_energy_std": float(residual_energy["normalized_energy_std"]),
            "normalized_energy_cv": float(residual_energy["normalized_energy_cv"]),
            "per_dim_residual_std": np.asarray(
                residual_energy["per_dim_residual_std"], dtype=np.float32
            ),
        },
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
            "test_steps": int(test_steps),
            "folder_ID": folder_ID,
        },
    }


# =========================================================
# PART 5: run one configuration on a fixed subject subset
# =========================================================

def evaluate_config_on_subjects_and_save(
    hp,
    subject_ids,
    preloaded_all,
    output_root="results_selected_configs",
    folder_ID="merged_resist",
    n_reservoirs=100,
    n_processes=20,
    lag=10,
    test_steps=20,
    base_seed=0,
    skip_existing_subjects=True,
):
    cfg_name = (
        f"ridge_{hp['ridge']:.6g}__"
        f"sr_{hp['spectral_radius']:.6g}__"
        f"N_{int(hp['N'])}__"
        f"ts_{hp['timescale']:.6g}"
    )
    cfg_dir = os.path.join(output_root, cfg_name)
    os.makedirs(cfg_dir, exist_ok=True)

    cfg_summary = {
        "config_name": cfg_name,
        "hyperparameters": hp,
        "subject_ids": list(subject_ids),
        "subjects": {},
    }

    for i, subject_ID in enumerate(subject_ids, start=1):
        print(f"\n[{cfg_name}] subject {i}/{len(subject_ids)}: {subject_ID}")

        subject_dir = os.path.join(cfg_dir, f"{subject_ID}_{folder_ID}")
        payload_path = os.path.join(subject_dir, "all_reservoirs_metrics.pkl")

        if skip_existing_subjects and os.path.exists(payload_path):
            print(f"  skipping existing subject: {subject_ID}")
            try:
                with open(payload_path, "rb") as f:
                    subject_payload = pickle.load(f)
                cfg_summary["subjects"][subject_ID] = {
                    "n_reservoirs_total": int(subject_payload.get("n_reservoirs_total", 0)),
                    "n_stable": int(subject_payload.get("n_stable", 0)),
                    "mean_CS_all_reservoirs": float(subject_payload.get("mean_CS_all_reservoirs", np.nan)),
                    "mean_RMSE20_all_reservoirs": float(subject_payload.get("mean_RMSE20_all_reservoirs", np.nan)),
                    "already_existed": True,
                }
            except Exception:
                cfg_summary["subjects"][subject_ID] = {"already_existed": True}
            continue

        runs = []
        for k in range(n_reservoirs):
            seed = None if base_seed is None else base_seed + k

            res = run_single_reservoir_full(
                subject_ID=subject_ID,
                preloaded=preloaded_all[subject_ID],
                folder_ID=folder_ID,
                ridge=hp["ridge"],
                transient=hp["transient"],
                spectral_radius=hp["spectral_radius"],
                win_std=hp["win_std"],
                N=hp["N"],
                timescale=hp["timescale"],
                lag=lag,
                n_processes=n_processes,
                dt=hp["dt"],
                train_length=hp["train_length"],
                test_steps=test_steps,
                seed=seed,
            )
            runs.append(res)

            print(
                f"  reservoir {k+1:03d}/{n_reservoirs} | "
                f"stable={res['stable']} | "
                f"mean_CS={res['mean_CS']:.6f} | "
                f"RMSE20={res['trajectory_rmse_mean']:.6f} | "
                f"maxRe={res['max_real_continuous_pole']:.6f}"
            )

        os.makedirs(subject_dir, exist_ok=True)

        subject_payload = {
            "subject_ID": subject_ID,
            "config_name": cfg_name,
            "hyperparameters": hp,
            "n_reservoirs_total": int(n_reservoirs),
            "all_runs": runs,
            "mean_CS_all_reservoirs": float(np.mean([r["mean_CS"] for r in runs])),
            "mean_RMSE20_all_reservoirs": float(np.mean([r["trajectory_rmse_mean"] for r in runs])),
            "n_stable": int(np.sum([r["stable"] for r in runs])),
        }

        with open(payload_path, "wb") as f:
            pickle.dump(subject_payload, f)

        cfg_summary["subjects"][subject_ID] = {
            "n_reservoirs_total": int(n_reservoirs),
            "n_stable": int(np.sum([r["stable"] for r in runs])),
            "mean_CS_all_reservoirs": float(np.mean([r["mean_CS"] for r in runs])),
            "mean_RMSE20_all_reservoirs": float(np.mean([r["trajectory_rmse_mean"] for r in runs])),
            "already_existed": False,
        }

    with open(os.path.join(cfg_dir, "config_summary.pkl"), "wb") as f:
        pickle.dump(cfg_summary, f)

    return cfg_summary


# =========================================================
# PART 6: choose subject set with replacement for existing
# =========================================================

def _subject_already_processed_for_all_configs(subject_ID, folder_ID, output_root, top_configs):
    for cfg in top_configs:
        hp = cfg["hyperparameters"]
        cfg_name = (
            f"ridge_{hp['ridge']:.6g}__"
            f"sr_{hp['spectral_radius']:.6g}__"
            f"N_{int(hp['N'])}__"
            f"ts_{hp['timescale']:.6g}"
        )
        payload_path = os.path.join(
            output_root,
            cfg_name,
            f"{subject_ID}_{folder_ID}",
            "all_reservoirs_metrics.pkl",
        )
        if not os.path.exists(payload_path):
            return False
    return True


def choose_subject_ids(
    folder_ID,
    output_root,
    top_configs,
    n_sub=20,
    subject_seed=123,
    replace_processed_subjects=True,
):
    all_subject_ids = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(folder_ID)
        if f.endswith(".csv")
    )
    if len(all_subject_ids) == 0:
        raise ValueError(f"No .csv files found in {folder_ID}")

    rng = np.random.default_rng(subject_seed)

    if not replace_processed_subjects:
        n_pick = min(n_sub, len(all_subject_ids))
        return sorted(rng.choice(all_subject_ids, size=n_pick, replace=False).tolist())

    fresh_subjects = []
    already_done_subjects = []

    for subject_ID in all_subject_ids:
        if _subject_already_processed_for_all_configs(
            subject_ID=subject_ID,
            folder_ID=folder_ID,
            output_root=output_root,
            top_configs=top_configs,
        ):
            already_done_subjects.append(subject_ID)
        else:
            fresh_subjects.append(subject_ID)

    if len(fresh_subjects) == 0:
        raise ValueError("All available subjects already seem processed for all selected configs.")

    n_pick = min(n_sub, len(fresh_subjects))
    chosen = sorted(rng.choice(fresh_subjects, size=n_pick, replace=False).tolist())

    print(f"\nRequested {n_sub} subjects.")
    print(f"Already fully processed for all selected configs: {len(already_done_subjects)}")
    print(f"Eligible fresh subjects: {len(fresh_subjects)}")
    print(f"Chosen fresh subjects: {len(chosen)}")

    return chosen


# =========================================================
# PART 7: top-level driver
# =========================================================

def run_top10_configs_on_random_subjects(
    results_reference_root="results_new",
    folder_ID="merged_resist",
    output_root="results_selected_configs",
    n_sub=20,
    subject_seed=123,
    n_reservoirs=100,
    n_processes=20,
    lag=10,
    test_steps=20,
    min_stable_required=90,
    top_k_configs=10,
    demean_and_detrend=False,
    variance_threshold=None,
    base_seed=0,
    replace_processed_subjects=True,
    skip_existing_subjects=True,
):
    top_configs = find_top_hyperparameter_configs(
        results_root=results_reference_root,
        folder_ID=folder_ID,
        min_stable_required=min_stable_required,
        top_k=top_k_configs,
    )

    if len(top_configs) == 0:
        raise ValueError("No qualifying configurations found.")

    print("\nSelected top configurations:")
    for i, cfg in enumerate(top_configs, start=1):
        hp = cfg["hyperparameters"]
        print(
            f"{i}. {cfg['config_name']} | "
            f"mean_top10_cs={cfg['mean_top10_cs']:.6f} | "
            f"mean_n_stable={cfg['mean_n_stable']:.2f} | "
            f"ridge={hp['ridge']}, sr={hp['spectral_radius']}, "
            f"N={hp['N']}, ts={hp['timescale']}"
        )

    if not os.path.isdir(folder_ID):
        raise ValueError(f"Folder not found: {folder_ID}")

    subject_ids = choose_subject_ids(
        folder_ID=folder_ID,
        output_root=output_root,
        top_configs=top_configs,
        n_sub=n_sub,
        subject_seed=subject_seed,
        replace_processed_subjects=replace_processed_subjects,
    )

    print("\nFixed selected subjects:")
    for s in subject_ids:
        print(" ", s)

    preloaded_all = preload_subjects(
        folder_ID=folder_ID,
        subject_ids=subject_ids,
        demean_and_detrend=demean_and_detrend,
        variance_threshold=variance_threshold,
    )

    master = {
        "results_reference_root": results_reference_root,
        "folder_ID": folder_ID,
        "selected_subject_ids": subject_ids,
        "n_sub": len(subject_ids),
        "subject_seed": subject_seed,
        "n_reservoirs": n_reservoirs,
        "n_processes": n_processes,
        "lag": lag,
        "test_steps": test_steps,
        "top_configs_reference": top_configs,
        "config_results": [],
        "replace_processed_subjects": replace_processed_subjects,
        "skip_existing_subjects": skip_existing_subjects,
    }

    os.makedirs(output_root, exist_ok=True)

    for i, cfg in enumerate(top_configs, start=1):
        print(f"\n========== CONFIG {i}/{len(top_configs)} ==========")
        hp = cfg["hyperparameters"]

        cfg_summary = evaluate_config_on_subjects_and_save(
            hp=hp,
            subject_ids=subject_ids,
            preloaded_all=preloaded_all,
            output_root=output_root,
            folder_ID=folder_ID,
            n_reservoirs=n_reservoirs,
            n_processes=n_processes,
            lag=lag,
            test_steps=test_steps,
            base_seed=base_seed,
            skip_existing_subjects=skip_existing_subjects,
        )

        master["config_results"].append(cfg_summary)

        with open(os.path.join(output_root, "master_summary.pkl"), "wb") as f:
            pickle.dump(master, f)

    return master


if __name__ == "__main__":
    master = run_top10_configs_on_random_subjects(
        results_reference_root="results_new",
        folder_ID="merged_resist",
        output_root="results_selected_configs",
        n_sub=20,
        subject_seed=123,
        n_reservoirs=100,
        n_processes=20,
        lag=10,
        test_steps=20,
        min_stable_required=90,
        top_k_configs=10,
        demean_and_detrend=False,
        variance_threshold=None,
        base_seed=0,
        replace_processed_subjects=True,
        skip_existing_subjects=True,
    )
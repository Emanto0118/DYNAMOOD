import os
import pickle
import itertools
import numpy as np
from one_subject import main_one_subject


def run_hyperparameter_sweep(
    folder_ID="merged_resist",
    subject_ID="1009623",
    output_path=None,
    n_repeats=10,
    base_seed=None,
):
    """
    Run repeated trials for each hyperparameter configuration, group the runs
    into a single dictionary, and progressively save all grouped dictionaries.

    Fixed:
        spectral_radius = 0.5
        Hstd = 1.0
        N = 500
        filter_type = "dft_lowpass"
        sampling_rate = 1 / 0.7
        lowpass_cutoff = 0.1
        interpolate_input = False
        reservoir_dt = data_dt = 0.7

    Swept:
        tau in [0.7, 1.0, 1.5, 2.0, 5.0, 10.0]
        variance_threshold in [
            0.995, 0.999, 0.9995, 0.9999, 0.99995, 0.99999, 0.999995
        ]
        noise_std in [0.0, 1e-8, 1e-7, 1e-6, 1e-4]
    """
    if output_path is None:
        output_dir = os.path.join("results", subject_ID)
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "hyperparameter_sweep.pkl")
    else:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    tau_values = [0.7, 1.0, 1.5, 2.0, 5.0, 10.0]
    variance_threshold_values = [
        0.995,
        0.999,
        0.9995,
        0.9999,
        0.99995,
        0.99999,
        0.999995,
    ]
    noise_values = [0.0, 1e-8, 1e-7, 1e-6, 1e-4]

    N_fixed = 500
    data_dt = 0.7
    reservoir_dt = data_dt

    if os.path.exists(output_path):
        with open(output_path, "rb") as f:
            all_grouped_results = pickle.load(f)
    else:
        all_grouped_results = []

    completed_keys = {
        (
            entry["hyperparameters"]["tau"],
            entry["hyperparameters"]["noise_std"],
            entry["hyperparameters"]["variance_threshold"],
            entry["hyperparameters"]["N"],
        )
        for entry in all_grouped_results
    }

    combinations = list(
        itertools.product(
            tau_values,
            variance_threshold_values,
            noise_values,
        )
    )

    total = len(combinations)

    for counter, (tau, variance_threshold, noise_std) in enumerate(combinations, start=1):
        config_key = (
            float(tau),
            float(noise_std),
            float(variance_threshold),
            int(N_fixed),
        )

        if config_key in completed_keys:
            print(f"[{counter}/{total}] Skipping completed config: {config_key}")
            continue

        print(f"[{counter}/{total}] Running config: {config_key}")

        runs = []
        for run_idx in range(n_repeats):
            seed = None if base_seed is None else base_seed + run_idx

            result = main_one_subject(
                folder_ID=folder_ID,
                subject_ID=subject_ID,
                ridge=1e-8,
                transient=40,
                spectral_radius=0.5,
                Hstd=0.1,
                N=N_fixed,
                tau=float(tau),
                reservoir_dt=reservoir_dt,
                data_dt=data_dt,
                noise_std=float(noise_std),
                lag=10,
                train_length=350,
                interpolate_input=False,
                seed=seed,
                variance_threshold=float(variance_threshold),
                filter_type="dft_lowpass",
                sampling_rate=1 / data_dt,
                lowpass_cutoff=0.1,
                lowpass_order=None,
                gaussian_sigma_samples=None,
            )

            runs.append(
                {
                    "run_idx": run_idx,
                    "seed": seed,
                    "result": result,
                }
            )

        grouped_result = {
            "folder_ID": folder_ID,
            "subject_ID": subject_ID,
            "n_repeats": n_repeats,
            "hyperparameters": {
                "spectral_radius": 0.5,
                "Hstd": 0.1,
                "N": int(N_fixed),
                "tau": float(tau),
                "noise_std": float(noise_std),
                "variance_threshold": float(variance_threshold),
                "ridge": 1e-8,
                "transient": 40,
                "reservoir_dt": reservoir_dt,
                "data_dt": data_dt,
                "lag": 10,
                "train_length": 350,
                "interpolate_input": False,
                "filter_type": "dft_lowpass",
                "sampling_rate": 1 / data_dt,
                "lowpass_cutoff": 0.1,
                "lowpass_order": None,
                "gaussian_sigma_samples": None,
            },
            "runs": runs,
        }

        all_grouped_results.append(grouped_result)

        with open(output_path, "wb") as f:
            pickle.dump(all_grouped_results, f)

        completed_keys.add(config_key)
        print(f"Saved {len(all_grouped_results)} grouped configurations to {output_path}")

    return all_grouped_results


if __name__ == "__main__":
    all_results = run_hyperparameter_sweep(
        folder_ID="merged_resist",
        subject_ID="1009623",
        n_repeats=10,
        base_seed=0,
    )
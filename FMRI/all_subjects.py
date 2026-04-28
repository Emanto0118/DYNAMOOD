import os
from one_subject import find_best_hyperparameters


def run_all_subjects(
    folder_ID="merged_resist",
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
    skip_existing=True,
):
    """
    Iterate over all {subject_ID}.csv files in folder_ID and run
    find_best_hyperparameters(...) for each subject.

    Parameters
    ----------
    folder_ID : str
        Folder containing files named like {subject_ID}.csv
    skip_existing : bool
        If True, skip subjects for which the output file already exists.

    Returns
    -------
    all_best_results : dict
        Maps subject_ID -> best_result
    """
    if not os.path.isdir(folder_ID):
        raise ValueError(f"Folder not found: {folder_ID}")

    csv_files = sorted(
        f for f in os.listdir(folder_ID)
        if f.endswith(".csv")
    )

    if len(csv_files) == 0:
        raise ValueError(f"No .csv files found in {folder_ID}")

    all_best_results = {}

    for fname in csv_files:
        subject_ID = os.path.splitext(fname)[0]
        print(f"\n===== Running subject {subject_ID} =====")

        results_dir = f"results/{subject_ID}_{folder_ID}"
        results_path = os.path.join(results_dir, "top_results.pkl")

        if skip_existing and os.path.exists(results_path):
            print(f"Skipping {subject_ID}: found existing {results_path}")
            continue

        try:
            best_result = find_best_hyperparameters(
                folder_ID=folder_ID,
                subject_ID=subject_ID,
                transient=transient,
                win_std=win_std,
                lag=lag,
                n_processes=n_processes,
                train_length=train_length,
                dt=dt,
                ridge_values=ridge_values,
                spectral_radius_values=spectral_radius_values,
                N_values=N_values,
                timescale_values=timescale_values,
                demean_and_detrend=demean_and_detrend,
                top_k=top_k,
            )

            all_best_results[subject_ID] = best_result
            print(f"Finished {subject_ID}")

        except Exception as e:
            print(f"Failed on subject {subject_ID}: {e}")
            all_best_results[subject_ID] = {
                "error": str(e)
            }

    return all_best_results


if __name__ == "__main__":
    all_best_results = run_all_subjects(
        folder_ID="merged_resist",
        transient=15,
        win_std=0.1,
        lag=10,
        n_processes=50,
        train_length=350,
        dt=0.7,
        demean_and_detrend=True,
        top_k=10,
        skip_existing=True,
    )

    print("\nDone.")
    print(f"Processed {len(all_best_results)} subjects.")



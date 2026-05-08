import os
import re
import pickle
import numpy as np
import matplotlib.pyplot as plt


def plot_lagged_cs_all_subjects(
    results_root="results",
    folder_ID="merged_resist",
    results_filename="top_results.pkl",
    output_filename="lagged_cs_all_subjects.png",
):
    """
    Find all completed subjects in results/, load their best saved result,
    extract lagged-correlation cosine similarity ("CS"), and plot CS vs lag
    for every subject on one figure.

    Expected per-subject results folder:
        results/{subject_ID}_{folder_ID}/top_results.pkl

    Expected structure inside the pickle:
        a list of result dicts, sorted best-first
    and in the best result:
        result["cf_reliability"]["CS"]

    Saves
    -----
    results/{output_filename}

    Returns
    -------
    subject_to_cs : dict
        Mapping subject_ID -> CS array
    savepath : str
        Path to saved plot
    """
    if not os.path.isdir(results_root):
        raise ValueError(f"Results folder not found: {results_root}")

    pattern = re.compile(rf"^(?P<subject>.+)_{re.escape(folder_ID)}$")
    subject_to_cs = {}

    for entry in sorted(os.listdir(results_root)):
        full_dir = os.path.join(results_root, entry)
        if not os.path.isdir(full_dir):
            continue

        match = pattern.match(entry)
        if match is None:
            continue

        subject_ID = match.group("subject")
        results_path = os.path.join(full_dir, results_filename)

        if not os.path.exists(results_path):
            print(f"[skip] {subject_ID}: missing {results_filename}")
            continue

        try:
            with open(results_path, "rb") as f:
                results = pickle.load(f)

            if not isinstance(results, list) or len(results) == 0:
                print(f"[skip] {subject_ID}: empty or invalid results list")
                continue

            best_result = results[0]

            if "cf_reliability" not in best_result:
                print(f"[skip] {subject_ID}: missing cf_reliability")
                continue

            cf_reliability = best_result["cf_reliability"]

            if "CS" not in cf_reliability:
                print(f"[skip] {subject_ID}: missing CS in cf_reliability")
                continue

            cs = np.asarray(cf_reliability["CS"], dtype=float).ravel()
            if cs.size == 0 or not np.any(np.isfinite(cs)):
                print(f"[skip] {subject_ID}: invalid CS")
                continue

            subject_to_cs[subject_ID] = cs

        except Exception as e:
            print(f"[skip] {subject_ID}: {e}")

    if len(subject_to_cs) == 0:
        raise ValueError("No valid subjects with CS found.")

    plt.figure(figsize=(10, 6))

    for subject_ID, cs in subject_to_cs.items():
        lags = np.arange(len(cs))
        plt.plot(lags, cs, marker="o", linewidth=1.5, alpha=0.8, label=subject_ID)

    plt.xlabel("Lag")
    plt.ylabel("Lagged-correlation cosine similarity")
    plt.title("Lagged correlation cosine similarity vs lag for all completed subjects")
    plt.grid(True, alpha=0.3)

    if len(subject_to_cs) <= 15:
        plt.legend(fontsize=8, ncol=2)
    else:
        plt.legend(fontsize=7, ncol=3)

    savepath = os.path.join(results_root, output_filename)
    plt.tight_layout()
    plt.savefig(savepath, dpi=300)
    plt.close()

    print(f"Saved plot to: {savepath}")
    return subject_to_cs, savepath


if __name__ == "__main__":
    subject_to_cs, savepath = plot_lagged_cs_all_subjects(
        results_root="results",
        folder_ID="merged_resist",
        results_filename="top_results.pkl",
        output_filename="lagged_cs_all_subjects.png",
    )
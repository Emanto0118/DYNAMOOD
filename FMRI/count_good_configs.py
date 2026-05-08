import os
import pickle
import numpy as np


def count_good_hyperparameter_configurations(
    results_root="results_new",
    folder_ID="merged_resist",
    min_stable_reservoirs=50,
    min_stable_cs=0.85,
    require_all_completed_subjects=True,
):
    """
    Count hyperparameter configurations that are 'good' based on:
      1) each completed subject having at least `min_stable_reservoirs` stable reservoirs
      2) stable reservoir mean CS being at least `min_stable_cs`

    By default, a config is considered good only if:
      - its config_summary status is 'completed'
      - every saved subject payload under that config satisfies the thresholds

    Notes
    -----
    This uses:
      - payload['n_stable']
      - payload['stable_mean_CS']

    from:
      results_new/{config_name}/{subject_ID}_{folder_ID}/top10_stable_reservoirs.pkl
    """
    if not os.path.isdir(results_root):
        raise ValueError(f"Results folder not found: {results_root}")

    good_configs = []
    inspected_configs = []

    for config_name in sorted(os.listdir(results_root)):
        cfg_dir = os.path.join(results_root, config_name)
        if not os.path.isdir(cfg_dir):
            continue

        summary_path = os.path.join(cfg_dir, "config_summary.pkl")
        if not os.path.exists(summary_path):
            continue

        with open(summary_path, "rb") as f:
            cfg_summary = pickle.load(f)

        status = cfg_summary.get("status", "unknown")
        subject_ids = cfg_summary.get("subject_ids", [])
        completed_subjects = cfg_summary.get("subjects_completed", [])

        if require_all_completed_subjects and status != "completed":
            inspected_configs.append({
                "config_name": config_name,
                "status": status,
                "is_good": False,
                "reason": "not_completed",
            })
            continue

        subjects_to_check = completed_subjects if len(completed_subjects) > 0 else subject_ids
        if len(subjects_to_check) == 0:
            inspected_configs.append({
                "config_name": config_name,
                "status": status,
                "is_good": False,
                "reason": "no_subjects_to_check",
            })
            continue

        subject_rows = []
        config_is_good = True
        fail_reason = None

        for subject_ID in subjects_to_check:
            subject_dir = os.path.join(cfg_dir, f"{subject_ID}_{folder_ID}")
            payload_path = os.path.join(subject_dir, "top10_stable_reservoirs.pkl")

            if not os.path.exists(payload_path):
                config_is_good = False
                fail_reason = f"missing_payload:{subject_ID}"
                break

            with open(payload_path, "rb") as f:
                payload = pickle.load(f)

            n_stable = int(payload.get("n_stable", 0))
            stable_mean_cs_arr = np.asarray(payload.get("stable_mean_CS", []), dtype=float)

            if stable_mean_cs_arr.size == 0:
                stable_mean_cs = np.nan
            else:
                stable_mean_cs = float(np.mean(stable_mean_cs_arr))

            subject_rows.append({
                "subject_ID": subject_ID,
                "n_stable": n_stable,
                "stable_mean_cs": stable_mean_cs,
            })

            if n_stable < min_stable_reservoirs:
                config_is_good = False
                fail_reason = f"n_stable<{min_stable_reservoirs} on {subject_ID}"
                break

            if not np.isfinite(stable_mean_cs) or stable_mean_cs < min_stable_cs:
                config_is_good = False
                fail_reason = f"stable_mean_cs<{min_stable_cs} on {subject_ID}"
                break

        row = {
            "config_name": config_name,
            "status": status,
            "is_good": config_is_good,
            "reason": "passed" if config_is_good else fail_reason,
            "n_subjects_checked": len(subject_rows),
            "mean_n_stable": float(np.mean([r["n_stable"] for r in subject_rows])) if len(subject_rows) else np.nan,
            "mean_stable_cs": float(np.mean([r["stable_mean_cs"] for r in subject_rows])) if len(subject_rows) else np.nan,
            "subject_rows": subject_rows,
        }
        inspected_configs.append(row)

        if config_is_good:
            good_configs.append(row)

    print(f"Inspected configs: {len(inspected_configs)}")
    print(f"Good configs: {len(good_configs)}")
    print()

    if len(good_configs) > 0:
        print("Good configurations:")
        for i, row in enumerate(good_configs, start=1):
            print(
                f"{i}. {row['config_name']} | "
                f"mean_n_stable={row['mean_n_stable']:.2f} | "
                f"mean_stable_cs={row['mean_stable_cs']:.4f} | "
                f"subjects_checked={row['n_subjects_checked']}"
            )
    else:
        print("No configurations met the thresholds.")

    return good_configs, inspected_configs


if __name__ == "__main__":
    good_configs, inspected_configs = count_good_hyperparameter_configurations(
        results_root="results_new",
        folder_ID="merged_resist",
        min_stable_reservoirs=80,
        min_stable_cs=0.85,
        require_all_completed_subjects=True,
    )
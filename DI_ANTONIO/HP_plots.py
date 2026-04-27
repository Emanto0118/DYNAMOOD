import os
import pickle
import numpy as np


def extract_all_runs(grouped_results):
    """
    Flatten all runs across all hyperparameter configurations.

    Returns one row per run.
    """
    rows = []

    for config in grouped_results:
        hp = config["hyperparameters"]

        for run in config["runs"]:
            result = run["result"]

            fc_rmse = result.get("FC_RMSE", np.nan)
            fcc_rmse = result.get("FCC_RMSE", np.nan)

            if "poles_max" in result:
                poles_max = result["poles_max"]
            elif "poles" in result:
                poles = np.asarray(result["poles"])
                poles_max = np.max(np.real(poles)) if len(poles) > 0 else np.nan
            else:
                poles_max = np.nan

            rows.append(
                {
                    "run_idx": run.get("run_idx", None),
                    "seed": run.get("seed", None),
                    "noise_std": float(hp["noise_std"]),
                    "N": int(hp["N"]),
                    "tau": float(hp["tau"]),
                    "variance_threshold": float(hp["variance_threshold"]),
                    "FC_RMSE": float(fc_rmse) if np.isfinite(fc_rmse) else np.nan,
                    "FCC_RMSE": float(fcc_rmse) if np.isfinite(fcc_rmse) else np.nan,
                    "poles_max": float(poles_max) if np.isfinite(poles_max) else np.nan,
                }
            )

    return rows


def print_run(row, rank=None, title=None):
    if title is not None:
        print(f"\n{title}")
    if rank is not None:
        print(f"\n#{rank}")

    print(
        f"N={row['N']}, "
        f"tau={row['tau']}, "
        f"variance_threshold={row['variance_threshold']}, "
        f"noise_std={row['noise_std']}, "
        f"run_idx={row['run_idx']}, "
        f"seed={row['seed']}"
    )
    print(f"  FC_RMSE  = {row['FC_RMSE']:.6g}")
    print(f"  FCC_RMSE = {row['FCC_RMSE']:.6g}")
    print(f"  poles_max = {row['poles_max']:.6g}")


def top_k_stable_runs(all_runs, key, k=3):
    """
    Return top-k stable runs sorted by the given metric.
    Stability criterion: poles_max < 0
    """
    stable = [
        r for r in all_runs
        if np.isfinite(r["poles_max"])
        and r["poles_max"] < 0
        and np.isfinite(r[key])
    ]

    stable_sorted = sorted(stable, key=lambda r: r[key])
    return stable_sorted[:k]


def top_k_stable_runs_combined(all_runs, k=3):
    """
    Combined ranking over FC_RMSE and FCC_RMSE for stable runs only.
    Uses normalized sum of the two metrics.
    """
    stable = [
        r for r in all_runs
        if np.isfinite(r["poles_max"])
        and r["poles_max"] < 0
        and np.isfinite(r["FC_RMSE"])
        and np.isfinite(r["FCC_RMSE"])
    ]

    if len(stable) == 0:
        return []

    fc = np.array([r["FC_RMSE"] for r in stable], dtype=float)
    fcc = np.array([r["FCC_RMSE"] for r in stable], dtype=float)

    fc_min, fc_max = np.min(fc), np.max(fc)
    fcc_min, fcc_max = np.min(fcc), np.max(fcc)

    fc_den = fc_max - fc_min if fc_max > fc_min else 1.0
    fcc_den = fcc_max - fcc_min if fcc_max > fcc_min else 1.0

    scored = []
    for r in stable:
        score = (
            (r["FC_RMSE"] - fc_min) / fc_den
            + (r["FCC_RMSE"] - fcc_min) / fcc_den
        )
        rr = dict(r)
        rr["combined_score"] = score
        scored.append(rr)

    scored = sorted(scored, key=lambda r: r["combined_score"])
    return scored[:k]


if __name__ == "__main__":
    subject_ID = "1009623"
    save_folder = os.path.join("results", subject_ID)
    results_path = os.path.join(save_folder, "hyperparameter_sweep.pkl")

    with open(results_path, "rb") as f:
        grouped_results = pickle.load(f)

    all_runs = extract_all_runs(grouped_results)

    stable_runs = [
        r for r in all_runs
        if np.isfinite(r["poles_max"]) and r["poles_max"] < 0
    ]

    print(f"Total runs: {len(all_runs)}")
    print(f"Stable runs (poles_max < 0): {len(stable_runs)}")

    # Top 3 by FC_RMSE
    top3_fc = top_k_stable_runs(all_runs, key="FC_RMSE", k=3)
    print("\n===== TOP 3 STABLE RUNS BY FC_RMSE =====")
    if len(top3_fc) == 0:
        print("No stable runs with valid FC_RMSE found.")
    else:
        for i, row in enumerate(top3_fc, start=1):
            print_run(row, rank=i)

    # Top 3 by FCC_RMSE
    top3_fcc = top_k_stable_runs(all_runs, key="FCC_RMSE", k=3)
    print("\n===== TOP 3 STABLE RUNS BY FCC_RMSE =====")
    if len(top3_fcc) == 0:
        print("No stable runs with valid FCC_RMSE found.")
    else:
        for i, row in enumerate(top3_fcc, start=1):
            print_run(row, rank=i)

    # Top 3 by combined score
    top3_combined = top_k_stable_runs_combined(all_runs, k=3)
    print("\n===== TOP 3 STABLE RUNS BY COMBINED FC_RMSE + FCC_RMSE =====")
    if len(top3_combined) == 0:
        print("No stable runs with valid FC_RMSE and FCC_RMSE found.")
    else:
        for i, row in enumerate(top3_combined, start=1):
            print_run(row, rank=i)
            print(f"  combined_score = {row['combined_score']:.6g}")
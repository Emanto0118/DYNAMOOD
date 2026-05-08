import os
import pickle
import numpy as np


def print_best_scores_per_subject(results_root="results_HP", folder_ID="merged_resist"):
    """
    For each subject, print:
    - the best-CS configuration and its RMSE too
    - the best-RMSE configuration and its CS too
    - the best stable-CS configuration and its stable-RMSE too
    - the best stable-RMSE configuration and its stable-CS too
    """
    if not os.path.isdir(results_root):
        raise ValueError(f"Results folder not found: {results_root}")

    suffix = f"_{folder_ID}"
    found_any = False

    for entry in sorted(os.listdir(results_root)):
        subject_folder = os.path.join(results_root, entry)

        if not os.path.isdir(subject_folder):
            continue
        if not entry.endswith(suffix):
            continue

        subject_ID = entry[: -len(suffix)]
        pkl_path = os.path.join(subject_folder, "top_results_no_wass.pkl")

        if not os.path.exists(pkl_path):
            print(f"{subject_ID}: missing top_results_no_wass.pkl")
            continue

        try:
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)

            top_by_cs = data.get("top_by_CS_mean", [])
            top_by_rmse = data.get("top_by_trajectory_rmse", [])
            top_by_cs_stab = data.get("top_by_mean_CS_stab", [])
            top_by_rmse_stab = data.get("top_by_trajectory_rmse_stab", [])

            if (
                len(top_by_cs) == 0
                and len(top_by_rmse) == 0
                and len(top_by_cs_stab) == 0
                and len(top_by_rmse_stab) == 0
            ):
                print(f"{subject_ID}: no results")
                continue

            # Best by CS
            if len(top_by_cs) > 0:
                best_cs_entry = top_by_cs[0]
                best_cs = best_cs_entry.get("CS_mean_over_lags", np.nan)
                best_cs_rmse = best_cs_entry.get("trajectory_rmse_mean", np.nan)
                hp_cs = best_cs_entry.get("hyperparameters", {})
                ridge_cs = hp_cs.get("ridge", None)
                sr_cs = hp_cs.get("spectral_radius", None)
                N_cs = hp_cs.get("N", None)
                ts_cs = hp_cs.get("timescale", None)
            else:
                best_cs = np.nan
                best_cs_rmse = np.nan
                ridge_cs = sr_cs = N_cs = ts_cs = None

            # Best by RMSE
            if len(top_by_rmse) > 0:
                best_rmse_entry = top_by_rmse[0]
                best_rmse = best_rmse_entry.get("trajectory_rmse_mean", np.nan)
                best_rmse_cs = best_rmse_entry.get("CS_mean_over_lags", np.nan)
                hp_rmse = best_rmse_entry.get("hyperparameters", {})
                ridge_rmse = hp_rmse.get("ridge", None)
                sr_rmse = hp_rmse.get("spectral_radius", None)
                N_rmse = hp_rmse.get("N", None)
                ts_rmse = hp_rmse.get("timescale", None)
            else:
                best_rmse = np.nan
                best_rmse_cs = np.nan
                ridge_rmse = sr_rmse = N_rmse = ts_rmse = None

            # Best by stable CS
            if len(top_by_cs_stab) > 0:
                best_cs_stab_entry = top_by_cs_stab[0]
                best_cs_stab = best_cs_stab_entry.get("mean_CS_stab", np.nan)
                best_cs_stab_rmse = best_cs_stab_entry.get("trajectory_rmse_mean_stab", np.nan)
                hp_cs_stab = best_cs_stab_entry.get("hyperparameters", {})
                ridge_cs_stab = hp_cs_stab.get("ridge", None)
                sr_cs_stab = hp_cs_stab.get("spectral_radius", None)
                N_cs_stab = hp_cs_stab.get("N", None)
                ts_cs_stab = hp_cs_stab.get("timescale", None)
            else:
                best_cs_stab = np.nan
                best_cs_stab_rmse = np.nan
                ridge_cs_stab = sr_cs_stab = N_cs_stab = ts_cs_stab = None

            # Best by stable RMSE
            if len(top_by_rmse_stab) > 0:
                best_rmse_stab_entry = top_by_rmse_stab[0]
                best_rmse_stab = best_rmse_stab_entry.get("trajectory_rmse_mean_stab", np.nan)
                best_rmse_stab_cs = best_rmse_stab_entry.get("mean_CS_stab", np.nan)
                hp_rmse_stab = best_rmse_stab_entry.get("hyperparameters", {})
                ridge_rmse_stab = hp_rmse_stab.get("ridge", None)
                sr_rmse_stab = hp_rmse_stab.get("spectral_radius", None)
                N_rmse_stab = hp_rmse_stab.get("N", None)
                ts_rmse_stab = hp_rmse_stab.get("timescale", None)
            else:
                best_rmse_stab = np.nan
                best_rmse_stab_cs = np.nan
                ridge_rmse_stab = sr_rmse_stab = N_rmse_stab = ts_rmse_stab = None

            print(f"{subject_ID}:")
            print(
                f"  best by CS         -> CS = {best_cs:.6f}, RMSE = {best_cs_rmse:.6f} | "
                f"ridge={ridge_cs}, spectral_radius={sr_cs}, N={N_cs}, timescale={ts_cs}"
            )
            print(
                f"  best by RMSE       -> RMSE = {best_rmse:.6f}, CS = {best_rmse_cs:.6f} | "
                f"ridge={ridge_rmse}, spectral_radius={sr_rmse}, N={N_rmse}, timescale={ts_rmse}"
            )
            print(
                f"  best by stable CS  -> CS_stab = {best_cs_stab:.6f}, RMSE_stab = {best_cs_stab_rmse:.6f} | "
                f"ridge={ridge_cs_stab}, spectral_radius={sr_cs_stab}, N={N_cs_stab}, timescale={ts_cs_stab}"
            )
            print(
                f"  best by stable RMSE-> RMSE_stab = {best_rmse_stab:.6f}, CS_stab = {best_rmse_stab_cs:.6f} | "
                f"ridge={ridge_rmse_stab}, spectral_radius={sr_rmse_stab}, N={N_rmse_stab}, timescale={ts_rmse_stab}"
            )

            found_any = True

        except Exception as e:
            print(f"{subject_ID}: failed to read ({e})")

    if not found_any:
        print("No valid subject results found.")


if __name__ == "__main__":
    print_best_scores_per_subject(results_root="results_HP", folder_ID="merged_resist")
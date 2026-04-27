import numpy as np
import matplotlib.pyplot as plt
import os

from read_csv_real import read_and_preprocess_data
from reservoir import reservoir_dynamics, generate_reservoir, autonomous_dynamics
from residues_and_poles import plot_poles, compute_residues_and_importance
from ridge import ridge_regression
from residuals import residual_autocorrelation
from functional_connectivities import functional_connectivities, functional_connectivities_rmse


def main_one_subject(
    folder_ID="merged_resist",
    subject_ID="1009623",
    ridge=5.0,
    transient=20,
    spectral_radius=0.5,
    N_dynamics = 10,
    Hstd=0.1,
    N=300,
    tau=0.7,
    reservoir_dt=0.01,
    data_dt=1.0,
    noise_std=0.0,
    lag=10,
    train_length=350,
    interpolate_input=True,
    seed=None,
    variance_threshold=0.92,
    filter_type=None,
    sampling_rate=None,
    lowpass_cutoff=None,
    lowpass_order=4,
    gaussian_sigma_samples=None,
):
    """
    Train one reservoir on one subject.

    Additional preprocessing options
    --------------------------------
    filter_type : {None, "lowpass", "gaussian"}
        Temporal filter applied before scaling/PCA.
    sampling_rate : float or None
        Sampling rate in Hz, needed for lowpass filtering.
    lowpass_cutoff : float or None
        Low-pass cutoff in Hz, needed for lowpass filtering.
    lowpass_order : int
        Butterworth low-pass order.
    gaussian_sigma_samples : float or None
        Gaussian smoothing sigma in units of samples.
    variance_threshold : float
        PCA retained variance threshold.
    """

    save_folder = os.path.join("results", subject_ID)


    data, processed_data, p_data, p_data_z, labels, pca, pc_scaler = read_and_preprocess_data(
        folder_ID=folder_ID,
        subject_ID=subject_ID,
        variance_threshold=variance_threshold,
        filter_type=filter_type,         # None, "lowpass", or "gaussian"
        sampling_rate=1 / 0.7,          # used only for "lowpass"
        lowpass_cutoff=0.1,             # used only for "lowpass"
        lowpass_order=4,                # used only for "lowpass"
        gaussian_sigma_samples=1.0,     # used only for "gaussian"
    )

    train = p_data_z[:train_length]
    test = p_data_z[train_length - 1:]
    eff_test = p_data_z[train_length:]
    input_dim = train.shape[1]
    test_length = test.shape[0]

    reservoir = generate_reservoir(
        N=N,
        input_dim=input_dim,
        spectral_radius=spectral_radius,
        Hstd=Hstd,
        seed=seed,
    )


    reservoir["tau"] = tau
    reservoir["dt"] = reservoir_dt
    reservoir["noise_std"] = noise_std

    R_list = []
    X_list = []

    for run in range(N_dynamics):

        R, X_used, reservoir = reservoir_dynamics(
            X=train,
            reservoir=reservoir,
            data_dt=data_dt,
            transient=transient,
            seed=seed,
            interpolate_input=interpolate_input,
        )

        # One-step-ahead fit: R_k -> X_{k+1}
        R_fit = R[:-1]
        X_fit = X_used[1:]
        R_list.append(R_fit)
        X_list.append(X_fit)

    X_tot = np.concatenate(X_list, axis = 0)
    R_tot = np.concatenate(R_list, axis = 0)

    print("Total X shape: ", X_tot.shape)
    print("Total R shape: ", R_tot.shape)

    reservoir["Wout"] = ridge_regression(X_tot, R_tot, ridge)

    poles, LTJ, V, U, E, importance = compute_residues_and_importance(reservoir)

    Xhat = R_fit @ reservoir["Wout"].T
    residuals = X_fit - Xhat


    residual_autocorrelation(residuals, lag, savepath = save_folder)

    try:
        X_auto, R_auto = autonomous_dynamics(
            reservoir,
            steps=300,
            data_dt=data_dt,
            seed=0,
        )

        auto_pca = pc_scaler.inverse_transform(X_auto)
        auto_full = pca.inverse_transform(auto_pca)

        test_pca = pc_scaler.inverse_transform(test)
        process_full = pca.inverse_transform(test_pca)

        train_pca = pc_scaler.inverse_transform(train)
        train_full = pca.inverse_transform(train_pca)

        auto_test = auto_full[:test_length]

        plt.figure(figsize=(12, 4))

        # Train-phase fit
        train_pred = Xhat
        train_real = X_fit

        # Test-phase autonomous rollout
        test_pred = X_auto[:eff_test.shape[0]]
        test_real = eff_test

        # Build common x-axes
        train_x = np.arange(train_real.shape[0])
        test_x = np.arange(train_real.shape[0], train_real.shape[0] + test_real.shape[0])

        # Plot real signal
        plt.plot(train_x, train_real[:, 0], label="real (train)", linewidth=2)
        plt.plot(test_x, test_real[:, 0], label="real (test)", linewidth=2, linestyle="--")

        # Plot predicted signal
        plt.plot(train_x, train_pred[:, 0], label="fit (train)", alpha=0.8)
        plt.plot(test_x, test_pred[:, 0], label="autonomous (test)", alpha=0.8, linestyle="--")

        # Vertical separator between train and test
        plt.axvline(train_real.shape[0] - 0.5, color="k", linestyle=":", label="train/test split")

        plt.xlabel("Time")
        plt.ylabel("Signal (PC space)")
        plt.title("Fit + autonomous dynamics (first PCA dimension)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_folder, "dyn_concat.png"), dpi=300)
        plt.close()

        FC_process, FC_auto = functional_connectivities(train_full, auto_full, savepath=save_folder)
        FC_rmse = np.sqrt(np.mean((FC_process - FC_auto) ** 2))
        FCC_rmse, FCC_cosine_similarity = functional_connectivities_rmse(process_full, auto_full, lag)
        v1 = FC_process.ravel()
        v2 = FC_auto.ravel()
        FC_cosine_similarity = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    except Exception as e:
        print(f"Autonomous dynamics failed: {e}")

    try:
        plot_poles(poles, importance, savepath = save_folder)
    except Exception as e:
        print(f"Pole plotting failed: {e}")

    print("\n[main_one_subject summary]")
    print(f"train shape: {train.shape}")
    print(f"R shape: {R.shape}")
    print(f"R_fit shape: {R_fit.shape}")
    print(f"X_fit shape: {X_fit.shape}")
    print(f"Wout shape: {reservoir['Wout'].shape}")
    print(f"residuals shape: {residuals.shape}")

    results = {
       
        "FC_RMSE": FC_rmse,
        "FCC_RMSE" : FCC_rmse,
        "poles_max": np.max(np.real(poles)),
        "CS": FC_cosine_similarity,
        "FCCS": FCC_cosine_similarity,
    }

    return results


if __name__ == "__main__":


    results = main_one_subject(
        folder_ID="merged_resist",
        subject_ID="1009623",
        ridge=1e-8,
        transient=40,
        spectral_radius=0.5,
        N_dynamics = 10,
        Hstd=0.1,
        N=1000,
        tau=1.0,
        reservoir_dt=0.7,
        data_dt=0.7,
        noise_std=1e-8,
        lag=10,
        train_length=350,
        interpolate_input=False,
        seed=None,
        variance_threshold=0.999995,  #0.999995
        filter_type= "dft_lowpass",
        sampling_rate=1 / 0.7,
        lowpass_cutoff=0.1,
        lowpass_order=1,
        gaussian_sigma_samples=None,
    )

    

    #Example 3: No filtering

    
    """results = main_one_subject(
        folder_ID="merged_resist",
        subject_ID="1009623",
        ridge=1e-7,
        transient=20,
        spectral_radius=0.5,
        Hstd=0.1,
        N_dynamics = 1,
        N=300,
        tau=0.7,
        reservoir_dt=0.007,
        data_dt=0.7,
        noise_std = 0.0,
        lag=10,
        train_length=350,
        interpolate_input=True,
        seed=None,
        variance_threshold=0.92,
        filter_type=None,
        sampling_rate=None,
        lowpass_cutoff=None,
        lowpass_order=4,
        gaussian_sigma_samples=None,
    )"""

    print(results)

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt
from scipy.signal import butter, filtfilt, detrend
from scipy.ndimage import gaussian_filter1d
import os


def demean_data(data):
    return data - np.mean(data, axis=0, keepdims=True)


def detrend_data(data):
    return detrend(data, axis=0, type="linear")


def zscore_per_dimension(data):
    scaler = StandardScaler()
    data_z = scaler.fit_transform(data)
    return data_z, scaler


def lowpass_filter_data(data, sampling_rate, cutoff, order=4):
    """
    Zero-phase Butterworth low-pass filter along time axis.
    """
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be > 0.")
    if cutoff <= 0:
        raise ValueError("cutoff must be > 0.")

    nyquist = 0.5 * sampling_rate
    if cutoff >= nyquist:
        raise ValueError(
            f"cutoff must be smaller than Nyquist frequency ({nyquist:.6f} Hz)."
        )

    b, a = butter(order, cutoff / nyquist, btype="low")
    filtered_data = filtfilt(b, a, data, axis=0)
    return filtered_data


def dft_lowpass_filter_data(data, sampling_rate, cutoff):
    """
    Ideal low-pass filter in the Fourier domain.

    Parameters
    ----------
    data : ndarray of shape (T, F)
        Time series data.
    sampling_rate : float
        Sampling rate in Hz.
    cutoff : float
        Cutoff frequency in Hz.

    Returns
    -------
    filtered_data : ndarray of shape (T, F)
    """
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be > 0.")
    if cutoff <= 0:
        raise ValueError("cutoff must be > 0.")

    T = data.shape[0]
    nyquist = 0.5 * sampling_rate
    if cutoff >= nyquist:
        raise ValueError(
            f"cutoff must be smaller than Nyquist frequency ({nyquist:.6f} Hz)."
        )

    freqs = np.fft.rfftfreq(T, d=1.0 / sampling_rate)
    spectrum = np.fft.rfft(data, axis=0)

    mask = freqs <= cutoff
    filtered_spectrum = spectrum * mask[:, None]

    filtered_data = np.fft.irfft(filtered_spectrum, n=T, axis=0)
    return filtered_data


def gaussian_smooth_data(data, sigma_samples):
    if sigma_samples <= 0:
        raise ValueError("sigma_samples must be > 0.")
    return gaussian_filter1d(data, sigma=sigma_samples, axis=0, mode="nearest")


def read_data(folder_ID="merged_resist", subject_ID="1009623"):
    df = pd.read_csv(f"{folder_ID}/{subject_ID}.csv")
    labels = df["label_name"].copy()
    df = df.drop(columns="label_name")

    data = df.to_numpy()
    data = np.transpose(data, (1, 0))  # (time, features)

    print("\n[read_data]")
    print(f"Loaded dataframe shape (without labels): {df.shape}")
    print(f"Transposed data shape: {data.shape}")
    print(f"Labels shape: {labels.shape}")

    return data, labels


def fit_PCA(data, variance_threshold=0.92):
    print("\n[fit_PCA]")
    print(f"Input data shape: {data.shape}")

    pca = PCA(n_components=variance_threshold, svd_solver="full")
    PCAed_data = pca.fit_transform(data)

    print(f"PCA output shape: {PCAed_data.shape}")
    print(f"Number of retained components: {pca.n_components_}")
    print(f"Explained variance ratio shape: {pca.explained_variance_ratio_.shape}")
    print(f"Cumulative explained variance: {np.sum(pca.explained_variance_ratio_):.6f}")

    return PCAed_data, pca


def evaluate_explained_variance(X, save_folder):
    print("\n[evaluate_explained_variance]")
    print(f"Input shape for variance evaluation: {X.shape}")

    pca = PCA()
    pca.fit(X)

    output_path = os.path.join(save_folder, "knee.png")

    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    components = np.arange(1, len(explained_variance_ratio) + 1)

    print(f"Full PCA number of components: {len(explained_variance_ratio)}")
    print(f"Final cumulative explained variance: {cumulative_variance[-1]:.6f}")

    plt.figure(figsize=(8, 5))
    plt.plot(
        components,
        explained_variance_ratio,
        marker="o",
        linestyle="--",
        color="b",
        label="Individual Explained Variance",
    )
    plt.bar(components, explained_variance_ratio, alpha=0.5, align="center")
    plt.step(
        components,
        cumulative_variance,
        where="mid",
        color="r",
        label="Cumulative Explained Variance",
    )

    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance Ratio")
    plt.title("PCA Explained Variance vs Component")
    plt.xticks(components)
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()


def read_and_preprocess_data(
    folder_ID="merged_resist",
    subject_ID="1009623",
    variance_threshold=0.92,
    filter_type=None,
    sampling_rate=None,
    lowpass_cutoff=None,
    lowpass_order=4,
    gaussian_sigma_samples=None,
):
    """
    Pipeline:
        1. read raw data
        2. demean each feature
        3. detrend each feature
        4. optionally filter
        5. PCA
        6. z-score each retained PC dimension

    filter_type options:
        None
        "lowpass"      -> Butterworth
        "dft_lowpass"  -> ideal Fourier-domain cutoff
        "gaussian"
    """
    raw_data, labels = read_data(folder_ID, subject_ID)
    save_folder = os.path.join("results", subject_ID)
    os.makedirs(save_folder, exist_ok=True)

    print("\n[read_and_preprocess_data]")
    print(f"Raw data shape: {raw_data.shape}")

    data = demean_data(raw_data)
    print("\n[demean]")
    print(f"Data shape after demeaning: {data.shape}")
    print(f"Mean after demeaning (first 5 features): {np.mean(data, axis=0)[:5]}")

    data = detrend_data(data)
    print("\n[detrend]")
    print(f"Data shape after detrending: {data.shape}")

    if filter_type is None:
        print("\n[filter]")
        print("No temporal filter applied.")

    elif filter_type == "lowpass":
        if sampling_rate is None:
            raise ValueError("sampling_rate must be provided when filter_type='lowpass'.")
        if lowpass_cutoff is None:
            raise ValueError("lowpass_cutoff must be provided when filter_type='lowpass'.")

        print("\n[lowpass_filter_butterworth]")
        print(
            f"Applying Butterworth low-pass filter with cutoff={lowpass_cutoff} Hz, "
            f"sampling_rate={sampling_rate} Hz, order={lowpass_order}"
        )

        data = lowpass_filter_data(
            data,
            sampling_rate=sampling_rate,
            cutoff=lowpass_cutoff,
            order=lowpass_order,
        )
        print(f"Data shape after Butterworth low-pass filter: {data.shape}")

    elif filter_type == "dft_lowpass":
        if sampling_rate is None:
            raise ValueError("sampling_rate must be provided when filter_type='dft_lowpass'.")
        if lowpass_cutoff is None:
            raise ValueError("lowpass_cutoff must be provided when filter_type='dft_lowpass'.")

        print("\n[lowpass_filter_dft]")
        print(
            f"Applying DFT low-pass filter with cutoff={lowpass_cutoff} Hz, "
            f"sampling_rate={sampling_rate} Hz"
        )

        data = dft_lowpass_filter_data(
            data,
            sampling_rate=sampling_rate,
            cutoff=lowpass_cutoff,
        )
        print(f"Data shape after DFT low-pass filter: {data.shape}")

    elif filter_type == "gaussian":
        if gaussian_sigma_samples is None:
            raise ValueError(
                "gaussian_sigma_samples must be provided when filter_type='gaussian'."
            )

        print("\n[gaussian_filter]")
        print(f"Applying Gaussian smoothing with sigma={gaussian_sigma_samples} samples")

        data = gaussian_smooth_data(
            data,
            sigma_samples=gaussian_sigma_samples,
        )
        print(f"Data shape after Gaussian smoothing: {data.shape}")

    else:
        raise ValueError(
            "filter_type must be one of: None, 'lowpass', 'dft_lowpass', 'gaussian'."
        )

    processed_data = data.copy()

    p_data, pca = fit_PCA(processed_data, variance_threshold=variance_threshold)
    p_data_z, pc_scaler = zscore_per_dimension(p_data)

    print("\n[zscore_after_pca]")
    print(f"PCA data shape before z-scoring: {p_data.shape}")
    print(f"PCA-zscored data shape: {p_data_z.shape}")
    print(f"PCA-zscored mean (first 5 dims): {np.mean(p_data_z, axis=0)[:5]}")
    print(f"PCA-zscored std  (first 5 dims): {np.std(p_data_z, axis=0)[:5]}")

    evaluate_explained_variance(processed_data, save_folder)

    print("\n[summary]")
    print(f"Raw data shape: {raw_data.shape}")
    print(f"Processed data shape: {processed_data.shape}")
    print(f"PCA data shape: {p_data.shape}")
    print(f"Z-scored PCA data shape: {p_data_z.shape}")
    print(f"Labels length: {len(labels)}")
    print(f"Retained PCA components: {pca.n_components_}")
    print(f"Retained variance: {np.sum(pca.explained_variance_ratio_):.6f}")

    plt.figure()
    plt.plot(p_data_z[:, 0])
    plt.title("Example Z-scored Dimension after PCA")
    plt.xlabel("Time")
    plt.ylabel("PC1 (z-scored)")
    plt.savefig(os.path.join(save_folder, "pca.png"))
    plt.close()

    return raw_data, processed_data, p_data, p_data_z, labels, pca, pc_scaler


if __name__ == "__main__":
    folder_ID = "merged_resist"
    subject_ID = "1009623"
    variance_threshold = 0.92

    raw_data, processed_data, p_data, p_data_z, labels, pca, pc_scaler = read_and_preprocess_data(
        folder_ID=folder_ID,
        subject_ID=subject_ID,
        variance_threshold=variance_threshold,
        filter_type="dft_lowpass",      # None, "lowpass", "dft_lowpass", or "gaussian"
        sampling_rate=1 / 0.7,
        lowpass_cutoff=0.1,
        lowpass_order=4,                # used only for Butterworth
        gaussian_sigma_samples=1.0,     # used only for Gaussian
    )

    print("\n[main]")
    print("Preprocessing completed successfully.")
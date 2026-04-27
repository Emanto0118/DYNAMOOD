import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.ndimage import gaussian_filter1d
import os


def lowpass_filter_data(data, sampling_rate, cutoff, order=4):
    """
    Apply a zero-phase Butterworth low-pass filter along the time axis.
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


def gaussian_smooth_data(data, sigma_samples):
    """
    Apply Gaussian smoothing along the time axis.

    Parameters
    ----------
    data : ndarray of shape (T, F)
        Time series data.
    sigma_samples : float
        Gaussian sigma in units of samples.

    Returns
    -------
    smoothed_data : ndarray of shape (T, F)
        Smoothed data.
    """
    if sigma_samples <= 0:
        raise ValueError("sigma_samples must be > 0.")

    return gaussian_filter1d(data, sigma=sigma_samples, axis=0, mode="nearest")


def read_data(folder_ID="merged_resist", subject_ID="1009623"):
    df = pd.read_csv(f"{folder_ID}/{subject_ID}.csv")
    labels = df["label_name"].copy()
    df = df.drop(columns="label_name")

    data = df.to_numpy()
    data = np.transpose(data, (1, 0))  # shape: (time, features)

    print("\n[read_data]")
    print(f"Loaded dataframe shape (without labels): {df.shape}")
    print(f"Transposed data shape: {data.shape}")
    print(f"Labels shape: {labels.shape}")

    return data, labels


def fit_PCA(data, variance_threshold=0.92):
    """
    data expected shape: (n_samples, n_features)
    """
    print("\n[fit_PCA]")
    print(f"Input data shape: {data.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)

    print(f"Z-scored data shape: {X_scaled.shape}")
    print(f"Z-scored data mean (first 5 features): {np.mean(X_scaled, axis=0)[:5]}")
    print(f"Z-scored data std  (first 5 features): {np.std(X_scaled, axis=0)[:5]}")

    pca = PCA(n_components=variance_threshold, svd_solver='full')
    PCAed_data = pca.fit_transform(X_scaled)

    print(f"PCA output shape: {PCAed_data.shape}")
    print(f"Number of retained components: {pca.n_components_}")
    print(f"Explained variance ratio shape: {pca.explained_variance_ratio_.shape}")
    print(f"Cumulative explained variance: {np.sum(pca.explained_variance_ratio_):.6f}")

    return PCAed_data, pca, scaler, X_scaled


def evaluate_explained_variance(X, save_folder):
    """
    X should already be in the representation you want to analyze.
    Usually this should be the z-scored data if PCA is performed after scaling.
    """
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
        marker='o',
        linestyle='--',
        color='b',
        label='Individual Explained Variance'
    )
    plt.bar(components, explained_variance_ratio, alpha=0.5, align='center')
    plt.step(
        components,
        cumulative_variance,
        where='mid',
        color='r',
        label='Cumulative Explained Variance'
    )

    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('PCA Explained Variance vs Component')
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
    Read and preprocess data, with optional filtering before scaling/PCA.

    Parameters
    ----------
    filter_type : {None, "lowpass", "gaussian"}
        Type of preprocessing filter to apply before scaling/PCA.
    sampling_rate : float or None
        Sampling rate in Hz, needed for Butterworth low-pass.
    lowpass_cutoff : float or None
        Low-pass cutoff in Hz, needed for Butterworth low-pass.
    lowpass_order : int
        Butterworth filter order.
    gaussian_sigma_samples : float or None
        Gaussian smoothing sigma in units of samples.
    """
    data, labels = read_data(folder_ID, subject_ID)
    save_folder = os.path.join("results", subject_ID)
    os.makedirs(save_folder, exist_ok=True)

    print("\n[read_and_preprocess_data]")
    print(f"Raw data shape before preprocessing: {data.shape}")

    if filter_type is None:
        print("\n[filter]")
        print("No temporal filter applied.")

    elif filter_type == "lowpass":
        if sampling_rate is None:
            raise ValueError("sampling_rate must be provided when filter_type='lowpass'.")
        if lowpass_cutoff is None:
            raise ValueError("lowpass_cutoff must be provided when filter_type='lowpass'.")

        print("\n[lowpass_filter]")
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

        print(f"Data shape after low-pass filter: {data.shape}")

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
            "filter_type must be one of: None, 'lowpass', 'gaussian'."
        )

    p_data, pca, scaler, X_scaled = fit_PCA(data, variance_threshold=variance_threshold)

    evaluate_explained_variance(X_scaled, save_folder)

    print("\n[summary]")
    print(f"Raw/filtered data shape: {data.shape}")
    print(f"Scaled data shape: {X_scaled.shape}")
    print(f"PCA data shape: {p_data.shape}")
    print(f"Labels length: {len(labels)}")
    print(f"Retained PCA components: {pca.n_components_}")
    print(f"Retained variance: {np.sum(pca.explained_variance_ratio_):.6f}")

    plt.figure()
    plt.plot(p_data[:, 0])
    plt.title("Example Dimension after PCA")
    plt.xlabel("Time")
    plt.ylabel("PC1")
    plt.savefig(os.path.join(save_folder, "pca.png"))
    plt.close()

    return data, X_scaled, p_data, labels, pca, scaler


if __name__ == "__main__":
    folder_ID = "merged_resist"
    subject_ID = "1009623"
    variance_threshold = 0.92

    data, X_scaled, p_data, labels, pca, scaler = read_and_preprocess_data(
        folder_ID=folder_ID,
        subject_ID=subject_ID,
        variance_threshold=variance_threshold,
        filter_type="gaussian",         # None, "lowpass", or "gaussian"
        sampling_rate=1 / 0.7,          # used only for "lowpass"
        lowpass_cutoff=0.1,             # used only for "lowpass"
        lowpass_order=4,                # used only for "lowpass"
        gaussian_sigma_samples=1.0,     # used only for "gaussian"
    )

    print("\n[main]")
    print("Preprocessing completed successfully.")
import os
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt
from scipy.signal import detrend


def read_data(folder_ID="merged_resist", subject_ID="1009623"):
    df = pd.read_csv(f"{folder_ID}/{subject_ID}.csv")
    labels = df["label_name"].copy()
    df.drop(columns="label_name", inplace=True)
    data = df.to_numpy()
    return np.transpose(data, (1, 0)), labels


def preprocess_data(data, demean_and_detrend=False):
    """
    Optionally demean and detrend each feature across time.

    Parameters
    ----------
    data : ndarray, shape (T, F)
    demean_and_detrend : bool, default=False

    Returns
    -------
    data_out : ndarray, shape (T, F)
    """
    data_out = data.copy()

    if demean_and_detrend:
        data_out = data_out - np.mean(data_out, axis=0, keepdims=True)
        data_out = detrend(data_out, axis=0, type="linear")

    return data_out


def fit_PCA(data):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)
    variance_threshold = 0.92
    pca = PCA(n_components=variance_threshold, svd_solver="full")
    PCAed_data = pca.fit_transform(X_scaled)
    return PCAed_data, pca, scaler


def evaluate_explained_variance(X):
    pca = PCA()
    pca.fit(X)

    explained_variance_ratio = pca.explained_variance_ratio_
    components = np.arange(1, len(explained_variance_ratio) + 1)

    os.makedirs("results", exist_ok=True)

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
        np.cumsum(explained_variance_ratio),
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
    plt.savefig("results/knee.png")
    plt.close()


def read_and_preprocess_data(
    folder_ID="merged_resist",
    subject_ID="1009623",
    demean_and_detrend=False,
):
    os.makedirs("results", exist_ok=True)

    data, labels = read_data(folder_ID, subject_ID)
    data_pre = preprocess_data(data, demean_and_detrend=demean_and_detrend)

    p_data, pca, scaler = fit_PCA(data_pre)
    evaluate_explained_variance(data_pre)

    print(p_data.shape)

    plt.figure()
    plt.plot(p_data[:, 0])
    plt.title("Example Dimension after PCA")
    plt.xlabel("Time")
    plt.ylabel("BOLD")
    plt.savefig("results/example.png")
    plt.close()

    return data, data_pre, p_data, labels, pca, scaler
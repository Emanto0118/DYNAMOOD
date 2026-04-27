import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt



def read_data(folder_ID = "merged_resist", subject_ID = "1009623"):
    df = pd.read_csv(f"{folder_ID}/{subject_ID}.csv")
    labels = df["label_name"].copy()
    df.drop(columns = "label_name", inplace = True)
    data = df.to_numpy()
    return np.transpose(data, (1, 0)), labels


def fit_PCA(data):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)
    variance_threshold = 0.92
    pca = PCA(n_components=variance_threshold, svd_solver='full')
    PCAed_data = pca.fit_transform(X_scaled)
    return PCAed_data, pca


def evaluate_explained_variance(X):

    # Perform PCA
    pca = PCA()
    pca.fit(X)

    # Get explained variance ratio
    explained_variance_ratio = pca.explained_variance_ratio_

    # Create component indices (1-based for readability)
    components = np.arange(1, len(explained_variance_ratio) + 1)

    # Plot explained variance
    plt.figure(figsize=(8, 5))
    plt.plot(components, explained_variance_ratio, marker='o', linestyle='--', color='b', label='Individual Explained Variance')
    plt.bar(components, explained_variance_ratio, alpha=0.5, align='center')

    # Plot cumulative explained variance
    plt.step(components, np.cumsum(explained_variance_ratio), where='mid', color='r', label='Cumulative Explained Variance')

    # Labels and title
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('PCA Explained Variance vs Component')
    plt.xticks(components)
    plt.legend()
    plt.grid(True)
    plt.savefig("results/knee.png")
    plt.close()

def read_and_preprocess_data(folder_ID = "merged_resist", subject_ID = "1009623"):

    data, labels = read_data(folder_ID, subject_ID)
    p_data, pca = fit_PCA(data)
    evaluate_explained_variance(data)
    print(p_data.shape)
    plt.plot(p_data[:, 0])
    plt.title("Example Dimension after PCA")
    plt.xlabel("Time")
    plt.ylabel("BOLD")
    plt.savefig("results/example.png")
    plt.close()

    return data, p_data, labels, pca
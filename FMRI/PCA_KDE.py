import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA


def _to_1d_importance(importance, n_poles):
    imp = np.asarray(importance, dtype=float)

    if imp.ndim == 1:
        if imp.shape[0] != n_poles:
            raise ValueError(
                f"1D importance has length {imp.shape[0]}, expected {n_poles}."
            )
        w = imp

    elif imp.ndim == 2:
        if imp.shape[0] == n_poles:
            w = np.mean(np.abs(imp), axis=1)
        elif imp.shape[1] == n_poles:
            w = np.mean(np.abs(imp), axis=0)
        else:
            raise ValueError(
                f"2D importance shape {imp.shape} incompatible with n_poles={n_poles}."
            )
    else:
        raise ValueError(f"Unsupported importance ndim={imp.ndim}.")

    return np.abs(w)


def prepare_weighted_poles(
    poles,
    importance,
    dt=0.7,
    min_importance=0.1,
    pole_space="continuous",
):
    poles = np.asarray(poles).ravel().astype(complex)
    w = _to_1d_importance(importance, len(poles))

    mask = np.isfinite(np.real(poles)) & np.isfinite(np.imag(poles)) & np.isfinite(w)
    poles = poles[mask]
    w = w[mask]

    if len(poles) == 0:
        raise ValueError("No valid poles after finite filtering.")

    if min_importance is not None:
        keep = w >= float(min_importance)
        poles = poles[keep]
        w = w[keep]

    if len(poles) == 0:
        raise ValueError("No poles left after min_importance filtering.")

    if pole_space == "continuous":
        poles = np.log(poles) / dt
    elif pole_space == "discrete":
        pass
    else:
        raise ValueError("pole_space must be 'continuous' or 'discrete'")

    mask = np.isfinite(np.real(poles)) & np.isfinite(np.imag(poles)) & np.isfinite(w)
    poles = poles[mask]
    w = w[mask]

    if len(poles) == 0:
        raise ValueError("No valid poles after pole-space conversion.")

    if np.sum(w) <= 0:
        w = np.ones_like(w) / len(w)
    else:
        w = w / np.sum(w)

    pts = np.column_stack([np.real(poles), np.imag(poles)])
    return pts, w


def load_refit_payload(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def collect_top_run_poles(
    subject_payload,
    dt=0.7,
    min_importance=0.1,
    pole_space="continuous",
    symmetrize=False,
):
    top_runs = subject_payload.get("top_runs", [])
    if len(top_runs) == 0:
        raise ValueError("No top_runs found in payload.")

    all_points = []
    all_weights = []

    for run in top_runs:
        pts, w = prepare_weighted_poles(
            poles=run["poles"],
            importance=run["importance"],
            dt=dt,
            min_importance=min_importance,
            pole_space=pole_space,
        )
        all_points.append(pts)
        all_weights.append(w)

    points = np.vstack(all_points)
    weights = np.concatenate(all_weights)

    weights = np.asarray(weights, dtype=float)
    weights = np.clip(weights, 0.0, None)
    if np.sum(weights) <= 0:
        weights = np.ones_like(weights) / len(weights)
    else:
        weights = weights / np.sum(weights)

    if symmetrize:
        mirrored = points.copy()
        mirrored[:, 1] *= -1.0
        points = np.vstack([points, mirrored])
        weights = np.concatenate([weights, weights])
        weights = weights / np.sum(weights)

    return points, weights


def compute_global_bounds(
    refit_root="results_HP_refit",
    folder_ID="merged_resist",
    payload_filename="refit_top10_analysis.pkl",
    min_importance=0.1,
    pole_space="continuous",
    symmetrize=False,
    pad_frac=0.08,
):
    suffix = f"_{folder_ID}"

    xs = []
    ys = []

    for entry in sorted(os.listdir(refit_root)):
        full_dir = os.path.join(refit_root, entry)
        if not os.path.isdir(full_dir):
            continue
        if not entry.endswith(suffix):
            continue

        payload_path = os.path.join(full_dir, payload_filename)
        if not os.path.exists(payload_path):
            continue

        try:
            payload = load_refit_payload(payload_path)
            dt = payload["used_hyperparameters"]["dt"]

            points, _ = collect_top_run_poles(
                subject_payload=payload,
                dt=dt,
                min_importance=min_importance,
                pole_space=pole_space,
                symmetrize=symmetrize,
            )
            xs.append(points[:, 0])
            ys.append(points[:, 1])
        except Exception as e:
            print(f"[skip bounds] {entry}: {e}")

    if len(xs) == 0:
        raise ValueError("No valid subjects found for computing global bounds.")

    x = np.concatenate(xs)
    y = np.concatenate(ys)

    x_range = max(1e-12, x.max() - x.min())
    y_range = max(1e-12, y.max() - y.min())

    xpad = pad_frac * x_range
    ypad = pad_frac * y_range

    xmin, xmax = x.min() - xpad, x.max() + xpad
    ymin, ymax = y.min() - ypad, y.max() + ypad

    return xmin, xmax, ymin, ymax


def compute_kde_on_fixed_grid(points, weights, xgrid, ygrid, bw_method="scott"):
    kde = gaussian_kde(
        np.vstack([points[:, 0], points[:, 1]]),
        weights=weights,
        bw_method=bw_method,
    )

    xx, yy = np.meshgrid(xgrid, ygrid)
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    return zz


def build_subject_kde_matrix(
    refit_root="results_HP_refit",
    folder_ID="merged_resist",
    payload_filename="refit_top10_analysis.pkl",
    min_importance=0.1,
    pole_space="continuous",
    symmetrize=False,
    bw_method="scott",
    gridsize=100,
):
    xmin, xmax, ymin, ymax = compute_global_bounds(
        refit_root=refit_root,
        folder_ID=folder_ID,
        payload_filename=payload_filename,
        min_importance=min_importance,
        pole_space=pole_space,
        symmetrize=symmetrize,
    )

    xgrid = np.linspace(xmin, xmax, gridsize)
    ygrid = np.linspace(ymin, ymax, gridsize)

    suffix = f"_{folder_ID}"
    subject_ids = []
    kde_vectors = []

    for entry in sorted(os.listdir(refit_root)):
        full_dir = os.path.join(refit_root, entry)
        if not os.path.isdir(full_dir):
            continue
        if not entry.endswith(suffix):
            continue

        payload_path = os.path.join(full_dir, payload_filename)
        if not os.path.exists(payload_path):
            continue

        subject_id = entry[: -len(suffix)]

        try:
            payload = load_refit_payload(payload_path)
            dt = payload["used_hyperparameters"]["dt"]

            points, weights = collect_top_run_poles(
                subject_payload=payload,
                dt=dt,
                min_importance=min_importance,
                pole_space=pole_space,
                symmetrize=symmetrize,
            )

            zz = compute_kde_on_fixed_grid(
                points=points,
                weights=weights,
                xgrid=xgrid,
                ygrid=ygrid,
                bw_method=bw_method,
            )

            kde_vectors.append(zz.ravel())
            subject_ids.append(subject_id)

        except Exception as e:
            print(f"[skip matrix] {subject_id}: {e}")

    if len(kde_vectors) == 0:
        raise ValueError("No valid KDE maps built.")

    X = np.vstack(kde_vectors)
    return subject_ids, X, xgrid, ygrid


def run_pca_on_kde_maps(
    refit_root="results_HP_refit",
    folder_ID="merged_resist",
    payload_filename="refit_top10_analysis.pkl",
    min_importance=0.1,
    pole_space="continuous",
    symmetrize=False,
    bw_method="scott",
    gridsize=100,
    n_components=3,
    output_dir="results_HP_refit_pca",
):
    os.makedirs(output_dir, exist_ok=True)

    subject_ids, X, xgrid, ygrid = build_subject_kde_matrix(
        refit_root=refit_root,
        folder_ID=folder_ID,
        payload_filename=payload_filename,
        min_importance=min_importance,
        pole_space=pole_space,
        symmetrize=symmetrize,
        bw_method=bw_method,
        gridsize=gridsize,
    )

    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X)

    print("Explained variance ratio:", pca.explained_variance_ratio_)

    # Save scores csv
    csv_path = os.path.join(output_dir, f"kde_pca_scores_{folder_ID}.csv")
    with open(csv_path, "w") as f:
        header = "subject_id," + ",".join([f"PC{i+1}" for i in range(scores.shape[1])])
        f.write(header + "\n")
        for sid, row in zip(subject_ids, scores):
            f.write(sid + "," + ",".join(map(str, row)) + "\n")

    # PC1 vs PC2
    if scores.shape[1] >= 2:
        plt.figure(figsize=(7, 6))
        plt.scatter(scores[:, 0], scores[:, 1])
        for sid, x, y in zip(subject_ids, scores[:, 0], scores[:, 1]):
            plt.annotate(sid, (x, y), fontsize=7, alpha=0.8)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("PCA of KDE maps: PC1 vs PC2")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"kde_pca_PC1_PC2_{folder_ID}.png"), dpi=300)
        plt.close()

    # PC1 vs PC3
    if scores.shape[1] >= 3:
        plt.figure(figsize=(7, 6))
        plt.scatter(scores[:, 0], scores[:, 2])
        for sid, x, y in zip(subject_ids, scores[:, 0], scores[:, 2]):
            plt.annotate(sid, (x, y), fontsize=7, alpha=0.8)
        plt.xlabel("PC1")
        plt.ylabel("PC3")
        plt.title("PCA of KDE maps: PC1 vs PC3")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"kde_pca_PC1_PC3_{folder_ID}.png"), dpi=300)
        plt.close()

        plt.figure(figsize=(7, 6))
        plt.scatter(scores[:, 1], scores[:, 2])
        for sid, x, y in zip(subject_ids, scores[:, 1], scores[:, 2]):
            plt.annotate(sid, (x, y), fontsize=7, alpha=0.8)
        plt.xlabel("PC2")
        plt.ylabel("PC3")
        plt.title("PCA of KDE maps: PC2 vs PC3")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"kde_pca_PC2_PC3_{folder_ID}.png"), dpi=300)
        plt.close()

        # 3D scatter
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(scores[:, 0], scores[:, 1], scores[:, 2])
        for sid, x, y, z in zip(subject_ids, scores[:, 0], scores[:, 1], scores[:, 2]):
            ax.text(x, y, z, sid, fontsize=7)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_zlabel("PC3")
        ax.set_title("PCA of KDE maps: PC1-PC2-PC3")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"kde_pca_3D_{folder_ID}.png"), dpi=300)
        plt.close()

    # Save first 3 PCA components back as images
    n_show = min(3, pca.components_.shape[0])
    for i in range(n_show):
        comp_img = pca.components_[i].reshape(len(ygrid), len(xgrid))
        plt.figure(figsize=(7, 6))
        plt.imshow(
            comp_img,
            origin="lower",
            extent=[xgrid[0], xgrid[-1], ygrid[0], ygrid[-1]],
            aspect="auto",
            cmap="coolwarm",
        )
        plt.colorbar(label=f"PC{i+1} loading")
        plt.xlabel("Real part")
        plt.ylabel("Imaginary part")
        plt.title(f"PCA component {i+1} of KDE maps")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"kde_pca_component_{i+1}_{folder_ID}.png"), dpi=300)
        plt.close()

    payload = {
        "subject_ids": subject_ids,
        "scores": scores,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "components": pca.components_,
        "xgrid": xgrid,
        "ygrid": ygrid,
        "min_importance": min_importance,
        "pole_space": pole_space,
        "symmetrize": symmetrize,
        "bw_method": bw_method,
        "gridsize": gridsize,
    }

    pkl_path = os.path.join(output_dir, f"kde_pca_{folder_ID}.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved PCA results to: {pkl_path}")
    print(f"Saved score table to: {csv_path}")

    return payload


if __name__ == "__main__":
    run_pca_on_kde_maps(
        refit_root="results_HP_refit",
        folder_ID="merged_resist",
        payload_filename="refit_top10_analysis.pkl",
        min_importance=0.1,
        pole_space="continuous",
        symmetrize=False,
        bw_method="scott",
        gridsize=100,
        n_components=3,
        output_dir="results_HP_refit_pca",
    )
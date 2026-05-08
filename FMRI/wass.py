import numpy as np
from scipy.optimize import linprog
from itertools import combinations


def _importance_to_1d(importance, n_poles):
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
        raise ValueError("importance must be 1D or 2D")

    w = np.abs(w)
    return w


def prepare_weighted_poles(
    poles,
    importance,
    dt=0.7,
    pole_space="continuous",
    top_k=40,
    stable_only=False,
):
    """
    Convert poles + importance into a weighted point cloud in R^2.

    pole_space:
        - "discrete"    : use lambda directly
        - "continuous"  : use log(lambda)/dt
    """
    poles = np.asarray(poles).ravel().astype(complex)
    w = _importance_to_1d(importance, len(poles))

    mask = np.isfinite(np.real(poles)) & np.isfinite(np.imag(poles)) & np.isfinite(w)
    poles = poles[mask]
    w = w[mask]

    if stable_only:
        poles = poles[np.abs(poles) < 1.0]
        w = w[np.abs(poles) < 1.0]

    if len(poles) == 0:
        raise ValueError("No valid poles after filtering.")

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
        raise ValueError("No valid poles after conversion.")

    order = np.argsort(w)[::-1]
    if top_k is not None:
        order = order[:top_k]

    poles = poles[order]
    w = w[order]

    w = w / np.sum(w)

    pts = np.column_stack([np.real(poles), np.imag(poles)])
    return pts, w


def weighted_wasserstein_2d(points1, weights1, points2, weights2):
    """
    Exact discrete 2D Wasserstein distance via linear programming.

    points1 : (n1, 2)
    weights1: (n1,)
    points2 : (n2, 2)
    weights2: (n2,)
    """
    points1 = np.asarray(points1, dtype=float)
    points2 = np.asarray(points2, dtype=float)
    weights1 = np.asarray(weights1, dtype=float)
    weights2 = np.asarray(weights2, dtype=float)

    n1 = len(weights1)
    n2 = len(weights2)

    if not np.isclose(np.sum(weights1), 1.0):
        weights1 = weights1 / np.sum(weights1)
    if not np.isclose(np.sum(weights2), 1.0):
        weights2 = weights2 / np.sum(weights2)

    C = np.linalg.norm(points1[:, None, :] - points2[None, :, :], axis=2)
    c = C.ravel()

    A_eq = []
    b_eq = []

    # row sums
    for i in range(n1):
        row = np.zeros(n1 * n2)
        row[i * n2:(i + 1) * n2] = 1.0
        A_eq.append(row)
        b_eq.append(weights1[i])

    # col sums
    for j in range(n2):
        col = np.zeros(n1 * n2)
        col[j::n2] = 1.0
        A_eq.append(col)
        b_eq.append(weights2[j])

    A_eq = np.asarray(A_eq)
    b_eq = np.asarray(b_eq)

    bounds = [(0.0, None)] * (n1 * n2)

    res = linprog(
        c,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not res.success:
        raise RuntimeError(f"Wasserstein LP failed: {res.message}")

    return float(res.fun)


def pole_coherence_distribution(
    run_results,
    dt=0.7,
    pole_space="continuous",
    top_k_poles=40,
    stable_only=False,
):
    """
    Compute all pairwise weighted Wasserstein distances among repeated runs.

    run_results : list of dicts
        Each dict must contain "poles" and "importance".

    Returns
    -------
    distances : list of float
    """
    prepared = []

    for r in run_results:
        pts, w = prepare_weighted_poles(
            poles=r["poles"],
            importance=r["importance"],
            dt=dt,
            pole_space=pole_space,
            top_k=top_k_poles,
            stable_only=stable_only,
        )
        prepared.append((pts, w))

    distances = []
    for i, j in combinations(range(len(prepared)), 2):
        pts1, w1 = prepared[i]
        pts2, w2 = prepared[j]
        d = weighted_wasserstein_2d(pts1, w1, pts2, w2)
        distances.append(d)

    return distances
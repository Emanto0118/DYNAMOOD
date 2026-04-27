import numpy as np
import pickle
from pathlib import Path


def save_mvou_matrix(params):
    """
    Generate a random stable MVOU drift matrix M and save it to disk.

    Conditions:
    - diagonal entries are fixed to -1
    - at least one eigenvalue must be complex
    - all eigenvalues must have strictly negative real part

    Parameters
    ----------
    params : dict
        Must contain:
        - "sys_dim"
        - "radius"
        - "tau"
        - "filename"
        Optional:
        - "seed"

    Returns
    -------
    None
    """
    rng = np.random.default_rng(params.get("seed", None))

    sys_dim = params["sys_dim"]
    radius = params["radius"]
    filename = params["filename"]

    while True:
        M = radius * rng.standard_normal((sys_dim, sys_dim)) / np.sqrt(sys_dim)
        np.fill_diagonal(M, -1.0)

        E = np.linalg.eigvals(M)

        has_complex = not np.all(np.isreal(E))
        stable = np.all(np.real(E) < 0.0)

        if has_complex and stable:
            break

    with open(filename, "wb") as f:
        pickle.dump(M, f)



def load_mvou_matrix(params):
    """
    Load an MVOU drift matrix and compute its stationary covariance.

    Parameters
    ----------
    params : dict
        Must contain:
        - "filename"
        - "sys_dim"
        - "tau"
        - "temperature"

    Returns
    -------
    M : ndarray, shape (P, P)
        Raw drift matrix before tau scaling
    s : ndarray, shape (P,)
        Per-dimension noise amplitudes
    V : ndarray, shape (P, P)
        Right eigenvectors
    W : ndarray, shape (P, P)
        Left eigenvectors, normalized biorthogonally
    E : ndarray, shape (P,)
        Eigenvalues of A = M / tau
    Sigma_infty : ndarray, shape (P, P)
        Stationary covariance matrix
    """
    filename = params["filename"]
    sys_dim = params["sys_dim"]
    tau = params["tau"]
    temperature = params["temperature"]

    if not Path(filename).is_file():
        raise FileNotFoundError(f"File not found: {filename}")

    with open(filename, "rb") as f:
        M = pickle.load(f)

    A = M / tau

    E, V = np.linalg.eig(A)

    # Left eigenvectors from inverse of V
    W = np.linalg.inv(V).T

    # Normalize so W^T V = I
    NF = W.T @ V
    W = W @ np.linalg.inv(NF.T)

    s = np.sqrt(temperature) * np.ones(sys_dim)

    Sigma_infty = np.zeros((sys_dim, sys_dim), dtype=float)
    D = np.diag((s ** 2) / tau)

    for n in range(sys_dim):
        v_n = V[:, n:n+1]
        w_n = W[:, n:n+1]

        for m in range(sys_dim):
            v_m = V[:, m:m+1]
            w_m = W[:, m:m+1]

            eigenvalue_contr = E[n] + np.conj(E[m])

            scalar = (w_n.conj().T @ D @ w_m).item()
            term = (1.0 / eigenvalue_contr) * v_n @ np.array([[scalar]]) @ v_m.conj().T

            Sigma_infty -= np.real(term)

    return M, s, V, W, E, Sigma_infty


def mvou_dynamics(transient, life, params):
    """
    Simulate an MVOU process using Euler-Maruyama integration.

    Parameters
    ----------
    transient : float
        Warm-up duration
    life : float
        Main simulation duration
    params : dict
        Must contain:
        - "filename"
        - "sys_dim"
        - "tau"
        - "temperature"
        - "dt"
        Optional:
        - "seed"

    Returns
    -------
    time_final : ndarray, shape (T,)
    X_final : ndarray, shape (sys_dim, T)
    params : dict
        Updated params with loaded objects and final state
    """
    rng = np.random.default_rng(params.get("seed", None))

    M, s, V, W, E, Sigma_infty = load_mvou_matrix(params)

    params = dict(params)
    params["Covariance"] = Sigma_infty
    params["values"] = E
    params["vectors_right"] = V
    params["vectors_left"] = W
    params["M"] = M
    params["s"] = s
    params["x"] = np.zeros((params["sys_dim"],), dtype=float)
    params["t"] = 0.0

    X_final = None
    time_final = None

    lifetimes = [transient, life]

    for phase_num, lifetime in enumerate(lifetimes):
        time = np.arange(params["t"], params["t"] + lifetime + params["dt"], params["dt"])
        time_length = len(time)

        X = np.zeros((params["sys_dim"], time_length), dtype=float)
        X[:, 0] = params["x"]

        dW = rng.standard_normal((params["sys_dim"], time_length - 1)) * np.sqrt(params["dt"])
        dW = (np.diag(s / params["tau"]) @ dW)

        for i in range(time_length - 1):
            X[:, i + 1] = (
                (M @ X[:, i] / params["tau"]) * params["dt"]
                + dW[:, i]
                + X[:, i]
            )

        params["x"] = X[:, -1].copy()
        params["t"] = time[-1]

        if phase_num == len(lifetimes) - 1:
            X_final = X
            time_final = time.copy()
            time_final -= time_final[0]
            params["t"] -= time_final[0]

    return time_final, X_final, params


if __name__ == "__main__":
    params = {
        "sys_dim": 8,
        "radius": 0.9,
        "tau": 2.0,
        "temperature": 1.0,
        "dt": 0.01,
        "filename": "mvou_matrix.pkl",
        "seed": 42,
    }

    save_mvou_matrix(params)
    t, X, out = mvou_dynamics(transient=10.0, life=50.0, params=params)

    print("Matrix shape:", out["M"].shape)
    print("Eigenvalues of A = M/tau:")
    print(out["values"])
    print("Stationary covariance shape:", out["Covariance"].shape)
    print("Trajectory shape:", X.shape)
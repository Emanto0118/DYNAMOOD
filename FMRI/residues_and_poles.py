import numpy as np
import matplotlib.pyplot as plt


def autonomous_matrix(reservoir):
    """
    Build the closed-loop autonomous matrix

        A = (1 - a) I + a (W + Win Wout)

    where a = reservoir['timescale'].
    """
    W = reservoir["W"]
    Win = reservoir["Win"]
    Wout = reservoir["Wout"]
    a = reservoir["timescale"]

    N = W.shape[0]

    if W.shape != (N, N):
        raise ValueError("W must have shape (N, N).")

    if Wout.shape[1] != N:
        raise ValueError("Wout must have shape (F, N).")

    F = Wout.shape[0]

    if Win.shape != (N, F):
        raise ValueError(f"Win must have shape ({N}, {F}), got {Win.shape}.")

    A = (1.0 - a) * np.eye(N) + a * (W + Win @ Wout)
    return A


def compute_poles(reservoir):
    """
    Compute the poles of the autonomous matrix.
    """
    A = autonomous_matrix(reservoir)
    return np.linalg.eigvals(A)



def compute_residues_and_importance(reservoir, dt=None, use_initial_state=True, eps=1e-14):
    """
    Compute autonomous modal quantities in the spirit of Di Antonio et al.,
    but for a DISCRETE-time reservoir.

    This replaces transfer-function residues with the article-style modal
    relevance based on the autonomous learned matrix.

    Discrete autonomous system
    --------------------------
        r[t+1] = A r[t]
        y[t]   = Wout r[t]

    with eigendecomposition
        A = V diag(mu) V^{-1}

    Then
        y[t] = Xi z[t],   Xi = Wout @ V,   z[t] = V^{-1} r[t]

    The article's continuous-time relevance is based on Xi_{jk} and on
    Xi_{jk} v_k(0) for initial-condition-dependent amplitudes. This discrete
    version uses the exact analogue Xi_{jk} z_k(0).  [oai_citation:0‡Advanced Science - 2026 - Di Antonio - Linearizing and Forecasting  A Reservoir Computing Route to Digital Twins of the.pdf](sediment://file_00000000bbdc724393cc00bdc1e37ea7)

    Parameters
    ----------
    reservoir : dict
        Must contain:
        - 'Wout'
        - either whatever autonomous_matrix(reservoir) uses, or a precomputed
          autonomous matrix through that function
        Optionally:
        - 'r' : initial state, shape (N,)
    dt : float or None
        If provided, also returns continuous-time poles log(mu)/dt.
    use_initial_state : bool
        If True, importance is based on mean_j |Xi_{jk} z_k(0)|.
        If False, importance is based on mean_j |Xi_{jk}|.
    eps : float
        Numerical tolerance.

    Returns
    -------
    poles : ndarray of shape (N,)
        Discrete-time poles (eigenvalues of the autonomous matrix).
    residues : list of ndarray
        One rank-1 modal contribution matrix per pole, each of shape (F, 1):
            Xi[:, [k]]                  if use_initial_state=False
            Xi[:, [k]] * z0[k]          if use_initial_state=True
        This keeps the same return slot name as your old function.
    importance : ndarray of shape (N,)
        Scalar modal relevance.
    """
    A = autonomous_matrix(reservoir)
    Wout = np.asarray(reservoir["Wout"])
    N = A.shape[0]

    if Wout.shape[1] != N:
        raise ValueError(f"Wout must have shape (F, {N}), got {Wout.shape}.")

    if "r" in reservoir:
        r0 = np.asarray(reservoir["r"], dtype=complex)
    else:
        r0 = np.zeros(N, dtype=complex)

    if r0.shape != (N,):
        raise ValueError(f"reservoir['r'] must have shape ({N},), got {r0.shape}.")

    # Right eigenvectors: A V = V diag(poles)
    poles, V = np.linalg.eig(A)

    # Left eigenvectors matched to V through inverse
    Vinv = np.linalg.inv(V)
    U = Vinv.conj().T

    # Biorthogonal normalization so that U^H V = I
    NF = U.conj().T @ V
    diag_NF = np.diag(NF)
    if np.any(np.abs(diag_NF) < eps):
        raise ValueError("Near-zero biorthogonality normalization encountered.")
    U = U / diag_NF.conj()[None, :]

    # Article-style modal output matrix Xi = Wout @ V
    Xi = Wout @ V                      # shape (F, N)

    # Modal amplitudes z0 = V^{-1} r0 = U^H r0
    z0 = U.conj().T @ r0               # shape (N,)

    residues = []
    importance = np.zeros(len(poles), dtype=float)

    for i in range(len(poles)):
        if use_initial_state:
            # Discrete analogue of Xi_{jk} v_k(0)
            res = Xi[:, i:i+1] * z0[i]
        else:
            # Pure mode relevance Xi_{jk}
            res = Xi[:, i:i+1]

        residues.append(res)
        importance[i] = np.mean(np.abs(res))

    # Optional continuous-time poles, if useful for plotting like the paper
    if dt is not None:
        reservoir["continuous_poles"] = np.log(poles) / dt

    reservoir["A_auto"] = A
    reservoir["Xi"] = Xi
    reservoir["z0"] = z0
    reservoir["V_modes"] = V
    reservoir["U_modes"] = U

    return poles, residues, importance

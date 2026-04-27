import numpy as np
import matplotlib.pyplot as plt


def compute_effective_matrix(LRNN):
    """
    Compute the autonomous closed-loop reservoir matrix

        A_eff = (J - I + JExt @ JOut.T) / tau

    Parameters
    ----------
    LRNN : dict
        Must contain:
        - "J"      : (N, N)
        - "JExt"   : (N, F)
        - "JOut"   : (N, F)
        - "tau"    : float

    Returns
    -------
    A_eff : ndarray, shape (N, N)
    """
    J = LRNN["J"]
    JExt = LRNN["JExt"]
    JOut = LRNN["JOut"]
    tau = LRNN["tau"]

    N = J.shape[0]
    A_eff = (J - np.eye(N) + JExt @ JOut.T) / tau
    return A_eff


def biorthogonal_modes(A):
    """
    Compute eigenvalues, right eigenvectors, and normalized left eigenvectors
    such that W^H V = I.

    Returns
    -------
    eigvals : ndarray, shape (N,)
    V : ndarray, shape (N, N)
        Right eigenvectors in columns
    W : ndarray, shape (N, N)
        Left eigenvectors in columns, normalized so W^H V = I
    """
    eigvals, V = np.linalg.eig(A)

    # Left eigenvectors as columns of eigenvectors of A^H
    eigvals_left, W = np.linalg.eig(A.conj().T)

    # Match left eigenvectors to right eigenvalues
    idx_match = []
    used = set()
    for lam in eigvals:
        d = np.abs(eigvals_left - np.conj(lam))
        for j in np.argsort(d):
            if j not in used:
                idx_match.append(j)
                used.add(j)
                break
    W = W[:, idx_match]

    # Normalize so W^H V = I on the diagonal
    for k in range(V.shape[1]):
        alpha = W[:, k].conj().T @ V[:, k]
        if np.abs(alpha) > 1e-14:
            W[:, k] = W[:, k] / np.conj(alpha)

    return eigvals, V, W


def compute_pole_importance(A_eff, JExt, JOut):
    """
    Compute poles and a modal importance score.

    Importance definition:
        I_k = ||JOut.T @ v_k|| * ||w_k^H @ JExt||

    where:
        v_k = right eigenvector of A_eff
        w_k = left eigenvector of A_eff normalized biorthogonally

    This measures how strongly each mode is both observable in output
    and excitable through the feedback/input channel.

    Parameters
    ----------
    A_eff : ndarray, shape (N, N)
    JExt : ndarray, shape (N, F)
    JOut : ndarray, shape (N, F)

    Returns
    -------
    poles : ndarray, shape (N,)
        Eigenvalues of A_eff
    importance : ndarray, shape (N,)
        Nonnegative importance score for each pole
    V : ndarray, shape (N, N)
        Right eigenvectors
    W : ndarray, shape (N, N)
        Left eigenvectors
    """
    poles, V, W = biorthogonal_modes(A_eff)

    N = len(poles)
    importance = np.zeros(N, dtype=float)

    for k in range(N):
        v_k = V[:, k]
        w_k = W[:, k]

        obs = np.linalg.norm(JOut.T @ v_k)
        ctrl = np.linalg.norm(w_k.conj().T @ JExt)

        importance[k] = np.real(obs * ctrl)

    return poles, importance, V, W


def normalize_importance(importance, eps=1e-15):
    """
    Normalize importances to [0, 1].
    """
    m = np.max(importance)
    if m < eps:
        return np.zeros_like(importance)
    return importance / m


def mvou_eigenvalues_from_params(mvou_params):
    """
    Compute MVOU eigenvalues using the Julia-sign convention:
        dx/dt = (M / tau) x + noise

    Parameters
    ----------
    mvou_params : dict
        Must contain:
        - "M"
        - "tau"

    Returns
    -------
    eigvals_mvou : ndarray
    A_mvou : ndarray
    """
    M = mvou_params["M"]
    tau = mvou_params["tau"]
    A_mvou = M / tau
    eigvals_mvou = np.linalg.eigvals(A_mvou)
    return eigvals_mvou, A_mvou


def compare_reservoir_to_mvou(LRNN, mvou_params):
    """
    Compute effective reservoir matrix, poles, importance, and MVOU eigenvalues.

    Parameters
    ----------
    LRNN : dict
        Reservoir dictionary from training
    mvou_params : dict
        Must contain at least:
        - "M"
        - "tau"

    Returns
    -------
    out : dict
        Contains A_eff, poles, normalized importance, MVOU eigenvalues, etc.
    """
    A_eff = compute_effective_matrix(LRNN)
    poles, importance, V, W = compute_pole_importance(A_eff, LRNN["JExt"], LRNN["JOut"])
    importance_norm = normalize_importance(importance)

    eigvals_mvou, A_mvou = mvou_eigenvalues_from_params(mvou_params)

    out = {
        "A_eff": A_eff,
        "poles": poles,
        "importance": importance,
        "importance_norm": importance_norm,
        "V": V,
        "W": W,
        "A_mvou": A_mvou,
        "eigvals_mvou": eigvals_mvou,
    }
    return out


def plot_poles_vs_mvou(results, top_k=None, figsize=(7, 7)):
    """
    Plot reservoir effective poles and MVOU eigenvalues in the complex plane.

    Reservoir poles are colored/sized by importance.

    Parameters
    ----------
    results : dict
        Output of compare_reservoir_to_mvou
    top_k : int or None
        If given, annotate only the top_k most important poles
    figsize : tuple
        Matplotlib figure size
    """
    poles = results["poles"]
    importance = results["importance_norm"]
    eigvals_mvou = results["eigvals_mvou"]

    fig, ax = plt.subplots(figsize=figsize)

    # MVOU eigenvalues
    ax.scatter(
        np.real(eigvals_mvou),
        np.imag(eigvals_mvou),
        marker="x",
        s=80,
        label="MVOU eigenvalues"
    )

    # Reservoir poles
    sizes = 20 + 40 * importance
    sc = ax.scatter(
        np.real(poles),
        np.imag(poles),
        s=sizes,
        c=importance,
        alpha=0.8,
        label="Reservoir effective poles"
    )

    if top_k is not None and top_k > 0:
        idx = np.argsort(importance)[::-1][:top_k]
        for j in idx:
            ax.annotate(
                str(j),
                (np.real(poles[j]), np.imag(poles[j])),
                fontsize=9
            )

    ax.axvline(0.0, linewidth=1)
    ax.axhline(0.0, linewidth=1)

    ax.set_xlabel("Re(lambda)")
    ax.set_ylabel("Im(lambda)")
    ax.set_title("Reservoir effective poles vs MVOU eigenvalues")
    ax.legend()
    plt.colorbar(sc, ax=ax, label="normalized pole importance")
    plt.tight_layout()
    plt.show()


def plot_importance_spectrum(results, figsize=(8, 3)):
    """
    Plot sorted pole importance.
    """
    importance = np.sort(results["importance_norm"])[::-1]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(importance, "o-")
    ax.set_xlabel("mode rank")
    ax.set_ylabel("normalized importance")
    ax.set_title("Reservoir pole importance")
    plt.tight_layout()
    plt.show()
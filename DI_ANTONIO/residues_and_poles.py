import numpy as np
import matplotlib.pyplot as plt
import os

def autonomous_matrix(reservoir):
    """
    Build the continuous-time autonomous generator matrix M:

        tau dr/dt = -r + W r + Win Wout r

    so that

        dr/dt = M r

    with
        M = (-I + W + Win Wout) / tau
    """
    W = reservoir["W"]
    Win = reservoir["Win"]
    Wout = reservoir["Wout"]
    tau = reservoir["tau"]

    N = W.shape[0]

    if W.shape != (N, N):
        raise ValueError("W must have shape (N, N).")

    if Wout.shape[1] != N:
        raise ValueError("Wout must have shape (F, N).")

    F = Wout.shape[0]

    if Win.shape != (N, F):
        raise ValueError(f"Win must have shape ({N}, {F}), got {Win.shape}.")

    if tau <= 0:
        raise ValueError("reservoir['tau'] must be > 0.")

    M = (-np.eye(N) + W + Win @ Wout) / tau
    return M


def compute_poles(reservoir):
    """
    Compute the continuous-time poles of the autonomous system.
    """
    M = autonomous_matrix(reservoir)
    return np.linalg.eigvals(M)


import numpy as np


def compute_residues_and_importance(reservoir):
    """
    Compute continuous-time poles and mode relevance in the same spirit as the
    Julia code.

    Continuous-time autonomous system
    ---------------------------------
        dr/dt = M r

    with
        M = (-I + W + Win Wout) / tau

    This function does NOT compute transfer-function residues.
    Instead, it computes mode relevance for a specific initial condition r0,
    analogous to the Julia code:

        lLTJ = Wout @ V
        rLTJ = U^H @ r0
        LTJ  = lLTJ * rLTJ

    where:
        M v_i = lambda_i v_i
        u_i^H M = lambda_i u_i^H

    Parameters
    ----------
    reservoir : dict
        Must contain:
        - 'W', 'Win', 'Wout', 'tau'
        - optionally 'r' : initial state used to evaluate modal relevance

    Returns
    -------
    poles : ndarray of shape (N,)
        Continuous-time poles.
    LTJ : ndarray of shape (F, N)
        Mode contribution matrix. Column i is the contribution of pole i
        across output dimensions.
    V : ndarray of shape (N, N)
        Right eigenvectors.
    U : ndarray of shape (N, N)
        Left eigenvectors, biorthogonally normalized so that U^H V = I.
    E : ndarray of shape (N,)
        Same as poles, returned for interface similarity with the Julia code.
    Z_norm : ndarray of shape (N,)
        Normalized mode relevance, computed as mean(abs(LTJ), axis=0),
        then divided by its maximum.
    """
    M = autonomous_matrix(reservoir)
    Wout = reservoir["Wout"]

    if "r" in reservoir:
        r0 = np.asarray(reservoir["r"], dtype=complex)
    else:
        r0 = np.zeros(M.shape[0], dtype=complex)

    N = M.shape[0]

    if r0.shape != (N,):
        raise ValueError(f"reservoir['r'] must have shape ({N},), got {r0.shape}.")

    if Wout.shape[1] != N:
        raise ValueError(f"Wout must have shape (F, {N}), got {Wout.shape}.")

    # Right eigenvectors / eigenvalues of the continuous-time generator
    E, V = np.linalg.eig(M)

    # Left eigenvectors from inverse of V, matching the Julia logic more closely
    Vinv = np.linalg.inv(V)
    U = Vinv.conj().T

    # Biorthogonal normalization so that U^H V = I
    NF = U.conj().T @ V
    diag_NF = np.diag(NF)

    if np.any(np.abs(diag_NF) < 1e-14):
        raise ValueError("Near-zero biorthogonality normalization encountered.")

    U = U / diag_NF.conj()[None, :]

    # Continuous-time poles are already the eigenvalues of M
    poles = E.copy()

    # Julia-style modal terms
    # rLTJ[i] = u_i^H r0
    rLTJ = U.conj().T @ r0            # shape (N,)

    # lLTJ[:, i] = Wout v_i
    lLTJ = Wout @ V                   # shape (F, N)

    # Column i = (Wout v_i) * (u_i^H r0)
    LTJ = lLTJ * rLTJ[None, :]        # shape (F, N)

    # Mean absolute contribution across outputs
    Z = np.mean(np.abs(LTJ), axis=0)
    Z_max = np.max(Z)
    Z_norm = Z / Z_max if Z_max > 0 else np.zeros_like(Z)

    unstable_poles = poles[poles.real > 0]
    if unstable_poles.size > 0:
        print("Poles with Re(lambda) > 0:")
        unstable_poles = unstable_poles[np.argsort(-unstable_poles.real)]
        for p in unstable_poles:
            print(f"{p.real:.6e} + {p.imag:.6e}j")
    else:
        print("No poles with Re(lambda) > 0.")

    reservoir["M_auto"] = M

    return poles, LTJ, V, U, E, Z_norm


import numpy as np
import matplotlib.pyplot as plt


def plot_poles(poles, importance, savepath, ax=None, normalize_importance=True):
    """
    Plot continuous-time poles in the complex plane, colored by importance.

    Less important poles are plotted first, so more important poles appear on top.
    """
    poles = np.asarray(poles)
    importance = np.asarray(importance, dtype=float)

    if normalize_importance:
        max_imp = np.max(importance)
        if max_imp > 0:
            imp_plot = importance / max_imp
        else:
            imp_plot = importance.copy()
    else:
        imp_plot = importance.copy()

    # Plot low-importance poles first, high-importance poles last
    order = np.argsort(imp_plot)
    poles_plot = poles[order]
    imp_plot = imp_plot[order]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    sizes = 30 + 10 * imp_plot
    alphas = 0.15 + 0.85 * imp_plot

    cmap = plt.cm.viridis
    colors = cmap(imp_plot)
    colors[:, 3] = alphas

    ax.scatter(
        poles_plot.real,
        poles_plot.imag,
        s=sizes,
        c=colors
    )

    ax.axvline(0.0, linestyle="--", linewidth=1)
    ax.axhline(0.0, linewidth=0.8)

    ax.set_xlabel("Re(pole)")
    ax.set_ylabel("Im(pole)")
    ax.set_title("Continuous-time autonomous poles")
    ax.set_aspect("equal", adjustable="box")

    vmin = np.min(imp_plot) if len(imp_plot) else 0.0
    vmax = np.max(imp_plot) if len(imp_plot) else 1.0
    if vmax == vmin:
        vmax = vmin + 1e-12

    sm = plt.cm.ScalarMappable(
        cmap="viridis",
        norm=plt.Normalize(vmin=vmin, vmax=vmax)
    )
    sm.set_array([])
    fig.colorbar(
        sm,
        ax=ax,
        label="Normalized importance" if normalize_importance else "Importance"
    )

    savefile = os.path.join(savepath, "poles.png")

    fig.savefig(savefile, bbox_inches="tight")
    plt.close(fig)

    return fig, ax, poles_plot, imp_plot
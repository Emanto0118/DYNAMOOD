import numpy as np


def _get_activation_and_derivative(activation):
    """
    Return activation function and its derivative.
    """
    if activation == "tanh":
        phi = np.tanh
        dphi = lambda x: 1.0 - np.tanh(x) ** 2
        return phi, dphi

    if activation == "sigmoid":
        phi = lambda x: 1.0 / (1.0 + np.exp(-x))
        dphi = lambda x: phi(x) * (1.0 - phi(x))
        return phi, dphi

    if activation == "relu":
        phi = lambda x: np.maximum(0.0, x)
        dphi = lambda x: (x > 0.0).astype(float)
        return phi, dphi

    if activation == "identity":
        phi = lambda x: x
        dphi = lambda x: np.ones_like(x)
        return phi, dphi

    raise ValueError(
        "Unsupported activation. Use one of: "
        "'tanh', 'sigmoid', 'relu', 'identity'."
    )


def compute_largest_lyapunov_exponent(
    reservoir,
    n_steps=5000,
    burn_in=500,
    eps=1e-8,
):
    """
    Compute the largest Lyapunov exponent of the autonomous nonlinear reservoir
    using the tangent-space (Benettin) method.

    The autonomous reservoir is assumed to evolve as

        x_t = Wout @ r_t
        r_{t+1} = (1-a) r_t + a * phi(W r_t + Win x_t + b)

    which can be rewritten as

        r_{t+1} = (1-a) r_t + a * phi(A r_t + b),

    where
        A = W + Win @ Wout.

    Parameters
    ----------
    reservoir : dict
        Must contain:
        - "W"         : ndarray, shape (N, N)
        - "Win"       : ndarray, shape (N, F)
        - "Wout"      : ndarray, shape (F, N)
        - "timescale" : float in (0, 1]
        - "r"         : ndarray, shape (N,)
        Optional:
        - "activation": str, one of {"tanh", "sigmoid", "relu", "identity"}
        - "bias"      : ndarray, shape (N,)
    n_steps : int
        Number of steps used for exponent estimation after burn-in.
    burn_in : int
        Number of initial autonomous steps discarded before estimation.
    eps : float
        Initial norm of the perturbation vector.

    Returns
    -------
    lle : float
        Estimated largest Lyapunov exponent per discrete-time step.
    """
    W = reservoir["W"]
    Win = reservoir["Win"]
    Wout = reservoir["Wout"]
    a = reservoir["timescale"]
    r = reservoir["r"].copy()
    activation = reservoir.get("activation", "tanh")
    bias = reservoir.get("bias", np.zeros(W.shape[0]))

    N = W.shape[0]

    if W.shape != (N, N):
        raise ValueError("W must have shape (N, N).")
    if Win.shape[0] != N:
        raise ValueError("Win must have shape (N, F).")
    if Wout.shape[1] != N:
        raise ValueError("Wout must have shape (F, N).")
    if r.shape != (N,):
        raise ValueError(f"r must have shape ({N},).")
    if bias.shape != (N,):
        raise ValueError(f"bias must have shape ({N},).")
    if not (0.0 < a <= 1.0):
        raise ValueError("timescale must be in the interval (0, 1].")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")
    if burn_in < 0:
        raise ValueError("burn_in must be non-negative.")
    if eps <= 0:
        raise ValueError("eps must be positive.")

    _, dphi = _get_activation_and_derivative(activation)

    # Closed-loop autonomous recurrent operator
    A = W + Win @ Wout

    # Burn-in to land on the autonomous attractor
    for _ in range(burn_in):
        pre = A @ r + bias
        if activation == "tanh":
            phi_pre = np.tanh(pre)
        elif activation == "sigmoid":
            phi_pre = 1.0 / (1.0 + np.exp(-pre))
        elif activation == "relu":
            phi_pre = np.maximum(0.0, pre)
        elif activation == "identity":
            phi_pre = pre
        else:
            raise ValueError("Unsupported activation.")
        r = (1.0 - a) * r + a * phi_pre

    # Random initial perturbation
    v = np.random.randn(N)
    v /= np.linalg.norm(v)
    v *= eps

    log_growth_sum = 0.0

    for _ in range(n_steps):
        pre = A @ r + bias

        # State update
        if activation == "tanh":
            phi_pre = np.tanh(pre)
        elif activation == "sigmoid":
            phi_pre = 1.0 / (1.0 + np.exp(-pre))
        elif activation == "relu":
            phi_pre = np.maximum(0.0, pre)
        elif activation == "identity":
            phi_pre = pre

        r = (1.0 - a) * r + a * phi_pre

        # Jacobian of the autonomous map at current point
        J = (1.0 - a) * np.eye(N) + a * (dphi(pre)[:, None] * A)

        # Tangent update
        v = J @ v
        norm_v = np.linalg.norm(v)

        if norm_v == 0.0:
            return -np.inf

        log_growth_sum += np.log(norm_v / eps)

        # Renormalize
        v = (eps / norm_v) * v

    lle = log_growth_sum / n_steps
    return float(lle)
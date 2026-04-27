import numpy as np


def generate_reservoir(N, input_dim, spectral_radius=0.9, win_std=1.0, seed=None):
    """
    Generate a reservoir dictionary containing W and Win.

    Parameters
    ----------
    N : int
        Number of reservoir units.
    input_dim : int
        Dimension of the input.
    spectral_radius : float
        Desired spectral radius of W.
    win_std : float
        Standard deviation of Win entries.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    reservoir : dict
        Dictionary with keys:
        - 'W'   : (N, N) recurrent matrix
        - 'Win' : (N, input_dim) input matrix
    """
    if seed is not None:
        np.random.seed(seed)

    W = np.random.randn(N, N)
    eigvals = np.linalg.eigvals(W)
    current_radius = np.max(np.abs(eigvals))

    if current_radius == 0:
        raise ValueError("Generated W has zero spectral radius, try again.")

    W *= spectral_radius / current_radius
    Win = win_std * np.random.randn(N, input_dim)

    reservoir = {
        "W": W,
        "Win": Win,
    }
    return reservoir


def reservoir_dynamics(X, reservoir, timescale=1.0, transient=0):
    """
    Run linear reservoir dynamics driven by input time series X.

    Parameters
    ----------
    X : ndarray of shape (T, F)
        Input time series.
    reservoir : dict
        Reservoir dictionary containing:
        - 'W'   : (N, N) recurrent matrix
        - 'Win' : (N, F) input matrix
    timescale : float
        Leak/update rate for the reservoir dynamics.
    transient : int
        Number of initial timesteps to discard.

    Returns
    -------
    R : ndarray of shape (T - transient, N)
        Reservoir state history after discarding the transient.
    """
    W = reservoir["W"]
    Win = reservoir["Win"]
    new_reservoir = reservoir.copy()

    T, F = X.shape
    N = W.shape[0]

    if W.shape != (N, N):
        raise ValueError("W must have shape (N, N).")

    if Win.shape != (N, F):
        raise ValueError(f"Win must have shape ({N}, {F}), got {Win.shape}.")

    if not (0 < timescale <= 1):
        raise ValueError("timescale must be in the interval (0, 1].")

    if not (0 <= transient < T):
        raise ValueError("transient must satisfy 0 <= transient < T.")

    r = np.zeros(N)
    R_hist = np.zeros((T, N))

    for t in range(T):
        r = (1.0 - timescale) * r + timescale * (W @ r + Win @ X[t])
        R_hist[t] = r

    R = R_hist[transient:]
    X_cut = X[transient:]
    new_reservoir["r"] = r
    return R, X_cut, new_reservoir



def autonomous_dynamics(reservoir, steps, noise_std):
    """
    Evolve the trained linear reservoir autonomously for a given number of steps,
    with both clean and noisy dynamics.

    The autonomous update is:

        x_clean(t+1) = Wout @ r_clean(t)
        x_noisy(t+1) = Wout @ r_noisy(t) + eta(t)

        r_clean(t+1) = (1 - a) r_clean(t) + a [W @ r_clean(t) + Win @ x_clean(t+1)]
        r_noisy(t+1) = (1 - a) r_noisy(t) + a [W @ r_noisy(t) + Win @ x_noisy(t+1)]

    where eta(t) is Gaussian noise with per-dimension standard deviation noise_std.

    Parameters
    ----------
    reservoir : dict
        Reservoir dictionary containing:
        - 'W'         : ndarray of shape (N, N)
        - 'Win'       : ndarray of shape (N, F)
        - 'Wout'      : ndarray of shape (F, N)
        - 'timescale' : float
        - 'r'         : ndarray of shape (N,)
            Last reservoir state from training.
    steps : int
        Number of autonomous steps.
    noise_std : ndarray of shape (F,) or float
        Standard deviation of the additive Gaussian noise applied to each
        component of X before multiplication by Win.

    Returns
    -------
    X_auto_noisy : ndarray of shape (steps, F)
        Autonomous outputs with additive noise.
    R_auto_noisy : ndarray of shape (steps, N)
        Reservoir states driven by noisy autonomous outputs.
    X_auto_clean : ndarray of shape (steps, F)
        Autonomous outputs without noise.
    R_auto_clean : ndarray of shape (steps, N)
        Reservoir states for noiseless autonomous evolution.
    """
    W = reservoir["W"]
    Win = reservoir["Win"]
    Wout = reservoir["Wout"]
    timescale = reservoir["timescale"]
    r0 = reservoir["r"]

    N = W.shape[0]
    F = Wout.shape[0]

    if W.shape != (N, N):
        raise ValueError("W must have shape (N, N).")

    if Win.shape != (N, F):
        raise ValueError(f"Win must have shape ({N}, {F}), got {Win.shape}.")

    if Wout.shape != (F, N):
        raise ValueError(f"Wout must have shape ({F}, {N}), got {Wout.shape}.")

    if r0.shape != (N,):
        raise ValueError(f"r must have shape ({N},), got {r0.shape}.")

    if not (0 < timescale <= 1):
        raise ValueError("timescale must be in the interval (0, 1].")

    if steps < 0:
        raise ValueError("steps must be non-negative.")

    noise_std = np.asarray(noise_std, dtype=float)
    if noise_std.ndim == 0:
        noise_std = np.full(F, float(noise_std))
    elif noise_std.shape != (F,):
        print(noise_std.shape)
        print(noise_std)
        raise ValueError(f"noise_std must have shape ({F},) or be a scalar.")

    if np.any(noise_std < 0):
        raise ValueError("noise_std entries must be non-negative.")

    r_clean = r0.copy()
    r_noisy = r0.copy()

    X_auto_clean = np.zeros((steps, F))
    R_auto_clean = np.zeros((steps, N))
    X_auto_noisy = np.zeros((steps, F))
    R_auto_noisy = np.zeros((steps, N))

    for t in range(steps):
        x_clean = Wout @ r_clean

        noise = noise_std * np.random.randn(F)
        x_noisy = Wout @ r_noisy + noise

        r_clean = (
            (1.0 - timescale) * r_clean
            + timescale * (W @ r_clean + Win @ x_clean)
        )

        r_noisy = (
            (1.0 - timescale) * r_noisy
            + timescale * (W @ r_noisy + Win @ x_noisy)
        )

        X_auto_clean[t] = x_clean
        R_auto_clean[t] = r_clean
        X_auto_noisy[t] = x_noisy
        R_auto_noisy[t] = r_noisy

    return X_auto_noisy, R_auto_noisy, X_auto_clean, R_auto_clean

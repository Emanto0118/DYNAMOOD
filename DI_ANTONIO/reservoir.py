import numpy as np

def generate_reservoir(N, input_dim, spectral_radius=0.9, Hstd=1.0, seed=None):
    """
    Generate a reservoir dictionary containing a ring-structured W and Win.

    Parameters
    ----------
    N : int
        Number of reservoir units.
    input_dim : int
        Dimension of the input.
    spectral_radius : float
        Desired spectral radius of W.
    Hstd : float
        Standard deviation of Win entries.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    reservoir : dict
        Dictionary with keys:
        - 'W'   : (N, N) ring recurrent matrix
        - 'Win' : (N, input_dim) input matrix
    """
    if seed is not None:
        np.random.seed(seed)

    # Ring connectivity:
    # node i receives from node i-1, with wrap-around from last to first
    W = np.zeros((N, N))
    for i in range(N - 1):
        W[i, i + 1] = spectral_radius
    W[N - 1, 0] = spectral_radius

    # Input matrix
    Win = Hstd * np.random.randn(N, input_dim)

    reservoir = {
        "W": W,
        "Win": Win,
    }
    return reservoir


def reservoir_dynamics(X, reservoir, data_dt, transient=0, seed=None, interpolate_input=True):
    """
    Run continuous-time linear reservoir dynamics driven by input time series X,
    using Euler-Maruyama integration on the reservoir timestep reservoir["dt"].

    The input X is defined on the original sampling grid with spacing data_dt.
    Optionally, X is linearly interpolated between consecutive samples during
    integration. Returned states are sampled only on the original X grid, for
    fitting Wout.

    Dynamics
    --------
    tau * dr = (-r + W @ r + Win @ x(t)) dt + noise_std * dW_t

    Parameters
    ----------
    X : ndarray of shape (T, F)
        Input time series on the original sampling grid.
    reservoir : dict
        Reservoir dictionary containing:
        - 'W'         : (N, N) recurrent matrix
        - 'Win'       : (N, F) input matrix
        - 'dt'        : internal integration timestep
        - 'tau'       : reservoir timescale
        - 'noise_std' : noise amplitude
    data_dt : float
        Sampling interval of X.
    transient : int
        Number of initial ORIGINAL sampled timesteps to discard.
    seed : int or None
        Random seed for reproducibility of the noise.
    interpolate_input : bool
        If True, linearly interpolate X between consecutive samples.
        If False, use zero-order hold with X[t] over each interval.

    Returns
    -------
    R : ndarray of shape (T - transient, N)
        Reservoir states on the original sampling grid only.
        Includes the initial zero state at index 0.
    X_cut : ndarray of shape (T - transient, F)
        Original input samples aligned with R on the original grid.
    new_reservoir : dict
        Copy of reservoir with final state stored in new_reservoir["r"].
    """
    if seed is not None:
        np.random.seed(seed)

    W = reservoir["W"]
    Win = reservoir["Win"]
    dt = reservoir["dt"]
    tau = reservoir["tau"]
    noise_std = reservoir["noise_std"]

    new_reservoir = reservoir.copy()

    T, F = X.shape
    N = W.shape[0]

    if W.shape != (N, N):
        raise ValueError("W must have shape (N, N).")

    if Win.shape != (N, F):
        raise ValueError(f"Win must have shape ({N}, {F}), got {Win.shape}.")

    if tau <= 0:
        raise ValueError("reservoir['tau'] must be > 0.")

    if dt <= 0:
        raise ValueError("reservoir['dt'] must be > 0.")

    if data_dt <= 0:
        raise ValueError("data_dt must be > 0.")

    if noise_std < 0:
        raise ValueError("reservoir['noise_std'] must be >= 0.")

    if not (0 <= transient < T):
        raise ValueError("transient must satisfy 0 <= transient < T.")

    ratio = data_dt / dt
    substeps = int(round(ratio))

    if not np.isclose(ratio, substeps):
        raise ValueError(
            f"data_dt / reservoir['dt'] must be close to an integer. "
            f"Got data_dt={data_dt}, dt={dt}, ratio={ratio}."
        )

    sqrt_dt = np.sqrt(dt)

    r = np.zeros(N)
    R_hist = np.zeros((T, N))
    R_hist[0] = r

    for t in range(T - 1):
        x0 = X[t]
        x1 = X[t + 1]

        for j in range(substeps):
            if interpolate_input:
                alpha = j / substeps
                x_t = (1.0 - alpha) * x0 + alpha * x1
            else:
                x_t = x0

            drift = (-r + W @ r + Win @ x_t) / tau
            noise = (noise_std / tau) * sqrt_dt * np.random.randn(N)
            r = r + dt * drift + noise

        R_hist[t + 1] = r

    R = R_hist[transient:]
    X_cut = X[transient:]
    new_reservoir["r"] = r

    return R, X_cut, new_reservoir


import numpy as np


def autonomous_dynamics(
    reservoir,
    steps,
    data_dt,
    initial_state=None,
    seed=None,
):
    """
    Simulate autonomous continuous-time reservoir dynamics on the internal
    timestep reservoir["dt"], and return states/outputs sampled on the
    original data grid.

    Closed-loop dynamics
    --------------------
        tau dr/dt = -r + (W + Win Wout) r + eta

    with additive white noise approximated by Euler-Maruyama:
        r <- r + dt * [(-r + (W + Win Wout) @ r) / tau]
             + (noise_std / tau) * sqrt(dt) * N(0, I)

    Parameters
    ----------
    reservoir : dict
        Must contain:
        - 'W'         : (N, N)
        - 'Win'       : (N, F)
        - 'Wout'      : (F, N)
        - 'dt'        : internal integration timestep
        - 'tau'       : time constant
        - 'noise_std' : scalar or array-like of shape (N,), optional
    steps : int
        Number of points to return on the original data grid.
    data_dt : float
        Sampling interval of the original data grid.
    initial_state : ndarray of shape (N,), optional
        Initial reservoir state. If None, uses reservoir["r"] if present,
        otherwise zeros.
    seed : int or None
        Random seed.

    Returns
    -------
    X_auto : ndarray of shape (steps, F)
        Autonomous output sampled on the original data grid.
    R_auto : ndarray of shape (steps, N)
        Reservoir states sampled on the original data grid.
    new_reservoir : dict
        Copy of reservoir with updated final state stored in ['r'].
    """
    if seed is not None:
        np.random.seed(seed)

    W = reservoir["W"]
    Win = reservoir["Win"]
    Wout = reservoir["Wout"]
    dt = reservoir["dt"]
    tau = reservoir["tau"]
    noise_std = reservoir.get("noise_std", 0.0)

    new_reservoir = reservoir.copy()

    N = W.shape[0]

    if W.shape != (N, N):
        raise ValueError("W must have shape (N, N).")

    if Wout.shape[1] != N:
        raise ValueError("Wout must have shape (F, N).")

    F = Wout.shape[0]

    if Win.shape != (N, F):
        raise ValueError(f"Win must have shape ({N}, {F}), got {Win.shape}.")

    if dt <= 0:
        raise ValueError("reservoir['dt'] must be > 0.")

    if tau <= 0:
        raise ValueError("reservoir['tau'] must be > 0.")

    if data_dt <= 0:
        raise ValueError("data_dt must be > 0.")

    if steps <= 0:
        raise ValueError("steps must be > 0.")

    ratio = data_dt / dt
    substeps = int(round(ratio))

    if not np.isclose(ratio, substeps):
        raise ValueError(
            f"data_dt / reservoir['dt'] must be close to an integer. "
            f"Got data_dt={data_dt}, dt={dt}, ratio={ratio}."
        )

    W_tilde = W + Win @ Wout

    if initial_state is None:
        if "r" in reservoir:
            r = np.array(reservoir["r"], dtype=float).copy()
        else:
            r = np.zeros(N, dtype=float)
    else:
        r = np.array(initial_state, dtype=float).copy()

    if r.shape != (N,):
        raise ValueError(f"initial_state must have shape ({N},), got {r.shape}.")

    R_auto = np.zeros((steps, N), dtype=float)
    X_auto = np.zeros((steps, F), dtype=float)

    sqrt_dt = np.sqrt(dt)

    # record initial sampled point
    R_auto[0] = r
    X_auto[0] = Wout @ r

    for k in range(steps - 1):
        for _ in range(substeps):
            drift = (-r + W_tilde @ r) / tau

            if np.isscalar(noise_std):
                noise = (noise_std / tau) * sqrt_dt * np.random.randn(N)
            else:
                noise_std_arr = np.asarray(noise_std, dtype=float)
                if noise_std_arr.shape != (N,):
                    raise ValueError(
                        f"If noise_std is not scalar, it must have shape ({N},), "
                        f"got {noise_std_arr.shape}."
                    )
                noise = (noise_std_arr / tau) * sqrt_dt * np.random.randn(N)

            r = r + dt * drift + noise

        R_auto[k + 1] = r
        X_auto[k + 1] = Wout @ r

    return X_auto, R_auto
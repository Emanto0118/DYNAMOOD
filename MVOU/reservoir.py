import numpy as np


def set_linear_rnn_fc(options, sys_dim, seed=None):
    """
    Initialize reservoir weight matrices with the same logic as the Julia code.

    Parameters
    ----------
    options : dict
        Must contain:
        - "NetSize": int
        - "J_std": float
        - "H_std": float
    sys_dim : int
        Input dimension.
    seed : int or None
        Random seed.

    Returns
    -------
    J : ndarray, shape (NetSize, NetSize)
        Reservoir weight matrix.
    JExt : ndarray, shape (NetSize, sys_dim)
        Input weight matrix.
    """
    rng = np.random.default_rng(seed)

    net_size = options["NetSize"]
    J_std = options["J_std"]
    H_std = options["H_std"]

    J = rng.standard_normal((net_size, net_size)) * J_std / np.sqrt(net_size)
    JExt = H_std * rng.standard_normal((net_size, sys_dim))

    return J, JExt

import numpy as np


def set_linear_rnn(options, sys_dim, seed=None):
    """
    Initialize reservoir weight matrices.

    J is initialized as a sparse random matrix:
    - each off-diagonal entry is nonzero with probability p
    - nonzero entries are drawn from a standard normal
    - then J is rescaled so its spectral radius equals spectral_radius

    JExt is initialized as before.

    Parameters
    ----------
    options : dict
        Must contain:
        - "NetSize": int
        - "H_std": float
        - "p": float in [0, 1]
        - "spectral_radius": float
        Optional:
        - "J_diag": float, diagonal value of J (default 0.0)
    sys_dim : int
        Input dimension.
    seed : int or None
        Random seed.

    Returns
    -------
    J : ndarray, shape (NetSize, NetSize)
        Reservoir weight matrix.
    JExt : ndarray, shape (NetSize, sys_dim)
        Input weight matrix.
    """
    rng = np.random.default_rng(seed)

    net_size = options["NetSize"]
    H_std = options["H_std"]
    p = options["p"]
    spectral_radius = options["J_std"]
    J_diag = options.get("J_diag", 0.0)

    if not (0.0 <= p <= 1.0):
        raise ValueError("'p' must be between 0 and 1.")

    if spectral_radius < 0.0:
        raise ValueError("'spectral_radius' must be nonnegative.")

    # Sparse mask
    mask = rng.random((net_size, net_size)) < p

    # Random sparse matrix
    J = np.zeros((net_size, net_size), dtype=float)
    J[mask] = rng.standard_normal(np.count_nonzero(mask))

    # Optional fixed diagonal
    np.fill_diagonal(J, J_diag)

    # Normalize by spectral radius
    eigvals = np.linalg.eigvals(J)
    sr = np.max(np.abs(eigvals))

    if sr > 0:
        J *= spectral_radius / sr

    # Input weights unchanged
    JExt = H_std * rng.standard_normal((net_size, sys_dim))

    return J, JExt


def reservoir_dyn(net_params, X, t, sys_dim, dt, seed=None):
    """
    Simulate reservoir dynamics driven by an input signal.

    This matches the Julia update:
        dRC = (field + interaction_term - RC[:, i]) / tau
        RC[:, i+1] = RC[:, i] + dRC * dt

    Parameters
    ----------
    net_params : dict
        Must contain:
        - "NetSize"
        - "J_std"
        - "H_std"
        - "tau"
    X : ndarray, shape (sys_dim, T)
        Input signal.
    t : ndarray, shape (T,)
        Time vector.
    sys_dim : int
        Input dimension.
    dt : float
        Time step.
    seed : int or None
        Random seed for weight initialization.

    Returns
    -------
    RC : ndarray, shape (NetSize, T)
        Reservoir states.
    t : ndarray, shape (T,)
        Same time vector.
    LRNN : dict
        Reservoir structure/parameters.
    """
    X = np.asarray(X, dtype=float)
    t = np.asarray(t, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array with shape (sys_dim, T).")
    if X.shape[0] != sys_dim:
        raise ValueError(f"X must have shape ({sys_dim}, T), got {X.shape}.")
    if X.shape[1] != len(t):
        raise ValueError("The number of time points in X and t must match.")

    LRNN = {}

    J, JExt = set_linear_rnn(net_params, sys_dim, seed=seed)

    LRNN["tau"] = net_params["tau"]
    LRNN["JExt"] = JExt
    LRNN["J"] = J
    LRNN["NetSize"] = net_params["NetSize"]
    LRNN["sys_dim"] = sys_dim
    LRNN["J_std"] = net_params["J_std"]
    LRNN["dt"] = dt

    RC = np.zeros((net_params["NetSize"], len(t)), dtype=float)

    for i in range(len(t) - 1):
        field = JExt @ X[:, i]
        interaction_term = J @ RC[:, i]
        dRC = (field + interaction_term - RC[:, i]) / net_params["tau"]
        RC[:, i + 1] = RC[:, i] + dRC * dt

    return RC, t, LRNN


def train_readout(LRNN, RC, Y, ridge=0.0):
    """
    Train a linear readout JOut from reservoir states to targets.

    This solves:
        argmin_W ||Y - W^T RC||^2 + ridge ||W||^2

    so that the output is:
        y = JOut^T r

    Parameters
    ----------
    LRNN : dict
        Reservoir dictionary from reservoir_dyn.
    RC : ndarray, shape (NetSize, T)
        Reservoir states.
    Y : ndarray, shape (sys_dim, T)
        Target output signal.
    ridge : float
        Ridge regularization strength.

    Returns
    -------
    LRNN : dict
        Updated dictionary with:
        - "JOut"
        - "Last_Train_Step"
        - "Last_Input"
        - "Error"
    """
    RC = np.asarray(RC, dtype=float)
    Y = np.asarray(Y, dtype=float)

    net_size, T = RC.shape
    sys_dim, Ty = Y.shape

    if Ty != T:
        raise ValueError("RC and Y must have the same number of time samples.")
    if sys_dim != LRNN["sys_dim"]:
        raise ValueError("Y first dimension must match LRNN['sys_dim'].")

    G = RC @ RC.T
    if ridge > 0.0:
        G = G + ridge * np.eye(net_size)

    JOut = np.linalg.solve(G, RC @ Y.T)

    Yhat = JOut.T @ RC
    err = np.sqrt(np.mean((Y - Yhat) ** 2, axis=1))

    LRNN["JOut"] = JOut
    LRNN["Last_Train_Step"] = RC[:, -1].copy()
    LRNN["Last_Input"] = Y[:, -1].copy()
    LRNN["Error"] = err

    return LRNN


def autonomous_dynamics(LRNN, steps, seed=None):
    """
    Run autonomous reservoir dynamics exactly in the Julia style.

    Julia logic:
        noise = randn(sys_dim) * Error
        field = JExt * (input_right_now + noise)
        interaction_term = J * step_right_now
        dRC = (field + interaction_term - step_right_now) / tau
        step_right_now = step_right_now + dRC * dt
        input_right_now = JOut' * step_right_now

    Parameters
    ----------
    LRNN : dict
        Must contain:
        - "J"
        - "JExt"
        - "JOut"
        - "tau"
        - "dt"
        - "sys_dim"
        - "Last_Train_Step"
        - "Last_Input"
        - "Error"
    steps : int
        Number of autonomous steps.
    seed : int or None
        Random seed.

    Returns
    -------
    simulation : ndarray, shape (sys_dim, steps)
        Generated output.
    t : ndarray, shape (steps,)
        Time vector.
    """
    rng = np.random.default_rng(seed)

    simulation = np.zeros((LRNN["sys_dim"], steps), dtype=float)
    t = np.zeros(steps, dtype=float)

    step_right_now = LRNN["Last_Train_Step"].copy()
    input_right_now = LRNN["Last_Input"].copy()

    for i in range(steps):
        noise = rng.standard_normal(LRNN["sys_dim"]) * LRNN["Error"]

        field = LRNN["JExt"] @ (input_right_now + noise)
        interaction_term = LRNN["J"] @ step_right_now
        dRC = (field + interaction_term - step_right_now) / LRNN["tau"]

        step_right_now = step_right_now + dRC * LRNN["dt"]
        input_right_now = LRNN["JOut"].T @ step_right_now

        simulation[:, i] = input_right_now
        t[i] = (i + 1) * LRNN["dt"]

    return simulation, t
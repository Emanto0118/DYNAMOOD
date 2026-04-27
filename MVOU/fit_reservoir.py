import numpy as np
import matplotlib.pyplot as plt

from mvou import save_mvou_matrix, mvou_dynamics
from reservoir import reservoir_dyn, train_readout, autonomous_dynamics
from residues_and_poles import compare_reservoir_to_mvou, plot_poles_vs_mvou, plot_importance_spectrum


def fit_reservoir_on_mvou():
    # ----------------------------
    # 1) MVOU parameters
    # ----------------------------
    mvou_params = {
        "sys_dim": 10,
        "radius": 0.9,
        "tau": 2.0,
        "temperature": 0.5,
        "dt": 0.01,
        "filename": "mvou_matrix.pkl",
        "seed": 569,
    }

    transient = 20.0
    life = 1000.0
    subdim = 5

    # Generate and save stable MVOU matrix
    save_mvou_matrix(mvou_params)

    # Simulate MVOU process
    t_mvou, X_mvou, mvou_out = mvou_dynamics(
        transient=transient,
        life=life,
        params=mvou_params,
    )

    mvou_params["sys_dim"] = subdim

    X_mvou = X_mvou[:subdim]

    # X_mvou already has shape (sys_dim, time)
    print("MVOU trajectory shape:", X_mvou.shape)

    # ----------------------------
    # 2) Reservoir parameters
    # ----------------------------
    net_params = {
        "NetSize": 500,
        "J_std": 0.95,
        "H_std": 0.5,
        "tau": 0.01,
        "p" : 0.03,
    }

    # Drive the reservoir with the MVOU signal
    RC, t_train, LRNN = reservoir_dyn(
        net_params=net_params,
        X=X_mvou,
        t=t_mvou,
        sys_dim=mvou_params["sys_dim"],
        dt=mvou_params["dt"],
        seed=0,
    )

    transient = 1000

    # Fit linear readout so reservoir reproduces the MVOU signal
    LRNN = train_readout(
        LRNN=LRNN,
        RC=RC[:, transient:],
        Y=X_mvou[:, transient:],
        ridge=1e-3,
    )

    print("Reservoir states shape:", RC.shape)
    print("Readout shape:", LRNN["JOut"].shape)
    print("Training RMSE per component:", LRNN["Error"])

    # ----------------------------
    # 3) Autonomous rollout
    # ----------------------------
    auto_steps = 5000

    simulation, t_auto = autonomous_dynamics(
        LRNN=LRNN,
        steps=auto_steps,
        seed=1,
    )

    print("Autonomous simulation shape:", simulation.shape)

    # ----------------------------
    # 4) Plot comparison
    # ----------------------------
    fig, axes = plt.subplots(mvou_params["sys_dim"], 1, figsize=(10, 7), sharex=False)

    if mvou_params["sys_dim"] == 1:
        axes = [axes]

    show_train = min(3000, X_mvou.shape[1])
    show_auto = min(3000, simulation.shape[1])

    for k in range(mvou_params["sys_dim"]):
        axes[k].plot(t_mvou[:show_train], X_mvou[k, :show_train], label="MVOU training signal")
        axes[k].plot(t_auto[:show_auto], simulation[k, :show_auto], label="Reservoir autonomous", alpha=0.8)
        axes[k].set_ylabel(f"x[{k}]")
        axes[k].legend(loc="upper right")

    axes[-1].set_xlabel("time")
    plt.tight_layout()
    plt.show()


    mvou_params_for_compare = {
        "M": mvou_out["M"],
        "tau": mvou_params["tau"],
    }

    results = compare_reservoir_to_mvou(LRNN, mvou_params_for_compare)

    print("A_eff shape:", results["A_eff"].shape)
    print("Top 10 reservoir poles by importance:")
    idx = np.argsort(results["importance"])[::-1][:10]
    for j in idx:
        lam = results["poles"][j]
        imp = results["importance_norm"][j]
        print(f"{j:4d}  pole = {lam.real:+.4f} {lam.imag:+.4f}j   importance = {imp:.4f}")

    print(results["eigvals_mvou"])

    plot_poles_vs_mvou(results, top_k=10)
    plot_importance_spectrum(results)

    return {
        "mvou_time": t_mvou,
        "mvou_signal": X_mvou,
        "mvou_params_out": mvou_out,
        "reservoir_states": RC,
        "LRNN": LRNN,
        "auto_time": t_auto,
        "auto_signal": simulation,
    }


if __name__ == "__main__":
    results = fit_reservoir_on_mvou()